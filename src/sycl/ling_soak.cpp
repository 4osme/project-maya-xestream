#include "ling_engine.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace ling = maya::ling;
using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;

namespace {
constexpr std::size_t mib = 1 << 20;
using Prompt = std::vector<std::uint32_t>;
using Logits = std::vector<float>;

std::size_t number(std::string_view text) {
    std::size_t value{};
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) {
        throw std::invalid_argument("expected a nonnegative integer");
    }
    return value;
}

Prompt read_prompt(const char* path, std::size_t limit) {
    std::ifstream file(path);
    Prompt result;
    for (std::string id; file >> id;) {
        const auto token = number(id);
        if (token >= ling::vocab || result.size() >= limit) throw std::invalid_argument("invalid soak prompt");
        result.push_back(static_cast<std::uint32_t>(token));
    }
    if (result.empty() || !file.eof() || file.bad()) throw std::runtime_error("cannot read soak prompt");
    return result;
}

struct Memory {
    std::uint64_t total{}, resident{}; // KiB
};

// Xe DRM fdinfo accounts for this process, not desktop/other clients.
// Deduplicate fd aliases by (PCI BDF, DRM client ID).
class VramProbe {
public:
    VramProbe() : sampler_([this](std::stop_token stop) {
        while (!stop.stop_requested()) {
            try { sample(); } catch (...) {
                const std::scoped_lock lock(mutex_);
                ++errors_;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
    }) {}

    void report(std::size_t round, bool final = false) {
        if (final) {
            sampler_.request_stop();
            sampler_.join();
        }
        const std::scoped_lock lock(mutex_);
        for (const auto& [pci, memory] : peak_) {
            std::cout << "vram pci=" << pci << " total_peak_mib=" << double(memory.total) / 1024
                      << " resident_peak_mib=" << double(memory.resident) / 1024 << " round=" << round
                      << " final=" << final << '\n';
        }
        std::cout << "vram_samples=" << samples_ << " sample_errors=" << errors_
                  << " reported_gpus=" << peak_.size() << '\n';
        if (peak_.empty()) std::cout << "vram fdinfo unavailable; use startup USM allocation totals\n";
    }
private:
    void sample() {
        std::map<std::pair<std::string, std::string>, Memory> clients;
        for (const auto& fd : std::filesystem::directory_iterator("/proc/self/fdinfo")) {
            std::ifstream file(fd.path());
            std::string pci, client, line;
            Memory memory;
            for (; std::getline(file, line);) {
                std::istringstream fields(line);
                std::string key;
                fields >> key;
                if (key == "drm-pdev:") fields >> pci;
                else if (key == "drm-client-id:") fields >> client;
                else if (key.starts_with("drm-total-vram") || key.starts_with("drm-resident-vram")) {
                    std::uint64_t size{};
                    std::string unit;
                    if (fields >> size >> unit && unit == "KiB") {
                        if (key.starts_with("drm-total-")) memory.total += size;
                        else memory.resident += size;
                    }
                }
            }
            if (!pci.empty() && !client.empty() && (memory.total || memory.resident)) {
                clients.emplace(std::pair{pci, client}, memory);
            }
        }
        std::map<std::string, Memory> by_gpu;
        for (const auto& [id, memory] : clients) {
            by_gpu[id.first].total += memory.total;
            by_gpu[id.first].resident += memory.resident;
        }
        const std::scoped_lock lock(mutex_);
        for (const auto& [pci, now] : by_gpu) {
            auto& peak = peak_[pci];
            peak.total = std::max(peak.total, now.total);
            peak.resident = std::max(peak.resident, now.resident);
        }
        ++samples_;
    }
    std::map<std::string, Memory> peak_;
    std::size_t samples_{}, errors_{};
    std::mutex mutex_;
    std::jthread sampler_;
};

struct Reference {
    std::vector<Logits> rows;
    std::vector<Prompt> ids;
};

template<class T>
void read_binary(std::istream& stream, std::span<T> values) {
    if (!stream.read(reinterpret_cast<char*>(values.data()), values.size_bytes())) {
        throw std::runtime_error("truncated soak reference");
    }
}

template<class T>
void write_binary(std::ostream& stream, std::span<const T> values) {
    if (!stream.write(reinterpret_cast<const char*>(values.data()), values.size_bytes())) {
        throw std::runtime_error("cannot write soak reference");
    }
}

constexpr std::string_view reference_magic = "LINGSOAK1";
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);

Reference load_reference(const std::filesystem::path& path, const std::vector<Prompt>& prompts, std::size_t generate) {
    std::ifstream stream(path, std::ios::binary);
    std::string magic(reference_magic.size(), '\0');
    read_binary(stream, std::span(magic));
    if (magic != reference_magic) throw std::runtime_error("unexpected soak reference format");
    std::uint32_t count{};
    read_binary(stream, std::span(&count, 1));
    if (count != generate) throw std::runtime_error("soak reference generation length does not match");
    for (const auto& prompt : prompts) {
        read_binary(stream, std::span(&count, 1));
        if (count != prompt.size()) throw std::runtime_error("soak reference prompt length does not match");
        Prompt ids(count);
        read_binary(stream, std::span(ids));
        if (ids != prompt) throw std::runtime_error("soak reference prompt tokens do not match");
    }
    Reference reference;
    reference.ids.resize(prompts.size(), Prompt(generate));
    for (auto& ids : reference.ids) read_binary(stream, std::span(ids));
    reference.rows.resize(generate, Logits(prompts.size() * ling::vocab));
    for (auto& row : reference.rows) read_binary(stream, std::span(row));
    if (stream.peek() != std::char_traits<char>::eof() || stream.bad()) {
        throw std::runtime_error("unexpected soak reference suffix");
    }
    return reference;
}

void save_reference(const std::filesystem::path& path, const std::vector<Prompt>& prompts,
                    const Reference& reference, std::size_t generate) {
    if (std::filesystem::exists(path)) throw std::runtime_error("refusing to overwrite soak reference");
    std::ofstream stream(path, std::ios::binary);
    write_binary(stream, std::span(reference_magic));
    const auto count = static_cast<std::uint32_t>(generate);
    write_binary(stream, std::span(&count, 1));
    for (const auto& prompt : prompts) {
        const auto count = static_cast<std::uint32_t>(prompt.size());
        write_binary(stream, std::span(&count, 1));
        write_binary(stream, std::span(prompt));
    }
    for (const auto& ids : reference.ids) write_binary(stream, std::span(ids));
    for (const auto& row : reference.rows) write_binary(stream, std::span(row));
    stream.close();
    if (!stream) throw std::runtime_error("cannot finish writing soak reference");
}

std::vector<ling::DecodeItem> pick(const Logits& rows, std::size_t sequences, std::vector<Prompt>& ids) {
    std::vector<ling::DecodeItem> items;
    for (std::size_t s = 0; s < sequences; ++s) {
        const auto token = ling::greedy_token(std::span(rows).subspan(s * ling::vocab, ling::vocab));
        items.push_back({s, token});
        ids[s].push_back(token);
    }
    return items;
}

void request(ling::Engine& engine, std::span<const Prompt> prompts, std::string_view label,
             std::size_t round, std::size_t generate, Reference& reference) {
    const auto slots = prompts.size();
    const bool build_reference = reference.rows.empty();
    for (std::size_t s = 0; s < slots; ++s) engine.reset_sequence(s);
    auto verify = [&](const Logits& rows, std::size_t step) {
        if (build_reference) {
            reference.rows.push_back(rows);
        } else {
            const auto& expected = reference.rows.at(step);
            if (rows.size() != expected.size() ||
                std::memcmp(rows.data(), expected.data(), rows.size() * sizeof(float)) != 0) {
                throw std::runtime_error("logit mismatch: " + std::string(label) + " round " +
                                         std::to_string(round + 1) + " step " + std::to_string(step));
            }
        }
    };

    Logits logits;
    logits.reserve(slots * ling::vocab);
    std::vector<Prompt> ids(slots);
    std::vector<ling::DecodeItem> items;
    items.reserve(slots);
    const auto start = Clock::now();
    std::size_t prompt_tokens = 0;
    for (std::size_t s = 0; s < slots; ++s) {
        auto row = engine.prefill(s, prompts[s], true);
        const auto token = ling::greedy_token(row);
        items.push_back({s, token});
        ids[s].push_back(token);
        logits.insert(logits.end(), row.begin(), row.end());
        prompt_tokens += prompts[s].size();
        std::cout << "slot=" << s << " request=" << label << " round=" << round + 1
                  << " prompt_tokens=" << prompts[s].size()
                  << " first_token_ms=" << Seconds(Clock::now() - start).count() * 1000 << '\n';
    }
    const auto prefill = Seconds(Clock::now() - start).count();
    verify(logits, 0);
    double first_decode = 0, steady = 0;
    std::vector<double> steady_steps;
    steady_steps.reserve(generate - 2);
    for (std::size_t step = 1; step < generate; ++step) {
        const auto began = Clock::now();
        logits = engine.decode(items);
        items = pick(logits, slots, ids); // force the same fixed workload past EOS
        const auto elapsed = Seconds(Clock::now() - began).count();
        if (step == 1) first_decode = elapsed;
        else {
            steady += elapsed;
            steady_steps.push_back(elapsed);
        }
        verify(logits, step); // validation is outside the inference timing
    }
    for (std::size_t s = 0; s < slots; ++s) {
        if (engine.position(s) != prompts[s].size() + generate - 1) {
            throw std::runtime_error("unexpected position after soak request");
        }
    }
    if (build_reference) reference.ids = ids;
    else if (reference.ids != ids) throw std::runtime_error("generated IDs differ from soak reference");
    std::sort(steady_steps.begin(), steady_steps.end());
    const auto p95 = steady_steps[(95 * steady_steps.size() + 99) / 100 - 1];
    std::cout << "request=" << label << " round=" << round + 1 << " prompt_tokens=" << prompt_tokens
              << " sequences=" << slots << " all_first_tokens_ms=" << prefill * 1000
              << " first_decode_ms=" << first_decode * 1000
              << " prefill_tok_s=" << prompt_tokens / prefill
              << " steady_decode_tok_s=" << slots * (generate - 2) / steady
              << " steady_decode_mean_ms=" << steady * 1000 / (generate - 2)
              << " steady_decode_p95_ms=" << p95 * 1000
              << " logit_rows=" << slots * generate
              << (build_reference ? " baseline" : " bit_identical") << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 12) {
            throw std::invalid_argument("Usage: maya-ling-soak PACK HOT_PROFILE B70_LAYERS CONTEXT SECONDS GENERATE LONG SHORT1 SHORT2 SHORT3 SHORT4\n"
                                        "   or: maya-ling-soak --all-long PACK HOT_PROFILE B70_LAYERS CONTEXT SECONDS GENERATE LONG1 LONG2 LONG3 LONG4\n"
                                        "Optional: --prefill-batch N --workspace-row-kib N --ragged-experts --mla-batch-context --min-rounds N --reference-in FILE --reference-out FILE");
        }
        const bool all_long = std::string_view(argv[1]) == "--all-long";
        const int offset = all_long ? 1 : 0;
        auto devices = ling::arc_devices();
        const auto b70 = number(argv[3 + offset]), context = number(argv[4 + offset]);
        const auto minimum = number(argv[5 + offset]), generate = number(argv[6 + offset]);
        if (devices.size() != 2 ||
            devices[0].get_info<sycl::info::device::name>().find("B70") == std::string::npos ||
            devices[1].get_info<sycl::info::device::name>().find("B580") == std::string::npos) {
            throw std::invalid_argument("soak needs B70 then B580, with no other Arc GPUs visible");
        }
        if (!b70 || b70 >= ling::layers || !minimum || generate < 3 || generate > context ||
            context > ling::context_limit) throw std::invalid_argument("invalid soak settings");
        std::vector<Prompt> prompts;
        for (int i = 7 + offset; i < 12; ++i) prompts.push_back(read_prompt(argv[i], context - generate + 1));

        ling::Settings settings;
        settings.context = context;
        settings.sequences = 4;
        settings.prefill_batch = 16;
        settings.dot = maya::xmx::Dot::subbyte;
        settings.vram_bytes = {31000 * mib, 11200 * mib};
        settings.layers_per_gpu = {b70, ling::layers - b70};
        settings.hot_profile = argv[2 + offset];
        settings.coalesce_cold_dma = true;
        settings.pipeline_cold_dma = true;
        std::size_t min_rounds = 2;
        std::filesystem::path reference_in, reference_out;
        for (int i = 12; i < argc; ++i) {
            const std::string_view option = argv[i];
            if (option == "--ragged-experts") {
                settings.ragged_experts = true;
                continue;
            }
            if (option == "--mla-batch-context") {
                settings.mla_batch_context = settings.mla_batch_projections = true;
                continue;
            }
            if (++i == argc) throw std::invalid_argument("missing soak option value");
            if (option == "--prefill-batch") settings.prefill_batch = number(argv[i]);
            else if (option == "--workspace-row-kib") settings.workspace_row_kib = number(argv[i]);
            else if (option == "--min-rounds") min_rounds = number(argv[i]);
            else if (option == "--reference-in") reference_in = argv[i];
            else if (option == "--reference-out") reference_out = argv[i];
            else throw std::invalid_argument("invalid soak option: " + std::string(option));
        }
        if (!min_rounds || (!all_long && (!reference_in.empty() || !reference_out.empty())) ||
            (!reference_in.empty() && !reference_out.empty())) {
            throw std::invalid_argument("invalid soak round count or reference mode");
        }

        std::cout << std::fixed << std::setprecision(2) << std::unitbuf;
        std::cout << "mode=" << (all_long ? "long4" : "mixed") << " context=" << context
                  << " minimum_s=" << minimum << " generate=" << generate
                  << " prefill_batch=" << settings.prefill_batch << " ragged_experts=" << settings.ragged_experts
                  << " mla_batch_context=" << settings.mla_batch_context
                  << " workspace_row_kib=" << settings.workspace_row_kib << '\n';
        Reference long_reference, short_reference;
        if (!reference_in.empty()) {
            long_reference = load_reference(reference_in, prompts, generate);
            std::cout << "loaded_reference=" << reference_in << " logit_rows=" << prompts.size() * generate << '\n';
        }
        VramProbe vram;
        const auto startup = Clock::now();
        ling::Engine engine(argv[1 + offset], std::move(devices), settings);
        std::cout << "load_s=" << Seconds(Clock::now() - startup).count() << '\n';
        const auto begin = Clock::now();
        std::size_t rounds = 0;
        do {
            if (all_long) {
                request(engine, prompts, "long4", rounds, generate, long_reference);
            } else {
                request(engine, std::span(prompts).first(1), "long", rounds, generate, long_reference);
                request(engine, std::span(prompts).subspan(1), "short4", rounds, generate, short_reference);
            }
            ++rounds;
            vram.report(rounds);
        } while (rounds < min_rounds || Seconds(Clock::now() - begin).count() < minimum);
        const auto elapsed = Seconds(Clock::now() - begin).count();
        vram.report(rounds, true);
        if (!reference_out.empty()) {
            save_reference(reference_out, prompts, long_reference, generate);
            std::cout << "saved_reference=" << reference_out << " logit_rows=" << prompts.size() * generate << '\n';
        }
        std::cout << "PASS soak rounds=" << rounds << " workloads=" << (all_long ? 1 : 2) * rounds
                  << " sequences=" << (all_long ? 4 : 5) * rounds << " elapsed_s=" << elapsed
                  << " mismatches=0 inference_errors=0\n";
    } catch (const std::exception& e) {
        std::cerr << "FAIL soak: " << e.what() << '\n';
        return 1;
    }
}
