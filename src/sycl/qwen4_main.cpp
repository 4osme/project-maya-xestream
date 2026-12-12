#include "qwen4_engine.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace qwen4 = maya::qwen4;
namespace {
using Clock = std::chrono::steady_clock;
constexpr std::size_t mib = 1 << 20;

std::size_t number(std::string_view value) {
    std::size_t n{};
    const auto r = std::from_chars(value.data(), value.data() + value.size(), n);
    if (value.empty() || r.ec != std::errc{} || r.ptr != value.data() + value.size()) {
        throw std::invalid_argument("expected non-negative integer: " + std::string(value));
    }
    return n;
}

std::vector<std::size_t> numbers(std::string_view value) {
    std::vector<std::size_t> out;
    while (true) {
        const auto end = value.find(',');
        out.push_back(number(value.substr(0, end)));
        if (end == std::string_view::npos) break;
        value.remove_prefix(end + 1);
    }
    return out;
}

std::vector<std::uint32_t> parse_tokens(std::string_view value) {
    std::vector<std::uint32_t> out;
    for (auto v : numbers(value)) out.push_back(static_cast<std::uint32_t>(v));
    return out;
}

std::uint32_t sample_logits(const std::vector<float>& logits, float temperature,
                            float top_p, std::size_t top_k, std::mt19937_64& rng) {
    if (temperature <= 0.0f) return qwen4::greedy_token(logits);
    const std::size_t n = logits.size();
    const float inv_t = 1.0f / temperature;
    // Fast path: collect finite candidates, apply top_k then top_p (nucleus)
    std::vector<std::pair<float, std::uint32_t>> cand;
    if (top_k > 0 && top_k < n) {
        cand.resize(n);
        for (std::size_t i = 0; i < n; ++i) {
            cand[i] = {std::isfinite(logits[i]) ? logits[i] : -1e30f, static_cast<std::uint32_t>(i)};
        }
        std::nth_element(cand.begin(), cand.begin() + top_k, cand.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize(top_k);
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    } else if (top_p > 0.0f && top_p < 1.0f) {
        // Compute max logit first and skip negligible tails (< max - 25*T) before sorting
        float max_l = -1e30f;
        for (float v : logits) if (std::isfinite(v) && v > max_l) max_l = v;
        const float cutoff = max_l - 25.0f * temperature;
        cand.reserve(1024);
        for (std::size_t i = 0; i < n; ++i) {
            if (std::isfinite(logits[i]) && logits[i] >= cutoff) {
                cand.emplace_back(logits[i], static_cast<std::uint32_t>(i));
            }
        }
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    } else {
        // Full softmax sampling (temperature=1.0, top_p=1.0, top_k=0 — ISTA-DASLab exact setting)
        float max_l = -1e30f;
        for (float v : logits) if (std::isfinite(v) && v > max_l) max_l = v;
        std::vector<double> probs(n);
        double sum = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double p = std::isfinite(logits[i]) ? std::exp(static_cast<double>(logits[i] - max_l) * inv_t) : 0.0;
            probs[i] = p;
            sum += p;
        }
        if (!(sum > 0.0)) return qwen4::greedy_token(logits);
        std::uniform_real_distribution<double> dist(0.0, sum);
        double r = dist(rng);
        for (std::size_t i = 0; i < n; ++i) {
            r -= probs[i];
            if (r <= 0.0) return static_cast<std::uint32_t>(i);
        }
        return static_cast<std::uint32_t>(n - 1);
    }

    if (cand.empty()) return qwen4::greedy_token(logits);
    const float max_l = cand[0].first;
    std::vector<double> probs(cand.size());
    double sum = 0.0;
    for (std::size_t i = 0; i < cand.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(cand[i].first - max_l) * inv_t);
        sum += probs[i];
    }
    if (top_p > 0.0f && top_p < 1.0f && sum > 0.0) {
        double cum = 0.0;
        std::size_t keep = cand.size();
        for (std::size_t i = 0; i < cand.size(); ++i) {
            cum += probs[i] / sum;
            if (cum >= static_cast<double>(top_p)) {
                keep = i + 1;
                break;
            }
        }
        probs.resize(keep);
        cand.resize(keep);
        sum = std::accumulate(probs.begin(), probs.end(), 0.0);
    }
    if (!(sum > 0.0)) return cand[0].second;
    std::uniform_real_distribution<double> dist(0.0, sum);
    double r = dist(rng);
    for (std::size_t i = 0; i < probs.size(); ++i) {
        r -= probs[i];
        if (r <= 0.0) return cand[i].second;
    }
    return cand.back().second;
}

void help() {
    std::cout <<
        "Usage: maya-qwen4-sycl --pack DIR --tokens ID,ID,... [options]\n"
        "       maya-qwen4-sycl --list-devices\n"
        "  --gpus ID,ID            Arc GPU indices (default: all)\n"
        "  --layers-per-gpu N,N    contiguous layer split summing to 40 (e.g. 28,12 for B70+B580)\n"
        "  --vram-mib N,N          cap each GPU's VRAM budget in MiB\n"
        "  --ple-path DIR          directory containing ple_ngram.bin and ple_ngram.json (default: --pack)\n"
        "  --ple-ram               mmap ple_ngram.bin into host DRAM (zero pread syscalls)\n"
        "  --mtp / --no-mtp        enable/disable MTP speculative decoding (default: --mtp)\n"
        "  --mtp-quant MODE        MTP sidecar precision: bf16 (default), w8, w4, or auto\n"
        "  --mtp-steps N           MTP speculative draft steps per verify, 1-3 (default: 2)\n"
        "  --boundary-fp32         disable BF16 compression on multi-GPU prefill boundary transfers\n"
        "  --no-vision             disable loading vision_bf16 sidecar\n"
        "  --kv-quant MODE         QSA KV cache precision: i8 (default) or i4 (50% KV VRAM)\n"
        "  --emb-host              keep INT8 embedding table (~500 MiB) in host RAM\n"
        "  --qsa-fp32-prefill      use FP32 reference prefill QSA (decode unchanged)\n"
        "  --gdn-fp32-prefill      use FP32 scalar prefill GDN (decode unchanged)\n"
        "  --no-fused-hc           disable fused HC up + pre-mix epilogue (A/B validation)\n"
        "  --context N             maximum context length up to 1048576 (default: 4096)\n"
        "  --prefill-batch N       prefill chunk width, 1-4096 (default: 256)\n"
        "  --generate N            number of greedy tokens to generate (default: 16)\n"
        "  --eval-stdin            persistent stdin/stdout eval mode (CHOICE or GEN lines)\n"
        "  --xmx-dot MODE          subbyte (default: int2/int4/int8 XMX), integer, or bf16\n"
        "  --mixed-projections     allow int2/int4/int8 attention, HC, and shared FFN tensors\n"
        "  --allow-ram-offload     stream cold experts from pinned host RAM when VRAM is tight\n"
        "  --cpu-cold-experts MODE cold expert mode: auto (default: PCIe vs CPU AVX-VNNI), on, off\n"
        "  --host-mib N            pinned RAM cap for cold experts (default: 65536)\n"
        "  --hot-profile FILE      calibrated 'layer expert count' rows for hot expert pinning\n"
        "  --hot-per-layer N       upper limit on VRAM-resident experts per layer (default: 256)\n"
        "  --no-ragged-experts     disable grouping unequal prefill expert rows by DPAS M tile\n"
        "  --xve-decode            use XVE W4A16/W8A16 GEMV for decode projections (rows <= 4)\n"
        "  --host-staged           disable PCIe peer access between GPUs\n"
        "  env MAYA_PLE_THREADS=N  N-gram SSD read threads (default 4x cores, clamped to 8..32)\n";
}
} // namespace

int main(int argc, char** argv) try {
    qwen4::Settings settings;
    std::filesystem::path pack;
    std::vector<std::uint32_t> prompt;
    std::vector<std::size_t> gpu_ids;
    std::size_t generate = 16;
    bool list = false;
    bool eval_stdin = false;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") { help(); return 0; }
        if (arg == "--list-devices") { list = true; continue; }
        if (arg == "--eval-stdin") { eval_stdin = true; continue; }
        if (arg == "--host-staged") { settings.peer_access = false; continue; }
        if (arg == "--ple-ram") { settings.ple_ram = true; continue; }
        if (arg == "--boundary-fp32") { settings.boundary_bf16 = false; continue; }
        if (arg == "--mtp") { settings.enable_mtp = true; continue; }
        if (arg == "--no-mtp") { settings.enable_mtp = false; continue; }
        if (arg == "--qsa-fp32-prefill") { settings.qsa_xmx_prefill = false; continue; }
        if (arg == "--gdn-fp32-prefill") { settings.gdn_xmx_prefill = false; continue; }
        if (arg == "--no-fused-hc") { settings.fused_hc = false; continue; }
        if (arg == "--trace-mtp") { settings.trace_mtp = true; continue; }
        if (arg == "--profile") { settings.profile = true; continue; }
        if (arg == "--no-vision") { settings.enable_vision = false; continue; }
        if (arg == "--emb-host") { settings.emb_host = true; continue; }
        if (arg == "--mixed-projections") { settings.mixed_projections = true; continue; }
        if (arg == "--allow-ram-offload") { settings.allow_ram_offload = true; continue; }
        if (arg == "--no-ragged-experts") { settings.ragged_experts = false; continue; }
        if (arg == "--xve-decode") { settings.xve_decode = true; continue; }
        if (i + 1 == argc) throw std::invalid_argument("missing value for " + std::string(arg));
        const std::string_view val(argv[++i]);
        if (arg == "--pack") pack = val;
        else if (arg == "--mtp-quant") settings.mtp_quant = std::string(val);
        else if (arg == "--kv-quant") {
            if (val == "i8" || val == "q8" || val == "8") settings.kv_bits = 8;
            else if (val == "i4" || val == "q4" || val == "4") settings.kv_bits = 4;
            else throw std::invalid_argument("--kv-quant must be i8 or i4");
        }
        else if (arg == "--cpu-cold-experts") settings.cpu_cold_experts = std::string(val);
        else if (arg == "--mtp-steps") {
            const auto v = number(val);
            if (v < 1 || v > 3) throw std::invalid_argument("--mtp-steps must be 1..3");
            settings.mtp_steps = v;
        }
        else if (arg == "--tokens") prompt = parse_tokens(val);
        else if (arg == "--gpus") gpu_ids = numbers(val);
        else if (arg == "--layers-per-gpu") settings.layers_per_gpu = numbers(val);
        else if (arg == "--vram-mib") {
            settings.vram_bytes = numbers(val);
            for (auto& v : settings.vram_bytes) v *= mib;
        }
        else if (arg == "--ple-path") settings.ple_path = val;
        else if (arg == "--capture-calibration") settings.capture_calibration = val;
        else if (arg == "--host-mib") settings.host_bytes = number(val) * mib;
        else if (arg == "--hot-profile") settings.hot_profile = val;
        else if (arg == "--hot-per-layer") settings.hot_per_layer = number(val);
        else if (arg == "--context") settings.context = number(val);
        else if (arg == "--prefill-batch") settings.prefill_batch = number(val);
        else if (arg == "--generate") generate = number(val);
        else if (arg == "--xmx-dot" && val == "subbyte") settings.dot = maya::xmx::Dot::subbyte;
        else if (arg == "--xmx-dot" && val == "integer") settings.dot = maya::xmx::Dot::integer;
        else if (arg == "--xmx-dot" && val == "bf16") settings.dot = maya::xmx::Dot::bf16;
        else throw std::invalid_argument("unknown option: " + std::string(arg));
    }

    auto all = qwen4::arc_devices();
    if (list) {
        for (std::size_t i = 0; i < all.size(); ++i) {
            std::cout << i << ": " << all[i].get_info<sycl::info::device::name>() << " ("
                      << all[i].get_info<sycl::info::device::global_mem_size>() / mib << " MiB)\n";
        }
        return all.empty() ? 1 : 0;
    }
    if (pack.empty() || (!eval_stdin && prompt.empty())) {
        help();
        return 1;
    }

    std::vector<sycl::device> devices;
    if (gpu_ids.empty()) {
        devices = std::move(all);
    } else {
        for (auto id : gpu_ids) {
            if (id >= all.size()) throw std::invalid_argument("Arc device index out of range");
            devices.push_back(all[id]);
        }
    }

    qwen4::Engine engine(pack, std::move(devices), settings);

    if (eval_stdin) {
        auto run_prefill = [&](const std::vector<std::uint32_t>& toks) {
            std::vector<float> lg;
            for (std::size_t pos = 0; pos < toks.size(); pos += settings.prefill_batch) {
                const auto take = std::min(settings.prefill_batch, toks.size() - pos);
                const bool is_last = (pos + take == toks.size());
                lg = engine.prefill(0, std::span(toks).subspan(pos, take), is_last);
            }
            return lg;
        };
        std::cout << "READY\n" << std::flush;
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            if (line == "QUIT") break;
            const auto bar = line.find('|');
            if (bar == std::string::npos) {
                std::cout << "ERR\n" << std::flush;
                continue;
            }
            std::string_view head_sv(line.data(), bar);
            std::string_view body_sv(line.data() + bar + 1, line.size() - bar - 1);
            while (!head_sv.empty() && head_sv.back() == ' ') head_sv.remove_suffix(1);
            while (!body_sv.empty() && body_sv.front() == ' ') body_sv.remove_prefix(1);
            auto tok_prompt = parse_tokens(body_sv);
            engine.reset_sequence(0);
            if (head_sv.starts_with("CHOICE ")) {
                auto choice_ids = parse_tokens(head_sv.substr(7));
                auto lg = run_prefill(tok_prompt);
                const auto top1 = qwen4::greedy_token(lg);
                for (std::size_t i = 0; i < choice_ids.size(); ++i) {
                    const auto cid = choice_ids[i];
                    const float lv = (cid < lg.size()) ? lg[cid] : -1e30f;
                    std::cout << (i ? " " : "") << lv;
                }
                std::cout << " " << top1 << '\n' << std::flush;
            } else if (head_sv.starts_with("GEN ")) {
                auto gen_args = numbers(head_sv.substr(4));
                const std::size_t max_tok = gen_args.size() >= 1 ? gen_args[0] : 16;
                const std::uint32_t stop_id = gen_args.size() >= 2 ? static_cast<std::uint32_t>(gen_args[1]) : 0xFFFFFFFFu;
                auto lg = run_prefill(tok_prompt);
                std::uint32_t tok = qwen4::greedy_token(lg);
                for (std::size_t s = 0; s < max_tok; ++s) {
                    if (tok == stop_id) break;
                    std::cout << (s ? " " : "") << tok;
                    if (s + 1 < max_tok) tok = engine.decode_greedy(0, tok);
                }
                std::cout << '\n' << std::flush;
            } else if (head_sv.starts_with("SAMPLE ")) {
                // SAMPLE <max_tokens> <temp> <top_p> <top_k> <seed> <stop_csv_or_none> | <tok_csv>
                std::istringstream iss(std::string(head_sv.substr(7)));
                std::size_t max_tok = 16;
                float temp = 0.0f, top_p = 1.0f;
                std::size_t top_k = 0;
                std::uint64_t seed = 42;
                std::string stop_csv;
                iss >> max_tok >> temp >> top_p >> top_k >> seed >> stop_csv;
                std::vector<std::uint32_t> stops;
                if (!stop_csv.empty() && stop_csv != "-") {
                    stops = parse_tokens(stop_csv);
                }
                auto is_stop = [&](std::uint32_t id) {
                    return std::find(stops.begin(), stops.end(), id) != stops.end();
                };
                auto lg = run_prefill(tok_prompt);
                std::size_t emitted = 0;
                const char* finish_reason = "length";
                if (temp <= 0.0f && engine.mtp_enabled()) {
                    std::uint32_t expected = qwen4::greedy_token(lg);
                    while (emitted < max_tok) {
                        if (is_stop(expected)) { finish_reason = "stop"; break; }
                        if (emitted + 1 == max_tok) {
                            std::cout << "T " << expected << '\n' << std::flush;
                            ++emitted;
                            break;
                        }
                        auto step = engine.decode_speculative_greedy(0, expected);
                        bool stopped = false;
                        for (auto tok : step.committed) {
                            if (emitted >= max_tok) break;
                            if (is_stop(tok)) { finish_reason = "stop"; stopped = true; break; }
                            std::cout << "T " << tok << '\n' << std::flush;
                            ++emitted;
                        }
                        if (stopped) break;
                        expected = step.next_token;
                    }
                } else if (temp <= 0.0f) {
                    std::uint32_t tok = qwen4::greedy_token(lg);
                    while (emitted < max_tok) {
                        if (is_stop(tok)) { finish_reason = "stop"; break; }
                        std::cout << "T " << tok << '\n' << std::flush;
                        ++emitted;
                        if (emitted < max_tok) tok = engine.decode_greedy(0, tok);
                    }
                } else {
                    std::mt19937_64 rng(seed);
                    std::uint32_t tok = sample_logits(lg, temp, top_p, top_k, rng);
                    while (emitted < max_tok) {
                        if (is_stop(tok)) { finish_reason = "stop"; break; }
                        std::cout << "T " << tok << '\n' << std::flush;
                        ++emitted;
                        if (emitted < max_tok) {
                            lg = engine.decode(std::array{qwen4::DecodeItem{0, tok}});
                            tok = sample_logits(lg, temp, top_p, top_k, rng);
                        }
                    }
                }
                std::cout << "DONE " << tok_prompt.size() << ' ' << emitted << ' ' << finish_reason << '\n' << std::flush;
            } else {
                std::cout << "ERR\n" << std::flush;
            }
        }
        return 0;
    }
    const auto t0 = Clock::now();
    std::vector<float> logits;
    for (std::size_t pos = 0; pos < prompt.size(); pos += settings.prefill_batch) {
        const auto take = std::min(settings.prefill_batch, prompt.size() - pos);
        const bool is_last = (pos + take == prompt.size());
        logits = engine.prefill(0, std::span(prompt).subspan(pos, take), is_last && generate > 0);
    }
    const double prefill_s = std::chrono::duration<double>(Clock::now() - t0).count();

    const auto t1 = Clock::now();
    std::vector<std::uint32_t> out;
    if (engine.mtp_enabled()) {
        if (settings.trace_mtp) {
            while (out.size() < generate) {
                const auto expected = qwen4::greedy_token(logits);
                if (out.size() + 1 == generate) {
                    out.push_back(expected);
                    break;
                }
                auto step = engine.decode_speculative(0, expected);
                for (auto tok : step.committed) {
                    if (out.size() < generate) out.push_back(tok);
                }
                logits = std::move(step.logits);
            }
        } else if (generate > 0) {
            std::uint32_t expected = qwen4::greedy_token(logits);
            while (out.size() < generate) {
                if (out.size() + 1 == generate) {
                    out.push_back(expected);
                    break;
                }
                auto step = engine.decode_speculative_greedy(0, expected);
                for (auto tok : step.committed) {
                    if (out.size() < generate) out.push_back(tok);
                }
                expected = step.next_token;
            }
        }
    } else if (settings.trace_mtp) {
        for (std::size_t step = 0; step < generate; ++step) {
            const auto tok = qwen4::greedy_token(logits);
            if (step < 8) {
                std::uint32_t top2 = tok == 0 ? 1 : 0;
                float top2_val = logits[top2];
                for (std::size_t i = 0; i < logits.size(); ++i) {
                    if (i != tok && logits[i] > top2_val) {
                        top2_val = logits[i];
                        top2 = static_cast<std::uint32_t>(i);
                    }
                }
                std::cerr << "[step] pos=" << engine.position(0) << " top1=" << tok << "(" << logits[tok]
                          << ") top2=" << top2 << "(" << top2_val << ")\n";
            }
            out.push_back(tok);
            if (step + 1 < generate) logits = engine.decode(std::array{qwen4::DecodeItem{0, tok}});
        }
    } else if (generate > 0) {
        std::uint32_t tok = qwen4::greedy_token(logits);
        for (std::size_t step = 0; step < generate; ++step) {
            out.push_back(tok);
            if (step + 1 < generate) tok = engine.decode_greedy(0, tok);
        }
    }
    const double decode_s = std::chrono::duration<double>(Clock::now() - t1).count();

    for (std::size_t i = 0; i < out.size(); ++i) std::cout << (i ? " " : "") << out[i];
    std::cout << '\n';
    const auto stats = engine.counters();
    std::cerr << "prefill " << prompt.size() / prefill_s << " tok/s, decode "
              << (out.size() ? out.size() / decode_s : 0.0) << " tok/s"
              << " | routed=" << stats.routed_experts
              << " hot_hits=" << stats.hot_hits << '/' << stats.routed_experts
              << " cold_dma=" << stats.cold_bytes << " B"
              << " ple_reads=" << stats.ple_reads << " (" << stats.ple_bytes << " B)";
    if (engine.mtp_enabled()) {
        std::cerr << " mtp=" << stats.mtp_accepted << '/' << stats.mtp_drafts;
    }
    std::cerr << '\n';
    if (settings.profile) engine.print_profile();
    return 0;
} catch (const std::exception& e) {
    std::cerr << "maya-qwen4-sycl: " << e.what() << '\n';
    return 1;
}
