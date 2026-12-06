#include "ling_engine.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <sys/socket.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

namespace ling = maya::ling;
namespace {
using Clock = std::chrono::steady_clock;
constexpr std::size_t mib = 1 << 20;

std::size_t number(std::string_view value) {
    std::size_t n{};
    const auto r = std::from_chars(value.data(), value.data() + value.size(), n);
    if (value.empty() || r.ec != std::errc{} || r.ptr != value.data() + value.size()) {
        throw std::invalid_argument("expected a non-negative integer, got " + std::string(value));
    }
    return n;
}

std::vector<std::size_t> numbers(std::string_view value) {
    std::vector<std::size_t> result;
    while (true) {
        const auto end = value.find(',');
        result.push_back(number(value.substr(0, end)));
        if (end == std::string_view::npos) break;
        value.remove_prefix(end + 1);
    }
    return result;
}

std::size_t to_bytes(std::size_t n) {
    if (n > std::numeric_limits<std::size_t>::max() / mib) {
        throw std::invalid_argument("memory budget overflow");
    }
    return n * mib;
}

std::vector<std::size_t> read_tokens(const std::filesystem::path& path) {
    std::ifstream in(path);
    std::vector<std::size_t> tokens;
    std::string value;
    while (in >> value) {
        if (tokens.size() >= ling::context_limit) throw std::invalid_argument("token file exceeds 524288 IDs");
        tokens.push_back(number(value));
    }
    if (!in.eof() || in.bad()) throw std::runtime_error("cannot read token file");
    return tokens;
}

void help() {
    std::cout <<
        "Usage: maya-ling-sycl --pack DIR --tokens ID,ID,... [options]\n"
        "       maya-ling-sycl --list-devices\n"
        "  --tokens-file FILE   read whitespace-separated token IDs\n"
        "  Repeat --tokens or --tokens-file for up to four independent sequences.\n"
        "  --gpus ID,ID         contiguous layer split across these Arc devices (default: all)\n"
        "  --layers-per-gpu N,N override the contiguous split (counts in --gpus order, sum 42)\n"
        "  --context N          maximum tokens, up to 524288 (default: 2048)\n"
        "  --prefill-batch N    prompt projection batch, 1 to 2048 (default: 4; >16 experimental)\n"
        "  --workspace-row-kib N  experimental per-row VRAM reserve above 16 (768..1024; default 1024)\n"
        "  --kda-chunked      fuse consecutive KDA recurrence steps during prefill (experimental)\n"
        "  --generate N         number of greedy output tokens (default: 1)\n"
        "  --vram-mib N,N       cap each GPU's memory budget\n"
        "  --host-mib N         pinned RAM cap for cold experts (default: 98304)\n"
        "  --hot-profile FILE   calibrated 'layer expert count' rows for optional int4 hot experts\n"
        "  --hot-per-layer N    upper limit on hot experts per layer (default: 512)\n"
        "  --record-profile FILE  save observed expert counts for later hot pinning\n"
        "  --capture-calibration DIR  save routed GPTQ input samples to an empty directory\n"
        "  --calibration-layers LIST  comma-separated MoE layers to capture (default: all)\n"
        "  --clamp MODE         checkpoint (default) or product (AGENTS.md variant)\n"
        "  --kv FORMAT         fp32 (default) or lossy int4 for the MLA cache\n"
        "  --xmx-dot MODE      subbyte (experimental s8 x s2/s4), integer, or bf16 (default)\n"
        "  --mixed-projections allow int2/int4/int8 attention and dense/shared FFN tensors\n"
        "  --trace              log layer loading and execution progress\n"
        "  --host-staged        disable PCIe peer access for layer boundaries\n"
        "  --ignore-eos         run all --generate steps (for benchmarks)\n"
        "  --decode-timing      report first decode step and subsequent throughput separately\n"
        "  --trace-decode-layers  synchronously time each decode layer (diagnostic; alters timing)\n"
        "  --warmup-decode     run/reset a dummy decode after loading (experimental; adds startup time)\n"
        "  --warmup-attention  warm representative layers after loading (experimental; adds startup time)\n"
        "  --profile-cold-dma  collect GPU copy event durations (diagnostics, not benchmark timing)\n"
        "  --profile-prefill   collect per-GPU prefill stage intervals (diagnostics, not benchmark timing)\n"
        "  --coalesce-cold-dma  copy an Expert's three packed projections in one transfer\n"
        "  --pipeline-cold-dma overlap cold Expert waves using two device staging banks\n"
        "  --ragged-experts    group unequal Expert row counts by DPAS tile shape\n"
        "  --cpu-cold-rows N   run cold int4 Experts with 1..N rows on the slow-link GPU's CPU (opt-in)\n"
        "  --cpu-cold-gpu N    select GPU lane for CPU cold Experts (default: B580)\n"
        "  --cpu-overlap       separate CPU activation copy queue (experimental)\n"
        "  --cpu-cold-max N    limit CPU Experts per layer (default: all eligible)\n"
        "  --mla-batch-projections batch the MLA key/value head projections across prefill rows\n"
        "  --mla-batch-context batch causal MLA prefill queries (implies batched projections; FP32 KV)\n"
        "  --mla-xmx            use XMX BF16 Flash-MLA prefill (default)\n"
        "  --mla-fp32           use exact FP32 MLA prefill instead of XMX BF16\n"
        "  --mla-query-batch N maximum causal MLA queries per submission, 1..32 (default 16)\n"
        "  --nextn-eval DIR    score real NextN proposals on one greedy sequence (no acceleration)\n"
        "  --nextn-spec DIR    experimentally verify one real NextN proposal at a time\n"
        "  --logits FILE        write first post-prompt logits as [sequence][vocab] fp32\n"
        "  --decode-logits FILE write subsequent logits [step][sequence][vocab] (requires --ignore-eos)\n"
        "  --serve              serve Project Maya StrataEngine protocol over stdin/stdout\n"
        "  --serve-maya-tcp PORT serve Project Maya StrataEngine protocol over TCP\n"
        "  --serve-tcp PORT     load model once and serve streaming token generation over TCP\n";
}

bool send_all(int fd, std::string_view data) {
    while (!data.empty()) {
        const auto n = ::send(fd, data.data(), data.size(), MSG_NOSIGNAL);
        if (n <= 0) return false;
        data.remove_prefix(static_cast<std::size_t>(n));
    }
    return true;
}

bool recv_line(int fd, std::string& line, std::string& buf) {
    line.clear();
    while (true) {
        const auto pos = buf.find('\n');
        if (pos != std::string::npos) {
            line = buf.substr(0, pos);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            buf.erase(0, pos + 1);
            return true;
        }
        char tmp[4096];
        const auto n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, static_cast<std::size_t>(n));
        if (buf.size() > 64 * 1024 * 1024) return false;
    }
}

std::uint32_t sample_token(std::span<float> logits, float temperature, float top_p,
                           std::size_t top_k, float min_p,
                           float penalty_repeat, float penalty_freq, float penalty_present,
                           std::size_t penalty_last_n,
                           const std::vector<std::uint32_t>& recent_tokens,
                           const std::vector<std::pair<std::uint32_t, float>>& logit_bias,
                           std::mt19937_64& rng) {
    const std::size_t n = logits.size();
    const bool has_penalty = (penalty_last_n > 0) &&
                             (penalty_repeat != 1.0f || penalty_freq != 0.0f || penalty_present != 0.0f);
    if (has_penalty && !recent_tokens.empty()) {
        const std::size_t win = std::min(penalty_last_n, recent_tokens.size());
        std::unordered_map<std::uint32_t, std::uint32_t> counts;
        counts.reserve(win);
        for (std::size_t i = recent_tokens.size() - win; i < recent_tokens.size(); ++i) {
            const auto tid = recent_tokens[i];
            if (tid < n) ++counts[tid];
        }
        for (const auto& [tid, cnt] : counts) {
            float v = logits[tid];
            if (penalty_repeat != 1.0f) {
                v = (v > 0.0f) ? (v / penalty_repeat) : (v * penalty_repeat);
            }
            if (penalty_freq != 0.0f) v -= penalty_freq * static_cast<float>(cnt);
            if (penalty_present != 0.0f) v -= penalty_present;
            logits[tid] = v;
        }
    }
    for (const auto& [tid, bias] : logit_bias) {
        if (tid < n) logits[tid] += bias;
    }
    if (temperature <= 0.0f) return ling::greedy_token(logits);
    const std::size_t k = (top_k > 0 && top_k < n) ? top_k : std::min<std::size_t>(n, 256);
    std::vector<std::uint32_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::nth_element(idx.begin(), idx.begin() + k, idx.end(),
                     [&](std::uint32_t a, std::uint32_t b) { return logits[a] > logits[b]; });
    idx.resize(k);
    std::sort(idx.begin(), idx.end(),
              [&](std::uint32_t a, std::uint32_t b) { return logits[a] > logits[b]; });
    const float max_v = logits[idx.front()];
    const float inv_t = 1.0f / temperature;
    std::vector<double> probs(k);
    double sum = 0.0;
    for (std::size_t i = 0; i < k; ++i) {
        const float v = logits[idx[i]];
        const double p = std::isfinite(v) ? std::exp(static_cast<double>((v - max_v) * inv_t)) : 0.0;
        probs[i] = p;
        sum += p;
    }
    if (!(sum > 0.0)) return idx.front();
    std::size_t keep = k;
    if (min_p > 0.0f && min_p < 1.0f) {
        const double threshold = probs[0] * static_cast<double>(min_p);
        keep = 1;
        while (keep < k && probs[keep] >= threshold) ++keep;
    }
    double sub_sum = 0.0;
    for (std::size_t i = 0; i < keep; ++i) sub_sum += probs[i];
    if (!(sub_sum > 0.0)) return idx.front();
    for (std::size_t i = 0; i < keep; ++i) probs[i] /= sub_sum;
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        for (std::size_t i = 0; i < keep; ++i) {
            cum += probs[i];
            if (cum >= static_cast<double>(top_p)) {
                keep = i + 1;
                break;
            }
        }
    }
    std::discrete_distribution<std::size_t> dist(probs.begin(), probs.begin() + keep);
    return idx[dist(rng)];
}

std::uint32_t sample_token(std::span<const float> logits, float temperature, float top_p,
                           std::size_t top_k, std::mt19937_64& rng) {
    if (temperature <= 0.0f) return ling::greedy_token(logits);
    std::vector<float> copy(logits.begin(), logits.end());
    return sample_token(copy, temperature, top_p, top_k, 0.0f, 1.0f, 0.0f, 0.0f, 0, {}, {}, rng);
}

int serve_tcp(ling::Engine& engine, std::size_t max_context, std::uint16_t port) {
    std::signal(SIGPIPE, SIG_IGN);
    const int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) throw std::runtime_error("socket() failed");
    int one = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(port);
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(srv);
        throw std::runtime_error("bind() failed on port " + std::to_string(port));
    }
    if (::listen(srv, 16) < 0) {
        ::close(srv);
        throw std::runtime_error("listen() failed");
    }
    std::cerr << "maya-ling-sycl: serving TCP on 0.0.0.0:" << port
              << " (context=" << max_context << ")\n" << std::flush;
    while (true) {
        const int client = ::accept(srv, nullptr, nullptr);
        if (client < 0) continue;
        ::setsockopt(client, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        std::string buf, line;
        while (recv_line(client, line, buf)) {
            if (line == "PING") {
                if (!send_all(client, "PONG\n")) break;
                continue;
            }
            if (line.rfind("GEN ", 0) != 0) {
                if (!send_all(client, "ERR unknown command\n")) break;
                continue;
            }
            const auto bar = line.find(" | ");
            if (bar == std::string::npos) {
                if (!send_all(client, "ERR malformed GEN command\n")) break;
                continue;
            }
            std::istringstream hdr(line.substr(4, bar - 4));
            std::size_t max_tokens = 256, top_k = 0;
            float temperature = 0.0f, top_p = 1.0f;
            std::uint64_t seed = 0;
            std::string stop_csv;
            if (!(hdr >> max_tokens >> temperature >> top_p >> top_k >> seed >> stop_csv)) {
                if (!send_all(client, "ERR invalid GEN header\n")) break;
                continue;
            }
            std::unordered_set<std::uint32_t> stops{156892, 156895};
            if (stop_csv != "-") {
                std::istringstream ss(stop_csv);
                std::string tok;
                while (std::getline(ss, tok, ',')) {
                    if (!tok.empty()) stops.insert(static_cast<std::uint32_t>(std::stoul(tok)));
                }
            }
            std::vector<std::uint32_t> prompt;
            std::istringstream body(line.substr(bar + 3));
            std::size_t tid = 0;
            bool bad = false;
            while (body >> tid) {
                if (tid >= ling::vocab) { bad = true; break; }
                prompt.push_back(static_cast<std::uint32_t>(tid));
            }
            if (bad || prompt.empty()) {
                if (!send_all(client, "ERR empty or invalid prompt tokens\n")) break;
                continue;
            }
            if (prompt.size() >= max_context) {
                if (!send_all(client, "ERR prompt exceeds context limit\n")) break;
                continue;
            }
            const std::size_t allowed = std::min(max_tokens, max_context - prompt.size());
            std::mt19937_64 rng(seed ? seed : static_cast<std::uint64_t>(
                Clock::now().time_since_epoch().count()));
            try {
                engine.reset_sequence(0);
                const auto t0 = Clock::now();
                auto logits = engine.prefill(0, prompt, allowed > 0);
                const double prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                const auto t1 = Clock::now();
                std::size_t emitted = 0;
                std::string reason = "length";
                bool client_ok = true;
                for (std::size_t step = 0; step < allowed; ++step) {
                    const auto next_tok = sample_token(logits, temperature, top_p, top_k, rng);
                    if (stops.count(next_tok)) {
                        reason = "stop";
                        break;
                    }
                    ++emitted;
                    if (!send_all(client, "TOK " + std::to_string(next_tok) + "\n")) {
                        client_ok = false;
                        break;
                    }
                    if (step + 1 < allowed) {
                        logits = engine.step(next_tok, true);
                    }
                }
                const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
                engine.reset_sequence(0);
                if (!client_ok) break;
                std::ostringstream done;
                done << "DONE " << reason << ' ' << prompt.size() << ' ' << emitted << ' '
                     << prefill_ms << ' ' << decode_ms << '\n';
                if (!send_all(client, done.str())) break;
            } catch (const std::exception& e) {
                if (!send_all(client, std::string("ERR ") + e.what() + "\n")) break;
            }
        }
        ::close(client);
    }
    ::close(srv);
    return 0;
}
struct MayaPrefixCache {
    struct Entry {
        std::vector<std::uint32_t> tokens;
        ling::KdaSnapshot kda;
    };
    std::vector<std::uint32_t> live_tokens;
    std::vector<Entry> snaps; // strictly increasing token lengths, all valid prefixes of current MLA KV cache
    static constexpr std::size_t max_snaps = 4;

    void clear(ling::Engine& engine) {
        engine.reset_sequence(0);
        live_tokens.clear();
        snaps.clear();
    }

    static bool is_strict_prefix(const std::vector<std::uint32_t>& pfx, const std::vector<std::uint32_t>& full) {
        return !pfx.empty() && pfx.size() < full.size() &&
               std::equal(pfx.begin(), pfx.end(), full.begin());
    }

    std::size_t prepare(ling::Engine& engine, const std::vector<std::uint32_t>& prompt) {
        if (is_strict_prefix(live_tokens, prompt)) {
            return live_tokens.size();
        }
        // Find longest saved KDA snapshot that is a strict prefix of prompt
        for (std::size_t i = snaps.size(); i > 0; --i) {
            const auto& e = snaps[i - 1];
            if (is_strict_prefix(e.tokens, prompt)) {
                const std::size_t reused = e.tokens.size();
                engine.restore_kda_snapshot(0, e.kda);
                live_tokens = e.tokens;
                // Invalidate any snapshots beyond `reused` because MLA KV will be overwritten after `reused`
                snaps.resize(i);
                return reused;
            }
        }
        clear(engine);
        return 0;
    }

    void record_snapshot(ling::Engine& engine, const std::vector<std::uint32_t>& prompt) {
        if (prompt.size() < 64) return;
        if (!snaps.empty() && snaps.back().tokens.size() == prompt.size()) return;
        Entry e{prompt, engine.save_kda_snapshot(0)};
        snaps.push_back(std::move(e));
        if (snaps.size() > max_snaps) {
            snaps.erase(snaps.begin());
        }
    }
};

template <typename SendFn, typename StopFn>
bool handle_maya_line(ling::Engine& engine, MayaPrefixCache& cache, std::size_t max_context, std::size_t prefill_chunk,
                      const std::string& line, SendFn&& send, StopFn&& check_stop) {
    if (line.empty() || line == "STOP") return true;
    if (line == "PING") return send("PONG\n");
    if (line == "QUIT") return false;
    if (line.rfind("GEN ", 0) != 0) return send("ERR unknown command\n");

    std::istringstream iss(line.substr(4));
    std::vector<std::string> parts;
    for (std::string tok; iss >> tok;) parts.push_back(std::move(tok));
    if (parts.size() < 2) return send("ERR malformed GEN command\n");

    long long max_new_signed = 0;
    try {
        max_new_signed = std::stoll(parts[0]);
    } catch (...) {
        return send("ERR invalid max_new\n");
    }
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    float penalty_repeat = 1.0f, penalty_freq = 0.0f, penalty_present = 0.0f;
    std::size_t top_k = 0, penalty_last_n = 64;
    std::uint64_t seed = 0;
    std::vector<std::pair<std::uint32_t, float>> logit_bias;
    for (std::size_t i = 1; i + 1 < parts.size(); ++i) {
        const auto eq = parts[i].find('=');
        if (eq == std::string::npos) continue;
        const auto k = parts[i].substr(0, eq);
        const auto v = parts[i].substr(eq + 1);
        try {
            if (k == "temperature") temperature = std::stof(v);
            else if (k == "top_p") top_p = std::stof(v);
            else if (k == "min_p") min_p = std::stof(v);
            else if (k == "top_k") top_k = static_cast<std::size_t>(std::stoull(v));
            else if (k == "penalty_repeat") penalty_repeat = std::stof(v);
            else if (k == "penalty_freq") penalty_freq = std::stof(v);
            else if (k == "penalty_present") penalty_present = std::stof(v);
            else if (k == "penalty_last_n") penalty_last_n = static_cast<std::size_t>(std::stoull(v));
            else if (k == "seed") seed = std::stoull(v);
            else if (k == "logit_bias") {
                std::istringstream bss(v);
                std::string entry;
                while (std::getline(bss, entry, ',')) {
                    const auto col = entry.find(':');
                    if (col != std::string::npos) {
                        const auto tid = static_cast<std::uint32_t>(std::stoull(entry.substr(0, col)));
                        const float b = std::stof(entry.substr(col + 1));
                        logit_bias.emplace_back(tid, b);
                    }
                }
            }
        } catch (...) {
        }
    }

    std::vector<std::uint32_t> prompt;
    {
        std::istringstream ids_ss(parts.back());
        std::string item;
        while (std::getline(ids_ss, item, ',')) {
            if (item.empty()) continue;
            try {
                const auto tid = std::stoull(item);
                if (tid >= ling::vocab) return send("ERR token id out of range\n");
                prompt.push_back(static_cast<std::uint32_t>(tid));
            } catch (...) {
                return send("ERR invalid token id\n");
            }
        }
    }
    if (prompt.empty()) return send("ERR empty prompt\n");
    if (prompt.size() >= max_context) return send("ERR prompt exceeds context limit\n");

    const std::size_t max_avail = max_context - prompt.size();
    const std::size_t allowed = (max_new_signed <= 0)
        ? max_avail
        : std::min<std::size_t>(static_cast<std::size_t>(max_new_signed), max_avail);
    std::mt19937_64 rng(seed ? seed : static_cast<std::uint64_t>(
        Clock::now().time_since_epoch().count()));
    const std::unordered_set<std::uint32_t> stops{156892, 156895};

    try {
        const auto c0 = engine.counters();
        const auto t0 = Clock::now();
        const std::size_t reused = cache.prepare(engine, prompt);
        std::vector<float> logits;
        const std::size_t chunk_sz = std::max<std::size_t>(1, prefill_chunk);
        const std::size_t to_read = prompt.size() - reused;
        // Save snapshot 8 tokens before prompt end so stripping trailing `<think>\n` on the next turn still hits 99.9%!
        const std::size_t snap_point = (prompt.size() >= 64 && to_read > 16) ? (prompt.size() - 8) : 0;
        bool cancelled = false;
        for (std::size_t pos = reused; pos < prompt.size(); ) {
            if (check_stop()) {
                cancelled = true;
                break;
            }
            std::size_t end_pos = std::min(pos + chunk_sz, prompt.size());
            if (snap_point > pos && snap_point < end_pos) {
                end_pos = snap_point;
            }
            const std::size_t take = end_pos - pos;
            const bool is_last = (end_pos == prompt.size());
            logits = engine.prefill(0, std::span<const std::uint32_t>(prompt).subspan(pos, take),
                                    is_last && allowed > 0);
            cache.live_tokens.insert(cache.live_tokens.end(), prompt.begin() + pos, prompt.begin() + end_pos);
            if (end_pos == snap_point) {
                cache.record_snapshot(engine, cache.live_tokens);
            }
            if (!is_last || to_read > chunk_sz || reused > 0) {
                const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                const std::size_t done_new = end_pos - reused;
                const double pp_tok_s = (elapsed_ms > 0.0 && done_new > 0) ? (done_new * 1000.0 / elapsed_ms) : 0.0;
                std::ostringstream pp;
                pp << "PP " << end_pos << ' ' << prompt.size() << ' ' << elapsed_ms << ' '
                   << pp_tok_s << ' ' << reused << '\n';
                if (!send(pp.str())) {
                    cache.clear(engine);
                    return false;
                }
            }
            pos = end_pos;
        }
        const double prefill_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (cancelled) {
            const auto c1 = engine.counters();
            const std::size_t hits = c1.hot_hits - c0.hot_hits;
            const std::size_t lookups = c1.routed_experts - c0.routed_experts;
            std::ostringstream done;
            done << "DONE 0 " << prompt.size() << ' ' << prefill_ms << " 0 cancel 0 0 "
                 << reused << ' ' << hits << ' ' << lookups << '\n';
            return send(done.str());
        }
        if (snap_point == 0) {
            cache.record_snapshot(engine, prompt);
        }
        const auto t1 = Clock::now();
        std::size_t emitted = 0;
        std::string finish = "length";
        // Maintain recent token window for repetition/frequency/presence penalties
        std::vector<std::uint32_t> recent_tokens;
        if (penalty_last_n > 0 && (penalty_repeat != 1.0f || penalty_freq != 0.0f || penalty_present != 0.0f)) {
            const std::size_t keep = std::min(penalty_last_n, prompt.size());
            recent_tokens.assign(prompt.end() - keep, prompt.end());
        }
        for (std::size_t step = 0; step < allowed; ++step) {
            if (check_stop()) {
                finish = "cancel";
                break;
            }
            const auto next_tok = sample_token(logits, temperature, top_p, top_k, min_p,
                                               penalty_repeat, penalty_freq, penalty_present,
                                               penalty_last_n, recent_tokens, logit_bias, rng);
            ++emitted;
            if (!recent_tokens.empty() || (penalty_last_n > 0 && (penalty_repeat != 1.0f || penalty_freq != 0.0f || penalty_present != 0.0f))) {
                recent_tokens.push_back(next_tok);
            }
            if (!send("T " + std::to_string(next_tok) + "\n")) {
                cache.clear(engine);
                return false;
            }
            if (stops.count(next_tok)) {
                finish = "eos";
                break;
            }
            if (step + 1 < allowed) {
                if (check_stop()) {
                    finish = "cancel";
                    break;
                }
                logits = engine.step(next_tok, true);
                cache.live_tokens.push_back(next_tok);
            }
        }
        const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
        const auto c1 = engine.counters();
        const std::size_t hits = c1.hot_hits - c0.hot_hits;
        const std::size_t lookups = c1.routed_experts - c0.routed_experts;
        const double decode_tok_s = (decode_ms > 0.0 && emitted > 0) ? (emitted * 1000.0 / decode_ms) : 0.0;
        const double hit_rate = lookups ? (static_cast<double>(hits) / static_cast<double>(lookups)) : 1.0;
        std::ostringstream stat;
        stat << "STAT tok_s=" << decode_tok_s << " hit_rate=" << hit_rate << '\n';
        if (!send(stat.str())) return false;
        std::ostringstream done;
        done << "DONE " << emitted << ' ' << prompt.size() << ' '
             << prefill_ms << ' ' << decode_ms << ' ' << finish
             << " 0 0 " << reused << ' ' << hits << ' ' << lookups << '\n';
        return send(done.str());
    } catch (const std::exception& e) {
        const std::string msg = e.what();
        cache.clear(engine);
        send("ERR " + msg + "\n");
        if (msg.find("DEVICE_LOST") != std::string::npos) {
            std::cerr << "maya-ling-sycl: fatal GPU device lost, exiting for restart\n" << std::flush;
            std::_Exit(1);
        }
        return true;
    }
}

int serve_maya_stdio(ling::Engine& engine, std::size_t max_context, std::size_t prefill_chunk) {
    MayaPrefixCache cache;
    std::cout << "INFO engine=ling-sycl\n"
              << "READY " << max_context << '\n' << std::flush;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!handle_maya_line(engine, cache, max_context, prefill_chunk, line, [](std::string_view s) {
                std::cout << s << std::flush;
                return static_cast<bool>(std::cout);
            }, []() { return false; })) {
            break;
        }
    }
    return 0;
}

int serve_maya_tcp(ling::Engine& engine, std::size_t max_context, std::size_t prefill_chunk, std::uint16_t port) {
    MayaPrefixCache cache;
    std::signal(SIGPIPE, SIG_IGN);
    const int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) throw std::runtime_error("socket() failed");
    int one = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(port);
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        ::close(srv);
        throw std::runtime_error("bind() failed on port " + std::to_string(port));
    }
    if (::listen(srv, 16) < 0) {
        ::close(srv);
        throw std::runtime_error("listen() failed");
    }
    std::cerr << "maya-ling-sycl: serving Maya protocol on 0.0.0.0:" << port
              << " (context=" << max_context << ", stop=1)\n" << std::flush;
    while (true) {
        const int client = ::accept(srv, nullptr, nullptr);
        if (client < 0) continue;
        ::setsockopt(client, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        const std::string banner = "INFO engine=ling-sycl\nREADY " + std::to_string(max_context) + " stop\n";
        if (!send_all(client, banner)) {
            ::close(client);
            continue;
        }
        std::string buf, line;
        auto check_stop = [client, &buf]() -> bool {
            char tmp[256];
            while (true) {
                const auto n = ::recv(client, tmp, sizeof(tmp), MSG_DONTWAIT);
                if (n > 0) {
                    buf.append(tmp, static_cast<std::size_t>(n));
                } else if (n == 0) {
                    return true; // peer closed
                } else {
                    break; // EAGAIN / EWOULDBLOCK
                }
            }
            bool stopped = false;
            while (true) {
                const auto nl = buf.find('\n');
                if (nl == std::string::npos) break;
                std::string cmd = buf.substr(0, nl);
                if (!cmd.empty() && cmd.back() == '\r') cmd.pop_back();
                if (cmd == "STOP" || cmd.empty()) {
                    buf.erase(0, nl + 1);
                    if (cmd == "STOP") stopped = true;
                } else {
                    break; // leave queued next command (e.g. GEN / PING / QUIT) intact
                }
            }
            return stopped;
        };
        while (recv_line(client, line, buf)) {
            if (!handle_maya_line(engine, cache, max_context, prefill_chunk, line,
                                  [client](std::string_view s) { return send_all(client, s); },
                                  check_stop)) {
                break;
            }
        }
        ::close(client);
    }
    ::close(srv);
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        ling::Settings settings;
        bool list = false, ignore_eos = false, decode_timing = false, warmup_decode = false, warmup_attention = false;
        std::filesystem::path pack, dump, decode_dump, profile;
        std::vector<std::vector<std::size_t>> prompts;
        std::vector<std::size_t> ids;
        std::size_t generate = 1;
        std::size_t serve_port = 0;
        std::size_t serve_maya_port = 0;
        bool serve_stdio = false;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            if (arg == "--help" || arg == "-h") {
                help();
                return 0;
            }
            if (arg == "--serve") {
                serve_stdio = true;
                continue;
            }
            if (arg == "--list-devices") {
                list = true;
                continue;
            }
            if (arg == "--trace") {
                settings.trace = true;
                continue;
            }
            if (arg == "--host-staged") {
                settings.peer_access = false;
                continue;
            }
            if (arg == "--ignore-eos") {
                ignore_eos = true;
                continue;
            }
            if (arg == "--decode-timing") {
                decode_timing = true;
                continue;
            }
            if (arg == "--trace-decode-layers") {
                settings.trace_decode_layers = true;
                continue;
            }
            if (arg == "--warmup-decode") {
                warmup_decode = true;
                continue;
            }
            if (arg == "--cpu-overlap") {
                settings.cpu_overlap = true;
                continue;
            }
            if (arg == "--warmup-attention") {
                warmup_attention = true;
                continue;
            }
            if (arg == "--profile-cold-dma") {
                settings.profile_cold_dma = true;
                continue;
            }
            if (arg == "--profile-prefill") {
                settings.profile_prefill = true;
                continue;
            }
            if (arg == "--coalesce-cold-dma") {
                settings.coalesce_cold_dma = true;
                continue;
            }
            if (arg == "--pipeline-cold-dma") {
                settings.pipeline_cold_dma = true;
                continue;
            }
            if (arg == "--ragged-experts") {
                settings.ragged_experts = true;
                continue;
            }
            if (arg == "--mla-batch-projections") {
                settings.mla_batch_projections = true;
                continue;
            }
            if (arg == "--cpu-cold-rows") {
                if (++i == argc) throw std::invalid_argument("--cpu-cold-rows needs a row count");
                settings.cpu_cold_rows = number(argv[i]);
                if (!settings.cpu_cold_rows || settings.cpu_cold_rows > 4) {
                    throw std::invalid_argument("--cpu-cold-rows accepts 1 to 4");
                }
                continue;
            }
            if (arg == "--mla-batch-context") {
                settings.mla_batch_context = settings.mla_batch_projections = true;
                continue;
            }
            if (arg == "--mla-xmx") {
                settings.mla_xmx = true;
                settings.mla_batch_context = settings.mla_batch_projections = true;
                continue;
            }
            if (arg == "--mla-fp32") {
                settings.mla_xmx = false;
                continue;
            }
            if (arg == "--mixed-projections") {
                settings.mixed_projections = true;
                continue;
            }
            if (arg == "--kda-chunked") {
                settings.kda_chunked = true;
                continue;
            }
            if (i + 1 == argc) throw std::invalid_argument("missing value for " + std::string(arg));
            const std::string_view value(argv[++i]);
            if (arg == "--pack") pack = value;
            else if (arg == "--logits") dump = value;
            else if (arg == "--decode-logits") decode_dump = value;
            else if (arg == "--nextn-eval" || arg == "--nextn-spec") {
                if (!settings.nextn_pack.empty()) throw std::invalid_argument("select only one NextN mode");
                settings.nextn_pack = value;
                settings.nextn_speculate = arg == "--nextn-spec";
            }
            else if (arg == "--tokens" || arg == "--tokens-file") {
                if (prompts.size() == ling::max_sequences) throw std::invalid_argument("at most four prompts");
                prompts.push_back(arg == "--tokens" ? numbers(value) : read_tokens(std::filesystem::path(value)));
            }
            else if (arg == "--gpus") ids = numbers(value);
            else if (arg == "--layers-per-gpu") settings.layers_per_gpu = numbers(value);
            else if (arg == "--context") settings.context = number(value);
            else if (arg == "--prefill-batch") settings.prefill_batch = number(value);
            else if (arg == "--cpu-cold-gpu") settings.cpu_cold_gpu = number(value);
            else if (arg == "--cpu-cold-max") settings.cpu_cold_max = number(value);
            else if (arg == "--mla-query-batch") settings.mla_query_batch = number(value);
            else if (arg == "--workspace-row-kib") settings.workspace_row_kib = number(value);
            else if (arg == "--generate") generate = number(value);
            else if (arg == "--host-mib") settings.host_bytes = to_bytes(number(value));
            else if (arg == "--vram-mib") {
                settings.vram_bytes = numbers(value);
                for (auto& v : settings.vram_bytes) v = to_bytes(v);
            } else if (arg == "--hot-profile") settings.hot_profile = value;
            else if (arg == "--hot-per-layer") settings.hot_per_layer = number(value);
            else if (arg == "--record-profile") profile = value;
            else if (arg == "--capture-calibration") settings.calibration_dir = value;
            else if (arg == "--calibration-layers") settings.calibration_layers = numbers(value);
            else if (arg == "--clamp" && value == "product") settings.clamp = ling::SwiGluLimit::product;
            else if (arg == "--clamp" && value == "checkpoint") settings.clamp = ling::SwiGluLimit::checkpoint;
            else if (arg == "--kv" && value == "int4") { settings.kv_int4 = true; settings.kv_int8 = false; }
            else if (arg == "--kv" && value == "int8") { settings.kv_int8 = true; settings.kv_int4 = false; }
            else if (arg == "--kv" && value == "fp32") { settings.kv_int4 = false; settings.kv_int8 = false; }
            else if (arg == "--xmx-dot" && value == "integer") settings.dot = maya::xmx::Dot::integer;
            else if (arg == "--xmx-dot" && value == "subbyte") settings.dot = maya::xmx::Dot::subbyte;
            else if (arg == "--xmx-dot" && value == "bf16") settings.dot = maya::xmx::Dot::bf16;
            else if (arg == "--serve-tcp") serve_port = number(value);
            else if (arg == "--serve-maya-tcp") serve_maya_port = number(value);
            else throw std::invalid_argument("invalid option: " + std::string(arg) + " " + std::string(value));
        }
        auto all = ling::arc_devices();
        if (list) {
            for (std::size_t i = 0; i < all.size(); ++i) {
                const auto& d = all[i];
                std::cout << i << ": " << d.get_info<sycl::info::device::name>() << " ("
                          << d.get_info<sycl::info::device::global_mem_size>() / mib << " MiB)\n";
            }
            return all.empty() ? 1 : 0;
        }
        if (pack.empty()) throw std::invalid_argument("--pack is required");
        if (serve_port || serve_maya_port || serve_stdio) {
            if (serve_port > 65535 || serve_maya_port > 65535) throw std::invalid_argument("--serve-tcp port out of range");
            settings.sequences = 1;
            std::vector<sycl::device> devices;
            if (ids.empty()) {
                devices = std::move(all);
            } else {
                for (auto id : ids) {
                    if (id >= all.size()) throw std::invalid_argument("Arc device index out of range");
                    devices.push_back(all[id]);
                }
            }
            ling::Engine engine(pack, std::move(devices), settings);
            if (serve_stdio) return serve_maya_stdio(engine, settings.context, settings.prefill_batch);
            if (serve_maya_port) return serve_maya_tcp(engine, settings.context, settings.prefill_batch,
                                                       static_cast<std::uint16_t>(serve_maya_port));
            return serve_tcp(engine, settings.context, static_cast<std::uint16_t>(serve_port));
        }
        if (prompts.empty()) throw std::invalid_argument("--pack and at least one prompt are required");
        if (!decode_dump.empty() && (!ignore_eos || generate < 2)) {
            throw std::invalid_argument("--decode-logits requires --ignore-eos and --generate >= 2");
        }
        settings.sequences = prompts.size();
        const auto continuation = generate > 0 ? generate - 1 : 0;
        std::size_t prompt_tokens = 0;
        for (const auto& tokens : prompts) {
            if (tokens.empty() || std::any_of(tokens.begin(), tokens.end(), [](auto tok) { return tok >= ling::vocab; })) {
                throw std::invalid_argument("each prompt must contain valid token IDs");
            }
            if (!settings.context || settings.context > ling::context_limit ||
                tokens.size() > settings.context || continuation > settings.context - tokens.size()) {
                throw std::invalid_argument("prompt and generation exceed --context");
            }
            prompt_tokens += tokens.size();
        }
        std::vector<sycl::device> devices;
        if (ids.empty()) {
            devices = std::move(all);
        } else {
            for (auto id : ids) {
                if (id >= all.size()) throw std::invalid_argument("Arc device index out of range");
                devices.push_back(all[id]);
            }
        }
        ling::Engine engine(pack, std::move(devices), settings);
        if (warmup_decode || warmup_attention) {
            if (warmup_decode && warmup_attention)
                throw std::invalid_argument("select only one warmup mode");
            if (settings.profile_prefill || !settings.nextn_pack.empty() || !settings.calibration_dir.empty() ||
                !profile.empty() || settings.trace_decode_layers)
                throw std::invalid_argument("decode warmup cannot be combined with profiling, NextN, calibration or layer trace");
            const auto warmup_start = Clock::now();
            if (warmup_attention) {
                engine.warmup_attention(prompts.size());
            } else {
                const std::uint32_t token = prompts.front().front();
                std::vector<ling::DecodeItem> warm;
                for (std::size_t i = 0; i < prompts.size(); ++i)
                    warm.push_back({i, token});
                engine.decode(warm);
                for (std::size_t i = 0; i < prompts.size(); ++i) engine.reset_sequence(i);
            }
            std::cerr << (warmup_attention ? "attention warmup and reset " : "decode warmup and reset ")
                      << std::chrono::duration<double, std::milli>(Clock::now() - warmup_start).count()
                      << " ms (excluded from prefill and decode timing)\n";
        }
        const auto before_prefill = engine.counters();
        auto started = Clock::now();
        std::vector<float> logits;
        logits.reserve(settings.sequences * ling::vocab);
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            const std::vector<std::uint32_t> prompt(prompts[i].begin(), prompts[i].end());
            auto row = engine.prefill(i, prompt, generate || !dump.empty());
            logits.insert(logits.end(), row.begin(), row.end());
        }
        const auto prefill_time = std::chrono::duration<double>(Clock::now() - started).count();
        const auto prefill_stats = engine.counters();
        auto write_logits = [](std::ostream& out, const std::vector<float>& x) {
            if (!out.write(reinterpret_cast<const char*>(x.data()), x.size() * sizeof(float))) {
                throw std::runtime_error("failed to write logits");
            }
        };
        if (!dump.empty()) {
            std::ofstream file(dump, std::ios::binary | std::ios::trunc);
            write_logits(file, logits);
        }
        std::ofstream decode_file;
        if (!decode_dump.empty()) decode_file.open(decode_dump, std::ios::binary | std::ios::trunc);
        started = Clock::now();
        std::vector<std::vector<std::uint32_t>> generated(prompts.size());
        std::vector<std::size_t> active;
        for (std::size_t i = 0; i < prompts.size(); ++i) active.push_back(i);
        std::size_t decode = 0, steps = 0;
        std::size_t first_step_tokens = 0;
        double first_step_seconds = 0;
        auto record_step = [&](std::size_t count) {
            decode += count;
            ++steps;
            if (decode_timing && steps == 1) {
                first_step_tokens = decode;
                first_step_seconds = std::chrono::duration<double>(Clock::now() - started).count();
            }
        };
        const auto eos = [](std::uint32_t token) { return token == 156892 || token == 156895; };
        if (settings.nextn_speculate) {
            auto& ids = generated.front();
            while (ids.size() < generate) {
                const auto expected = ling::greedy_token(std::span(logits).last(ling::vocab));
                if ((!ignore_eos && eos(expected)) || ids.size() + 1 == generate) {
                    ids.push_back(expected);
                    break;
                }
                auto window = engine.nextn_window(expected, ids.size() + 2 < generate);
                ids.insert(ids.end(), window.committed.begin(), window.committed.end());
                logits = std::move(window.logits);
                if (!decode_dump.empty()) write_logits(decode_file, logits);
                record_step(window.committed.size());
                if (!ignore_eos && eos(ids.back())) break;
            }
        } else for (std::size_t i = 0; i < generate && !active.empty(); ++i) {
            std::vector<ling::DecodeItem> next;
            for (std::size_t r = 0; r < active.size(); ++r) {
                const auto row = std::span(logits).subspan(r * ling::vocab, ling::vocab);
                const auto token = ling::greedy_token(row);
                generated[active[r]].push_back(token);
                if (ignore_eos || !eos(token)) {
                    next.push_back({active[r], token});
                }
            }
            if (next.empty() || i + 1 == generate) break;
            logits = engine.decode(next);
            if (!decode_dump.empty()) write_logits(decode_file, logits);
            active.clear();
            for (const auto& item : next) active.push_back(item.sequence);
            record_step(next.size());
        }
        const auto decode_time = std::chrono::duration<double>(Clock::now() - started).count();
        if (generate) {
            for (const auto& row : generated) {
                for (std::size_t i = 0; i < row.size(); ++i) std::cout << (i ? " " : "") << row[i];
                std::cout << '\n';
            }
        }
        if (!profile.empty()) engine.write_profile(profile);
        const auto stats = engine.counters();
        std::cerr << "prefill " << prompt_tokens / prefill_time << " tok/s, decode "
                  << (decode ? decode / decode_time : 0.0) << " tok/s (" << decode
                  << " tokens in " << steps << " measured decode steps)\n";
        if (decode_timing && steps) {
            std::cerr << "first decode step " << first_step_seconds * 1000 << " ms (" << first_step_tokens << " tokens)";
            if (steps > 1) {
                std::cerr << ", later decode " << (decode - first_step_tokens) / (decode_time - first_step_seconds)
                          << " tok/s (" << decode - first_step_tokens << " tokens in " << steps - 1 << " steps)";
            }
            std::cerr << '\n';
        }
        auto traffic = [&](const char* phase, const ling::Counters& high, const ling::Counters& low, std::size_t n) {
            if (!n) return;
            std::cerr << phase << " hot hits " << high.hot_hits - low.hot_hits << '/'
                      << high.routed_experts - low.routed_experts << ", cold DMA "
                      << (high.cold_bytes - low.cold_bytes) / n << " B/token, inter-GPU boundary "
                      << (high.boundary_bytes - low.boundary_bytes) / n << " B/token, router D2H "
                      << (high.router_bytes - low.router_bytes) / n << " B/token, logits D2H "
                      << (high.logits_bytes - low.logits_bytes) / n << " B/token\n";
            for (std::size_t i = 0; i < high.cold_by_gpu.size(); ++i) {
                const auto& a = high.cold_by_gpu[i];
                const auto b = low.cold_by_gpu.empty() ? ling::ColdDmaCounters{} : low.cold_by_gpu.at(i);
                const auto bytes = a.bytes - b.bytes, copies = a.copies - b.copies;
                const auto ns = a.active_ns - b.active_ns;
                std::cerr << phase << " GPU " << i << " cold DMA " << bytes / n << " B/token ("
                          << bytes << " B in " << copies << " copies)";
                if (settings.profile_cold_dma) {
                    std::cerr << ", " << double(ns) / 1e6 << " ms summed copy time";
                    if (ns) std::cerr << ", " << double(bytes) / ns << " GB/s while copying";
                }
                std::cerr << '\n';
            }
        };
        traffic("prefill", prefill_stats, before_prefill, prompt_tokens);
        traffic("decode", stats, prefill_stats, decode);
        std::cerr << "routed FFN kernel submissions: prefill=" << prefill_stats.routed_ffn_kernels - before_prefill.routed_ffn_kernels
                  << " decode=" << stats.routed_ffn_kernels - prefill_stats.routed_ffn_kernels << '\n';
        std::cerr << "MLA head projections: prefill=" << prefill_stats.mla_head_projections - before_prefill.mla_head_projections
                  << " decode=" << stats.mla_head_projections - prefill_stats.mla_head_projections << '\n';
        std::cerr << "MLA context submissions: prefill=" << prefill_stats.mla_context_submissions - before_prefill.mla_context_submissions
                  << " decode=" << stats.mla_context_submissions - prefill_stats.mla_context_submissions << '\n';
        std::cerr << "CPU cold Experts: prefill=" << prefill_stats.cpu_cold_experts - before_prefill.cpu_cold_experts
                  << " decode=" << stats.cpu_cold_experts - prefill_stats.cpu_cold_experts
                  << " rows=" << stats.cpu_cold_rows
                  << " wall_ms=" << double(stats.cpu_cold_ns) / 1e6 << '\n';
        for (std::size_t i = 0; i < prefill_stats.prefill_by_gpu.size(); ++i) {
            const auto& t = prefill_stats.prefill_by_gpu[i];
            auto ms = [](std::uint64_t ns) { return double(ns) / 1e6; };
            std::cerr << "prefill stages GPU " << i << " layer_chunks=" << t.layer_chunks
                      << " kda_ms=" << ms(t.kda_ns) << " mla_ms=" << ms(t.mla_ns)
                      << " dense_ms=" << ms(t.dense_ns) << " moe_ms=" << ms(t.moe_ns)
                      << " router_gpu_ms=" << ms(t.router_gpu_ns)
                      << " host_router_wait_ms=" << ms(t.router_wait_ns)
                      << " host_route_submit_ms=" << ms(t.route_submit_ns) << '\n';
        }
        if (!settings.nextn_pack.empty()) {
            std::cerr << (settings.nextn_speculate ? "NextN speculative matches " : "NextN width-one matches ")
                      << stats.nextn_matches << '/' << stats.nextn_predictions << ", rewinds " << stats.nextn_rewinds
                      << ", prefill cold DMA " << prefill_stats.nextn_cold_bytes
                      << " B, decode cold DMA " << stats.nextn_cold_bytes - prefill_stats.nextn_cold_bytes
                      << " B in " << stats.nextn_cold_copies - prefill_stats.nextn_cold_copies << " copies\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "maya-ling-sycl: " << e.what() << '\n';
        return 1;
    }
}
