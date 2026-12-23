#include "qwen4_engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifndef _WIN32
#include <csignal>
#endif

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

// ---- Upstream project-maya --serve protocol (docs/qwen4moe/PROTOCOL.md) ----
constexpr std::uint32_t kQwen4VocabSize = 248320;
constexpr std::array<std::uint32_t, 5> kDefaultQwen4Eos = {
    248044, // <|endoftext|>
    248046, // <|im_end|>
    248063, // <|fim_pad|>
    248064, // <|repo_name|>
    248065, // <|file_sep|>
};

bool parse_float_strict(std::string_view sv, float& out) {
    if (sv.empty()) return false;
    std::string s(sv);
    char* end = nullptr;
    const double d = std::strtod(s.c_str(), &end);
    if (end != s.c_str() + s.size()) return false;
    if (!std::isfinite(d)) return false;
    const float f = static_cast<float>(d);
    if (!std::isfinite(f)) return false;
    out = f;
    return true;
}

bool parse_i64_strict(std::string_view sv, std::int64_t& out) {
    if (sv.empty()) return false;
    std::int64_t v = 0;
    const auto r = std::from_chars(sv.data(), sv.data() + sv.size(), v);
    if (r.ec != std::errc{} || r.ptr != sv.data() + sv.size()) return false;
    out = v;
    return true;
}

bool parse_seed_mod64(std::string_view sv, std::uint64_t& out) {
    if (sv.empty()) return false;
    std::uint64_t acc = 0;
    for (char c : sv) {
        if (c < '0' || c > '9') return false;
        acc = acc * 10ull + static_cast<std::uint64_t>(c - '0');
    }
    out = acc;
    return true;
}

struct ServeGenReq {
    std::size_t max_new = 16;
    float temperature = 0.0f;
    float top_p = 1.0f;
    std::int64_t top_k = 0;
    float min_p = 0.0f;
    std::uint64_t seed = 0;
    bool has_seed = false;
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    std::int64_t penalty_last_n = 64;
    std::unordered_map<std::uint32_t, float> logit_bias;
    std::int64_t logprobs = -1;
    std::int64_t think_budget = -1;
    std::int64_t think_end = -1;
    std::int64_t think_end_also = -1;
    std::vector<std::uint32_t> stop_ids;
    bool cold = false;
    std::string image_file;
    std::vector<std::uint32_t> ids;
};

bool encode_mmi1_vision(const std::string& path, maya::qwen4::Engine& engine,
                        std::vector<float>& out_embeds, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "failed to open GENI picture file: " + path;
        return false;
    }
    char magic[4] = {};
    std::int32_t count = 0;
    if (!f.read(magic, 4) || std::memcmp(magic, "MMI1", 4) != 0 ||
        !f.read(reinterpret_cast<char*>(&count), 4) || count < 0 || count > 4096) {
        err = "invalid MMI1 picture file: " + path;
        return false;
    }
    out_embeds.clear();
    constexpr std::size_t ps = maya::qwen4::vision_patch_size;
    constexpr std::size_t tp = maya::qwen4::vision_temporal_patch;
    constexpr std::size_t ms = maya::qwen4::vision_spatial_merge;
    constexpr std::size_t pdim = maya::qwen4::vision_patch_dim;
    for (std::int32_t i = 0; i < count; ++i) {
        std::int64_t start = 0;
        std::int32_t width = 0, height = 0;
        if (!f.read(reinterpret_cast<char*>(&start), 8) ||
            !f.read(reinterpret_cast<char*>(&width), 4) ||
            !f.read(reinterpret_cast<char*>(&height), 4) ||
            width <= 0 || height <= 0 ||
            (width % static_cast<std::int32_t>(ps * ms)) != 0 ||
            (height % static_cast<std::int32_t>(ps * ms)) != 0) {
            err = "invalid picture header in MMI1 file: " + path;
            return false;
        }
        const std::size_t w = static_cast<std::size_t>(width);
        const std::size_t h = static_cast<std::size_t>(height);
        std::vector<std::uint8_t> rgb(h * w * 3);
        if (!f.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()))) {
            err = "truncated RGB data in MMI1 file: " + path;
            return false;
        }
        const std::size_t grid_h = h / ps;
        const std::size_t grid_w = w / ps;
        std::vector<float> patches(grid_h * grid_w * pdim);
        for (std::size_t gh = 0; gh < grid_h; ++gh) {
            for (std::size_t gw = 0; gw < grid_w; ++gw) {
                float* dst = patches.data() + (gh * grid_w + gw) * pdim;
                for (std::size_t c = 0; c < 3; ++c) {
                    for (std::size_t t = 0; t < tp; ++t) {
                        for (std::size_t dy = 0; dy < ps; ++dy) {
                            const std::size_t y = gh * ps + dy;
                            const std::size_t base_x = gw * ps;
                            float* row_dst = dst + ((c * tp + t) * ps + dy) * ps;
                            for (std::size_t dx = 0; dx < ps; ++dx) {
                                const std::uint8_t px = rgb[(y * w + base_x + dx) * 3 + c];
                                row_dst[dx] = static_cast<float>(px) * (1.0f / 127.5f) - 1.0f;
                            }
                        }
                    }
                }
            }
        }
        auto emb = engine.encode_vision(patches, 1, grid_h, grid_w);
        out_embeds.insert(out_embeds.end(), emb.begin(), emb.end());
    }
    return true;
}

bool parse_serve_gen(std::string_view line, std::size_t context_limit, std::uint32_t vocab_size,
                     ServeGenReq& req, std::string& err, std::size_t& counted_ids) {
    counted_ids = 0;
    std::vector<std::string_view> fields;
    std::size_t p = 0;
    while (p < line.size()) {
        while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
        if (p >= line.size()) break;
        std::size_t q = p;
        while (q < line.size() && line[q] != ' ' && line[q] != '\t') ++q;
        fields.push_back(line.substr(p, q - p));
        p = q;
    }
    const bool geni = (!fields.empty() && fields[0] == "GENI");
    if (fields.size() < (geni ? 4u : 3u) || (!geni && fields[0] != "GEN")) {
        err = "malformed GEN/GENI line: expected GEN <max_new> [key=value...] <ids> or GENI <max_new> [key=value...] <file> <ids>";
        return false;
    }
    if (geni) {
        req.image_file = std::string(fields[fields.size() - 2]);
    }
    // Parse IDs first so counted_ids is available even if max_new or a key fails.
    {
        std::string_view id_sv = fields.back();
        if (id_sv.empty()) { err = "empty prompt ids"; return false; }
        std::size_t pos = 0;
        while (true) {
            const auto comma = id_sv.find(',', pos);
            std::string_view tok_sv = (comma == std::string_view::npos)
                ? id_sv.substr(pos) : id_sv.substr(pos, comma - pos);
            if (tok_sv.empty()) { err = "empty token id in prompt"; return false; }
            std::int64_t tid = -1;
            if (!parse_i64_strict(tok_sv, tid) || tid < 0 || static_cast<std::uint64_t>(tid) >= vocab_size) {
                err = "invalid or out-of-vocabulary prompt token id: " + std::string(tok_sv);
                return false;
            }
            req.ids.push_back(static_cast<std::uint32_t>(tid));
            if (comma == std::string_view::npos) break;
            pos = comma + 1;
        }
        counted_ids = req.ids.size();
    }
    // Parse max_new without overflow
    {
        std::string_view mn_sv = fields[1];
        if (mn_sv.empty()) { err = "missing max_new"; return false; }
        for (char c : mn_sv) {
            if (c < '0' || c > '9') { err = "invalid max_new: " + std::string(mn_sv); return false; }
        }
        std::size_t mn = 0;
        const auto r = std::from_chars(mn_sv.data(), mn_sv.data() + mn_sv.size(), mn);
        if (r.ec == std::errc::result_out_of_range || mn > context_limit) {
            const std::size_t room = (req.ids.size() + 8 < context_limit) ? (context_limit - req.ids.size() - 8) : 0;
            err = "max_new exceeds context; there is room for " + std::to_string(room) + " new tokens";
            return false;
        }
        if (r.ec != std::errc{} || mn < 1) {
            err = "max_new must be a positive integer";
            return false;
        }
        req.max_new = mn;
    }
    if (req.ids.size() + 8 > context_limit || req.max_new > context_limit - req.ids.size() - 8) {
        const std::size_t room = (req.ids.size() + 8 < context_limit) ? (context_limit - req.ids.size() - 8) : 0;
        err = "prompt + max_new exceeds context; there is room for " + std::to_string(room) + " new tokens";
        return false;
    }
    // Parse key=value pairs
    const std::size_t kv_end = geni ? (fields.size() - 2) : (fields.size() - 1);
    for (std::size_t i = 2; i < kv_end; ++i) {
        const auto eq = fields[i].find('=');
        if (eq == std::string_view::npos || eq == 0) {
            err = "expected key=value field, got: " + std::string(fields[i]);
            return false;
        }
        const auto k = fields[i].substr(0, eq);
        const auto v = fields[i].substr(eq + 1);
        if (k == "temperature") {
            if (!parse_float_strict(v, req.temperature) || req.temperature < 0.0f) {
                err = "invalid temperature: " + std::string(v); return false;
            }
        } else if (k == "top_p") {
            if (!parse_float_strict(v, req.top_p) || req.top_p <= 0.0f || req.top_p > 1.0f) {
                err = "invalid top_p: " + std::string(v); return false;
            }
        } else if (k == "top_k") {
            if (!parse_i64_strict(v, req.top_k) || req.top_k < 0) {
                err = "invalid top_k: " + std::string(v); return false;
            }
        } else if (k == "min_p") {
            if (!parse_float_strict(v, req.min_p) || req.min_p < 0.0f || req.min_p > 1.0f) {
                err = "invalid min_p: " + std::string(v); return false;
            }
        } else if (k == "seed") {
            if (!parse_seed_mod64(v, req.seed)) {
                err = "invalid seed: " + std::string(v); return false;
            }
            req.has_seed = true;
        } else if (k == "penalty_repeat") {
            if (!parse_float_strict(v, req.penalty_repeat) || req.penalty_repeat <= 0.0f) {
                err = "invalid penalty_repeat: " + std::string(v); return false;
            }
        } else if (k == "penalty_freq") {
            if (!parse_float_strict(v, req.penalty_freq)) {
                err = "invalid penalty_freq: " + std::string(v); return false;
            }
        } else if (k == "penalty_present") {
            if (!parse_float_strict(v, req.penalty_present)) {
                err = "invalid penalty_present: " + std::string(v); return false;
            }
        } else if (k == "penalty_last_n") {
            if (!parse_i64_strict(v, req.penalty_last_n) || req.penalty_last_n < -1) {
                err = "invalid penalty_last_n: " + std::string(v); return false;
            }
        } else if (k == "logprobs") {
            if (!parse_i64_strict(v, req.logprobs) || req.logprobs < 0 || req.logprobs > 20) {
                err = "invalid logprobs (must be 0..20): " + std::string(v); return false;
            }
        } else if (k == "think_budget") {
            if (!parse_i64_strict(v, req.think_budget) || req.think_budget < 0) {
                err = "invalid think_budget: " + std::string(v); return false;
            }
        } else if (k == "think_end") {
            if (!parse_i64_strict(v, req.think_end) || req.think_end < 0 ||
                static_cast<std::uint64_t>(req.think_end) >= vocab_size) {
                err = "invalid think_end: " + std::string(v); return false;
            }
        } else if (k == "think_end_also") {
            if (!parse_i64_strict(v, req.think_end_also) || req.think_end_also < 0 ||
                static_cast<std::uint64_t>(req.think_end_also) >= vocab_size) {
                err = "invalid think_end_also: " + std::string(v); return false;
            }
        } else if (k == "cold") {
            if (v == "0") req.cold = false;
            else if (v == "1") req.cold = true;
            else { err = "invalid cold (must be 0 or 1): " + std::string(v); return false; }
        } else if (k == "cvec" || k == "ablate") {
            if (v != "0" && v != "1") { err = "invalid " + std::string(k) + ": " + std::string(v); return false; }
        } else if (k == "stop_ids") {
            if (!v.empty()) {
                std::size_t sp = 0;
                while (true) {
                    const auto c = v.find(',', sp);
                    auto item = (c == std::string_view::npos) ? v.substr(sp) : v.substr(sp, c - sp);
                    std::int64_t sid = -1;
                    if (!parse_i64_strict(item, sid) || sid < 0 ||
                        static_cast<std::uint64_t>(sid) >= vocab_size) {
                        err = "invalid stop_ids entry: " + std::string(item); return false;
                    }
                    req.stop_ids.push_back(static_cast<std::uint32_t>(sid));
                    if (c == std::string_view::npos) break;
                    sp = c + 1;
                }
            }
        } else if (k == "logit_bias") {
            if (!v.empty()) {
                std::size_t bp = 0;
                while (true) {
                    const auto c = v.find(',', bp);
                    auto item = (c == std::string_view::npos) ? v.substr(bp) : v.substr(bp, c - bp);
                    const auto colon = item.find(':');
                    if (colon == std::string_view::npos) {
                        err = "invalid logit_bias entry: " + std::string(item); return false;
                    }
                    std::int64_t bid = -1;
                    float bval = 0.0f;
                    if (!parse_i64_strict(item.substr(0, colon), bid) || bid < 0 ||
                        static_cast<std::uint64_t>(bid) >= vocab_size ||
                        !parse_float_strict(item.substr(colon + 1), bval)) {
                        err = "invalid logit_bias entry: " + std::string(item); return false;
                    }
                    req.logit_bias[static_cast<std::uint32_t>(bid)] = bval;
                    if (c == std::string_view::npos) break;
                    bp = c + 1;
                }
            }
        }
        // Unknown keys are silently ignored per PROTOCOL.md 3.2.
    }
    return true;
}

std::uint32_t sample_logits_serve(std::vector<float>& logits, const ServeGenReq& req,
                                  const std::vector<std::uint32_t>& history, std::mt19937_64& rng,
                                  std::string& lp_line_out, std::uint32_t forced_tok, bool use_forced,
                                  bool& non_finite_out, bool& all_banned_out) {
    non_finite_out = false;
    all_banned_out = false;
    lp_line_out.clear();
    const std::size_t n = logits.size();
    for (float v : logits) {
        if (!std::isfinite(v)) { non_finite_out = true; return 0; }
    }
    // 1. Apply logit_bias (-100 or below acts as ban in server.py)
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    for (const auto& [tid, bias] : req.logit_bias) {
        if (tid < n) {
            if (bias <= -100.0f) logits[tid] = kNegInf;
            else logits[tid] += bias;
        }
    }
    // 2. Apply penalties over penalty_last_n tokens
    const bool has_pen = (req.penalty_repeat != 1.0f || req.penalty_freq != 0.0f || req.penalty_present != 0.0f);
    if (has_pen && req.penalty_last_n != 0 && !history.empty()) {
        const std::size_t win = (req.penalty_last_n < 0)
            ? history.size()
            : std::min<std::size_t>(history.size(), static_cast<std::size_t>(req.penalty_last_n));
        std::unordered_map<std::uint32_t, std::uint32_t> counts;
        counts.reserve(win);
        for (std::size_t i = history.size() - win; i < history.size(); ++i) {
            ++counts[history[i]];
        }
        for (const auto& [tid, cnt] : counts) {
            if (tid >= n || !std::isfinite(logits[tid])) continue;
            float& l = logits[tid];
            if (req.penalty_repeat != 1.0f) {
                l = (l > 0.0f) ? (l / req.penalty_repeat) : (l * req.penalty_repeat);
            }
            l -= static_cast<float>(cnt) * req.penalty_freq + req.penalty_present;
        }
    }
    // Check if any token remains unbanned
    float max_l = kNegInf;
    std::uint32_t best_id = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (logits[i] > max_l) {
            max_l = logits[i];
            best_id = static_cast<std::uint32_t>(i);
        }
    }
    if (!std::isfinite(max_l)) {
        if (!use_forced) { all_banned_out = true; return 0; }
    }
    // 3. Optional logprobs (T=1 log-softmax over whole vocab after bias+penalties)
    double log_z = 0.0;
    std::vector<std::pair<float, std::uint32_t>> lp_top;
    if (req.logprobs >= 0 && std::isfinite(max_l)) {
        double sum_exp = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            if (std::isfinite(logits[i])) {
                sum_exp += std::exp(static_cast<double>(logits[i] - max_l));
            }
        }
        log_z = static_cast<double>(max_l) + std::log(sum_exp);
        const std::size_t want = static_cast<std::size_t>(req.logprobs);
        if (want > 0) {
            lp_top.reserve(n);
            for (std::size_t i = 0; i < n; ++i) {
                if (std::isfinite(logits[i])) lp_top.emplace_back(logits[i], static_cast<std::uint32_t>(i));
            }
            const std::size_t keep = std::min(want, lp_top.size());
            std::partial_sort(lp_top.begin(), lp_top.begin() + keep, lp_top.end(),
                              [](const auto& a, const auto& b) {
                                  return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                              });
            lp_top.resize(keep);
        }
    }
    // 4. Pick token (forced, greedy, or top_k -> top_p -> min_p -> temperature -> draw)
    std::uint32_t chosen = best_id;
    if (use_forced) {
        chosen = forced_tok;
    } else if (req.temperature > 0.0f) {
        std::vector<std::pair<float, std::uint32_t>> cand;
        const std::size_t tk = static_cast<std::size_t>(req.top_k);
        if (tk > 0 && tk < n) {
            cand.reserve(n);
            for (std::size_t i = 0; i < n; ++i) {
                if (std::isfinite(logits[i])) cand.emplace_back(logits[i], static_cast<std::uint32_t>(i));
            }
            if (cand.size() > tk) {
                std::nth_element(cand.begin(), cand.begin() + tk, cand.end(),
                                 [](const auto& a, const auto& b) { return a.first > b.first; });
                cand.resize(tk);
            }
            std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        } else {
            const float cutoff = max_l - 25.0f * req.temperature;
            cand.reserve(2048);
            for (std::size_t i = 0; i < n; ++i) {
                if (std::isfinite(logits[i]) && logits[i] >= cutoff) {
                    cand.emplace_back(logits[i], static_cast<std::uint32_t>(i));
                }
            }
            std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        }
        if (!cand.empty()) {
            const double inv_t = 1.0 / static_cast<double>(req.temperature);
            const float cmax = cand[0].first;
            // Apply min_p (relative to max probability at T=1 or T; llama.cpp applies min_p before temp)
            if (req.min_p > 0.0f) {
                const float min_logit = cmax + std::log(req.min_p);
                std::size_t keep = 1;
                while (keep < cand.size() && cand[keep].first >= min_logit) ++keep;
                cand.resize(keep);
            }
            std::vector<double> probs(cand.size());
            double sum = 0.0;
            for (std::size_t i = 0; i < cand.size(); ++i) {
                probs[i] = std::exp(static_cast<double>(cand[i].first - cmax) * inv_t);
                sum += probs[i];
            }
            if (req.top_p > 0.0f && req.top_p < 1.0f && sum > 0.0) {
                double cum = 0.0;
                std::size_t keep = cand.size();
                for (std::size_t i = 0; i < cand.size(); ++i) {
                    cum += probs[i] / sum;
                    if (cum >= static_cast<double>(req.top_p)) { keep = i + 1; break; }
                }
                cand.resize(keep);
                probs.resize(keep);
                sum = std::accumulate(probs.begin(), probs.end(), 0.0);
            }
            if (sum > 0.0) {
                std::uniform_real_distribution<double> dist(0.0, sum);
                double r = dist(rng);
                chosen = cand.back().second;
                for (std::size_t i = 0; i < probs.size(); ++i) {
                    r -= probs[i];
                    if (r <= 0.0) { chosen = cand[i].second; break; }
                }
            } else {
                chosen = cand[0].second;
            }
        }
    }
    // 5. Format LP line if requested
    if (req.logprobs >= 0) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(6);
        const double chosen_lp = (chosen < n && std::isfinite(logits[chosen]) && std::isfinite(max_l))
            ? (static_cast<double>(logits[chosen]) - log_z) : -9999.0;
        oss << "LP " << chosen << ' ' << (chosen_lp < -9999.0 ? -9999.0 : chosen_lp);
        for (const auto& [lv, tid] : lp_top) {
            const double lp = static_cast<double>(lv) - log_z;
            oss << ' ' << tid << ':' << (lp < -9999.0 ? -9999.0 : lp);
        }
        lp_line_out = oss.str();
    }
    return chosen;
}

// Lossless speculative verification for temperature > 0 (greedy draft q(d)=1 -> accept with prob p(d),
// else sample from residual distribution p'(x) proportional to p(x) for x != d).
// When draft_token == 0xFFFFFFFFu, draws directly from p(x) (bonus token).
std::pair<bool, std::uint32_t> verify_or_sample_mtp_serve(
    std::span<const float> logits, const ServeGenReq& req, std::uint32_t draft_token,
    std::mt19937_64& rng) {
    const std::size_t n = logits.size();
    if (n == 0) return {false, 0};
    float max_l = -std::numeric_limits<float>::infinity();
    std::uint32_t best_id = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (std::isfinite(logits[i]) && logits[i] > max_l) {
            max_l = logits[i];
            best_id = static_cast<std::uint32_t>(i);
        }
    }
    if (!std::isfinite(max_l)) return {false, 0};

    std::vector<std::pair<float, std::uint32_t>> cand;
    const std::size_t tk = static_cast<std::size_t>(req.top_k);
    if (tk > 0 && tk < n) {
        // Fast threshold prefilter before nth_element: keep top_k candidates cleanly.
        const float cutoff = max_l - 25.0f * req.temperature;
        cand.reserve(std::min<std::size_t>(n, 4096));
        for (std::size_t i = 0; i < n; ++i) {
            if (std::isfinite(logits[i]) && logits[i] >= cutoff) {
                cand.emplace_back(logits[i], static_cast<std::uint32_t>(i));
            }
        }
        if (cand.size() < tk) {
            cand.clear();
            cand.reserve(n);
            for (std::size_t i = 0; i < n; ++i) {
                if (std::isfinite(logits[i])) cand.emplace_back(logits[i], static_cast<std::uint32_t>(i));
            }
        }
        if (cand.size() > tk) {
            std::nth_element(cand.begin(), cand.begin() + tk, cand.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            cand.resize(tk);
        }
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    } else {
        const float cutoff = max_l - 25.0f * req.temperature;
        cand.reserve(2048);
        for (std::size_t i = 0; i < n; ++i) {
            if (std::isfinite(logits[i]) && logits[i] >= cutoff) {
                cand.emplace_back(logits[i], static_cast<std::uint32_t>(i));
            }
        }
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    }
    if (cand.empty()) {
        return {draft_token == best_id, best_id};
    }

    const double inv_t = 1.0 / static_cast<double>(req.temperature);
    const float cmax = cand[0].first;
    if (req.min_p > 0.0f) {
        const float min_logit = cmax + std::log(req.min_p);
        std::size_t keep = 1;
        while (keep < cand.size() && cand[keep].first >= min_logit) ++keep;
        cand.resize(keep);
    }
    std::vector<double> probs(cand.size());
    double sum = 0.0;
    for (std::size_t i = 0; i < cand.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(cand[i].first - cmax) * inv_t);
        sum += probs[i];
    }
    if (req.top_p > 0.0f && req.top_p < 1.0f && sum > 0.0) {
        double cum = 0.0;
        std::size_t keep = cand.size();
        for (std::size_t i = 0; i < cand.size(); ++i) {
            cum += probs[i] / sum;
            if (cum >= static_cast<double>(req.top_p)) { keep = i + 1; break; }
        }
        cand.resize(keep);
        probs.resize(keep);
        sum = std::accumulate(probs.begin(), probs.end(), 0.0);
    }
    if (sum <= 0.0) {
        return {draft_token == cand[0].second, cand[0].second};
    }

    auto draw_from = [&](double total) -> std::uint32_t {
        if (total <= 0.0) return cand[0].second;
        std::uniform_real_distribution<double> dist(0.0, total);
        double r = dist(rng);
        std::uint32_t picked = cand.back().second;
        for (std::size_t i = 0; i < probs.size(); ++i) {
            if (probs[i] <= 0.0) continue;
            r -= probs[i];
            if (r <= 0.0) { picked = cand[i].second; break; }
        }
        return picked;
    };

    if (draft_token == 0xFFFFFFFFu) {
        return {true, draw_from(sum)};
    }

    std::size_t draft_idx = cand.size();
    for (std::size_t i = 0; i < cand.size(); ++i) {
        if (cand[i].second == draft_token) { draft_idx = i; break; }
    }
    const double p_draft = (draft_idx < cand.size()) ? (probs[draft_idx] / sum) : 0.0;
    std::uniform_real_distribution<double> udist(0.0, 1.0);
    if (udist(rng) < p_draft) {
        return {true, draft_token};
    }
    double rem_sum = sum;
    if (draft_idx < cand.size()) {
        rem_sum -= probs[draft_idx];
        probs[draft_idx] = 0.0;
    }
    return {false, draw_from(rem_sum)};
}

std::pair<bool, std::uint32_t> verify_or_sample_candidates_serve(
    std::span<const qwen4::Engine::FilteredCandidate> raw_cand, std::uint32_t best_id,
    const ServeGenReq& req, std::uint32_t draft_token, std::mt19937_64& rng) {
    if (raw_cand.empty()) {
        return {draft_token == best_id, best_id};
    }
    std::vector<std::pair<float, std::uint32_t>> cand;
    cand.reserve(raw_cand.size());
    for (const auto& c : raw_cand) cand.emplace_back(c.logit, c.id);
    const std::size_t tk = static_cast<std::size_t>(req.top_k);
    if (tk > 0 && cand.size() > tk) {
        std::nth_element(cand.begin(), cand.begin() + tk, cand.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        cand.resize(tk);
    }
    std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    const double inv_t = 1.0 / static_cast<double>(req.temperature);
    const float cmax = cand[0].first;
    if (req.min_p > 0.0f) {
        const float min_logit = cmax + std::log(req.min_p);
        std::size_t keep = 1;
        while (keep < cand.size() && cand[keep].first >= min_logit) ++keep;
        cand.resize(keep);
    }
    std::vector<double> probs(cand.size());
    double sum = 0.0;
    for (std::size_t i = 0; i < cand.size(); ++i) {
        probs[i] = std::exp(static_cast<double>(cand[i].first - cmax) * inv_t);
        sum += probs[i];
    }
    if (req.top_p > 0.0f && req.top_p < 1.0f && sum > 0.0) {
        double cum = 0.0;
        std::size_t keep = cand.size();
        for (std::size_t i = 0; i < cand.size(); ++i) {
            cum += probs[i] / sum;
            if (cum >= static_cast<double>(req.top_p)) { keep = i + 1; break; }
        }
        cand.resize(keep);
        probs.resize(keep);
        sum = std::accumulate(probs.begin(), probs.end(), 0.0);
    }
    if (sum <= 0.0) {
        return {draft_token == cand[0].second, cand[0].second};
    }

    auto draw_from = [&](double total) -> std::uint32_t {
        if (total <= 0.0) return cand[0].second;
        std::uniform_real_distribution<double> dist(0.0, total);
        double r = dist(rng);
        std::uint32_t picked = cand.back().second;
        for (std::size_t i = 0; i < probs.size(); ++i) {
            if (probs[i] <= 0.0) continue;
            r -= probs[i];
            if (r <= 0.0) { picked = cand[i].second; break; }
        }
        return picked;
    };

    if (draft_token == 0xFFFFFFFFu) {
        return {true, draw_from(sum)};
    }
    std::size_t draft_idx = cand.size();
    for (std::size_t i = 0; i < cand.size(); ++i) {
        if (cand[i].second == draft_token) { draft_idx = i; break; }
    }
    const double p_draft = (draft_idx < cand.size()) ? (probs[draft_idx] / sum) : 0.0;
    std::uniform_real_distribution<double> udist(0.0, 1.0);
    if (udist(rng) < p_draft) {
        return {true, draft_token};
    }
    double rem_sum = sum;
    if (draft_idx < cand.size()) {
        rem_sum -= probs[draft_idx];
        probs[draft_idx] = 0.0;
    }
    return {false, draw_from(rem_sum)};
}

int run_serve_protocol(qwen4::Engine& engine, const qwen4::Settings& settings,
                       const std::vector<std::uint32_t>& eos_ids,
                       std::size_t prefix_cache_slots, std::size_t prefix_cache_max_mib) {
#ifndef _WIN32
    std::signal(SIGPIPE, SIG_IGN);
#endif
    std::cerr << "maya-qwen4moe: maya-qwen4-sycl (XeStream Intel Arc SYCL)\n";
    std::cerr << "drafting: " << (engine.mtp_enabled() ? "mtp - MTP sidecar enabled" : "off - disabled")
              << " (steps=" << settings.mtp_steps << ", min_p=" << settings.mtp_min_p << ")\n";
    std::cerr << "maya-qwen4moe: session is up (serve, context " << settings.context
              << ", sequences=" << settings.sequences
              << ", prefix_cache=" << prefix_cache_slots << " slots / " << prefix_cache_max_mib << " MiB)\n"
              << std::flush;

    // Emit INFO line(s) + READY per PROTOCOL.md 2.1
    std::ostringstream eos_csv;
    for (std::size_t i = 0; i < eos_ids.size(); ++i) {
        if (i) eos_csv << ',';
        eos_csv << eos_ids[i];
    }
    const std::size_t total_experts = 40 * 256;
    const std::size_t hot_slots = std::min<std::size_t>(total_experts, 40 * settings.hot_per_layer);
    const std::size_t ram_slots = total_experts - hot_slots;
    std::cout << "INFO engine=xestream-sycl"
              << " engine_kind=qwen4moe"
              << " arch=qwen4exp"
              << " context=" << settings.context
              << " kv=" << (settings.kv_bits == 4 ? "q4" : "q8")
              << " experts=" << total_experts
              << " expert_slots=" << hot_slots
              << " ram_slots=" << ram_slots
              << " backend=sycl"
              << " spec=" << (engine.mtp_enabled() ? "mtp" : "off")
              << " mtp=" << (engine.mtp_enabled() ? 1 : 0)
              << " lookup=0"
              << (engine.vision_enabled()
                  ? " vision=qwen4moe vision_patch=16 vision_merge=2 vision_min_pixels=8192 vision_max_pixels=4194304 image_token=248056 image_start=248053 image_end=248054"
                  : " vision=none")
              << " logit_bias=1"
              << " logprobs=20"
              << " eos=" << eos_csv.str() << '\n';
    std::cout << "READY " << settings.context << " stop\n" << std::flush;
    if (!std::cout.good()) {
        std::cerr << "maya-qwen4moe: the protocol output closed; ending\n" << std::flush;
        return 1;
    }

    // Background stdin reader so STOP / PAUSE / WRAP / QUIT preempt immediately
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> queue;
    std::atomic<bool> stop_flag{false};
    std::atomic<bool> wrap_flag{false};
    std::atomic<bool> quit_flag{false};
    int pending_gens = 0;

    std::thread reader([&]() {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line == "QUIT") {
                stop_flag.store(true, std::memory_order_relaxed);
                quit_flag.store(true, std::memory_order_relaxed);
                cv.notify_all();
                break;
            }
            if (line == "STOP" || line == "PAUSE" || line == "PAUSE keep" ||
                line.starts_with("STOP ") || line.starts_with("PAUSE ")) {
                std::lock_guard lk(mu);
                if (pending_gens > 0) stop_flag.store(true, std::memory_order_relaxed);
                continue;
            }
            if (line == "WRAP") {
                std::lock_guard lk(mu);
                if (pending_gens > 0) wrap_flag.store(true, std::memory_order_relaxed);
                continue;
            }
            {
                std::lock_guard lk(mu);
                if (line.starts_with("GEN ") || line.starts_with("GENI ")) ++pending_gens;
                queue.push_back(std::move(line));
            }
            cv.notify_one();
        }
        stop_flag.store(true, std::memory_order_relaxed);
        quit_flag.store(true, std::memory_order_relaxed);
        cv.notify_all();
    });

    struct LiveSlot {
        std::vector<std::uint32_t> tokens;
        std::uint64_t last_used = 0;
        bool has_vision = false;
    };
    struct CachedPrefix {
        std::vector<std::uint32_t> tokens;
        std::shared_ptr<qwen4::Engine::SequenceSnapshot> snapshot;
        std::size_t bytes = 0;
        std::uint64_t last_used = 0;
    };
    std::vector<LiveSlot> slots(settings.sequences);
    std::vector<CachedPrefix> ram_cache;
    std::size_t ram_cache_bytes = 0;
    const std::size_t ram_cache_cap = prefix_cache_max_mib * (1024ull * 1024ull);
    std::uint64_t lru_tick = 1;
    const std::unordered_set<std::uint32_t> eos_set(eos_ids.begin(), eos_ids.end());

    auto save_slot_to_ram = [&](std::size_t slot_id) {
        if (prefix_cache_slots == 0 || ram_cache_cap == 0) return;
        const auto& sl = slots[slot_id];
        if (sl.has_vision || sl.tokens.size() < 16) return;
        for (auto& entry : ram_cache) {
            if (entry.tokens == sl.tokens) {
                entry.last_used = ++lru_tick;
                return;
            }
        }
        auto snap = engine.save_snapshot(slot_id);
        const std::size_t sz = qwen4::Engine::snapshot_bytes(snap);
        if (sz == 0 || sz > ram_cache_cap) return;
        while (!ram_cache.empty() &&
               (ram_cache.size() >= prefix_cache_slots || ram_cache_bytes + sz > ram_cache_cap)) {
            auto victim = std::min_element(ram_cache.begin(), ram_cache.end(),
                                           [](const CachedPrefix& a, const CachedPrefix& b) {
                                               return a.last_used < b.last_used;
                                           });
            ram_cache_bytes -= victim->bytes;
            ram_cache.erase(victim);
        }
        ram_cache.push_back({sl.tokens, std::move(snap), sz, ++lru_tick});
        ram_cache_bytes += sz;
    };

    auto pick_victim_slot = [&](std::size_t avoid_slot) -> std::size_t {
        for (std::size_t i = 0; i < slots.size(); ++i) {
            if (i != avoid_slot && slots[i].tokens.empty()) return i;
        }
        std::size_t best = 0;
        std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
        for (std::size_t i = 0; i < slots.size(); ++i) {
            if (i == avoid_slot) continue;
            if (slots[i].last_used < oldest) {
                oldest = slots[i].last_used;
                best = i;
            }
        }
        return best;
    };

    auto finish_gen_bookkeeping = [&]() {
        std::lock_guard lk(mu);
        if (pending_gens > 0) --pending_gens;
        if (pending_gens == 0 && !quit_flag.load(std::memory_order_relaxed)) {
            stop_flag.store(false, std::memory_order_relaxed);
            wrap_flag.store(false, std::memory_order_relaxed);
        }
    };

    int exit_code = 0;
    while (true) {
        std::string cmd;
        {
            std::unique_lock lk(mu);
            cv.wait(lk, [&]() { return !queue.empty() || quit_flag.load(std::memory_order_relaxed); });
            if (queue.empty() && quit_flag.load(std::memory_order_relaxed)) break;
            cmd = std::move(queue.front());
            queue.pop_front();
        }

        if (cmd == "RESET") {
            for (std::size_t i = 0; i < slots.size(); ++i) {
                engine.reset_sequence(i);
                slots[i].tokens.clear();
                slots[i].has_vision = false;
                slots[i].last_used = 0;
            }
            ram_cache.clear();
            ram_cache_bytes = 0;
            std::cout << "OK\n" << std::flush;
            continue;
        }

        if (!cmd.starts_with("GEN ") && !cmd.starts_with("GENI ")) {
            std::cout << "ERR unsupported command\n" << std::flush;
            continue;
        }

        ServeGenReq req;
        std::string err;
        std::size_t counted_ids = 0;
        if (!parse_serve_gen(cmd, settings.context, kQwen4VocabSize, req, err, counted_ids)) {
            std::cout << "ERR " << err << '\n'
                      << "DONE 0 " << counted_ids << " 0.0 0.0 cancel 0 0 0 0 0\n" << std::flush;
            finish_gen_bookkeeping();
            continue;
        }

        std::vector<float> vision_embeds;
        const bool has_vision = !req.image_file.empty();
        if (has_vision) {
            if (!engine.vision_enabled()) {
                std::cout << "ERR vision sidecar is not loaded (omit --no-vision)\n"
                          << "DONE 0 " << counted_ids << " 0.0 0.0 cancel 0 0 0 0 0\n" << std::flush;
                finish_gen_bookkeeping();
                continue;
            }
            std::string verr;
            if (!encode_mmi1_vision(req.image_file, engine, vision_embeds, verr)) {
                std::cout << "ERR " << verr << '\n'
                          << "DONE 0 " << counted_ids << " 0.0 0.0 cancel 0 0 0 0 0\n" << std::flush;
                finish_gen_bookkeeping();
                continue;
            }
        }

        // Multi-session VRAM slot routing + Host-RAM prefix snapshot cache
        // (disabled for multimodal turns or explicit cold requests).
        std::size_t active_slot = 0;
        std::size_t reused = 0;
        double restore_ms = 0.0;
        if (!has_vision && !req.cold) {
            std::size_t best_vram_slot = slots.size();
            std::size_t best_vram_len = 0;
            for (std::size_t i = 0; i < slots.size(); ++i) {
                const auto& sl = slots[i];
                if (!sl.has_vision && !sl.tokens.empty() && sl.tokens.size() < req.ids.size() &&
                    sl.tokens.size() > best_vram_len &&
                    std::equal(sl.tokens.begin(), sl.tokens.end(), req.ids.begin())) {
                    best_vram_slot = i;
                    best_vram_len = sl.tokens.size();
                }
            }
            std::size_t best_ram_idx = ram_cache.size();
            std::size_t best_ram_len = best_vram_len;
            for (std::size_t i = 0; i < ram_cache.size(); ++i) {
                const auto& cp = ram_cache[i];
                if (!cp.tokens.empty() && cp.tokens.size() < req.ids.size() &&
                    cp.tokens.size() > best_ram_len &&
                    std::equal(cp.tokens.begin(), cp.tokens.end(), req.ids.begin())) {
                    best_ram_idx = i;
                    best_ram_len = cp.tokens.size();
                }
            }
            if (best_ram_idx < ram_cache.size()) {
                auto chosen_snap = ram_cache[best_ram_idx].snapshot;
                auto chosen_toks = ram_cache[best_ram_idx].tokens;
                ram_cache[best_ram_idx].last_used = ++lru_tick;
                active_slot = pick_victim_slot(slots.size());
                if (!slots[active_slot].tokens.empty()) save_slot_to_ram(active_slot);
                const auto tr0 = Clock::now();
                engine.restore_snapshot(active_slot, chosen_snap);
                restore_ms = std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();
                slots[active_slot].tokens = std::move(chosen_toks);
                slots[active_slot].has_vision = false;
                slots[active_slot].last_used = ++lru_tick;
                reused = slots[active_slot].tokens.size();
            } else if (best_vram_slot < slots.size()) {
                active_slot = best_vram_slot;
                slots[active_slot].last_used = ++lru_tick;
                reused = best_vram_len;
            } else {
                active_slot = pick_victim_slot(slots.size());
                if (!slots[active_slot].tokens.empty()) save_slot_to_ram(active_slot);
                engine.reset_sequence(active_slot);
                slots[active_slot].tokens.clear();
                slots[active_slot].has_vision = false;
                slots[active_slot].last_used = ++lru_tick;
            }
        } else {
            active_slot = pick_victim_slot(slots.size());
            if (!slots[active_slot].tokens.empty()) save_slot_to_ram(active_slot);
            engine.reset_sequence(active_slot);
            slots[active_slot].tokens.clear();
            slots[active_slot].has_vision = has_vision;
            slots[active_slot].last_used = ++lru_tick;
        }
        auto& live_tokens = slots[active_slot].tokens;

        const auto c_start = engine.counters();
        const auto t_pp0 = Clock::now();
        std::vector<float> logits;
        bool cancelled = false;
        const std::size_t total_prompt = req.ids.size();
        std::size_t vis_tok_offset = 0;
        for (std::size_t pos = reused; pos < total_prompt; pos += settings.prefill_batch) {
            if (stop_flag.load(std::memory_order_relaxed)) {
                cancelled = true;
                break;
            }
            const std::size_t take = std::min(settings.prefill_batch, total_prompt - pos);
            const bool is_last = (pos + take == total_prompt);
            auto chunk = std::span(req.ids).subspan(pos, take);
            if (has_vision) {
                std::size_t n_img = 0;
                for (auto tid : chunk) {
                    if (tid == maya::qwen4::image_token_id) ++n_img;
                }
                if (n_img > 0) {
                    const std::size_t need = (vis_tok_offset + n_img) * maya::qwen4::hidden;
                    if (need > vision_embeds.size()) {
                        std::cout << "ERR vision embeddings count mismatch with image_pad tokens\n"
                                  << "DONE 0 " << total_prompt << " 0.0 0.0 cancel 0 0 0 0 0\n" << std::flush;
                        cancelled = true;
                        break;
                    }
                    auto chunk_vis = std::span<const float>(
                        vision_embeds.data() + vis_tok_offset * maya::qwen4::hidden,
                        n_img * maya::qwen4::hidden);
                    logits = engine.prefill_multimodal(active_slot, chunk, chunk_vis, is_last);
                    vis_tok_offset += n_img;
                } else {
                    logits = engine.prefill(active_slot, chunk, is_last);
                }
            } else {
                logits = engine.prefill(active_slot, chunk, is_last);
            }
            live_tokens.insert(live_tokens.end(), req.ids.begin() + pos, req.ids.begin() + pos + take);
            const std::size_t read_now = pos + take;
            const double pp_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_pp0).count();
            const std::size_t actual_read = read_now - reused;
            const double pp_tok_s = (pp_ms > 0.0) ? (actual_read * 1000.0 / pp_ms) : 0.0;
            std::cout << "PP " << read_now << ' ' << total_prompt << ' '
                      << std::fixed << std::setprecision(1) << pp_ms << ' '
                      << pp_tok_s << ' ' << reused << '\n' << std::flush;
        }
        const double prompt_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_pp0).count();
        if (!std::cout.good()) {
            std::cerr << "maya-qwen4moe: the protocol output closed; ending\n" << std::flush;
            exit_code = 1;
            break;
        }

        if (cancelled) {
            const auto c_end = engine.counters();
            const std::size_t hits = c_end.hot_hits - c_start.hot_hits;
            const std::size_t lookups = c_end.routed_experts - c_start.routed_experts;
            std::cout << "DONE 0 " << total_prompt << ' ' << std::fixed << std::setprecision(1)
                      << prompt_ms << " 0.0 cancel 0 0 " << reused << ' ' << hits << ' ' << lookups
                      << '\n' << std::flush;
            finish_gen_bookkeeping();
            if (quit_flag.load(std::memory_order_relaxed)) break;
            continue;
        }

        // Decode loop
        const auto t_dec0 = Clock::now();
        std::mt19937_64 rng(req.has_seed ? req.seed : std::random_device{}());
        std::vector<std::uint32_t> history = req.ids;
        std::unordered_set<std::uint32_t> end_set = eos_set;
        for (auto s : req.stop_ids) end_set.insert(s);
        auto is_end = [&](std::uint32_t id) { return end_set.find(id) != end_set.end(); };

        bool think_open = (req.think_end >= 0 && req.think_budget >= 0);
        std::int64_t think_count = 0;
        const bool has_penalties = (req.penalty_repeat != 1.0f || req.penalty_freq != 0.0f || req.penalty_present != 0.0f);
        const bool can_fast_mtp = engine.mtp_enabled() &&
                                  req.logit_bias.empty() && !has_penalties && req.logprobs < 0;
        const bool mtp_greedy = (req.temperature <= 0.0f);

        std::size_t generated = 0;
        std::size_t mtp_rounds = 0;
        const char* finish_reason = "length";
        bool had_err = false;

        auto emit_stat = [&](std::size_t gen_n) {
            if (gen_n > 0 && (gen_n % 8 == 0)) {
                const double dec_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_dec0).count();
                const double tok_s = (dec_ms > 0.0) ? (gen_n * 1000.0 / dec_ms) : 0.0;
                const double ms_tok = (gen_n > 0) ? (dec_ms / gen_n) : 0.0;
                std::cout << "STAT tok_s=" << std::fixed << std::setprecision(2) << tok_s
                          << " ms_tok=" << ms_tok << '\n' << std::flush;
            }
        };

        if (can_fast_mtp && (!think_open || req.think_budget > 6)) {
            // Fast MTP path (greedy zero-D2H for temp<=0, lossless speculative sampling for temp>0)
            auto verify_cb = [&](std::size_t /*step_idx*/, std::uint32_t draft_tok,
                                 std::span<const float> row_logits) -> std::pair<bool, std::uint32_t> {
                return verify_or_sample_mtp_serve(row_logits, req, draft_tok, rng);
            };
            auto fast_verify_cb = [&](std::size_t /*step_idx*/, std::uint32_t draft_tok,
                                      std::span<const qwen4::Engine::FilteredCandidate> cands,
                                      std::uint32_t best_id) -> std::pair<bool, std::uint32_t> {
                return verify_or_sample_candidates_serve(cands, best_id, req, draft_tok, rng);
            };
            const float filter_margin = (req.top_k > 0 ? 12.0f : 16.0f) * req.temperature;
            const std::size_t filter_min_k = (req.top_k > 0) ? static_cast<std::size_t>(req.top_k) : 0;
            std::uint32_t expected = mtp_greedy
                ? qwen4::greedy_token(logits)
                : verify_or_sample_mtp_serve(logits, req, 0xFFFFFFFFu, rng).second;
            while (generated < req.max_new) {
                if (stop_flag.load(std::memory_order_relaxed)) { finish_reason = "cancel"; break; }
                if (think_open && (wrap_flag.load(std::memory_order_relaxed) || think_count >= req.think_budget)) {
                    expected = static_cast<std::uint32_t>(req.think_end);
                    think_open = false;
                }
                if (is_end(expected)) {
                    std::cout << "T " << expected << '\n' << std::flush;
                    ++generated;
                    emit_stat(generated);
                    finish_reason = "stop";
                    break;
                }
                if (generated + settings.mtp_steps + 1 >= req.max_new ||
                    (think_open && (wrap_flag.load(std::memory_order_relaxed) || think_count + 6 >= req.think_budget))) {
                    std::cout << "T " << expected << '\n' << std::flush;
                    ++generated;
                    if (think_open) {
                        if (expected == static_cast<std::uint32_t>(req.think_end) ||
                            (req.think_end_also >= 0 && expected == static_cast<std::uint32_t>(req.think_end_also))) {
                            think_open = false;
                        } else {
                            ++think_count;
                        }
                    }
                    emit_stat(generated);
                    if (generated >= req.max_new) { finish_reason = "length"; break; }
                    const std::uint32_t fed = expected;
                    if (mtp_greedy) {
                        expected = engine.decode_greedy(active_slot, fed);
                    } else {
                        qwen4::DecodeItem item{active_slot, fed};
                        auto next_lg = engine.decode(std::span<const qwen4::DecodeItem>(&item, 1));
                        expected = verify_or_sample_mtp_serve(next_lg, req, 0xFFFFFFFFu, rng).second;
                    }
                    live_tokens.push_back(fed);
                    continue;
                }
                auto step = mtp_greedy
                    ? engine.decode_speculative_greedy(active_slot, expected)
                    : engine.decode_speculative_sampled_fast(
                          active_slot, expected, filter_margin, filter_min_k, fast_verify_cb, verify_cb);
                ++mtp_rounds;
                bool done_loop = false;
                for (std::size_t ci = 0; ci < step.committed.size(); ++ci) {
                    const auto tok = step.committed[ci];
                    std::cout << "T " << tok << '\n' << std::flush;
                    ++generated;
                    live_tokens.push_back(tok);
                    if (think_open) {
                        if (tok == static_cast<std::uint32_t>(req.think_end) ||
                            (req.think_end_also >= 0 && tok == static_cast<std::uint32_t>(req.think_end_also))) {
                            think_open = false;
                        } else {
                            ++think_count;
                        }
                    }
                    emit_stat(generated);
                    if (is_end(tok)) {
                        if (ci + 1 < step.committed.size()) live_tokens.clear();
                        finish_reason = "stop";
                        done_loop = true;
                        break;
                    }
                    if (generated >= req.max_new) {
                        if (ci + 1 < step.committed.size()) live_tokens.clear();
                        finish_reason = "length";
                        done_loop = true;
                        break;
                    }
                }
                if (done_loop) break;
                expected = step.next_token;
            }
        } else {
            while (generated < req.max_new) {
                if (stop_flag.load(std::memory_order_relaxed)) { finish_reason = "cancel"; break; }
                bool force = false;
                std::uint32_t forced_tok = 0;
                if (think_open && (wrap_flag.load(std::memory_order_relaxed) || think_count >= req.think_budget)) {
                    force = true;
                    forced_tok = static_cast<std::uint32_t>(req.think_end);
                    think_open = false;
                }
                std::string lp_line;
                bool non_finite = false, all_banned = false;
                const std::uint32_t tok = sample_logits_serve(
                    logits, req, history, rng, lp_line, forced_tok, force, non_finite, all_banned);
                if (non_finite) {
                    engine.reset_sequence(active_slot);
                    live_tokens.clear();
                    std::cout << "ERR non-finite logits\n" << std::flush;
                    finish_reason = "cancel";
                    had_err = true;
                    break;
                }
                if (all_banned) {
                    std::cout << "ERR all tokens banned by logit_bias\n" << std::flush;
                    finish_reason = "cancel";
                    had_err = true;
                    break;
                }
                std::cout << "T " << tok << '\n';
                if (!lp_line.empty()) std::cout << lp_line << '\n';
                std::cout << std::flush;
                ++generated;
                history.push_back(tok);
                if (think_open) {
                    if (tok == static_cast<std::uint32_t>(req.think_end) ||
                        (req.think_end_also >= 0 && tok == static_cast<std::uint32_t>(req.think_end_also))) {
                        think_open = false;
                    } else {
                        ++think_count;
                    }
                }
                emit_stat(generated);
                if (is_end(tok)) { finish_reason = "stop"; break; }
                if (generated >= req.max_new) { finish_reason = "length"; break; }
                if (stop_flag.load(std::memory_order_relaxed)) { finish_reason = "cancel"; break; }
                logits = engine.decode(std::array{qwen4::DecodeItem{active_slot, tok}});
                live_tokens.push_back(tok);
            }
        }

        const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_dec0).count();
        const auto c_end = engine.counters();
        const std::size_t drafts_acc = c_end.mtp_accepted - c_start.mtp_accepted;
        const std::size_t drafts_off = c_end.mtp_drafts - c_start.mtp_drafts;
        const std::size_t hits = c_end.hot_hits - c_start.hot_hits;
        const std::size_t lookups = c_end.routed_experts - c_start.routed_experts;

        const double pp_tok_s = (prompt_ms > 0.0) ? ((total_prompt - reused) * 1000.0 / prompt_ms) : 0.0;
        const double dec_tok_s = (decode_ms > 0.0) ? (generated * 1000.0 / decode_ms) : 0.0;
        std::cerr << "qwen4moe serve: slot=" << active_slot << " prompt " << total_prompt << " tokens (" << reused
                  << " reused";
        if (restore_ms > 0.0) std::cerr << ", ram_restore=" << std::fixed << std::setprecision(1) << restore_ms << " ms";
        std::cerr << ") in " << std::fixed << std::setprecision(1) << prompt_ms << " ms, " << pp_tok_s
                  << " tok/s; decode " << generated << " tokens in " << decode_ms << " ms, "
                  << dec_tok_s << " tok/s; " << finish_reason << '\n' << std::flush;

        if (!had_err && drafts_off > 0) {
            std::cout << "DP kept=" << drafts_acc << " offered=" << drafts_off
                      << " ds_kept=" << drafts_acc << " ds_offered=" << drafts_off
                      << " lk_kept=0 lk_offered=0 rounds=" << mtp_rounds << '\n';
        }
        std::cout << "DONE " << generated << ' ' << total_prompt << ' '
                  << std::fixed << std::setprecision(1) << prompt_ms << ' ' << decode_ms << ' '
                  << finish_reason << ' ' << drafts_acc << ' ' << drafts_off << ' '
                  << reused << ' ' << hits << ' ' << lookups << '\n' << std::flush;
        if (!std::cout.good()) {
            std::cerr << "maya-qwen4moe: the protocol output closed; ending\n" << std::flush;
            exit_code = 1;
            break;
        }
        finish_gen_bookkeeping();
        if (quit_flag.load(std::memory_order_relaxed)) break;
    }

    if (reader.joinable()) reader.detach();
    return exit_code;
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
        "  --mtp-steps N           MTP speculative draft steps per verify, 1-5 (default: 2)\n"
        "  --mtp-min-p FLOAT       MTP confidence gate: stop drafting when top-1 prob < FLOAT (default: 0.0)\n"
        "  --sequences N           live VRAM sequence slots for multi-session --serve, 1-4 (default: 1)\n"
        "  --prefix-cache-slots N  host-RAM context prefix snapshot slots in --serve (default: 4, 0=off)\n"
        "  --prefix-cache-max-mib N max host RAM for prefix snapshots in MiB (default: 4096)\n"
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
        "  --engram-graft FILE     Layer-1 DeepSeek-V4.1 Engram graft file (QWEN4ENG)\n"
        "  --engram-table FILE     NVMe-resident DeepSeek-V4.1 engram_l1.q4_0 table\n"
        "  --engram-alpha FLOAT    M4-Sparse sentinel gate scale (default: 0.80)\n"
        "  --engram-tau FLOAT      M4-Sparse sentinel gate threshold (default: 0.05)\n"
        "  --engram-cache-mib N    RAM clock cache for NVMe Engram table in MiB (default: 256)\n"
        "  --engram-shuffled       negative control: salt Engram n-gram hashes\n"
        "  --ssd-direct            use O_DIRECT unbuffered NVMe reads + small RAM cache for PLE & Engram\n"
        "  --no-graph              disable SYCL command_graph decode replay (A/B benchmark)\n"
        "  --dump-l1 DIR           dump Layer-1 post-PLE mean-stream hidden states for Engram calibration\n"
        "  --max-think-tokens N    cap thinking tokens before forcing </think> (248069); 0=unlimited\n"
        "  --think-loop-guard      detect 16-token thinking loops and force </think> (248069)\n"
        "  env MAYA_PLE_THREADS=N  N-gram SSD read threads (default 4x cores, clamped to 8..32)\n";
}

#if defined(__linux__)
// Enable Level Zero V2 immediate command lists by default before UR/SYCL initializes
// (respects explicit user overrides such as UR_LOADER_USE_LEVEL_ZERO_V2=0).
__attribute__((constructor(101)))
static void maya_default_l0_v2_env() {
    ::setenv("UR_LOADER_USE_LEVEL_ZERO_V2", "1", 0);
    ::setenv("SYCL_UR_USE_LEVEL_ZERO_V2", "1", 0);
}
#endif
} // namespace

int main(int argc, char** argv) try {
    qwen4::Settings settings;
    std::filesystem::path pack;
    std::vector<std::uint32_t> prompt;
    std::vector<std::size_t> gpu_ids;
    std::size_t generate = 16;
    bool list = false;
    bool eval_stdin = false;
    bool serve_mode = false;
    std::size_t prefix_cache_slots = 4;
    std::size_t prefix_cache_max_mib = 4096;
    std::size_t max_think_tokens = 0;
    bool think_loop_guard = false;
    std::vector<std::uint32_t> eos_ids(kDefaultQwen4Eos.begin(), kDefaultQwen4Eos.end());

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--help" || arg == "-h") { help(); return 0; }
        if (arg == "--version") {
            std::cout << "maya-qwen4-sycl xestream-sycl\n"
                      << "Project Maya Attribution License 1.0 (XeStream Intel Arc SYCL)\n";
            return 0;
        }
        if (arg == "--license" || arg == "--licence") {
            std::cout << "Project Maya Attribution License 1.0 (see LICENSE in repository root)\n";
            return 0;
        }
        if (arg == "--list-devices") { list = true; continue; }
        if (arg == "--eval-stdin") { eval_stdin = true; continue; }
        if (arg == "--serve") { serve_mode = true; continue; }
        if (arg == "--ignore-cal" || arg == "--recalibrate" || arg == "--repeatable") { continue; }
        if (arg == "--host-staged") { settings.peer_access = false; continue; }
        if (arg == "--ple-ram") { settings.ple_ram = true; continue; }
        if (arg == "--boundary-fp32") { settings.boundary_bf16 = false; continue; }
        if (arg == "--mtp") { settings.enable_mtp = true; continue; }
        if (arg == "--no-mtp") { settings.enable_mtp = false; continue; }
        if (arg == "--qsa-fp32-prefill") { settings.qsa_xmx_prefill = false; continue; }
        if (arg == "--gdn-fp32-prefill") { settings.gdn_xmx_prefill = false; continue; }
        if (arg == "--no-fused-hc") { settings.fused_hc = false; continue; }
        if (arg == "--trace-mtp") { settings.trace_mtp = true; continue; }
        if (arg == "--profile") {
            if (i + 1 < argc && argv[i + 1][0] != '-') { ++i; continue; }
            settings.profile = true;
            continue;
        }
        if (arg == "--no-vision") { settings.enable_vision = false; continue; }
        if (arg == "--emb-host") { settings.emb_host = true; continue; }
        if (arg == "--mixed-projections") { settings.mixed_projections = true; continue; }
        if (arg == "--allow-ram-offload") { settings.allow_ram_offload = true; continue; }
        if (arg == "--no-ragged-experts") { settings.ragged_experts = false; continue; }
        if (arg == "--xve-decode") { settings.xve_decode = true; continue; }
        if (arg == "--engram-shuffled") { settings.engram_shuffled = true; continue; }
        if (arg == "--ssd-direct") { settings.ssd_direct = true; continue; }
        if (arg == "--no-graph") { settings.graph_replay = false; continue; }
        if (arg == "--think-loop-guard") { think_loop_guard = true; continue; }
        if (i + 1 == argc) throw std::invalid_argument("missing value for " + std::string(arg));
        const std::string_view val(argv[++i]);
        if (arg == "--pack" || arg == "--model" || arg == "--gguf" || arg == "-m") pack = val;
        else if (arg == "--engram-graft") settings.engram_graft = val;
        else if (arg == "--engram-table") settings.engram_table = val;
        else if (arg == "--engram-alpha") {
            if (!parse_float_strict(val, settings.engram_alpha)) throw std::invalid_argument("bad --engram-alpha");
        }
        else if (arg == "--engram-tau") {
            if (!parse_float_strict(val, settings.engram_tau)) throw std::invalid_argument("bad --engram-tau");
        }
        else if (arg == "--engram-cache-mib") settings.engram_cache_mib = number(val);
        else if (arg == "--dump-l1") settings.dump_l1_dir = val;
        else if (arg == "--max-think-tokens") max_think_tokens = number(val);
        else if (arg == "--mtp-quant") settings.mtp_quant = std::string(val);
        else if (arg == "--kv-quant" || arg == "--kv") {
            if (val == "i8" || val == "q8" || val == "8" || val == "f16" || val == "fp16") settings.kv_bits = 8;
            else if (val == "i4" || val == "q4" || val == "4") settings.kv_bits = 4;
            else throw std::invalid_argument("--kv-quant/--kv must be i8/q8/f16 or i4/q4");
        }
        else if (arg == "--drafting") {
            if (val == "off" || val == "none") settings.enable_mtp = false;
            else settings.enable_mtp = true;
        }
        else if (arg == "--eos") {
            eos_ids = parse_tokens(val);
        }
        else if (arg == "--cpu-cold-experts") settings.cpu_cold_experts = std::string(val);
        else if (arg == "--mtp-steps") {
            const auto v = number(val);
            if (v < 1 || v > 5) throw std::invalid_argument("--mtp-steps must be 1..5");
            settings.mtp_steps = v;
        }
        else if (arg == "--mtp-min-p" || arg == "--spec-min-p") {
            const float v = std::stof(std::string(val));
            if (v < 0.0f || v > 1.0f) throw std::invalid_argument("--mtp-min-p must be in [0, 1]");
            settings.mtp_min_p = v;
        }
        else if (arg == "--sequences" || arg == "--parallel") {
            const auto v = number(val);
            settings.sequences = std::clamp<std::size_t>(v, 1, qwen4::max_sequences);
        }
        else if (arg == "--prefix-cache-slots" || arg == "--prompt-cache") {
            if (val == "off" || val == "none" || val == "0") prefix_cache_slots = 0;
            else if (val == "on" || val == "auto") prefix_cache_slots = 4;
            else prefix_cache_slots = number(val);
        }
        else if (arg == "--prefix-cache-max-mib") {
            prefix_cache_max_mib = number(val);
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
        else if (arg == "--context" || arg == "--max-context" || arg == "--ctx") settings.context = number(val);
        else if (arg == "--prefill-batch" || arg == "--prefill-chunk") settings.prefill_batch = number(val);
        else if (arg == "--prefill") {
            settings.prefill_batch = (val == "auto") ? 256 : number(val);
        }
        else if (arg == "--generate") generate = number(val);
        else if (arg == "--xmx-dot" && val == "subbyte") settings.dot = maya::xmx::Dot::subbyte;
        else if (arg == "--xmx-dot" && val == "integer") settings.dot = maya::xmx::Dot::integer;
        else if (arg == "--xmx-dot" && val == "bf16") settings.dot = maya::xmx::Dot::bf16;
        else if (arg == "--vram-reserve-mib" || arg == "--expert-cache" || arg == "--kv-streaming" ||
                 arg == "--kv-resident" || arg == "--dflash" || arg == "--layer-split" ||
                 arg == "--reserve-gb" || arg == "--cpu-threads" || arg == "--cal-file" ||
                 arg == "--draft-ids") {
            std::cerr << "maya-qwen4moe: " << arg << ' ' << val << ": compatibility flag, ignored\n";
        }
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
    if (pack.empty() || (!eval_stdin && !serve_mode && prompt.empty())) {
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

    if (serve_mode) {
        return run_serve_protocol(engine, settings, eos_ids, prefix_cache_slots, prefix_cache_max_mib);
    }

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
                constexpr std::uint32_t kThinkStart = 248068;
                constexpr std::uint32_t kThinkEnd = 248069;
                bool in_think = false;
                for (auto pt : tok_prompt) {
                    if (pt == kThinkStart) in_think = true;
                    else if (pt == kThinkEnd) in_think = false;
                }
                std::size_t think_count = 0;
                std::vector<std::uint32_t> think_hist;
                for (std::size_t s = 0; s < max_tok; ++s) {
                    if (tok == stop_id) break;
                    if (in_think) {
                        if (tok == kThinkEnd) {
                            in_think = false;
                        } else {
                            ++think_count;
                            think_hist.push_back(tok);
                            bool force_end = (max_think_tokens > 0 && think_count >= max_think_tokens);
                            if (!force_end && think_loop_guard && think_hist.size() >= 32) {
                                constexpr std::size_t kWin = 16;
                                const std::size_t n = think_hist.size();
                                const auto* tail = think_hist.data() + (n - kWin);
                                for (std::size_t p = 0; p + kWin <= n - kWin; ++p) {
                                    if (std::memcmp(think_hist.data() + p, tail, kWin * sizeof(std::uint32_t)) == 0) {
                                        force_end = true;
                                        break;
                                    }
                                }
                            }
                            if (force_end) {
                                tok = kThinkEnd;
                                in_think = false;
                            }
                        }
                    } else if (tok == kThinkStart) {
                        in_think = true;
                    }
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
        engine.print_engram_stats();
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
    engine.print_engram_stats();
    if (settings.profile) engine.print_profile();
    return 0;
} catch (const std::exception& e) {
    std::cerr << "maya-qwen4-sycl: " << e.what() << '\n';
    return 1;
}
