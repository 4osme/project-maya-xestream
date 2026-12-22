#include "muse_engine.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr std::uint32_t kTokEom = 200007u;
constexpr std::array<std::uint32_t, 5> kSelfPrefix = {200022u, 140680u, 328u, 19669u, 200023u}; // <|start|>assistant to=self<|message|>
constexpr std::array<std::uint32_t, 6> kToUserSeq  = {200007u, 200022u, 140680u, 328u, 76976u, 200023u}; // <|eom|><|start|>assistant to=user<|message|>

std::vector<std::uint32_t> parse_csv_u32(const std::string& s) {
    std::vector<std::uint32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(static_cast<std::uint32_t>(std::stoul(tok)));
    }
    return out;
}

std::vector<std::size_t> parse_csv_size(const std::string& s) {
    std::vector<std::size_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(static_cast<std::size_t>(std::stoull(tok)));
    }
    return out;
}

std::uint32_t argmax_token(const std::vector<float>& logits) {
    return static_cast<std::uint32_t>(
        std::max_element(logits.begin(), logits.end()) - logits.begin());
}

std::uint32_t sample_token(const std::vector<float>& logits, float temp, int top_k, float top_p, std::mt19937& rng) {
    if (temp <= 0.0f) return argmax_token(logits);
    const std::size_t n = logits.size();
    std::vector<std::pair<float, std::uint32_t>> cand;
    cand.reserve(n);
    for (std::size_t i = 0; i < n; ++i) cand.emplace_back(logits[i] / temp, static_cast<std::uint32_t>(i));
    const std::size_t k = (top_k > 0 && static_cast<std::size_t>(top_k) < n) ? static_cast<std::size_t>(top_k) : n;
    std::partial_sort(cand.begin(), cand.begin() + k, cand.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    cand.resize(k);

    const float max_l = cand[0].first;
    std::vector<float> probs(k);
    float sum = 0.0f;
    for (std::size_t i = 0; i < k; ++i) {
        probs[i] = std::exp(cand[i].first - max_l);
        sum += probs[i];
    }
    for (float& p : probs) p /= sum;

    std::size_t cut = k;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        for (std::size_t i = 0; i < k; ++i) {
            cum += probs[i];
            if (cum >= top_p) { cut = i + 1; break; }
        }
    }
    std::discrete_distribution<std::size_t> dist(probs.begin(), probs.begin() + cut);
    return cand[dist(rng)].second;
}

double log_softmax_prob(const std::vector<float>& logits, std::uint32_t target) {
    const float max_l = *std::max_element(logits.begin(), logits.end());
    double sum_exp = 0.0;
    for (float v : logits) sum_exp += std::exp(static_cast<double>(v - max_l));
    return static_cast<double>(logits[target] - max_l) - std::log(sum_exp);
}

bool is_eos(std::uint32_t tok) {
    return tok == 200001u || tok == 200008u; // <|end_of_text|>, <|eot|>
}

bool ends_with_self_prefix(const std::vector<std::uint32_t>& toks) {
    if (toks.size() < kSelfPrefix.size()) return false;
    const std::size_t off = toks.size() - kSelfPrefix.size();
    for (std::size_t i = 0; i < kSelfPrefix.size(); ++i) {
        if (toks[off + i] != kSelfPrefix[i]) return false;
    }
    return true;
}

// Detect quantization-induced runaway thinking loops in `to=self`
bool detect_think_loop(const std::vector<std::uint32_t>& think_toks) {
    const std::size_t n = think_toks.size();
    // Check 12-token window repeated >= 3 times, or 6-token window repeated >= 4 times
    auto check_win = [&](std::size_t win, std::size_t min_reps) -> bool {
        if (n < win * min_reps) return false;
        const std::uint32_t* tail = think_toks.data() + (n - win);
        std::size_t reps = 1;
        for (std::size_t i = 0; i + win <= n - win; ++i) {
            if (std::equal(tail, tail + win, think_toks.data() + i)) {
                ++reps;
                if (reps >= min_reps) return true;
            }
        }
        return false;
    };
    return check_win(12, 3) || check_win(6, 4);
}

// Strata-style request-local n-gram lookup (3-gram / 4-gram suffix match -> draft continuation)
std::vector<std::uint32_t> ngram_lookup_draft(const std::vector<std::uint32_t>& all_toks, std::size_t max_draft) {
    const std::size_t n = all_toks.size();
    if (max_draft == 0 || n < 5) return {};
    // Search most recent occurrence of 4-gram, falling back to 3-gram
    for (std::size_t gram : {std::size_t{4}, std::size_t{3}}) {
        if (n <= gram + 1) continue;
        const std::uint32_t* pat = all_toks.data() + (n - gram);
        for (std::size_t pos = n - gram - 1; pos-- > 0;) {
            if (std::equal(pat, pat + gram, all_toks.data() + pos)) {
                std::vector<std::uint32_t> draft;
                const std::size_t avail = std::min(max_draft, n - (pos + gram));
                draft.reserve(avail);
                for (std::size_t k = 0; k < avail; ++k) {
                    const std::uint32_t t = all_toks[pos + gram + k];
                    if (is_eos(t) || t == kTokEom) break;
                    draft.push_back(t);
                }
                if (!draft.empty()) return draft;
            }
        }
    }
    return {};
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: maya-muse-sycl <pack_dir> [--tokens 1,2,3] [--max-tokens N]\n"
                  << "       [--context N] [--prefill-batch N] [--layers-per-gpu 32,20]\n"
                  << "       [--temp 0.0] [--top-k 64] [--top-p 0.95] [--seed 42]\n"
                  << "       [--max-think-tokens N] [--think-loop-guard]\n"
                  << "       [--engram-graft path.bin] [--engram-table engram_l1.q4_0]\n"
                  << "       [--engram-alpha 0.80] [--engram-tau 0.05] [--engram-shuffled]\n"
                  << "       [--moe-top-k 4] [--ngram-lookup N]\n"
                  << "       [--ppl] [--dump-logits path.bin] [--profile]\n";
        return 1;
    }

    std::filesystem::path pack_dir = argv[1];
    maya::muse::Settings settings;
    std::vector<std::uint32_t> tokens = {200000u}; // BOS default
    std::size_t max_tokens = 32;
    std::size_t max_think_tokens = 0; // 0 = unlimited
    bool think_loop_guard = false;
    std::size_t ngram_lookup = 0;     // 0 = off; >0 = draft len for lossless speculative verify
    float temp = 0.0f;
    int top_k = 64;
    float top_p = 0.95f;
    unsigned seed = 42;
    bool ppl_mode = false;
    std::string dump_logits;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + flag);
            return argv[++i];
        };
        if (a == "--tokens") tokens = parse_csv_u32(need("--tokens"));
        else if (a == "--max-tokens") max_tokens = std::stoull(need("--max-tokens"));
        else if (a == "--max-think-tokens") { max_think_tokens = std::stoull(need("--max-think-tokens")); think_loop_guard = true; }
        else if (a == "--think-loop-guard") think_loop_guard = true;
        else if (a == "--context") settings.context = std::stoull(need("--context"));
        else if (a == "--prefill-batch") settings.prefill_batch = std::stoull(need("--prefill-batch"));
        else if (a == "--layers-per-gpu") settings.layers_per_gpu = parse_csv_size(need("--layers-per-gpu"));
        else if (a == "--moe-top-k") settings.moe_top_k = std::stoull(need("--moe-top-k"));
        else if (a == "--ngram-lookup") ngram_lookup = std::stoull(need("--ngram-lookup"));
        else if (a == "--engram-graft") settings.engram.graft_path = need("--engram-graft");
        else if (a == "--engram-table") settings.engram.table_path = need("--engram-table");
        else if (a == "--engram-alpha") settings.engram.alpha0 = std::stof(need("--engram-alpha"));
        else if (a == "--engram-tau") settings.engram.tau = std::stof(need("--engram-tau"));
        else if (a == "--engram-shuffled") settings.engram.shuffled = true;
        else if (a == "--temp") temp = std::stof(need("--temp"));
        else if (a == "--top-k") top_k = std::stoi(need("--top-k"));
        else if (a == "--top-p") top_p = std::stof(need("--top-p"));
        else if (a == "--seed") seed = static_cast<unsigned>(std::stoul(need("--seed")));
        else if (a == "--ppl") ppl_mode = true;
        else if (a == "--dump-logits") dump_logits = need("--dump-logits");
        else if (a == "--dump-l1") settings.dump_l1_path = need("--dump-l1");
        else if (a == "--profile") settings.profile = true;
        else {
            std::cerr << "Unknown argument: " << a << "\n";
            return 1;
        }
    }

    auto devices = maya::muse::arc_devices();
    maya::muse::Engine engine(pack_dir, std::move(devices), settings);

    if (ppl_mode) {
        if (tokens.size() < 2) {
            std::cerr << "--ppl requires at least 2 tokens\n";
            return 1;
        }
        double nll = 0.0;
        std::size_t count = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i + 1 < tokens.size(); ++i) {
            auto logits = engine.decode(tokens[i]);
            nll -= log_softmax_prob(logits, tokens[i + 1]);
            ++count;
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double ppl = std::exp(nll / static_cast<double>(count));
        std::cout << std::fixed << std::setprecision(4)
                  << "PPL=" << ppl << " tokens=" << count
                  << " time=" << sec << "s (" << (count / sec) << " tok/s)\n";
        if (settings.profile) engine.print_profile();
        return 0;
    }

    const auto tp0 = std::chrono::steady_clock::now();
    auto logits = engine.prefill(tokens, true);
    const auto tp1 = std::chrono::steady_clock::now();
    const double prefill_sec = std::chrono::duration<double>(tp1 - tp0).count();

    if (!dump_logits.empty()) {
        std::ofstream out(dump_logits, std::ios::binary);
        out.write(reinterpret_cast<const char*>(logits.data()), logits.size() * sizeof(float));
        std::cerr << "[muse] Dumped " << logits.size() << " logits to " << dump_logits << "\n";
    }

    // Print top-5 next tokens from prefill
    {
        std::vector<std::uint32_t> idx(logits.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(),
                          [&](std::uint32_t a, std::uint32_t b) { return logits[a] > logits[b]; });
        std::cerr << "[muse] Prefill " << tokens.size() << " tok in "
                  << std::fixed << std::setprecision(3) << prefill_sec << "s ("
                  << (tokens.size() / std::max(prefill_sec, 1e-9)) << " tok/s) | top5:";
        for (int k = 0; k < 5; ++k) {
            std::cerr << " " << idx[k] << "(" << std::setprecision(2) << logits[idx[k]] << ")";
        }
        std::cerr << "\n";
    }

    std::mt19937 rng(seed);
    std::vector<std::uint32_t> all_toks = tokens;
    std::vector<std::uint32_t> generated;
    std::vector<std::uint32_t> think_toks;
    bool in_think = ends_with_self_prefix(tokens);
    bool forced_close = false;
    bool loop_triggered = false;
    std::size_t answer_toks = 0;
    std::size_t ngram_proposed = 0;
    std::size_t ngram_accepted = 0;

    auto apply_think_bias = [&](std::vector<float>& lg) {
        if (!in_think || max_think_tokens == 0) return;
        const std::size_t soft_start = (max_think_tokens * 85) / 100;
        if (think_toks.size() >= soft_start && think_toks.size() < max_think_tokens) {
            const float frac = static_cast<float>(think_toks.size() - soft_start) /
                               static_cast<float>(std::max<std::size_t>(1, max_think_tokens - soft_start));
            lg[kTokEom] += 2.0f + 8.0f * frac;
        }
    };

    auto push_token = [&](std::uint32_t t) {
        generated.push_back(t);
        all_toks.push_back(t);
        if (in_think) {
            if (t == kTokEom) {
                in_think = false;
            } else {
                think_toks.push_back(t);
            }
        } else {
            if (!is_eos(t)) ++answer_toks;
            if (ends_with_self_prefix(all_toks)) in_think = true;
        }
    };

    apply_think_bias(logits);
    std::uint32_t next_tok = sample_token(logits, temp, top_k, top_p, rng);
    push_token(next_tok);

    const auto td0 = std::chrono::steady_clock::now();
    while (generated.size() < max_tokens && !is_eos(next_tok)) {
        // Check thinking budget or runaway loop guard
        const bool hit_budget = in_think && max_think_tokens > 0 && think_toks.size() >= max_think_tokens;
        const bool hit_loop = in_think && think_loop_guard && detect_think_loop(think_toks);
        if (hit_budget || hit_loop) {
            if (hit_loop) loop_triggered = true;
            forced_close = true;
            // Feed the current last token + <|eom|><|start|>assistant to=user<|message|>
            std::vector<std::uint32_t> trans;
            trans.reserve(1 + kToUserSeq.size());
            trans.push_back(next_tok);
            for (auto tt : kToUserSeq) trans.push_back(tt);
            logits = engine.prefill(trans, true);
            for (auto tt : kToUserSeq) {
                generated.push_back(tt);
                all_toks.push_back(tt);
            }
            in_think = false;
            next_tok = sample_token(logits, temp, top_k, top_p, rng);
            push_token(next_tok);
            continue;
        }

        // Optional lossless Strata-style request-local n-gram speculative lookup (greedy mode)
        if (ngram_lookup > 0 && temp <= 0.0f && generated.size() + 2 < max_tokens) {
            const std::size_t rem_budget = (in_think && max_think_tokens > 0 && think_toks.size() < max_think_tokens)
                                               ? (max_think_tokens - think_toks.size())
                                               : max_tokens;
            const std::size_t cap_draft = std::min({ngram_lookup, max_tokens - generated.size() - 1, rem_budget});
            auto draft = ngram_lookup_draft(all_toks, cap_draft);
            if (!draft.empty()) {
                const std::size_t pos_before = engine.position();
                std::vector<std::uint32_t> batch;
                batch.reserve(1 + draft.size());
                batch.push_back(next_tok);
                for (auto d : draft) batch.push_back(d);

                auto all_lg = engine.forward_all_logits(batch);
                ngram_proposed += draft.size();

                std::size_t acc = 0;
                std::uint32_t bonus_tok = 0;
                for (std::size_t k = 0; k < draft.size(); ++k) {
                    apply_think_bias(all_lg[k]);
                    const std::uint32_t pred = argmax_token(all_lg[k]);
                    if (pred == draft[k]) {
                        push_token(pred);
                        ++acc;
                        ++ngram_accepted;
                    } else {
                        bonus_tok = pred;
                        break;
                    }
                }
                if (acc == draft.size()) {
                    apply_think_bias(all_lg[draft.size()]);
                    bonus_tok = argmax_token(all_lg[draft.size()]);
                }
                // Roll back unaccepted draft KV slots; keep [0 .. acc] (1 + acc tokens)
                engine.rollback(pos_before + 1 + acc);
                next_tok = bonus_tok;
                push_token(next_tok);
                continue;
            }
        }

        logits = engine.decode(next_tok);
        apply_think_bias(logits);
        next_tok = sample_token(logits, temp, top_k, top_p, rng);
        push_token(next_tok);
    }
    const auto td1 = std::chrono::steady_clock::now();
    const double decode_sec = std::chrono::duration<double>(td1 - td0).count();
    const std::size_t decode_toks = generated.size() > 1 ? (generated.size() - 1) : 0;

    std::cout << "GENERATED_IDS:";
    for (std::size_t i = 0; i < generated.size(); ++i) {
        std::cout << (i ? "," : "") << generated[i];
    }
    std::cout << "\n";
    if (decode_toks > 0) {
        std::cerr << "[muse] Decode " << decode_toks << " tok in "
                  << std::fixed << std::setprecision(3) << decode_sec << "s ("
                  << std::setprecision(2) << (decode_toks / std::max(decode_sec, 1e-9)) << " tok/s)"
                  << " | think=" << think_toks.size()
                  << " answer=" << answer_toks
                  << (forced_close ? " [forced_close]" : "")
                  << (loop_triggered ? " [loop_guard]" : "");
        if (ngram_proposed > 0) {
            std::cerr << " | ngram=" << ngram_accepted << "/" << ngram_proposed
                      << " (" << std::setprecision(1)
                      << (100.0 * static_cast<double>(ngram_accepted) / static_cast<double>(ngram_proposed)) << "%)";
        }
        std::cerr << "\n";
    }
    if (settings.profile) engine.print_profile();
    return 0;
}
