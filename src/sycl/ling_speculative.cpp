#include "ling_speculative.hpp"

#include <algorithm>
#include <stdexcept>

namespace maya::ling {
namespace {
bool eos(std::uint32_t token) {
    return token == 156892 || token == 156895; // generation_config.eos_token_id
}
} // namespace

SpeculativeResult speculative_greedy(Engine& engine, const Draft& draft, std::size_t sequence,
                                     std::span<const std::uint32_t> prompt, std::size_t generate,
                                     std::size_t width, bool stop_on_eos) {
    if (!engine.speculative_enabled() || engine.position(sequence) != 0) {
        throw std::invalid_argument("speculative generation requires an enabled, fresh target sequence");
    }
    const auto remaining = engine.remaining(sequence);
    if (!draft || !width || width > max_speculative_tokens || prompt.empty() ||
        prompt.size() > remaining || generate > remaining - prompt.size()) {
        throw std::invalid_argument("invalid speculative draft, width or context");
    }
    SpeculativeResult result;
    std::vector<std::uint32_t> history(prompt.begin(), prompt.end());
    history.reserve(prompt.size() + generate);
    result.tokens.reserve(generate);
    result.logits = engine.prefill(sequence, prompt, true);
    while (result.tokens.size() < generate) {
        const auto expected = greedy_token(result.logits);
        const auto limit = std::min(width, generate - result.tokens.size());
        auto proposals = draft(history, limit);
        if (proposals.size() > limit ||
            std::any_of(proposals.begin(), proposals.end(), [](auto token) { return token >= vocab; })) {
            throw std::runtime_error("draft returned invalid speculative proposals");
        }
        if (proposals.empty()) {
            result.logits = engine.prefill(sequence, {&expected, 1}, true);
            result.tokens.push_back(expected);
            history.push_back(expected);
        } else {
            if (stop_on_eos) {
                const auto stop = std::find_if(proposals.begin(), proposals.end(), eos);
                if (stop != proposals.end()) proposals.erase(stop + 1, proposals.end());
            }
            result.proposed += proposals.size();
            auto verified = engine.verify_greedy(sequence, proposals, expected);
            result.accepted += verified.accepted;
            result.corrections += verified.committed.size() - verified.accepted;
            result.rollbacks += verified.rolled_back;
            result.tokens.insert(result.tokens.end(), verified.committed.begin(), verified.committed.end());
            history.insert(history.end(), verified.committed.begin(), verified.committed.end());
            result.logits = std::move(verified.logits);
        }
        if (stop_on_eos && eos(result.tokens.back())) break;
    }
    return result;
}
} // namespace maya::ling
