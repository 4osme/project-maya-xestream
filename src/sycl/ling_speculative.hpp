#pragma once

#include "ling_engine.hpp"

#include <functional>

namespace maya::ling {

// The draft must use the same token IDs as the target. Each call receives
// only committed history, including target corrections. A stateful draft
// must reconcile its own cache with this history before proposing again.
using Draft = std::function<std::vector<std::uint32_t>(std::span<const std::uint32_t> history,
                                                       std::size_t limit)>;

struct SpeculativeResult {
    std::vector<std::uint32_t> tokens;
    std::vector<float> logits; // target cursor for additional decoding
    std::size_t proposed = 0;
    std::size_t accepted = 0;
    std::size_t corrections = 0;
    std::size_t rollbacks = 0;
};

// Greedy verification, not sampling. Uses a fresh target sequence so the
// prompt is the draft's complete history. It must have space to consume
// both the prompt and up to `generate` new tokens.
SpeculativeResult speculative_greedy(Engine& engine, const Draft& draft, std::size_t sequence,
                                     std::span<const std::uint32_t> prompt, std::size_t generate,
                                     std::size_t width = max_speculative_tokens, bool stop_on_eos = true);

} // namespace maya::ling
