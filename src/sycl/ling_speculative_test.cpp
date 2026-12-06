#include "ling_speculative.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace ling = maya::ling;
namespace xmx = maya::xmx;

namespace {
template <class T>
auto alloc(sycl::queue& queue, std::size_t count) {
    auto free = [&queue](T* data) {
        queue.wait();
        sycl::free(data, queue);
    };
    auto result = std::unique_ptr<T, decltype(free)>(sycl::malloc_device<T>(count, queue), free);
    if (!result) throw std::bad_alloc();
    return result;
}

// Synthetic draft, not a model loader. A one-hot cursor and a packed BF16
// projection provide deterministic proposals (including injected mistakes).
// This exercises the same XMX primitive a model-specific draft would use.
void fixture(const char* pack, std::vector<sycl::device> devices, bool kv_int4) {
    constexpr std::uint32_t prompt[] = {1, 2, 1, 2, 1};
    constexpr std::size_t steps = 13;
    constexpr std::uint32_t draft_eos = 156895;
    sycl::queue queue(devices.front());
    ling::Settings settings;
    settings.context = std::size(prompt) + steps;
    settings.sequences = 2;
    settings.dot = xmx::Dot::subbyte;
    settings.mixed_projections = true;
    settings.kv_int4 = kv_int4;
    settings.speculative = true;
    settings.hot_per_layer = 2;
    settings.hot_profile = std::filesystem::path(pack) / "hot.txt";
    ling::Engine engine(pack, std::move(devices), settings);
    auto logits = engine.prefill(0, prompt, true);
    try {
        const ling::Draft unused = [](auto, auto) -> std::vector<std::uint32_t> {
            throw std::runtime_error("draft should not be invoked for an already-prefilled sequence");
        };
        ling::speculative_greedy(engine, unused, 0, prompt, 1);
        throw std::runtime_error("speculative session accepted incomplete draft history");
    } catch (const std::invalid_argument&) {
        if (engine.position(0) != std::size(prompt)) throw std::runtime_error("invalid request advanced target");
    }
    std::vector<std::uint32_t> expected;
    for (std::size_t i = 0; i < steps; ++i) {
        const auto next = ling::greedy_token(logits);
        expected.push_back(next);
        logits = engine.decode(std::array{ling::DecodeItem{0, next}});
    }
    if (std::any_of(expected.begin(), expected.end(), [](auto t) { return t == 156892 || t == 156895; })) {
        throw std::runtime_error("stateful fixture unexpectedly generated EOS");
    }
    auto planned = expected;
    planned[0] = expected[0] == 2 ? 1 : 2; // first-token rejection: no rewind
    planned[3] = expected[3] == 2 ? 1 : 2; // middle rejection with an unused suffix
    planned[9] = draft_eos;              // rejected draft EOS is not target EOS
    std::vector<std::uint32_t> candidates = planned;
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(std::unique(candidates.begin(), candidates.end()), candidates.end());
    if (candidates.size() > xmx::tile_n) throw std::runtime_error("fixture exceeded one BF16 tile");
    std::vector<std::uint32_t> weights(xmx::bf16_word_count(candidates.size(), steps));
    const auto one = static_cast<std::uint32_t>(std::bit_cast<std::uint16_t>(xmx::Activation(1.0f)));
    for (std::size_t k = 0; k < steps; ++k) {
        const auto n = std::lower_bound(candidates.begin(), candidates.end(), planned[k]) - candidates.begin();
        weights[k / 2 * xmx::tile_n + n] |= one << (16 * (k % 2));
    }
    auto a = alloc<xmx::Activation>(queue, steps);
    auto w = alloc<std::uint32_t>(queue, weights.size());
    auto c = alloc<float>(queue, candidates.size());
    const auto ready = queue.memcpy(w.get(), weights.data(), weights.size() * sizeof(weights[0]));
    std::size_t projections = 0;
    const ling::Draft draft = [&](std::span<const std::uint32_t> history, std::size_t limit) {
        if (history.size() < std::size(prompt) ||
            !std::equal(std::begin(prompt), std::end(prompt), history.begin())) {
            throw std::runtime_error("draft received an incorrect prompt");
        }
        const auto suffix = history.subspan(std::size(prompt));
        if (suffix.size() > expected.size() || !std::equal(suffix.begin(), suffix.end(), expected.begin())) {
            throw std::runtime_error("draft received uncommitted history");
        }
        std::vector<std::uint32_t> proposals;
        for (std::size_t i = 0; i < limit; ++i) {
            const auto k = suffix.size() + i;
            if (k >= steps) throw std::runtime_error("draft asked to cross the context limit");
            std::array<xmx::Activation, steps> one_hot{};
            one_hot[k] = xmx::Activation(1.0f);
            const auto uploaded = queue.memcpy(a.get(), one_hot.data(), sizeof(one_hot));
            const auto projected = xmx::multiply_bf16(queue, 1, candidates.size(), steps,
                                                      a.get(), w.get(), c.get(), {ready, uploaded});
            std::vector<float> scores(candidates.size());
            queue.memcpy(scores.data(), c.get(), scores.size() * sizeof(float), projected).wait_and_throw();
            const auto best = std::max_element(scores.begin(), scores.end()) - scores.begin();
            if (scores[best] != 1.0f || candidates[best] != planned[k]) {
                throw std::runtime_error("unexpected native BF16 draft projection");
            }
            proposals.push_back(candidates[best]);
            ++projections;
        }
        return proposals;
    };
    const auto actual = ling::speculative_greedy(engine, draft, 1, prompt, steps);
    if (actual.tokens != expected || actual.accepted != 10 || actual.corrections != 3 ||
        actual.rollbacks != 2 || actual.proposed != 17 || projections != 19 ||
        engine.remaining(0) != 0 || engine.remaining(1) != 0) {
        throw std::runtime_error("speculative decode differs from isolated greedy or expected branch coverage");
    }
    double max_error = 0;
    if (actual.logits.size() != logits.size()) throw std::runtime_error("missing post-verification cursor");
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(actual.logits[i]) || !std::isfinite(logits[i])) {
            throw std::runtime_error("non-finite post-verification cursor");
        }
        max_error = std::max(max_error, std::abs(double(actual.logits[i]) - logits[i]));
    }
    if (max_error > 1e-5) throw std::runtime_error("post-verification target state differs from greedy");
    std::cout << "PASS BF16 draft / native subbyte target: " << steps << " greedy tokens matched; "
              << actual.accepted << '/' << actual.proposed << " accepted, " << actual.corrections
              << " corrected (" << actual.rollbacks << " rewinds), " << projections << " BF16 projections; "
              << (kv_int4 ? "int4" : "fp32") << " MLA cursor max_abs=" << max_error << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2 || argc > 3 || (argc == 3 && std::string_view(argv[2]) != "--int4-kv")) {
            throw std::invalid_argument("Usage: maya-ling-speculative-test STATEFUL_PACK [--int4-kv]");
        }
        auto gpus = ling::arc_devices();
        if (gpus.empty()) throw std::runtime_error("no Intel Arc GPU visible");
        fixture(argv[1], std::move(gpus), argc == 3);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
