#include "ling_engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace ling = maya::ling;

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("Usage: maya-ling-prefill-test STATEFUL_PACK");
        const auto devices = ling::arc_devices();
        if (devices.empty()) throw std::runtime_error("no Intel Arc GPU visible");
        // One full wide chunk plus a tail that also spans more than one XMX row tile.
        std::array<std::uint32_t, ling::max_prefill_batch + 9> prompt{};
        for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = 1 + i % 2;
        const auto run = [&](std::size_t chunk, bool coalesce = false, bool pipeline = false, bool xmx_mla = false) {
            ling::Settings settings;
            settings.context = prompt.size() + 1;
            settings.prefill_batch = chunk;
            settings.dot = maya::xmx::Dot::subbyte;
            settings.mixed_projections = true;
            settings.profile_cold_dma = chunk == ling::max_prefill_batch;
            settings.kda_chunked = chunk == ling::max_prefill_batch;
            settings.coalesce_cold_dma = coalesce;
            settings.pipeline_cold_dma = pipeline;
            settings.profile_prefill = pipeline;
            settings.mla_batch_projections = pipeline;
            settings.mla_batch_context = pipeline;
            settings.mla_xmx = xmx_mla;
            settings.sequences = 2;
            settings.hot_per_layer = 2;
            settings.hot_profile = std::filesystem::path(argv[1]) / "hot.txt";
            ling::Engine engine(argv[1], devices, settings);
            auto run_prompt = [&] {
                // Offset the wide chunk so a query batch crosses position 256
                // and its early rows have fewer visible KV partitions.
                engine.prefill(std::span(prompt).first(3), false);
                return engine.prefill(std::span(prompt).subspan(3), true);
            };
            auto cursor = run_prompt();
            const auto before_decode = engine.counters();
            const auto& prefill = before_decode.prefill_by_gpu;
            const auto token = ling::greedy_token(cursor);
            auto after = engine.decode(std::array{ling::DecodeItem{0, token}});
            if (engine.position(0) != prompt.size() + 1) throw std::runtime_error("incorrect cursor position");
            const auto counters = engine.counters();
            if (pipeline) {
                std::size_t layer_chunks = 0;
                std::uint64_t kda = 0, mla = 0, dense = 0, moe = 0, router = 0;
                if (prefill.size() != devices.size() || counters.prefill_by_gpu.size() != prefill.size()) {
                    throw std::runtime_error("missing prefill profiling counters");
                }
                for (std::size_t d = 0; d < prefill.size(); ++d) {
                    const auto& t = prefill[d];
                    layer_chunks += t.layer_chunks; kda += t.kda_ns; mla += t.mla_ns;
                    dense += t.dense_ns; moe += t.moe_ns; router += t.router_gpu_ns;
                    if (counters.prefill_by_gpu[d].layer_chunks != t.layer_chunks) {
                        throw std::runtime_error("decode unexpectedly modified prefill profiling counters");
                    }
                }
                if (layer_chunks != 3 * ling::layers || !kda || !mla || !dense || !moe || !router) {
                    throw std::runtime_error("incorrect prefill profiling counters");
                }
                if (before_decode.mla_head_projections != 3 * 7 * 2 ||
                    counters.mla_head_projections - before_decode.mla_head_projections != 2 * 7) {
                    throw std::runtime_error("incorrect batched MLA projection counts");
                }
                if (before_decode.mla_context_submissions != 7 * (2 + ling::max_prefill_batch / 16) ||
                    counters.mla_context_submissions - before_decode.mla_context_submissions != 7) {
                    if (!xmx_mla) throw std::runtime_error("incorrect batched MLA context counts");
                }
                std::cout << "PASS batched MLA context crossed a causal partition boundary; decode not batched\n";
            }
            std::size_t sum = 0;
            for (const auto& gpu : counters.cold_by_gpu) {
                sum += gpu.bytes;
                if ((gpu.bytes != 0) != (gpu.copies != 0) ||
                    (gpu.active_ns != 0) != (settings.profile_cold_dma && gpu.copies != 0)) {
                    throw std::runtime_error("inconsistent per-GPU cold copy counters");
                }
            }
            if (!sum || sum != counters.cold_bytes || counters.cold_by_gpu.size() != devices.size()) {
                throw std::runtime_error("per-GPU cold copy bytes do not sum to the total");
            }
            if (pipeline) {
                engine.prefill(1, std::span(prompt).first(1), false);
                engine.reset_sequence(0);
                if (engine.position(0) || engine.position(1) != 1) {
                    throw std::runtime_error("reset changed another sequence cursor");
                }
                if (run_prompt() != cursor ||
                    engine.decode(std::array{ling::DecodeItem{0, token}}) != after) {
                    throw std::runtime_error("reused sequence differs from a fresh sequence");
                }
                std::cout << "PASS resident sequence reset: prompt and continuation reproduced exactly\n";
            }
            return std::pair{std::array{std::move(cursor), std::move(after)}, counters};
        };
        const auto [reference, base_stats] = run(4);
        const auto [wide, wide_stats] = run(ling::max_prefill_batch);
        const auto [merged, merged_stats] = run(ling::max_prefill_batch, true);
        const auto [pipelined, pipelined_stats] = run(ling::max_prefill_batch, true, true);
        const auto [xmx_res, xmx_stats] = run(ling::max_prefill_batch, true, true, true);
        (void)xmx_stats;
        double xmx_sum = 0, xmx_na = 0, xmx_nb = 0;
        for (std::size_t step = 0; step < reference.size(); ++step) {
            if (ling::greedy_token(reference[step]) != ling::greedy_token(xmx_res[step])) {
                throw std::runtime_error("XMX Flash-MLA changed greedy token");
            }
            for (std::size_t i = 0; i < ling::vocab; ++i) {
                const double a = reference[step][i], b = xmx_res[step][i];
                if (!std::isfinite(b)) throw std::runtime_error("non-finite XMX Flash-MLA logit");
                xmx_sum += a * b;
                xmx_na += a * a;
                xmx_nb += b * b;
            }
        }
        const double xmx_cos = xmx_sum / std::sqrt(xmx_na * xmx_nb);
        if (!(xmx_cos > 0.9999)) throw std::runtime_error("XMX Flash-MLA cosine too low");
        std::cout << "PASS XMX BF16 Flash-MLA parity: cosine=" << xmx_cos << '\n';
        double max_error = 0;
        for (std::size_t step = 0; step < wide.size(); ++step) {
            const auto& a = reference[step];
            const auto& b = wide[step];
            if (a.size() != ling::vocab || b.size() != a.size() ||
                ling::greedy_token(a) != ling::greedy_token(b)) {
                throw std::runtime_error("wide prefill changes the greedy cursor");
            }
            for (std::size_t i = 0; i < a.size(); ++i) {
                if (!std::isfinite(a[i]) || !std::isfinite(b[i])) throw std::runtime_error("non-finite logits");
                max_error = std::max(max_error, std::abs(double(a[i]) - b[i]));
            }
        }
        if (max_error > 1e-5) throw std::runtime_error("wide prefill changes logits");
        if (merged != wide) throw std::runtime_error("coalesced DMA changes logits");
        if (pipelined != merged) throw std::runtime_error("pipelined DMA changes logits");
        for (std::size_t d = 0; d < devices.size(); ++d) {
            const auto a = wide_stats.cold_by_gpu[d], b = merged_stats.cold_by_gpu[d];
            if (a.bytes != b.bytes || a.copies != 3 * b.copies) {
                throw std::runtime_error("coalesced DMA did not preserve bytes and merge copies");
            }
            const auto c = pipelined_stats.cold_by_gpu[d];
            if (b.bytes != c.bytes || b.copies != c.copies) {
                throw std::runtime_error("pipelined DMA changes expert transfers");
            }
        }
        std::cout << "PASS prefill chunks 4 and " << ling::max_prefill_batch
                  << ": prompt and continuation logits max_abs=" << max_error << '\n';
        std::cout << "PASS coalesced mixed-precision expert DMA: identical logits and bytes, one third of the copies\n";
        std::cout << "PASS two-bank mixed-precision expert DMA: identical logits, bytes and copies\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
