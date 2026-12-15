#include "qwen4_ops.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace q = maya::qwen4;
int main() try {
    sycl::queue queue(sycl::gpu_selector_v);
    std::vector<void*> allocations;
    auto alloc = [&]<class T>(std::size_t n) {
        auto* p = sycl::malloc_shared<T>(n, queue);
        if (!p) throw std::bad_alloc();
        allocations.push_back(p);
        return p;
    };
    std::uint32_t seed = 12345;
    auto rand = [&]() {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        return float(seed & 65535) / 32768.0f - 1.0f;
    };
    for (std::size_t tokens : {31, 128, 515, 1024}) {
        const std::size_t rows = tokens == 31 ? 16 : tokens == 515 ? 109 : tokens == 1024 ? 128 : 32;
        auto* query = alloc.operator()<float>(rows * q::qsa_q_gate_width);
        auto* blocks = alloc.operator()<std::uint32_t>(tokens / 4);
        auto* ref = alloc.operator()<float>(rows * q::qsa_q_width);
        auto* got = alloc.operator()<float>(rows * q::qsa_q_width);
        q::QsaCache cache;
        cache.k_i8 = alloc.operator()<std::int8_t>(tokens * 2 * 256);
        cache.v_i8 = alloc.operator()<std::int8_t>(tokens * 2 * 256);
        cache.k_scale = alloc.operator()<sycl::half>(tokens * 2);
        cache.v_scale = alloc.operator()<sycl::half>(tokens * 2);
        for (std::size_t i = 0; i < rows * q::qsa_q_gate_width; ++i) query[i] = rand();
        for (std::size_t i = 0; i < tokens * 2 * 256; ++i) {
            cache.k_i8[i] = std::int8_t(rand() * 120);
            cache.v_i8[i] = std::int8_t(rand() * 120);
        }
        for (std::size_t i = 0; i < tokens * 2; ++i) {
            cache.k_scale[i] = 0.005f + std::abs(rand()) * 0.011f;
            cache.v_scale[i] = 0.005f + std::abs(rand()) * 0.017f;
        }
        for (std::size_t i = 0; i < tokens / 4; ++i) blocks[i] = i;
        for (bool sparse : {false, true}) {
            const auto count = sparse ? tokens / 8 : tokens / 4;
            for (std::size_t i = 0; i < count; ++i) blocks[i] = sparse ? i * 2 : i;
            q::qsa_context_q8(queue, tokens, rows, query, cache, blocks, count,
                              ref, nullptr, {}, nullptr, nullptr, false).wait_and_throw();
            q::qsa_context_q8(queue, tokens, rows, query, cache, blocks, count,
                              got, nullptr, {}, nullptr, nullptr, true).wait_and_throw();
            double error2 = 0, ref2 = 0, maxerr = 0;
            for (std::size_t i = 0; i < rows * q::qsa_q_width; ++i) {
                if (!std::isfinite(got[i])) throw std::runtime_error("non-finite QSA");
                const double d = got[i] - ref[i];
                error2 += d * d; ref2 += double(ref[i]) * ref[i];
                maxerr = std::max(maxerr, std::abs(d));
            }
            const double rel = std::sqrt(error2 / ref2);
            std::cout << "QSA tokens=" << tokens << " sparse=" << sparse
                      << " rel_l2=" << rel << " max_abs=" << maxerr << std::endl;
            if (rel > 0.015 || maxerr > 0.015) throw std::runtime_error("QSA reference tolerance exceeded");
        }
    }
    // Direct exact top-512 reference oracle tests (512 boundary, odd sizes, ties, -0.0f, 1M = 262,144 blocks)
    {
        auto* scores = alloc.operator()<float>(262144);
        auto* sel = alloc.operator()<std::uint32_t>(q::qsa_max_blocks);
        auto* topk_buf = alloc.operator()<std::uint32_t>(q::QsaTopkScratch::total_u32());
        auto scratch = q::QsaTopkScratch::from_buffer(topk_buf);
        std::cout << "QSA topk scratch=" << q::QsaTopkScratch::total_bytes() << " B" << std::endl;

        auto verify_case = [&](const char* name, std::size_t num_blocks, std::size_t rows, auto fill_fn, bool bench) {
            std::vector<float> host_scores(num_blocks);
            for (std::size_t b = 0; b < num_blocks; ++b) {
                host_scores[b] = fill_fn(b);
                scores[b] = host_scores[b];
            }
            const std::size_t keep = std::min(num_blocks, q::qsa_max_blocks);
            std::vector<std::uint32_t> expected(keep);
            if (num_blocks <= q::qsa_max_blocks) {
                for (std::size_t i = 0; i < keep; ++i) expected[i] = static_cast<std::uint32_t>(i);
            } else {
                const std::size_t recent = std::min<std::size_t>(
                    q::qsa_max_blocks, (rows + q::qsa_block_tokens - 1) / q::qsa_block_tokens + 1);
                for (std::size_t r = 0; r < recent; ++r) {
                    expected[r] = static_cast<std::uint32_t>(num_blocks - recent + r);
                }
                const std::size_t avail = num_blocks - recent;
                std::vector<std::uint32_t> idx(avail);
                for (std::size_t b = 0; b < avail; ++b) idx[b] = static_cast<std::uint32_t>(b);
                auto cmp = [&](std::uint32_t a, std::uint32_t b) {
                    const float sa = host_scores[a];
                    const float sb = host_scores[b];
                    if (sa != sb) return sa > sb;
                    return a < b;
                };
                std::partial_sort(idx.begin(), idx.begin() + (q::qsa_max_blocks - recent), idx.end(), cmp);
                for (std::size_t k = recent; k < q::qsa_max_blocks; ++k) expected[k] = idx[k - recent];
            }

            const auto t0 = std::chrono::steady_clock::now();
            q::qsa_topk_blocks(queue, num_blocks, rows, scores, sel, scratch).wait_and_throw();
            const double ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            for (std::size_t i = 0; i < keep; ++i) {
                if (sel[i] != expected[i]) {
                    throw std::runtime_error(std::string("QSA topk mismatch in ") + name +
                                             " at pos=" + std::to_string(i) +
                                             " got=" + std::to_string(sel[i]) +
                                             " expected=" + std::to_string(expected[i]));
                }
            }
            if (bench) {
                const auto b0 = std::chrono::steady_clock::now();
                for (int r = 0; r < 5; ++r) {
                    q::qsa_topk_blocks(queue, num_blocks, rows, scores, sel, scratch).wait_and_throw();
                }
                const double avg_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - b0).count() / 5.0;
                std::cout << "QSA topk " << name << " blocks=" << num_blocks << " rows=" << rows
                          << " PASS (1st=" << ms << " ms, avg5=" << avg_ms << " ms)" << std::endl;
            } else {
                std::cout << "QSA topk " << name << " blocks=" << num_blocks << " rows=" << rows
                          << " PASS (" << ms << " ms)" << std::endl;
            }
        };

        verify_case("below_512", 511, 1, [&](std::size_t) { return rand(); }, false);
        verify_case("exact_512", 512, 1, [&](std::size_t) { return rand(); }, false);
        verify_case("above_512", 513, 1, [&](std::size_t) { return rand(); }, false);
        verify_case("odd_1027_r109", 1027, 109, [&](std::size_t) { return rand(); }, false);
        verify_case("all_ties_4099", 4099, 2, [&](std::size_t) { return 0.25f; }, false);
        verify_case("neg_zero_ties_4099", 4099, 1, [&](std::size_t b) {
            return (b % 3 == 0) ? -0.0f : (b % 3 == 1) ? 0.0f : -1.0f;
        }, false);
        verify_case("random_32K_8192", 8192, 1, [&](std::size_t) { return rand() * 10.0f; }, true);
        verify_case("all_ties_262144", 262144, 1, [&](std::size_t) { return 1.0f; }, false);
        verify_case("random_1M_262144", 262144, 1, [&](std::size_t) { return rand() * 10.0f; }, true);
        verify_case("random_1M_r512", 262144, 512, [&](std::size_t) { return rand() * 10.0f; }, true);

        // End-to-end rows=1 vs rows=2 sparse QSA equivalence above 2,048 tokens (MTP parity).
        constexpr std::size_t max_tok = 4100;
        constexpr std::size_t max_blk = max_tok / q::qsa_block_tokens + 1;
        q::QsaCache cache{
            alloc.operator()<std::int8_t>(max_tok * q::qsa_kv_width),
            alloc.operator()<sycl::half>(max_tok * q::qsa_kv_heads),
            alloc.operator()<std::int8_t>(max_tok * q::qsa_kv_width),
            alloc.operator()<sycl::half>(max_tok * q::qsa_kv_heads),
            alloc.operator()<std::int8_t>(max_blk * q::qsa_idx_dim),
            alloc.operator()<float>(max_blk),
            nullptr,
        };
        for (std::size_t i = 0; i < max_tok * q::qsa_kv_width; ++i) {
            cache.k_i8[i] = static_cast<std::int8_t>(std::lrint(rand() * 120.0f));
            cache.v_i8[i] = static_cast<std::int8_t>(std::lrint(rand() * 120.0f));
        }
        for (std::size_t i = 0; i < max_tok * q::qsa_kv_heads; ++i) {
            cache.k_scale[i] = 0.008f + 0.004f * std::abs(rand());
            cache.v_scale[i] = 0.008f + 0.004f * std::abs(rand());
        }
        for (std::size_t i = 0; i < max_blk * q::qsa_idx_dim; ++i) {
            cache.idx_k_i8[i] = static_cast<std::int8_t>(std::lrint(rand() * 120.0f));
        }
        for (std::size_t i = 0; i < max_blk; ++i) {
            cache.idx_k_scale[i] = 0.01f + 0.005f * std::abs(rand());
        }
        auto* q_gate = alloc.operator()<float>(2 * q::qsa_q_gate_width);
        auto* idx_qk = alloc.operator()<float>(2 * q::qsa_idx_qk_width);
        for (std::size_t i = 0; i < 2 * q::qsa_q_gate_width; ++i) q_gate[i] = rand();
        for (std::size_t i = 0; i < 2 * q::qsa_idx_qk_width; ++i) idx_qk[i] = rand();

        auto* scores2 = alloc.operator()<float>(4 * max_blk);
        auto* sel2 = alloc.operator()<std::uint32_t>(4 * q::qsa_max_blocks);
        auto* sel1_r0 = alloc.operator()<std::uint32_t>(q::qsa_max_blocks);
        auto* sel1_r1 = alloc.operator()<std::uint32_t>(q::qsa_max_blocks);
        auto* out2 = alloc.operator()<float>(2 * q::qsa_q_width);
        auto* out1 = alloc.operator()<float>(2 * q::qsa_q_width);
        auto* sp_out = alloc.operator()<float>(4 * q::qsa_q_heads * q::qsa_decode_splits * q::qsa_head_dim);
        auto* sp_ms = alloc.operator()<float>(4 * q::qsa_q_heads * q::qsa_decode_splits * 2);

        for (const std::size_t tok : {std::size_t{2052}, std::size_t{4096}, std::size_t{4098}}) {
            std::size_t cnt2 = 0, cnt0 = 0, cnt1 = 0;
            auto s2 = q::qsa_select_blocks_q8(queue, tok, 2, idx_qk, cache, scores2, sel2, &cnt2, {}, scratch);
            q::qsa_context_q8(queue, tok, 2, q_gate, cache, sel2, cnt2, out2, nullptr, {s2},
                              sp_out, sp_ms, true, q::qsa_max_blocks).wait_and_throw();

            auto s0 = q::qsa_select_blocks_q8(queue, tok - 1, 1, idx_qk, cache, scores2, sel1_r0, &cnt0, {}, scratch);
            q::qsa_context_q8(queue, tok - 1, 1, q_gate, cache, sel1_r0, cnt0, out1, nullptr, {s0},
                              sp_out, sp_ms, true, q::qsa_max_blocks).wait_and_throw();

            auto s1 = q::qsa_select_blocks_q8(queue, tok, 1, idx_qk + q::qsa_idx_qk_width, cache,
                                              scores2, sel1_r1, &cnt1, {}, scratch);
            q::qsa_context_q8(queue, tok, 1, q_gate + q::qsa_q_gate_width, cache, sel1_r1, cnt1,
                              out1 + q::qsa_q_width, nullptr, {s1},
                              sp_out, sp_ms, true, q::qsa_max_blocks).wait_and_throw();

            for (std::size_t i = 0; i < cnt0; ++i) {
                if (sel2[i] != sel1_r0[i]) {
                    throw std::runtime_error("QSA rows=2 vs rows=1 row0 block mismatch at tok=" + std::to_string(tok));
                }
            }
            for (std::size_t i = 0; i < cnt1; ++i) {
                if (sel2[q::qsa_max_blocks + i] != sel1_r1[i]) {
                    throw std::runtime_error("QSA rows=2 vs rows=1 row1 block mismatch at tok=" + std::to_string(tok));
                }
            }
            float max_abs = 0.0f;
            for (std::size_t i = 0; i < 2 * q::qsa_q_width; ++i) {
                max_abs = std::max(max_abs, std::abs(out2[i] - out1[i]));
            }
            std::cout << "QSA rows=2 vs rows=1 parity tok=" << tok
                      << " blocks=(" << cnt0 << "," << cnt1 << ") max_abs=" << max_abs << std::endl;
            if (max_abs > 0.0f) {
                throw std::runtime_error("QSA rows=2 vs rows=1 output mismatch at tok=" + std::to_string(tok));
            }
        }
    }

    queue.wait_and_throw();
    for (auto* p : allocations) sycl::free(p, queue);
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
