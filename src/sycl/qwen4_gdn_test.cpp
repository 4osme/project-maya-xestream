#include "qwen4_ops.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace q = maya::qwen4;

int main() try {
    sycl::queue queue(sycl::gpu_selector_v, sycl::property::queue::enable_profiling{});
    std::vector<void*> allocations;
    auto alloc = [&]<class T>(std::size_t n) {
        auto* p = sycl::malloc_shared<T>(n, queue);
        if (!p) throw std::bad_alloc();
        allocations.push_back(p);
        return p;
    };

    std::uint32_t seed = 54321;
    auto rand = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return float(seed & 65535) / 32768.0f - 1.0f;
    };

    constexpr std::size_t max_rows = 1024;
    constexpr std::size_t hist_sz = q::gdn_qkv_width * (q::gdn_conv_taps - 1);
    constexpr std::size_t state_sz = q::gdn_v_heads * q::gdn_head_dim * q::gdn_head_dim;

    auto* a_log = alloc.operator()<float>(q::gdn_v_heads);
    auto* dt_bias = alloc.operator()<float>(q::gdn_v_heads);
    auto* conv = alloc.operator()<float>(q::gdn_qkv_width * q::gdn_conv_taps);
    auto* norm = alloc.operator()<float>(q::gdn_head_dim);
    for (std::size_t i = 0; i < q::gdn_v_heads; ++i) {
        a_log[i] = -3.0f + 0.5f * rand();
        dt_bias[i] = -1.0f + 0.5f * rand();
    }
    for (std::size_t i = 0; i < q::gdn_qkv_width * q::gdn_conv_taps; ++i) conv[i] = 0.25f * rand();
    for (std::size_t i = 0; i < q::gdn_head_dim; ++i) norm[i] = 0.8f + 0.4f * std::abs(rand());

    auto* qkv0 = alloc.operator()<float>(max_rows * q::gdn_qkv_width);
    auto* z0 = alloc.operator()<float>(max_rows * q::gdn_v_width);
    auto* a0 = alloc.operator()<float>(max_rows * q::gdn_v_heads);
    auto* b0 = alloc.operator()<float>(max_rows * q::gdn_v_heads);
    auto* hist0 = alloc.operator()<float>(hist_sz);
    auto* state0 = alloc.operator()<float>(state_sz);

    auto* qkv_ref = alloc.operator()<float>(max_rows * q::gdn_qkv_width);
    auto* a_ref = alloc.operator()<float>(max_rows * q::gdn_v_heads);
    auto* b_ref = alloc.operator()<float>(max_rows * q::gdn_v_heads);
    auto* hist_ref = alloc.operator()<float>(hist_sz);
    auto* state_ref = alloc.operator()<float>(state_sz);
    auto* out_ref = alloc.operator()<float>(max_rows * q::gdn_v_width);

    auto* qkv_got = alloc.operator()<float>(max_rows * q::gdn_qkv_width);
    auto* a_got = alloc.operator()<float>(max_rows * q::gdn_v_heads);
    auto* b_got = alloc.operator()<float>(max_rows * q::gdn_v_heads);
    auto* hist_got = alloc.operator()<float>(hist_sz);
    auto* state_got = alloc.operator()<float>(state_sz);
    auto* out_got = alloc.operator()<float>(max_rows * q::gdn_v_width);

    const std::size_t max_chunks = q::GdnChunkScratch::chunks_for(max_rows);
    auto wy_scratch = q::GdnChunkScratch::from_buffers(
        alloc.operator()<maya::xmx::Activation>(max_chunks * q::GdnChunkScratch::bf_elems_per_chunk()),
        alloc.operator()<float>(max_chunks * q::gdn_v_heads),
        max_chunks);

    for (std::size_t i = 0; i < max_rows * q::gdn_qkv_width; ++i) qkv0[i] = 0.5f * rand();
    for (std::size_t i = 0; i < max_rows * q::gdn_v_width; ++i) z0[i] = rand();
    for (std::size_t i = 0; i < max_rows * q::gdn_v_heads; ++i) {
        a0[i] = rand();
        b0[i] = rand();
    }
    for (std::size_t i = 0; i < hist_sz; ++i) hist0[i] = 0.2f * rand();
    for (std::size_t i = 0; i < state_sz; ++i) state0[i] = 0.1f * rand();

    auto rel_l2 = [](const float* a, const float* b, std::size_t n) {
        double num = 0.0, den = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            num += d * d;
            den += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        return std::sqrt(num / std::max(den, 1e-12));
    };

    for (const std::size_t rows : {std::size_t{32}, std::size_t{109}, std::size_t{512}, std::size_t{1024}}) {
        std::memcpy(qkv_ref, qkv0, rows * q::gdn_qkv_width * sizeof(float));
        std::memcpy(a_ref, a0, rows * q::gdn_v_heads * sizeof(float));
        std::memcpy(b_ref, b0, rows * q::gdn_v_heads * sizeof(float));
        std::memcpy(hist_ref, hist0, hist_sz * sizeof(float));
        std::memcpy(state_ref, state0, state_sz * sizeof(float));

        std::memcpy(qkv_got, qkv0, rows * q::gdn_qkv_width * sizeof(float));
        std::memcpy(a_got, a0, rows * q::gdn_v_heads * sizeof(float));
        std::memcpy(b_got, b0, rows * q::gdn_v_heads * sizeof(float));
        std::memcpy(hist_got, hist0, hist_sz * sizeof(float));
        std::memcpy(state_got, state0, state_sz * sizeof(float));

        q::GdnArgs ref_args{qkv_ref, z0, a_ref, b_ref, a_log, dt_bias, conv, norm, hist_ref, state_ref, out_ref, nullptr};
        q::GdnArgs got_args{qkv_got, z0, a_got, b_got, a_log, dt_bias, conv, norm, hist_got, state_got, out_got, nullptr};

        q::gdn_chunk(queue, ref_args, rows, {}, nullptr, nullptr, {}, false).wait_and_throw();
        q::gdn_chunk(queue, got_args, rows, {}, nullptr, nullptr, wy_scratch, true).wait_and_throw();

        const double err_o = rel_l2(out_got, out_ref, rows * q::gdn_v_width);
        const double err_s = rel_l2(state_got, state_ref, state_sz);
        float hist_max = 0.0f;
        for (std::size_t i = 0; i < hist_sz; ++i) {
            hist_max = std::max(hist_max, std::abs(hist_got[i] - hist_ref[i]));
        }
        std::cout << "GDN WY XMX vs FP32 rows=" << rows
                  << " rel_O=" << err_o << " rel_S=" << err_s
                  << " hist_max=" << hist_max;
        if (err_o > 0.015 || err_s > 0.015 || hist_max > 0.0f) {
            std::cout << " FAIL" << std::endl;
            throw std::runtime_error("GDN WY XMX reference tolerance exceeded");
        }
        if (rows >= 512) {
            auto ev_ms = [](const q::Events& evs) -> double {
                double ms = 0.0;
                for (const auto& ev : evs) {
                    const auto st = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
                    const auto en = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
                    if (en >= st) ms += static_cast<double>(en - st) * 1e-6;
                }
                return ms;
            };
            double x_conv = 0, x_prep = 0, x_wy = 0, x_rec = 0, x_norm = 0;
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < 5; ++r) {
                q::GdnProfile gp;
                q::gdn_chunk(queue, got_args, rows, {}, nullptr, nullptr, wy_scratch, true, &gp).wait_and_throw();
                x_conv += ev_ms(gp.conv);
                x_prep += ev_ms(gp.prep);
                x_wy += ev_ms(gp.wy_prep);
                x_rec += ev_ms(gp.rec);
                x_norm += ev_ms(gp.norm);
            }
            const double xmx_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count() / 5.0;

            double f_conv = 0, f_prep = 0, f_rec = 0, f_norm = 0;
            const auto t1 = std::chrono::steady_clock::now();
            for (int r = 0; r < 5; ++r) {
                q::GdnProfile gp;
                q::gdn_chunk(queue, ref_args, rows, {}, nullptr, nullptr, {}, false, &gp).wait_and_throw();
                f_conv += ev_ms(gp.conv);
                f_prep += ev_ms(gp.prep);
                f_rec += ev_ms(gp.rec);
                f_norm += ev_ms(gp.norm);
            }
            const double fp32_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t1).count() / 5.0;
            std::cout << " | avg5 xmx=" << xmx_ms << " ms fp32=" << fp32_ms
                      << " ms (" << (fp32_ms / std::max(xmx_ms, 1e-6)) << "x)\n"
                      << "  [xmx  gpu ms] conv=" << x_conv / 5.0
                      << " prep=" << x_prep / 5.0
                      << " wy_prep=" << x_wy / 5.0
                      << " rec=" << x_rec / 5.0
                      << " norm=" << x_norm / 5.0
                      << " sum=" << (x_conv + x_prep + x_wy + x_rec + x_norm) / 5.0 << "\n"
                      << "  [fp32 gpu ms] conv=" << f_conv / 5.0
                      << " prep=" << f_prep / 5.0
                      << " rec=" << f_rec / 5.0
                      << " norm=" << f_norm / 5.0
                      << " sum=" << (f_conv + f_prep + f_rec + f_norm) / 5.0;
        }
        std::cout << " PASS" << std::endl;
    }

    queue.wait_and_throw();
    for (auto* p : allocations) sycl::free(p, queue);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
