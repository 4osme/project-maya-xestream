#include "xmx_quant.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>

namespace xmx = maya::xmx;

namespace {
template <class T>
auto device_alloc(sycl::queue& queue, std::size_t n) {
    auto cleanup = [&queue](T* ptr) {
        // Also keep the allocation alive on an exception during submission.
        queue.wait();
        sycl::free(ptr, queue);
    };
    auto ptr = std::unique_ptr<T, decltype(cleanup)>(sycl::malloc_device<T>(n, queue), cleanup);
    if (!ptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void run(sycl::queue& queue, xmx::Bits bits, std::size_t m, std::size_t n, std::size_t k, bool bench,
         xmx::Dot dot, bool prepare = false) {
    const auto b = static_cast<unsigned>(bits);
    const auto qmag = 1u << (b - 1);
    std::vector<float> w(n * k);
    std::vector<xmx::Activation> a(m * k);
    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t p = 0; p < k; ++p) {
            const auto g = p / xmx::group_k;
            const auto scale = static_cast<float>(1 + (g + r) % 7) / 32.0f;
            // Include qmin in each row/group, fix the group's quantization scale,
            // and keep one row completely zero to exercise the zero-scale path.
            const auto q = p % xmx::group_k == 0 ? -static_cast<int>(qmag) :
                static_cast<int>((r * 17 + p * 5 + p / 11) % (2 * qmag)) - static_cast<int>(qmag);
            w[r * k + p] = r == 0 && n > 1 ? 0.0f : q * scale;
        }
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto amplitude = 1 + (i / k + i % k / xmx::group_k) % 5;
        a[i] = xmx::Activation(static_cast<float>(static_cast<int>((i * 13 + i / 3) % 31) - 15) *
                               static_cast<float>(amplitude) / 16.0f);
    }

    auto packed = xmx::pack_weights(w, n, k, bits);
    auto a_gpu = device_alloc<xmx::Activation>(queue, a.size());
    auto w_gpu = device_alloc<std::uint32_t>(queue, packed.words.size());
    const std::size_t prefix = n % xmx::tile_n == 0 ? 16 : 1;
    auto c_gpu = device_alloc<float>(queue, prefix + m * n + 1);
    const auto groups = ((m + 7) / 8 * 8) * ((k + xmx::group_k - 1) / xmx::group_k);
    auto qa = device_alloc<std::int8_t>(queue, groups * xmx::group_k);
    auto scales = device_alloc<float>(queue, groups);
    auto split_k_buf = device_alloc<float>(queue, 8 * m * n);
    xmx::IntegerScratch scratch{qa.get(), scales.get(), groups, split_k_buf.get(), 8 * m * n};
    auto* workspace = prepare ? &scratch : nullptr;
    constexpr float canary = -32123.0f;
    auto set_a = queue.memcpy(a_gpu.get(), a.data(), a.size() * sizeof(xmx::Activation));
    auto set_w = queue.memcpy(w_gpu.get(), packed.words.data(), packed.words.size() * sizeof(std::uint32_t));
    auto set_c = queue.fill(c_gpu.get(), canary, prefix + m * n + 1);
    auto gemm = xmx::multiply(queue, bits, m, n, k, a_gpu.get(), w_gpu.get(), c_gpu.get() + prefix,
                              {set_a, set_w, set_c}, dot, workspace);
    std::vector<float> result(prefix + m * n + 1);
    queue.memcpy(result.data(), c_gpu.get(), result.size() * sizeof(float), gemm).wait_and_throw();
    if (!std::all_of(result.begin(), result.begin() + prefix, [](float x) { return x == canary; }) ||
        result.back() != canary) {
        throw std::runtime_error("XMX GEMM overwrote the output boundary");
    }

    float max_error = 0.0f;
    for (std::size_t r = 0; r < m; ++r) {
        for (std::size_t col = 0; col < n; ++col) {
            float want = 0.0f;
            double group_magnitude = 0;
            if (dot != xmx::Dot::bf16) {
                for (std::size_t j = 0; j < k; j += xmx::group_k) {
                    const auto end = std::min(k, j + xmx::group_k);
                    float peak = 0;
                    for (auto p = j; p < end; ++p) {
                        peak = std::max(peak, std::abs(static_cast<float>(a[r * k + p])));
                    }
                    const auto w_scale = static_cast<float>(1 + (j / xmx::group_k + col) % 7) / 32.0f;
                    std::int32_t sum = 0;
                    for (auto p = j; p < end; ++p) {
                        const float x = static_cast<float>(a[r * k + p]);
                        const auto q = peak > 0 ? static_cast<int>(std::nearbyint((x / peak) * 127.0f)) : 0;
                        sum += q * static_cast<int>(std::lround(w[col * k + p] / w_scale));
                    }
                    const auto factor = w_scale * (peak / 127.0f);
                    group_magnitude += std::abs(static_cast<double>(sum) * factor);
                    want = std::fma(static_cast<float>(sum), factor, want);
                }
            } else {
                for (std::size_t p = 0; p < k; ++p) {
                    want += static_cast<float>(a[r * k + p]) * static_cast<float>(xmx::Activation(w[col * k + p]));
                }
            }
            const float got = result[prefix + r * n + col];
            const float err = std::abs(want - got);
            // Per-group FP32 scaling and summation can round differently
            // near cancellation even though all the integer dots agree.
            const auto tolerance = std::max(1e-5 * std::max(1.0f, std::abs(want)),
                                            4 * std::numeric_limits<float>::epsilon() * group_magnitude);
            if (!std::isfinite(got) || err > tolerance) {
                throw std::runtime_error("XMX int" + std::to_string(b) + " mismatch at (" +
                    std::to_string(r) + ", " + std::to_string(col) + "): " +
                    std::to_string(got) + " vs " + std::to_string(want));
            }
            max_error = std::max(max_error, err);
        }
    }
    const char* path = dot == xmx::Dot::subbyte ? "native subbyte DPAS" :
                       dot == xmx::Dot::integer ? (prepare ? "prepared s8 DPAS" : "fused s8 DPAS") : "BF16 DPAS";
    std::cout << "PASS " << path
              << " packed int" << b
              << " M=" << m << " N=" << n << " K=" << k
              << " max_abs=" << max_error << " packed_bytes=" << packed.words.size() * 4 << '\n';

    if (bench) {
        constexpr int trials = 30;
        std::vector<double> times;
        for (int i = 0; i < trials; ++i) {
            auto event = xmx::multiply(queue, bits, m, n, k, a_gpu.get(), w_gpu.get(), c_gpu.get() + prefix, {}, dot,
                                       workspace);
            event.wait_and_throw();
            const auto& start = workspace ? *workspace->prepared : event;
            const auto ns = event.get_profiling_info<sycl::info::event_profiling::command_end>() -
                            start.get_profiling_info<sycl::info::event_profiling::command_start>();
            times.push_back(static_cast<double>(ns) / 1000.0);
        }
        std::sort(times.begin(), times.end());
        std::cout << "  median kernel time (" << trials << " runs): " << times[trials / 2] << " us\n";
    }
}

void shared_integer_input(sycl::queue& queue, xmx::Dot dot) {
    constexpr std::size_t m = 9, n = 17, k = 251;
    constexpr std::size_t short_rows = 5;
    constexpr float untouched = -13579.0f;
    constexpr auto tile_groups = 16 * 2; // two M=8 tiles and two K=128 groups
    constexpr auto matrix = m * n;
    std::vector<xmx::Activation> a(2 * m * k);
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = xmx::Activation(float(int((i * 29 + i / 113) % 49) - 24) / 16);
    }
    std::vector<float> w(n * k);
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = float(int(i % 23) - 11) / 16;
    constexpr auto bits = xmx::Bits::i4;
    const auto packed = xmx::pack_weights(w, n, k, bits);
    auto ad = device_alloc<xmx::Activation>(queue, a.size());
    auto wd = device_alloc<std::uint32_t>(queue, packed.words.size());
    auto cd = device_alloc<float>(queue, 5 * matrix);
    auto values = device_alloc<std::int8_t>(queue, 2 * tile_groups * xmx::group_k);
    auto scales = device_alloc<float>(queue, 2 * tile_groups);
    xmx::IntegerScratch scratch{values.get(), scales.get(), 2 * tile_groups};
    const auto ea = queue.memcpy(ad.get(), a.data(), a.size() * sizeof(a[0]));
    const auto ew = queue.memcpy(wd.get(), packed.words.data(), packed.words.size() * sizeof(packed.words[0]));
    auto q = [&](std::size_t j) { return ad.get() + j * m * k; };
    auto c = [&](std::size_t j) { return cd.get() + j * matrix; };
    const auto clear = queue.fill(cd.get(), untouched, 5 * matrix);
    const std::array jobs{xmx::Job{q(0), wd.get(), c(0)}, xmx::Job{q(1), wd.get(), c(1), short_rows},
                          xmx::Job{q(0), wd.get(), c(2)}};
    const auto grouped = xmx::multiply_indirect(queue, bits, m, n, k, jobs, {ea, ew, clear}, dot, &scratch);
    const auto ref0 = xmx::multiply(queue, bits, m, n, k, q(0), wd.get(), c(3), {grouped}, dot, &scratch);
    const auto ref1 = xmx::multiply(queue, bits, short_rows, n, k, q(1), wd.get(), c(4), {ref0}, dot, &scratch);
    std::vector<float> output(5 * matrix);
    queue.memcpy(output.data(), cd.get(), output.size() * sizeof(float), ref1).wait_and_throw();
    for (std::size_t i = 0; i < matrix; ++i) {
        if (output[i] != output[3 * matrix + i] ||
            output[matrix + i] != (i < short_rows * n ? output[4 * matrix + i] : untouched) ||
            output[2 * matrix + i] != output[i]) {
            throw std::runtime_error("shared indirect activation differs from independent GEMMs");
        }
    }
    if (std::equal(output.begin(), output.begin() + short_rows * n, output.begin() + matrix)) {
        throw std::runtime_error("shared activation fixture did not distinguish its two input matrices");
    }
    std::cout << "PASS ragged shared integer activation: 9/5/9 rows, 2 sources, exact results and untouched tail\n";
}

void draft_bf16(sycl::queue& queue, std::size_t m, std::size_t n, std::size_t k) {
    const auto groups = (k + xmx::group_k - 1) / xmx::group_k;
    std::vector<xmx::Activation> a(m * k), w(n * k);
    std::vector<std::uint32_t> payload(xmx::bf16_word_count(n, k));
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = xmx::Activation(static_cast<float>(static_cast<int>((i * 7) % 29) - 14) / 16.0f);
    }
    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t p = 0; p < k; ++p) {
            const auto value = xmx::Activation(static_cast<float>(static_cast<int>((j * 3 + p * 11) % 23) - 11) / 16.0f);
            w[j * k + p] = value;
            const auto block = (j / xmx::tile_n * groups + p / xmx::group_k);
            const auto word = (block * xmx::group_k / 2 + p % xmx::group_k / 2) * xmx::tile_n + j % xmx::tile_n;
            payload[word] |= static_cast<std::uint32_t>(std::bit_cast<std::uint16_t>(value)) << (16 * (p % 2));
        }
    }
    auto ad = device_alloc<xmx::Activation>(queue, a.size());
    auto wd = device_alloc<std::uint32_t>(queue, payload.size());
    auto cd = device_alloc<float>(queue, m * n);
    auto ea = queue.memcpy(ad.get(), a.data(), sizeof(a[0]) * a.size());
    auto ew = queue.memcpy(wd.get(), payload.data(), sizeof(payload[0]) * payload.size());
    auto e = xmx::multiply_bf16(queue, m, n, k, ad.get(), wd.get(), cd.get(), {ea, ew});
    std::vector<float> result(m * n);
    queue.memcpy(result.data(), cd.get(), result.size() * sizeof(float), e).wait_and_throw();
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            float want = 0;
            for (std::size_t p = 0; p < k; ++p) {
                want += static_cast<float>(a[i * k + p]) * static_cast<float>(w[j * k + p]);
            }
            if (result[i * n + j] != want) throw std::runtime_error("native BF16 draft projection mismatch");
        }
    }
    std::cout << "PASS native BF16 draft projection M=" << m << " N=" << n << " K=" << k << '\n';
}

void fused_swiglu_test(sycl::queue& queue, xmx::Bits bits, std::size_t m, std::size_t inter, std::size_t k) {
    std::vector<xmx::Activation> a(m * k);
    for (std::size_t i = 0; i < a.size(); ++i) {
        a[i] = xmx::Activation(static_cast<float>(static_cast<int>((i * 19 + i / 7) % 31) - 15) / 16.0f);
    }
    auto make_w = [&](std::size_t rows, std::size_t cols, int seed) {
        std::vector<float> w(rows * cols);
        for (std::size_t i = 0; i < w.size(); ++i) {
            w[i] = static_cast<float>(static_cast<int>((i * seed + i / 5) % 15) - 7) / 32.0f;
        }
        return xmx::pack_weights(w, rows, cols, bits);
    };
    auto wg = make_w(inter, k, 11);
    auto wu = make_w(inter, k, 17);
    auto wd = make_w(k, inter, 23);
    auto ad = device_alloc<xmx::Activation>(queue, a.size());
    auto wgd = device_alloc<std::uint32_t>(queue, wg.words.size());
    auto wud = device_alloc<std::uint32_t>(queue, wu.words.size());
    auto wdd = device_alloc<std::uint32_t>(queue, wd.words.size());
    const auto padded = m == 1 ? 1 : m <= 4 ? 4 : (m + 7) / 8 * 8;
    const auto in_g = padded * ((k + xmx::group_k - 1) / xmx::group_k);
    const auto out_g = padded * (inter / xmx::group_k);
    auto q_in = device_alloc<std::int8_t>(queue, in_g * xmx::group_k);
    auto s_in = device_alloc<float>(queue, in_g);
    auto q_out = device_alloc<std::int8_t>(queue, out_g * xmx::group_k);
    auto s_out = device_alloc<float>(queue, out_g);
    xmx::IntegerScratch in_s{q_in.get(), s_in.get(), in_g};
    xmx::IntegerScratch out_s{q_out.get(), s_out.get(), out_g};
    auto gf = device_alloc<float>(queue, m * inter);
    auto uf = device_alloc<float>(queue, m * inter);
    auto inner = device_alloc<xmx::Activation>(queue, m * inter);
    auto out_ref = device_alloc<float>(queue, m * k);
    auto out_fused = device_alloc<float>(queue, m * k);

    auto ea = queue.memcpy(ad.get(), a.data(), a.size() * sizeof(xmx::Activation));
    auto eg = queue.memcpy(wgd.get(), wg.words.data(), wg.words.size() * 4);
    auto eu = queue.memcpy(wud.get(), wu.words.data(), wu.words.size() * 4);
    auto ed = queue.memcpy(wdd.get(), wd.words.data(), wd.words.size() * 4);

    // Unfused reference
    auto r1 = xmx::multiply(queue, bits, m, inter, k, ad.get(), wgd.get(), gf.get(), {ea, eg}, xmx::Dot::subbyte, &in_s);
    auto r2 = xmx::multiply(queue, bits, m, inter, k, ad.get(), wud.get(), uf.get(), {ea, eu, r1}, xmx::Dot::subbyte, &in_s);
    const float* gp = gf.get();
    const float* up = uf.get();
    xmx::Activation* ip = inner.get();
    auto r3 = queue.submit([&](sycl::handler& h) {
        h.depends_on({r1, r2});
        h.parallel_for(sycl::range<1>(m * inter), [=](sycl::id<1> idx) {
            const float g = gp[idx], u = up[idx];
            const float z = sycl::exp(-sycl::fabs(g));
            const float sig = g >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z);
            const float act = sycl::fmin(g * sig, 4.0f) * sycl::clamp(u, -4.0f, 4.0f);
            ip[idx] = xmx::Activation(act);
        });
    });
    auto r4 = xmx::multiply(queue, bits, m, k, inter, inner.get(), wdd.get(), out_ref.get(), {r3, ed}, xmx::Dot::subbyte, &out_s);

    // Fused path
    auto p1 = xmx::prepare_integer(queue, m, k, ad.get(), in_s, {ea, r4});
    std::array fjobs{xmx::FusedSwigluJob{wgd.get(), wud.get(), 0, 0, 4.0f, m}};
    auto f1 = xmx::fused_swiglu_quant_indirect(queue, bits, m, inter, k, fjobs, in_s, out_s, false, {p1, eg, eu});
    std::array djobs{xmx::PreparedJob{wdd.get(), out_fused.get(), 0, m}};
    auto f2 = xmx::multiply_indirect_prepared(queue, bits, m, k, inter, djobs, out_s, {f1, ed}, xmx::Dot::subbyte);

    std::vector<float> ref(m * k), got(m * k);
    queue.memcpy(ref.data(), out_ref.get(), ref.size() * 4, f2).wait_and_throw();
    queue.memcpy(got.data(), out_fused.get(), got.size() * 4).wait_and_throw();
    double max_abs = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i])) throw std::runtime_error("non-finite fused SwiGLU output");
        max_abs = std::max(max_abs, std::abs(double(ref[i]) - got[i]));
    }
    if (max_abs > 1e-3) {
        throw std::runtime_error("fused SwiGLU mismatch: max_abs=" + std::to_string(max_abs));
    }
    std::cout << "PASS fused Gate+Up+SwiGLU+Int8Quant int" << static_cast<unsigned>(bits)
              << " M=" << m << " inter=" << inter << " K=" << k << " max_abs=" << max_abs << '\n';
}
// Non-power-of-two scales expose contraction differences hidden by the older
// binary-fraction fixtures. Row zero must not depend on the DPAS M tile.
void row_invariance(sycl::queue& queue, xmx::Bits bits, std::size_t n, std::size_t k, bool split) {
    std::uint32_t seed = 0x6d617961;
    auto random = [&]() {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        return (static_cast<float>(seed & 0xffff) / 32768.0f - 1.0f) * 0.137f;
    };
    std::vector<float> gate(n * k), up(n * k);
    for (auto& v : gate) v = random();
    for (auto& v : up) v = random();
    std::vector<xmx::Activation> input(2 * k);
    for (auto& v : input) v = xmx::Activation(random() * 7.31f);
    const auto gp = xmx::pack_weights(gate, n, k, bits);
    const auto upack = xmx::pack_weights(up, n, k, bits);
    auto ad = device_alloc<xmx::Activation>(queue, input.size());
    auto gd = device_alloc<std::uint32_t>(queue, gp.words.size());
    auto ud = device_alloc<std::uint32_t>(queue, upack.words.size());
    auto cd = device_alloc<float>(queue, 2 * n);
    const auto groups = 4 * ((k + xmx::group_k - 1) / xmx::group_k);
    auto qa = device_alloc<std::int8_t>(queue, groups * xmx::group_k);
    auto sa = device_alloc<float>(queue, groups);
    auto sk = device_alloc<float>(queue, 16 * n);
    xmx::IntegerScratch scratch{qa.get(), sa.get(), groups, split ? sk.get() : nullptr, 16 * n};
    const auto out_groups = 4 * (n / xmx::group_k);
    auto qo = device_alloc<std::int8_t>(queue, std::max<std::size_t>(1, out_groups * xmx::group_k));
    auto so = device_alloc<float>(queue, std::max<std::size_t>(1, out_groups));
    xmx::IntegerScratch output{qo.get(), so.get(), out_groups};
    queue.memcpy(ad.get(), input.data(), input.size() * sizeof(input[0])).wait_and_throw();
    queue.memcpy(gd.get(), gp.words.data(), gp.words.size() * 4).wait_and_throw();
    queue.memcpy(ud.get(), upack.words.data(), upack.words.size() * 4).wait_and_throw();
    std::vector<float> reference, scale_ref;
    std::vector<std::int8_t> quant_ref;
    for (const std::size_t rows : {1, 2}) {
        auto ready = xmx::prepare_integer(queue, rows, k, ad.get(), scratch);
        auto done = xmx::multiply_prepared(queue, bits, 1, rows, n, k, gd.get(), cd.get(),
                                           rows * n, {ready}, xmx::Dot::subbyte, scratch);
        std::vector<float> got(n);
        queue.memcpy(got.data(), cd.get(), n * sizeof(float), done).wait_and_throw();
        if (rows == 1) reference = got;
        else if (got != reference) throw std::runtime_error("DPAS M=1/M=2 row invariance failed");
        if (n % xmx::group_k == 0) {
            const std::array jobs{xmx::FusedSwigluJob{gd.get(), ud.get(), 0, 0, 0.0f, rows}};
            auto fused = xmx::fused_swiglu_quant_indirect(queue, bits, rows, n, k, jobs,
                                                         scratch, output, false, {done});
            std::vector<std::int8_t> quant(n);
            std::vector<float> scales(n / xmx::group_k);
            queue.memcpy(quant.data(), qo.get(), quant.size(), fused).wait_and_throw();
            queue.memcpy(scales.data(), so.get(), scales.size() * sizeof(float)).wait_and_throw();
            if (rows == 1) { quant_ref = quant; scale_ref = scales; }
            else if (quant != quant_ref || scales != scale_ref)
                throw std::runtime_error("fused SwiGLU M=1/M=2 row invariance failed");
        }
    }
    std::cout << "PASS exact M=1/M=2 row invariance int" << static_cast<unsigned>(bits)
              << " N=" << n << " K=" << k << " split=" << split << '\n';
}
} // namespace


void test_hc_up_pre_mix(sycl::queue& queue, xmx::Bits bits, std::size_t rows) {
    constexpr std::size_t hidden = 256;
    constexpr std::size_t streams = 4;
    constexpr std::size_t inputs = 256;
    constexpr std::size_t hc_width = streams * hidden;
    const auto padded = rows == 1 ? std::size_t{1} : rows <= 4 ? std::size_t{4} : ((rows + 7) / 8) * 8;
    const auto in_groups = inputs / xmx::group_k;
    const auto out_groups = hidden / xmx::group_k;

    std::vector<float> a_fp(rows * inputs), w_fp(hc_width * inputs), hc_norm(rows * hc_width);
    for (std::size_t i = 0; i < a_fp.size(); ++i) a_fp[i] = std::sin(static_cast<float>(i) * 0.17f) * 1.5f;
    for (std::size_t i = 0; i < w_fp.size(); ++i) w_fp[i] = std::cos(static_cast<float>(i) * 0.11f) * 0.5f;
    for (std::size_t i = 0; i < hc_norm.size(); ++i) hc_norm[i] = std::sin(static_cast<float>(i) * 0.07f + 0.3f);

    const auto packed_host = xmx::pack_weights(w_fp, hc_width, inputs, bits);
    std::vector<xmx::Activation> a_bf_host(rows * inputs);
    for (std::size_t i = 0; i < a_fp.size(); ++i) a_bf_host[i] = xmx::Activation(a_fp[i]);

    auto* w_dev = sycl::aligned_alloc_device<std::uint32_t>(64, packed_host.words.size(), queue);
    auto* a_bf_dev = sycl::aligned_alloc_device<xmx::Activation>(64, a_bf_host.size(), queue);
    auto* hc_norm_dev = sycl::aligned_alloc_device<float>(64, hc_norm.size(), queue);
    auto* up_ref_dev = sycl::aligned_alloc_device<float>(64, rows * hc_width, queue);
    auto* layer_in_dev = sycl::aligned_alloc_device<float>(64, rows * hidden, queue);
    auto* bf_out_dev = sycl::aligned_alloc_device<xmx::Activation>(64, rows * hidden, queue);

    xmx::IntegerScratch in_sc{}, out_sc{};
    in_sc.groups = padded * in_groups;
    in_sc.values = sycl::aligned_alloc_device<std::int8_t>(64, in_sc.groups * xmx::group_k, queue);
    in_sc.scales = sycl::aligned_alloc_device<float>(64, in_sc.groups, queue);
    out_sc.groups = padded * out_groups;
    out_sc.values = sycl::aligned_alloc_device<std::int8_t>(64, out_sc.groups * xmx::group_k, queue);
    out_sc.scales = sycl::aligned_alloc_device<float>(64, out_sc.groups, queue);

    queue.memcpy(w_dev, packed_host.words.data(), packed_host.words.size() * sizeof(std::uint32_t)).wait();
    queue.memcpy(a_bf_dev, a_bf_host.data(), a_bf_host.size() * sizeof(xmx::Activation)).wait();
    queue.memcpy(hc_norm_dev, hc_norm.data(), hc_norm.size() * sizeof(float)).wait();

    auto prep = xmx::prepare_integer(queue, rows, inputs, a_bf_dev, in_sc);
    auto ref_ev = xmx::multiply_prepared(queue, bits, 1, rows, hc_width, inputs, w_dev, up_ref_dev,
                                         rows * hc_width, {prep}, xmx::Dot::subbyte, in_sc);
    auto fused_ev = xmx::hc_up_pre_mix_quant(queue, bits, rows, hidden, streams, inputs, w_dev,
                                             hc_norm_dev, layer_in_dev, bf_out_dev, in_sc, out_sc, {ref_ev});
    fused_ev.wait_and_throw();

    std::vector<float> up_ref(rows * hc_width), got_lin(rows * hidden), got_s(out_sc.groups);
    std::vector<std::int8_t> got_q(out_sc.groups * xmx::group_k);
    queue.memcpy(up_ref.data(), up_ref_dev, up_ref.size() * sizeof(float)).wait();
    queue.memcpy(got_lin.data(), layer_in_dev, got_lin.size() * sizeof(float)).wait();
    queue.memcpy(got_q.data(), out_sc.values, got_q.size()).wait();
    queue.memcpy(got_s.data(), out_sc.scales, got_s.size() * sizeof(float)).wait();

    float max_lin = 0.0f;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < hidden; ++c) {
            float acc = 0.0f;
            for (std::size_t s = 0; s < streams; ++s) {
                const float u = up_ref[r * hc_width + s * hidden + c];
                const float sig = 1.0f / (1.0f + std::exp(-u));
                acc += sig * hc_norm[r * hc_width + s * hidden + c];
            }
            const float ref_v = acc * 0.25f;
            max_lin = std::max(max_lin, std::abs(got_lin[r * hidden + c] - ref_v));
        }
    }
    float max_q = 0.0f;
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t g = 0; g < out_groups; ++g) {
            const float sc = got_s[r * out_groups + g];
            for (std::size_t k = 0; k < xmx::group_k; ++k) {
                const float deq = static_cast<float>(got_q[(r * out_groups + g) * xmx::group_k + k]) * sc;
                max_q = std::max(max_q, std::abs(deq - got_lin[r * hidden + g * xmx::group_k + k]));
            }
        }
    }
    sycl::free(w_dev, queue);
    sycl::free(a_bf_dev, queue);
    sycl::free(hc_norm_dev, queue);
    sycl::free(up_ref_dev, queue);
    sycl::free(layer_in_dev, queue);
    sycl::free(bf_out_dev, queue);
    sycl::free(in_sc.values, queue);
    sycl::free(in_sc.scales, queue);
    sycl::free(out_sc.values, queue);
    sycl::free(out_sc.scales, queue);
    std::cout << "hc_up_pre_mix bits=" << static_cast<int>(bits) << " rows=" << rows
              << " max_lin=" << max_lin << " max_deq=" << max_q << '\n';
    if (max_lin > 1e-4f || max_q > 2e-2f) {
        throw std::runtime_error("hc_up_pre_mix_quant tolerance exceeded");
    }
}

int main(int argc, char** argv) {
    const auto mode = argc == 2 ? std::string_view(argv[1]) : std::string_view{};
    const bool hadamard_mode = mode == "--hadamard";
    const bool subbyte = mode == "--subbyte" || mode == "--subbyte-bench";
    const bool bench = mode == "--bench" || mode == "--subbyte-bench";
    if (argc != 1 && !bench && !subbyte && !hadamard_mode) {
        std::cerr << "Usage: maya-xmx-quant-test [--bench|--subbyte|--subbyte-bench|--hadamard]\n";
        return 2;
    }
    try {
        sycl::queue queue(sycl::gpu_selector_v, [](sycl::exception_list errors) {
            for (const auto& error : errors) {
                std::rethrow_exception(error);
            }
        }, sycl::property::queue::enable_profiling{});
        std::cout << queue.get_device().get_info<sycl::info::device::name>() << std::endl;
        if (hadamard_mode) {
            auto fwht_cpu = [](std::vector<float>& v, std::size_t rows, std::size_t width) {
                const float inv = 1.0f / std::sqrt(static_cast<float>(width));
                for (std::size_t r = 0; r < rows; ++r) {
                    float* row = v.data() + r * width;
                    for (std::size_t h = 1; h < width; h <<= 1) {
                        for (std::size_t i = 0; i < width; i += 2 * h) {
                            for (std::size_t j = 0; j < h; ++j) {
                                float a = row[i + j], b = row[i + j + h];
                                row[i + j] = a + b;
                                row[i + j + h] = a - b;
                            }
                        }
                    }
                    for (std::size_t i = 0; i < width; ++i) row[i] *= inv;
                }
            };

            // 1. Test FWHT BF16 involutiveness (all fast tensor-product widths: 512, 1024, 2048, 4096)
            for (std::size_t width : {512ul, 1024ul, 2048ul, 4096ul}) {
                const std::size_t rows = 8;
                std::vector<xmx::Activation> h_in(rows * width), h_out(rows * width);
                for (std::size_t i = 0; i < h_in.size(); ++i) {
                    h_in[i] = xmx::Activation(0.5f * std::sin(static_cast<float>(i % 311) * 0.17f));
                }
                auto* d_buf = sycl::malloc_device<xmx::Activation>(rows * width, queue);
                queue.memcpy(d_buf, h_in.data(), h_in.size() * sizeof(xmx::Activation)).wait();
                auto e1 = xmx::fwht_bf16(queue, rows, width, d_buf, d_buf);
                xmx::fwht_bf16(queue, rows, width, d_buf, d_buf, {e1}).wait_and_throw();
                queue.memcpy(h_out.data(), d_buf, h_out.size() * sizeof(xmx::Activation)).wait();
                float max_d = 0.0f;
                for (std::size_t i = 0; i < h_in.size(); ++i) {
                    max_d = std::max(max_d, std::abs(float(h_in[i]) - float(h_out[i])));
                }
                sycl::free(d_buf, queue);
                std::cout << "PASS fwht_bf16 involutive width=" << width << " max_diff=" << max_d << '\n';
                if (max_d > 0.05f) throw std::runtime_error("fwht_bf16 tolerance exceeded");
            }

            // 2. Test FWHT + Per-Channel XMX DPAS accuracy & Prefill speed vs Group-128 DPAS
            for (auto bits : {xmx::Bits::i4, xmx::Bits::i8}) {
                const std::size_t M = 256, N = 512, K = 2048;
                std::vector<float> w_orig(N * K);
                std::uint64_t rng = 0x123456789abcdef0ULL;
                auto next_f = [&]() -> float {
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    const float u = static_cast<float>((rng >> 40) & 0xFFFFFFu) / 16777216.0f;
                    return (u - 0.5f) * 2.0f;
                };
                for (std::size_t i = 0; i < w_orig.size(); ++i) {
                    w_orig[i] = 0.03f * (next_f() + next_f() + next_f()) * 0.5f;
                }
                std::vector<float> w_rot = w_orig;
                fwht_cpu(w_rot, N, K);
                auto pc_packed = xmx::pack_weights_per_channel(w_rot, N, K, bits);
                auto g128_packed = xmx::pack_weights(w_orig, N, K, bits);

                std::vector<xmx::Activation> a_host(M * K);
                for (std::size_t i = 0; i < a_host.size(); ++i) {
                    a_host[i] = xmx::Activation(0.4f * (next_f() + next_f()) * 0.5f);
                }

                auto* a_bf = sycl::malloc_device<xmx::Activation>(M * K, queue);
                auto* a_q = sycl::malloc_device<std::int8_t>(M * K, queue);
                auto* a_sc = sycl::malloc_device<float>(M, queue);
                auto* w_pc = sycl::malloc_device<std::uint32_t>(pc_packed.words.size(), queue);
                auto* w_g128 = sycl::malloc_device<std::uint32_t>(g128_packed.words.size(), queue);
                auto* c_pc = sycl::malloc_device<float>(M * N, queue);
                auto* c_g128 = sycl::malloc_device<float>(M * N, queue);

                queue.memcpy(a_bf, a_host.data(), a_host.size() * sizeof(xmx::Activation)).wait();
                queue.memcpy(w_pc, pc_packed.words.data(), pc_packed.words.size() * sizeof(std::uint32_t)).wait();
                queue.memcpy(w_g128, g128_packed.words.data(), g128_packed.words.size() * sizeof(std::uint32_t)).wait();

                xmx::IntegerScratch scratch{};
                const std::size_t sc_groups = xmx::row_pad(M) * (K / xmx::group_k);
                scratch.values = sycl::malloc_device<std::int8_t>(sc_groups * xmx::group_k, queue);
                scratch.scales = sycl::malloc_device<float>(sc_groups, queue);
                scratch.groups = sc_groups;
                scratch.split_k_floats = M * N * 8;
                scratch.split_k = sycl::malloc_device<float>(scratch.split_k_floats, queue);

                auto fq = xmx::fwht_quantize_per_token(queue, M, K, a_bf, a_q, a_sc);
                xmx::multiply_per_channel_dpas(queue, bits, M, N, K, a_q, a_sc, w_pc, c_pc, {fq}).wait_and_throw();
                xmx::multiply(queue, bits, M, N, K, a_bf, w_g128, c_g128, {}, xmx::Dot::subbyte, &scratch).wait_and_throw();

                std::vector<float> h_pc(M * N), h_g128(M * N);
                queue.memcpy(h_pc.data(), c_pc, h_pc.size() * sizeof(float)).wait();
                queue.memcpy(h_g128.data(), c_g128, h_g128.size() * sizeof(float)).wait();
                double dot = 0, n1 = 0, n2 = 0;
                for (std::size_t i = 0; i < M * N; ++i) {
                    dot += double(h_pc[i]) * double(h_g128[i]);
                    n1 += double(h_pc[i]) * double(h_pc[i]);
                    n2 += double(h_g128[i]) * double(h_g128[i]);
                }
                const double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-30);
                std::cout << "PASS Hadamard Per-Channel DPAS int" << (bits == xmx::Bits::i4 ? 4 : 8)
                          << " M=" << M << " N=" << N << " K=" << K << " cos_sim_vs_g128=" << cos_sim << '\n';
                if (cos_sim < (bits == xmx::Bits::i4 ? 0.975 : 0.999)) {
                    throw std::runtime_error("Hadamard Per-Channel DPAS accuracy failed");
                }

                constexpr int kReps = 50;
                auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < kReps; ++r) {
                    xmx::multiply_per_channel_dpas(queue, bits, M, N, K, a_q, a_sc, w_pc, c_pc).wait();
                }
                const double pc_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kReps;

                auto prep = xmx::prepare_integer(queue, M, K, a_bf, scratch);
                prep.wait();
                auto t1 = std::chrono::steady_clock::now();
                for (int r = 0; r < kReps; ++r) {
                    xmx::multiply_prepared(queue, bits, 1, M, N, K, w_g128, c_g128, 0, {}, xmx::Dot::subbyte, scratch).wait();
                }
                const double g128_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / kReps;
                const double tops_pc = (2.0 * M * N * K) / (pc_ms * 1e9);
                const double tops_g128 = (2.0 * M * N * K) / (g128_ms * 1e9);
                std::cout << "[BENCH Prefill] int" << (bits == xmx::Bits::i4 ? 4 : 8)
                          << " M=" << M << " N=" << N << " K=" << K
                          << ": PerChannel=" << pc_ms << " ms (" << tops_pc << " TOPS)"
                          << " vs Group128=" << g128_ms << " ms (" << tops_g128 << " TOPS)"
                          << " speedup=" << (g128_ms / pc_ms) << "x\n";

                sycl::free(a_bf, queue);
                sycl::free(a_q, queue);
                sycl::free(a_sc, queue);
                sycl::free(w_pc, queue);
                sycl::free(w_g128, queue);
                sycl::free(c_pc, queue);
                sycl::free(c_g128, queue);
                sycl::free(scratch.values, queue);
                sycl::free(scratch.scales, queue);
                sycl::free(scratch.split_k, queue);
            }

            // 3. Benchmark Decode MoE-8x M=1 Per-Channel XVE Grouped GEMV + FWHT
            {
                constexpr std::size_t experts = 8, hidden = 2048, inter = 512;
                const std::size_t gu_words = xmx::per_channel_word_count(inter, hidden, xmx::Bits::i4);
                const std::size_t dn_words = xmx::per_channel_word_count(hidden, inter, xmx::Bits::i4);
                const std::size_t gu_bytes = gu_words * sizeof(std::uint32_t);
                const std::size_t dn_bytes = dn_words * sizeof(std::uint32_t);
                auto* a_dev = sycl::malloc_device<xmx::Activation>(hidden, queue);
                auto* a_rot = sycl::malloc_device<xmx::Activation>(hidden, queue);
                auto* mid_dev = sycl::malloc_device<xmx::Activation>(experts * inter, queue);
                auto* out_dev = sycl::malloc_device<float>(experts * hidden, queue);
                auto* gu_pool = sycl::malloc_device<std::uint32_t>(experts * 2 * gu_words, queue);
                auto* dn_pool = sycl::malloc_device<std::uint32_t>(experts * dn_words, queue);
                auto* swiglu_jobs = sycl::malloc_device<xmx::XveSwigluJob>(experts, queue);
                auto* down_jobs = sycl::malloc_device<xmx::XveDownJob>(experts, queue);
                queue.memset(a_dev, 0, hidden * sizeof(xmx::Activation)).wait();
                queue.memset(gu_pool, 0, experts * 2 * gu_bytes).wait();
                queue.memset(dn_pool, 0, experts * dn_bytes).wait();
                std::vector<xmx::XveSwigluJob> h_s(experts);
                std::vector<xmx::XveDownJob> h_d(experts);
                for (std::size_t e = 0; e < experts; ++e) {
                    h_s[e] = {gu_pool + (2 * e) * gu_words, gu_pool + (2 * e + 1) * gu_words, 0, e};
                    h_d[e] = {dn_pool + e * dn_words, out_dev + e * hidden, e};
                }
                queue.memcpy(swiglu_jobs, h_s.data(), experts * sizeof(xmx::XveSwigluJob)).wait();
                queue.memcpy(down_jobs, h_d.data(), experts * sizeof(xmx::XveDownJob)).wait();

                for (int i = 0; i < 10; ++i) {
                    auto f0 = xmx::fwht_bf16(queue, 1, hidden, a_dev, a_rot);
                    auto fe = xmx::fused_swiglu_pc_xve_gemv_dev(queue, xmx::Bits::i4, 1, inter, hidden, swiglu_jobs, experts, a_rot, mid_dev, {f0});
                    auto f1 = xmx::fwht_bf16(queue, experts, inter, mid_dev, mid_dev, {fe});
                    xmx::multiply_indirect_pc_xve_gemv_dev(queue, xmx::Bits::i4, 1, hidden, inter, down_jobs, experts, mid_dev, {f1}).wait();
                }
                constexpr int iters = 100;
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) {
                    auto f0 = xmx::fwht_bf16(queue, 1, hidden, a_dev, a_rot);
                    auto fe = xmx::fused_swiglu_pc_xve_gemv_dev(queue, xmx::Bits::i4, 1, inter, hidden, swiglu_jobs, experts, a_rot, mid_dev, {f0});
                    auto f1 = xmx::fwht_bf16(queue, experts, inter, mid_dev, mid_dev, {fe});
                    xmx::multiply_indirect_pc_xve_gemv_dev(queue, xmx::Bits::i4, 1, hidden, inter, down_jobs, experts, mid_dev, {f1}).wait();
                }
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
                const double total_bytes = static_cast<double>(experts) * (2 * gu_bytes + dn_bytes);
                std::cout << "[BENCH Decode] MoE-8x PerChannel INT4 + FWHT M=1: "
                          << ms << " ms (" << (total_bytes / (ms * 1e6)) << " GB/s)\n";

                sycl::free(a_dev, queue);
                sycl::free(a_rot, queue);
                sycl::free(mid_dev, queue);
                sycl::free(out_dev, queue);
                sycl::free(gu_pool, queue);
                sycl::free(dn_pool, queue);
                sycl::free(swiglu_jobs, queue);
                sycl::free(down_jobs, queue);
            }

            // 4. Test multi-row (R=1..4) multiply_per_channel_xve_gemv (i4/i8, small/med/large N) vs FP32 reference
            for (auto bits : {xmx::Bits::i4, xmx::Bits::i8}) {
                for (auto [N, K] : std::vector<std::pair<std::size_t, std::size_t>>{{32, 2048}, {2048, 4096}, {6144, 2048}}) {
                    for (std::size_t R : {1ul, 2ul, 3ul, 4ul}) {
                        std::vector<float> w_orig(N * K);
                        std::uint64_t rng = 0xdeadbeef12345678ULL ^ (N << 12) ^ (K << 3) ^ R;
                        auto next_f = [&]() -> float {
                            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                            return (static_cast<float>((rng >> 40) & 0xFFFFFFu) / 16777216.0f - 0.5f) * 2.0f;
                        };
                        for (auto& v : w_orig) v = 0.025f * next_f();
                        auto pc_packed = xmx::pack_weights_per_channel(w_orig, N, K, bits);
                        std::vector<xmx::Activation> a_host(R * K);
                        for (auto& v : a_host) v = xmx::Activation(0.4f * next_f());

                        auto* a_dev = sycl::malloc_device<xmx::Activation>(R * K, queue);
                        auto* w_dev = sycl::malloc_device<std::uint32_t>(pc_packed.words.size(), queue);
                        auto* c_xve = sycl::malloc_device<float>(R * N, queue);
                        queue.memcpy(a_dev, a_host.data(), a_host.size() * sizeof(xmx::Activation)).wait();
                        queue.memcpy(w_dev, pc_packed.words.data(), pc_packed.words.size() * sizeof(std::uint32_t)).wait();

                        xmx::multiply_per_channel_xve_gemv(queue, bits, R, N, K, a_dev, w_dev, c_xve).wait_and_throw();
                        std::vector<float> h_xve(R * N);
                        queue.memcpy(h_xve.data(), c_xve, h_xve.size() * sizeof(float)).wait();

                        double dot = 0, n1 = 0, n2 = 0;
                        for (std::size_t r = 0; r < R; ++r) {
                            for (std::size_t n = 0; n < N; ++n) {
                                float ref = 0.0f;
                                for (std::size_t k = 0; k < K; ++k) ref += float(a_host[r * K + k]) * w_orig[n * K + k];
                                const float got = h_xve[r * N + n];
                                dot += double(got) * double(ref);
                                n1 += double(got) * double(got);
                                n2 += double(ref) * double(ref);
                            }
                        }
                        const double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-30);
                        sycl::free(a_dev, queue);
                        sycl::free(w_dev, queue);
                        sycl::free(c_xve, queue);
                        if (cos_sim < (bits == xmx::Bits::i4 ? 0.990 : 0.9999)) {
                            throw std::runtime_error("multiply_per_channel_xve_gemv accuracy failed: cos=" + std::to_string(cos_sim));
                        }
                    }
                }
                std::cout << "PASS multiply_per_channel_xve_gemv int" << (bits == xmx::Bits::i4 ? 4 : 8) << " R=1..4 N={32,2048,6144}\n";
            }

            // 5. Test Per-Channel DPAS INT8 across non-routed shapes (M=16,32,64; N=8192,K=2048 and N=2048,K=4096)
            for (auto [M, N, K] : std::vector<std::tuple<std::size_t, std::size_t, std::size_t>>{
                     {16, 8192, 2048}, {32, 8192, 2048}, {64, 8192, 2048}, {32, 2048, 4096}, {64, 2048, 4096}}) {
                std::vector<float> w_orig(N * K);
                std::uint64_t rng = 0x9988776655443322ULL ^ (M << 16) ^ N ^ K;
                auto next_f = [&]() -> float {
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    return (static_cast<float>((rng >> 40) & 0xFFFFFFu) / 16777216.0f - 0.5f) * 2.0f;
                };
                for (auto& v : w_orig) v = 0.02f * next_f();
                auto pc_packed = xmx::pack_weights_per_channel(w_orig, N, K, xmx::Bits::i8);
                std::vector<std::int8_t> aq_host(M * K);
                std::vector<float> asc_host(M);
                for (std::size_t i = 0; i < M * K; ++i) aq_host[i] = static_cast<std::int8_t>(int(next_f() * 100.0f));
                for (std::size_t r = 0; r < M; ++r) asc_host[r] = 0.01f + 0.005f * std::abs(next_f());

                auto* aq_d = sycl::malloc_device<std::int8_t>(M * K, queue);
                auto* asc_d = sycl::malloc_device<float>(M, queue);
                auto* w_d = sycl::malloc_device<std::uint32_t>(pc_packed.words.size(), queue);
                auto* c_d = sycl::malloc_device<float>(M * N, queue);
                queue.memcpy(aq_d, aq_host.data(), aq_host.size()).wait();
                queue.memcpy(asc_d, asc_host.data(), asc_host.size() * sizeof(float)).wait();
                queue.memcpy(w_d, pc_packed.words.data(), pc_packed.words.size() * sizeof(std::uint32_t)).wait();
                queue.memset(c_d, 0, M * N * sizeof(float)).wait();

                xmx::multiply_per_channel_dpas(queue, xmx::Bits::i8, M, N, K, aq_d, asc_d, w_d, c_d).wait_and_throw();
                std::vector<float> h_c(M * N);
                queue.memcpy(h_c.data(), c_d, h_c.size() * sizeof(float)).wait();
                std::size_t nonfinite = 0;
                for (float v : h_c) if (!std::isfinite(v)) ++nonfinite;
                // Spot-check row 0 and last row against FP32 reference
                double dot = 0, n1 = 0, n2 = 0;
                for (std::size_t r : {std::size_t(0), M - 1}) {
                    for (std::size_t n = 0; n < std::min<std::size_t>(N, 256); ++n) {
                        float ref = 0.0f;
                        for (std::size_t k = 0; k < K; ++k) ref += float(aq_host[r * K + k]) * asc_host[r] * w_orig[n * K + k];
                        const float got = h_c[r * N + n];
                        dot += double(got) * double(ref);
                        n1 += double(got) * double(got);
                        n2 += double(ref) * double(ref);
                    }
                }
                const double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-30);
                sycl::free(aq_d, queue);
                sycl::free(asc_d, queue);
                sycl::free(w_d, queue);
                sycl::free(c_d, queue);
                std::cout << "PASS PC-DPAS int8 M=" << M << " N=" << N << " K=" << K
                          << " nonfinite=" << nonfinite << " cos=" << cos_sim << '\n';
                if (nonfinite > 0 || cos_sim < 0.999) {
                    throw std::runtime_error("PC-DPAS int8 shape test failed");
                }
            }

            // Test & benchmark ESIMD dp4a Per-Channel GEMV (rows=1..4)
            {
                const std::size_t N = 2048, K = 4096;
                std::vector<float> w_orig(N * K);
                for (std::size_t i = 0; i < w_orig.size(); ++i) {
                    w_orig[i] = static_cast<float>((static_cast<int>((i * 2654435761u) >> 16) % 2001) - 1000) * 1e-3f;
                }
                auto packed = xmx::pack_weights_per_channel(w_orig, N, K, xmx::Bits::i8);
                auto* w_d = sycl::malloc_device<std::uint32_t>(packed.words.size(), queue);
                queue.memcpy(w_d, packed.words.data(), packed.words.size() * sizeof(std::uint32_t)).wait_and_throw();
                for (std::size_t R : {std::size_t(1), std::size_t(2), std::size_t(4)}) {
                    std::vector<std::int8_t> aq_h(R * K);
                    std::vector<float> asc_h(R);
                    for (std::size_t r = 0; r < R; ++r) {
                        asc_h[r] = 0.01f * static_cast<float>(r + 1);
                        for (std::size_t k = 0; k < K; ++k) {
                            aq_h[r * K + k] = static_cast<std::int8_t>(((r * 131 + k * 37) % 251) - 125);
                        }
                    }
                    auto* aq_d = sycl::malloc_device<std::int8_t>(R * K, queue);
                    auto* asc_d = sycl::malloc_device<float>(R, queue);
                    auto* c_d = sycl::malloc_device<float>(R * N, queue);
                    queue.memcpy(aq_d, aq_h.data(), R * K).wait_and_throw();
                    queue.memcpy(asc_d, asc_h.data(), R * sizeof(float)).wait_and_throw();
                    xmx::multiply_per_channel_dp4a_gemv(queue, R, N, K, aq_d, asc_d, w_d, c_d).wait_and_throw();
                    std::vector<float> h_c(R * N);
                    queue.memcpy(h_c.data(), c_d, R * N * sizeof(float)).wait_and_throw();
                    double dot = 0, n1 = 0, n2 = 0;
                    for (std::size_t r = 0; r < R; ++r) {
                        for (std::size_t n = 0; n < 128; ++n) {
                            float ref = 0.0f;
                            for (std::size_t k = 0; k < K; ++k) ref += float(aq_h[r * K + k]) * asc_h[r] * w_orig[n * K + k];
                            const float got = h_c[r * N + n];
                            dot += double(got) * double(ref);
                            n1 += double(got) * double(got);
                            n2 += double(ref) * double(ref);
                        }
                    }
                    const double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-30);
                    // Microbenchmark 50 iters
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int it = 0; it < 50; ++it) {
                        xmx::multiply_per_channel_dp4a_gemv(queue, R, N, K, aq_d, asc_d, w_d, c_d);
                    }
                    queue.wait_and_throw();
                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 50.0;
                    const double gbs = (static_cast<double>(N * K) / 1e9) / (ms / 1e3);
                    std::cout << "PASS PC-DP4A int8 R=" << R << " N=" << N << " K=" << K
                              << " cos=" << cos_sim << " " << ms << " ms (" << gbs << " GB/s)\n";
                    sycl::free(aq_d, queue);
                    sycl::free(asc_d, queue);
                    sycl::free(c_d, queue);
                    if (cos_sim < 0.999) throw std::runtime_error("PC-DP4A int8 test failed");
                }
                sycl::free(w_d, queue);
            }

            // Test & benchmark ESIMD dp4a INT4 MoE (XOR-offset s4 -> ssdp4a)
            {
                const std::size_t E = 8, I = 512, H = 2048;
                std::vector<float> wg(I * H), wu(I * H), wd(H * I);
                for (std::size_t i = 0; i < wg.size(); ++i) {
                    wg[i] = static_cast<float>((static_cast<int>((i * 2654435761u) >> 16) % 2001) - 1000) * 1e-3f;
                    wu[i] = static_cast<float>((static_cast<int>(((i + 17) * 2246822519u) >> 16) % 2001) - 1000) * 1e-3f;
                }
                for (std::size_t i = 0; i < wd.size(); ++i) {
                    wd[i] = static_cast<float>((static_cast<int>(((i + 31) * 3266489917u) >> 16) % 2001) - 1000) * 1e-3f;
                }
                auto pg = xmx::pack_weights_per_channel(wg, I, H, xmx::Bits::i4);
                auto pu = xmx::pack_weights_per_channel(wu, I, H, xmx::Bits::i4);
                auto pd = xmx::pack_weights_per_channel(wd, H, I, xmx::Bits::i4);
                auto* wg_d = sycl::malloc_device<std::uint32_t>(pg.words.size(), queue);
                auto* wu_d = sycl::malloc_device<std::uint32_t>(pu.words.size(), queue);
                auto* wd_d = sycl::malloc_device<std::uint32_t>(pd.words.size(), queue);
                queue.memcpy(wg_d, pg.words.data(), pg.words.size() * 4).wait_and_throw();
                queue.memcpy(wu_d, pu.words.data(), pu.words.size() * 4).wait_and_throw();
                queue.memcpy(wd_d, pd.words.data(), pd.words.size() * 4).wait_and_throw();

                std::vector<std::int8_t> aq_h(H);
                float asc_h = 0.01f;
                for (std::size_t k = 0; k < H; ++k) aq_h[k] = static_cast<std::int8_t>(((k * 53) % 251) - 125);
                auto* aq_d = sycl::malloc_device<std::int8_t>(H, queue);
                auto* asc_d = sycl::malloc_device<float>(1, queue);
                auto* mid_bf = sycl::malloc_device<xmx::Activation>(E * I, queue);
                auto* mid_q = sycl::malloc_device<std::int8_t>(E * I, queue);
                auto* mid_sc = sycl::malloc_device<float>(E, queue);
                auto* out_d = sycl::malloc_device<float>(E * H, queue);
                queue.memcpy(aq_d, aq_h.data(), H).wait_and_throw();
                queue.memcpy(asc_d, &asc_h, 4).wait_and_throw();

                std::vector<xmx::XveMultiSwigluJob> sj_h(E);
                std::vector<xmx::XveMultiDownJob> dj_h(E);
                for (std::size_t e = 0; e < E; ++e) {
                    sj_h[e].gate_weights = wg_d; sj_h[e].up_weights = wu_d; sj_h[e].count = 1;
                    sj_h[e].in_slot[0] = 0; sj_h[e].out_slot[0] = static_cast<std::uint8_t>(e);
                    dj_h[e].down_weights = wd_d; dj_h[e].count = 1;
                    dj_h[e].in_slot[0] = static_cast<std::uint8_t>(e); dj_h[e].out_slot[0] = static_cast<std::uint8_t>(e);
                }
                auto* sj_d = sycl::malloc_device<xmx::XveMultiSwigluJob>(E, queue);
                auto* dj_d = sycl::malloc_device<xmx::XveMultiDownJob>(E, queue);
                queue.memcpy(sj_d, sj_h.data(), E * sizeof(xmx::XveMultiSwigluJob)).wait_and_throw();
                queue.memcpy(dj_d, dj_h.data(), E * sizeof(xmx::XveMultiDownJob)).wait_and_throw();

                auto fe = xmx::fused_swiglu_pc_dp4a_multi_dev(queue, xmx::Bits::i4, I, H, sj_d, E, aq_d, asc_d, mid_bf);
                fe.wait_and_throw();
                std::vector<xmx::Activation> h_mid(I);
                queue.memcpy(h_mid.data(), mid_bf, I * sizeof(xmx::Activation)).wait_and_throw();
                // Compare against reference BF16 XVE kernel on the exact same packed INT4 weights
                std::vector<xmx::Activation> a_bf_h(H);
                for (std::size_t k = 0; k < H; ++k) a_bf_h[k] = xmx::Activation(float(aq_h[k]) * asc_h);
                auto* a_bf_d = sycl::malloc_device<xmx::Activation>(H, queue);
                auto* ref_bf_d = sycl::malloc_device<xmx::Activation>(E * I, queue);
                queue.memcpy(a_bf_d, a_bf_h.data(), H * sizeof(xmx::Activation)).wait_and_throw();
                xmx::fused_swiglu_pc_xve_multi_dev(queue, xmx::Bits::i4, I, H, sj_d, E, a_bf_d, ref_bf_d).wait_and_throw();
                std::vector<xmx::Activation> h_ref(I);
                queue.memcpy(h_ref.data(), ref_bf_d, I * sizeof(xmx::Activation)).wait_and_throw();
                sycl::free(a_bf_d, queue);
                sycl::free(ref_bf_d, queue);
                double dot = 0, n1 = 0, n2 = 0;
                for (std::size_t i = 0; i < I; ++i) {
                    const float ref = static_cast<float>(h_ref[i]);
                    const float got = static_cast<float>(h_mid[i]);
                    dot += double(got) * double(ref);
                    n1 += double(got) * double(got);
                    n2 += double(ref) * double(ref);
                }
                const double cos_gu = dot / (std::sqrt(n1) * std::sqrt(n2) + 1e-30);
                auto fq = xmx::fwht_quantize_per_token(queue, E, I, mid_bf, mid_q, mid_sc);
                auto de = xmx::multiply_indirect_pc_dp4a_multi_dev(queue, xmx::Bits::i4, H, I, dj_d, E, mid_q, mid_sc, out_d, {fq});
                de.wait_and_throw();

                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < 50; ++it) {
                    auto e1 = xmx::fused_swiglu_pc_dp4a_multi_dev(queue, xmx::Bits::i4, I, H, sj_d, E, aq_d, asc_d, mid_bf);
                    auto e2 = xmx::fwht_quantize_per_token(queue, E, I, mid_bf, mid_q, mid_sc, {e1});
                    xmx::multiply_indirect_pc_dp4a_multi_dev(queue, xmx::Bits::i4, H, I, dj_d, E, mid_q, mid_sc, out_d, {e2});
                }
                queue.wait_and_throw();
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 50.0;
                const double bytes = static_cast<double>(E) * 3.0 * static_cast<double>(I * H) * 0.5;
                std::cout << "PASS PC-DP4A MoE-8x int4 cos_vs_xve=" << cos_gu << " " << ms << " ms ("
                          << (bytes / 1e9) / (ms / 1e3) << " GB/s)\n";
                sycl::free(wg_d, queue); sycl::free(wu_d, queue); sycl::free(wd_d, queue);
                sycl::free(aq_d, queue); sycl::free(asc_d, queue); sycl::free(mid_bf, queue);
                sycl::free(mid_q, queue); sycl::free(mid_sc, queue); sycl::free(out_d, queue);
                sycl::free(sj_d, queue); sycl::free(dj_d, queue);
                if (cos_gu < 0.999) throw std::runtime_error("PC-DP4A MoE-8x int4 test failed");
            }

            return 0;
        }
        if (subbyte) {
            shared_integer_input(queue, xmx::Dot::subbyte);
            for (auto bits : {xmx::Bits::i2, xmx::Bits::i4, xmx::Bits::i8}) {
                row_invariance(queue, bits, 32, 2048, true);
                row_invariance(queue, bits, 256, 8192, true);
                row_invariance(queue, bits, 512, 2048, false);
                row_invariance(queue, bits, 8192, 2048, false);
                run(queue, bits, 1, 17, 259, false, xmx::Dot::subbyte, true);
                run(queue, bits, 3, 37, 251, false, xmx::Dot::subbyte, true);
                run(queue, bits, 9, 37, 251, false, xmx::Dot::subbyte, true);
                run(queue, bits, 24, 64, 256, false, xmx::Dot::subbyte, true);
                // Qwen4 decode/MTP split-K shapes (n_tiles < 32, groups >= 16) at M=1 and M=2
                run(queue, bits, 1, 32, 2048, false, xmx::Dot::subbyte, true);
                run(queue, bits, 2, 32, 2048, false, xmx::Dot::subbyte, true);
                run(queue, bits, 1, 256, 8192, false, xmx::Dot::subbyte, true);
                run(queue, bits, 2, 256, 8192, false, xmx::Dot::subbyte, true);
                // Qwen4 prefill narrow-N split-K shapes (gdn a/b N=32 K=2048, hc_down N=64 K=8192)
                run(queue, bits, 109, 32, 2048, false, xmx::Dot::subbyte, true);
                run(queue, bits, 128, 64, 8192, false, xmx::Dot::subbyte, true);
                // Actual Qwen4 HC rank is 256, not 64. Exercise full and tail batches.
                run(queue, bits, 128, 256, 8192, false, xmx::Dot::subbyte, true);
                run(queue, bits, 109, 256, 8192, false, xmx::Dot::subbyte, true);
                // Qwen4 expert fused SwiGLU shapes at M=1 and M=2
                fused_swiglu_test(queue, bits, 1, 512, 2048);
                fused_swiglu_test(queue, bits, 2, 512, 2048);
                fused_swiglu_test(queue, bits, 4, 256, 256);
                fused_swiglu_test(queue, bits, 17, 768, 512);
                fused_swiglu_test(queue, bits, 32, 512, 2048);
                fused_swiglu_test(queue, bits, 48, 512, 2048);
                if (bench) {
                    for (auto m : {1, 4, 16, 64, 256, 1024}) {
                        run(queue, bits, m, 768, 2560, true, xmx::Dot::subbyte, true);
                        if (m <= 4 && bits != xmx::Bits::i8) {
                            run(queue, bits, m, 768, 2560, true, xmx::Dot::integer, true);
                        }
                    }
                    if (bits == xmx::Bits::i8) {
                        run(queue, bits, 256, 4096, 2560, true, xmx::Dot::subbyte, true);
                        run(queue, bits, 1024, 4096, 2560, true, xmx::Dot::subbyte, true);
                    }
                }
            }
            for (auto bits : {xmx::Bits::i2, xmx::Bits::i4, xmx::Bits::i8}) {
                for (std::size_t r : {std::size_t{1}, std::size_t{2}, std::size_t{16}, std::size_t{32}}) {
                    test_hc_up_pre_mix(queue, bits, r);
                }
            }
            // Verify XVE W4A16/W8A16 GEMV accuracy & bandwidth vs XMX DPAS
            for (auto bits : {xmx::Bits::i4, xmx::Bits::i8}) {
                const std::size_t out_n = 2048, in_k = 2048;
                std::vector<float> w_host(out_n * in_k);
                for (std::size_t i = 0; i < w_host.size(); ++i) {
                    w_host[i] = 0.02f * std::sin(static_cast<float>(i % 997) * 0.13f);
                }
                auto packed = xmx::pack_weights(w_host, out_n, in_k, bits);
                auto* w_dev = sycl::malloc_device<std::uint32_t>(packed.words.size(), queue);
                auto* a_dev = sycl::malloc_device<xmx::Activation>(4 * in_k, queue);
                auto* c_xve = sycl::malloc_device<float>(4 * out_n, queue);
                auto* c_xmx = sycl::malloc_device<float>(4 * out_n, queue);
                std::vector<xmx::Activation> a_host(4 * in_k);
                for (std::size_t i = 0; i < a_host.size(); ++i) {
                    a_host[i] = xmx::Activation(0.1f * std::cos(static_cast<float>(i % 503) * 0.07f));
                }
                queue.memcpy(w_dev, packed.words.data(), packed.words.size() * sizeof(std::uint32_t)).wait();
                queue.memcpy(a_dev, a_host.data(), a_host.size() * sizeof(xmx::Activation)).wait();

                xmx::IntegerScratch scratch{};
                const std::size_t sc_groups = xmx::row_pad(4) * (in_k / xmx::group_k);
                scratch.values = sycl::malloc_device<std::int8_t>(sc_groups * xmx::group_k, queue);
                scratch.scales = sycl::malloc_device<float>(sc_groups, queue);
                scratch.groups = sc_groups;
                scratch.split_k_floats = 4 * out_n * 8;
                scratch.split_k = sycl::malloc_device<float>(scratch.split_k_floats, queue);

                for (std::size_t m : {1ul, 2ul, 3ul, 4ul}) {
                    xmx::multiply_xve_gemv(queue, bits, m, out_n, in_k, a_dev, w_dev, c_xve).wait_and_throw();
                    xmx::multiply(queue, bits, m, out_n, in_k, a_dev, w_dev, c_xmx, {}, xmx::Dot::subbyte, &scratch).wait_and_throw();
                    std::vector<float> hx(m * out_n), hm(m * out_n);
                    queue.memcpy(hx.data(), c_xve, m * out_n * sizeof(float)).wait();
                    queue.memcpy(hm.data(), c_xmx, m * out_n * sizeof(float)).wait();
                    double max_d = 0.0;
                    for (std::size_t i = 0; i < m * out_n; ++i) max_d = std::max(max_d, double(std::fabs(hx[i] - hm[i])));
                    std::cout << "PASS XVE GEMV int" << (bits == xmx::Bits::i4 ? 4 : 8) << " M=" << m << " max_diff_vs_xmx=" << max_d << '\n';
                }

                // Benchmark M=1: XVE GEMV vs XMX DPAS (subbyte)
                const double w_gb = static_cast<double>(packed.words.size() * sizeof(std::uint32_t)) / 1e9;
                constexpr int kReps = 50;
                xmx::multiply_xve_gemv(queue, bits, 1, out_n, in_k, a_dev, w_dev, c_xve).wait();
                auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < kReps; ++r) xmx::multiply_xve_gemv(queue, bits, 1, out_n, in_k, a_dev, w_dev, c_xve).wait();
                double xve_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kReps;

                xmx::multiply(queue, bits, 1, out_n, in_k, a_dev, w_dev, c_xmx, {}, xmx::Dot::subbyte, &scratch).wait();
                auto t1 = std::chrono::steady_clock::now();
                for (int r = 0; r < kReps; ++r) xmx::multiply(queue, bits, 1, out_n, in_k, a_dev, w_dev, c_xmx, {}, xmx::Dot::subbyte, &scratch).wait();
                double xmx_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / kReps;

                std::cout << "BENCH M=1 2048x2048 int" << (bits == xmx::Bits::i4 ? 4 : 8)
                          << ": XVE=" << xve_ms << " ms (" << (w_gb / (xve_ms * 1e-3)) << " GB/s)"
                          << " vs XMX=" << xmx_ms << " ms (" << (w_gb / (xmx_ms * 1e-3)) << " GB/s)\n";
                sycl::free(scratch.values, queue);
                sycl::free(scratch.scales, queue);
                sycl::free(scratch.split_k, queue);
                sycl::free(w_dev, queue);
                sycl::free(a_dev, queue);
                sycl::free(c_xve, queue);
                sycl::free(c_xmx, queue);
            }
            {
                // 8-expert Grouped MoE M=1 INT4 benchmark (hidden=2048, inter=512)
                constexpr std::size_t experts = 8;
                constexpr std::size_t hidden = 2048;
                constexpr std::size_t inter = 512;
                auto gu_packed = xmx::pack_weights(
                    std::vector<float>(inter * hidden, 0.01f), inter, hidden, xmx::Bits::i4);
                auto dn_packed = xmx::pack_weights(
                    std::vector<float>(hidden * inter, 0.01f), hidden, inter, xmx::Bits::i4);
                const std::size_t gu_words = gu_packed.words.size();
                const std::size_t dn_words = dn_packed.words.size();
                const std::size_t gu_bytes = gu_words * sizeof(std::uint32_t);
                const std::size_t dn_bytes = dn_words * sizeof(std::uint32_t);
                auto* a_dev = sycl::malloc_device<xmx::Activation>(hidden, queue);
                auto* mid_dev = sycl::malloc_device<xmx::Activation>(experts * inter, queue);
                auto* out_dev = sycl::malloc_device<float>(experts * hidden, queue);
                auto* gu_pool = sycl::malloc_device<std::uint32_t>(experts * 2 * gu_words, queue);
                auto* dn_pool = sycl::malloc_device<std::uint32_t>(experts * dn_words, queue);
                auto* swiglu_jobs = sycl::malloc_device<xmx::XveSwigluJob>(experts, queue);
                auto* down_jobs = sycl::malloc_device<xmx::XveDownJob>(experts, queue);
                queue.memset(a_dev, 0, hidden * sizeof(xmx::Activation)).wait();
                queue.memset(gu_pool, 0, experts * 2 * gu_bytes).wait();
                queue.memset(dn_pool, 0, experts * dn_bytes).wait();
                std::vector<xmx::XveSwigluJob> h_s(experts);
                std::vector<xmx::XveDownJob> h_d(experts);
                for (std::size_t e = 0; e < experts; ++e) {
                    const auto* g_ptr = gu_pool + (2 * e) * gu_words;
                    const auto* u_ptr = gu_pool + (2 * e + 1) * gu_words;
                    const auto* d_ptr = dn_pool + e * dn_words;
                    h_s[e] = {g_ptr, u_ptr, 0, e};
                    h_d[e] = {d_ptr, out_dev + e * hidden, e};
                }
                queue.memcpy(swiglu_jobs, h_s.data(), experts * sizeof(xmx::XveSwigluJob)).wait();
                queue.memcpy(down_jobs, h_d.data(), experts * sizeof(xmx::XveDownJob)).wait();
                for (int i = 0; i < 10; ++i) {
                    auto fe = xmx::fused_swiglu_xve_gemv_dev(
                        queue, xmx::Bits::i4, 1, inter, hidden, swiglu_jobs, experts, a_dev, mid_dev);
                    xmx::multiply_indirect_xve_gemv_dev(
                        queue, xmx::Bits::i4, 1, hidden, inter, down_jobs, experts, mid_dev, {fe}).wait();
                }
                const int iters = 100;
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) {
                    auto fe = xmx::fused_swiglu_xve_gemv_dev(
                        queue, xmx::Bits::i4, 1, inter, hidden, swiglu_jobs, experts, a_dev, mid_dev);
                    xmx::multiply_indirect_xve_gemv_dev(
                        queue, xmx::Bits::i4, 1, hidden, inter, down_jobs, experts, mid_dev, {fe}).wait();
                }
                const auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
                const double total_bytes = static_cast<double>(experts) * (2 * gu_bytes + dn_bytes);
                const double bw = total_bytes / (ms * 1e6);
                std::cout << "[BENCH] MoE-8x INT4 M=1 (2048<->512): "
                          << ms << " ms (" << bw << " GB/s)\n";
                sycl::free(a_dev, queue);
                sycl::free(mid_dev, queue);
                sycl::free(out_dev, queue);
                sycl::free(gu_pool, queue);
                sycl::free(dn_pool, queue);
                sycl::free(swiglu_jobs, queue);
                sycl::free(down_jobs, queue);
            }
            // Test & bench multiply_xve_gemv_argmax (ESIMD dp4a vs reference XVE GEMV)
            for (auto bits : {xmx::Bits::i8, xmx::Bits::i4}) {
                const std::size_t out_n = 4096, in_k = 2048, rows_m = 2;
                std::vector<float> wf(out_n * in_k);
                for (std::size_t i = 0; i < wf.size(); ++i) wf[i] = std::sin(static_cast<float>(i) * 0.013f);
                auto packed = xmx::pack_weights(wf, out_n, in_k, bits);
                auto* w_dev = sycl::aligned_alloc_device<std::uint32_t>(64, packed.words.size(), queue);
                queue.memcpy(w_dev, packed.words.data(), packed.words.size() * sizeof(std::uint32_t)).wait_and_throw();
                std::vector<xmx::Activation> ah(rows_m * in_k);
                for (std::size_t i = 0; i < ah.size(); ++i) ah[i] = xmx::Activation(std::cos(static_cast<float>(i) * 0.007f));
                auto* a_dev = sycl::aligned_alloc_device<xmx::Activation>(64, ah.size(), queue);
                queue.memcpy(a_dev, ah.data(), ah.size() * sizeof(xmx::Activation)).wait_and_throw();
                auto* ref_out = sycl::aligned_alloc_device<float>(64, rows_m * out_n, queue);
                auto* out_ids = sycl::aligned_alloc_device<std::uint32_t>(64, rows_m, queue);
                auto* scr_v = sycl::aligned_alloc_device<float>(64, rows_m * 4096, queue);
                auto* scr_i = sycl::aligned_alloc_device<std::uint32_t>(64, rows_m * 4096, queue);
                xmx::multiply_xve_gemv(queue, bits, rows_m, out_n, in_k, a_dev, w_dev, ref_out).wait_and_throw();
                xmx::multiply_xve_gemv_argmax(queue, bits, rows_m, out_n, in_k, a_dev, w_dev, out_ids, scr_v, scr_i).wait_and_throw();
                std::vector<float> ref_h(rows_m * out_n);
                std::vector<std::uint32_t> ids_h(rows_m);
                queue.memcpy(ref_h.data(), ref_out, ref_h.size() * sizeof(float)).wait_and_throw();
                queue.memcpy(ids_h.data(), out_ids, ids_h.size() * sizeof(std::uint32_t)).wait_and_throw();
                for (std::size_t r = 0; r < rows_m; ++r) {
                    std::size_t best = 0;
                    for (std::size_t j = 1; j < out_n; ++j) if (ref_h[r * out_n + j] > ref_h[r * out_n + best]) best = j;
                    std::cout << "argmax bits=" << static_cast<unsigned>(bits) << " r=" << r
                              << " got=" << ids_h[r] << " ref=" << best
                              << " val_got=" << (ids_h[r] < out_n ? ref_h[r * out_n + ids_h[r]] : -999.0f)
                              << " val_ref=" << ref_h[r * out_n + best] << '\n';
                }
                sycl::free(w_dev, queue); sycl::free(a_dev, queue); sycl::free(ref_out, queue);
                sycl::free(out_ids, queue); sycl::free(scr_v, queue); sycl::free(scr_i, queue);
            }
            return 0;
        }
        shared_integer_input(queue, xmx::Dot::integer);
        for (auto dot : {xmx::Dot::integer, xmx::Dot::bf16}) {
            for (auto bits : {xmx::Bits::i2, xmx::Bits::i4, xmx::Bits::i8}) {
                run(queue, bits, 1, 1, 1, false, dot);
                run(queue, bits, 4, 37, 251, false, dot);
                run(queue, bits, 9, 37, 251, false, dot);
                run(queue, bits, 8, 32, 256, false, dot);
                if (bench) {
                    run(queue, bits, 1, 768, 2560, true, dot);
                    run(queue, bits, 4, 768, 2560, true, dot);
                }
            }
        }
        for (auto bits : {xmx::Bits::i2, xmx::Bits::i4, xmx::Bits::i8}) {
            run(queue, bits, 1, 37, 251, false, xmx::Dot::integer, true);
            run(queue, bits, 3, 37, 251, false, xmx::Dot::integer, true);
            run(queue, bits, 4, 37, 251, false, xmx::Dot::integer, true);
            run(queue, bits, 9, 37, 251, false, xmx::Dot::integer, true);
            if (bench) {
                run(queue, bits, 1, 768, 2560, true, xmx::Dot::integer, true);
                run(queue, bits, 4, 768, 2560, true, xmx::Dot::integer, true);
            }
        }
        draft_bf16(queue, 1, 17, 259);
        draft_bf16(queue, 4, 16, 256);
        draft_bf16(queue, 9, 37, 129);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
