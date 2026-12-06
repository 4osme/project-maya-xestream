#include "ling_engine.hpp"
#include "ling_cpu_expert.hpp"
#include "ling_ops.hpp"
#include "ling_pack.hpp"

#include <algorithm>
#include <barrier>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <immintrin.h>
#include <iostream>
#include <numeric>
#include <thread>

namespace ling = maya::ling;
namespace xmx = maya::xmx;
using A = xmx::Activation;
using Clock = std::chrono::steady_clock;
constexpr auto H = ling::hidden, I = ling::expert_intermediate;

class Workers {
    std::barrier<> sync;
    std::function<void(std::size_t)> job;
    bool stop = false;
    std::vector<std::jthread> threads;
public:
    const std::size_t count;
    explicit Workers(std::size_t n) : sync(n), count(n) {
        for (std::size_t i = 1; i < n; ++i) threads.emplace_back([&, i] {
            for (;;) {
                sync.arrive_and_wait();
                if (stop) return;
                job(i);
                sync.arrive_and_wait();
            }
        });
    }
    ~Workers() { stop = true; sync.arrive_and_wait(); }
    void run(std::function<void(std::size_t)> f) {
        job = std::move(f);
        sync.arrive_and_wait();
        job(0);
        sync.arrive_and_wait();
    }
};

struct Quant {
    std::vector<std::int8_t> q;
    std::vector<float> scale;
    explicit Quant(std::size_t size) : q(size), scale(size / 128) {}
    void prepare(std::span<const A> a) {
        for (std::size_t g = 0; g < a.size() / 128; ++g) {
            float peak = 0;
            for (std::size_t j = 0; j < 128; ++j) peak = std::max(peak, std::abs(float(a[g * 128 + j])));
            scale[g] = peak / 127.0f;
            for (std::size_t j = 0; j < 128; ++j)
                q[g * 128 + j] = peak ? std::nearbyint(float(a[g * 128 + j]) / peak * 127.0f) : 0;
        }
    }
};

__attribute__((target("avx2,avxvnni")))
static __m256i vnni(__m256i sum, __m256i a, __m256i w) {
    return _mm256_dpbusd_avx_epi32(sum, a, w);
}

// Eight output columns at once. Unpack four K codes per column into byte
// lanes and reuse those weights for all rows before reading the next group.
template<bool Trace = false>
__attribute__((target("avx2,fma")))
static void project(const std::uint32_t* w, unsigned bits, const Quant& a, float* output,
                    std::size_t rows, std::size_t n, std::size_t k, std::size_t worker,
                    std::size_t workers, bool use_vnni, float* trace_sum = nullptr,
                    float* trace_scale = nullptr) {
    const auto mask = _mm256_set1_epi32((1u << bits) - 1);
    const auto sign = _mm256_set1_epi8(1u << (bits - 1));
    const auto ones = _mm256_set1_epi16(1);
    const std::size_t groups = k / 128, per_word = 32 / bits, block_words = 16 * (1 + 128 / per_word);
    for (std::size_t col = worker * 8; col < n; col += workers * 8) {
        __m256 total[16];
        for (std::size_t r = 0; r < rows; ++r) total[r] = _mm256_setzero_ps();
        for (std::size_t g = 0; g < groups; ++g) {
            const auto* block = w + (col / 16 * groups + g) * block_words + col % 16;
            const auto ws = _mm256_castsi256_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(block)));
            __m256i sums[16];
            for (std::size_t r = 0; r < rows; ++r) sums[r] = _mm256_setzero_si256();
            for (std::size_t j = 0; j < 128; j += 4) {
                const auto raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 16 * (1 + j / per_word)));
                auto codes = _mm256_setzero_si256();
                for (int b = 0; b < 4; ++b) {
                    auto code = _mm256_and_si256(_mm256_srlv_epi32(raw, _mm256_set1_epi32((j % per_word + b) * bits)), mask);
                    codes = _mm256_or_si256(codes, _mm256_sllv_epi32(code, _mm256_set1_epi32(b * 8)));
                }
                const auto weights = _mm256_sub_epi8(_mm256_xor_si256(codes, sign), sign);
                for (std::size_t r = 0; r < rows; ++r) {
                    std::int32_t word;
                    std::memcpy(&word, a.q.data() + r * k + g * 128 + j, sizeof(word));
                    const auto act = _mm256_set1_epi32(word);
                    const auto abs = _mm256_abs_epi8(act), signed_w = _mm256_sign_epi8(weights, act);
                    sums[r] = use_vnni ? vnni(sums[r], abs, signed_w) :
                        _mm256_add_epi32(sums[r], _mm256_madd_epi16(_mm256_maddubs_epi16(abs, signed_w), ones));
                }
            }
            for (std::size_t r = 0; r < rows; ++r)
                total[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums[r]),
                    _mm256_mul_ps(ws, _mm256_set1_ps(a.scale[r * groups + g])), total[r]);
            if constexpr (Trace) {
                _mm256_storeu_ps(trace_sum + g * n + col, total[0]);
                _mm256_storeu_ps(trace_scale + g * n + col,
                    _mm256_mul_ps(ws, _mm256_set1_ps(a.scale[g])));
            }
        }
        for (std::size_t r = 0; r < rows; ++r) _mm256_storeu_ps(output + r * n + col, total[r]);
    }
}

__attribute__((target("avx2")))
static std::array<std::int32_t, 8> debug_group_dots(
    const std::uint32_t* block, unsigned bits, const std::int8_t* input) {
    const auto mask = _mm256_set1_epi32((1u << bits) - 1);
    const auto sign = _mm256_set1_epi8(1u << (bits - 1));
    auto sum = _mm256_setzero_si256();
    const auto per_word = 32 / bits;
    for (std::size_t j = 0; j < xmx::group_k; j += 4) {
        const auto raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block + 16 * (1 + j / per_word)));
        auto codes = _mm256_setzero_si256();
        for (int b = 0; b < 4; ++b) {
            auto code = _mm256_and_si256(_mm256_srlv_epi32(raw, _mm256_set1_epi32((j % per_word + b) * bits)), mask);
            codes = _mm256_or_si256(codes, _mm256_sllv_epi32(code, _mm256_set1_epi32(b * 8)));
        }
        const auto weights = _mm256_sub_epi8(_mm256_xor_si256(codes, sign), sign);
        std::int32_t word;
        std::memcpy(&word, input + j, sizeof(word));
        const auto act = _mm256_set1_epi32(word);
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(
            _mm256_maddubs_epi16(_mm256_abs_epi8(act), _mm256_sign_epi8(weights, act)), _mm256_set1_epi16(1)));
    }
    std::array<std::int32_t, 8> result{};
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(result.data()), sum);
    return result;
}

template<class F> static double measure(F f) {
    for (int j = 0; j < 4; ++j) f();
    std::vector<double> times;
    for (int j = 0; j < 31; ++j) {
        const auto start = Clock::now();
        f();
        times.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

template<class T> static auto memory(sycl::queue& q, std::size_t n, bool host = false) {
    auto release = [&q](T* p) { sycl::free(p, q); };
    std::unique_ptr<T, decltype(release)> p(host ? sycl::malloc_host<T>(n, q) : sycl::malloc_device<T>(n, q), release);
    if (!p) throw std::bad_alloc();
    return p;
}

struct ling::CpuExpert::Impl {
    Workers workers{6};
    bool use_vnni = __builtin_cpu_supports("avxvnni");
    Quant qi{4 * H}, qd{4 * I};
    std::array<float, 4 * I> gate{}, up{};
    std::array<A, 4 * I> inner{};
};

ling::CpuExpert::CpuExpert() {
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma"))
        throw std::runtime_error("CPU Expert requires AVX2/FMA");
    impl_ = std::make_unique<Impl>();
}

ling::CpuExpert::~CpuExpert() = default;

static float cpu_swiglu(float gate, float up, float limit, ling::SwiGluLimit mode) {
    const auto z = std::exp(-std::abs(gate));
    const auto s = gate * (gate >= 0 ? 1.0f / (1.0f + z) : z / (1.0f + z));
    if (!limit) return s * up;
    return mode == ling::SwiGluLimit::checkpoint ? std::min(s, limit) * std::clamp(up, -limit, limit) :
        std::clamp(s * up, -limit, limit);
}

void ling::CpuExpert::run(Expert w, std::size_t rows, const A* input,
                           float* output, float limit, SwiGluLimit mode) {
    if (!rows || rows > 4 || w.gate.bits != xmx::Bits::i4 ||
        w.up.bits != xmx::Bits::i4 || w.down.bits != xmx::Bits::i4)
        throw std::invalid_argument("CPU Expert requires 1–4 int4 rows");
    auto& s = *impl_;
    s.qi.prepare({input, rows * H});
    s.workers.run([&](auto worker) {
        project(w.gate.packed, 4, s.qi, s.gate.data(), rows, I, H, worker, s.workers.count, s.use_vnni);
        project(w.up.packed, 4, s.qi, s.up.data(), rows, I, H, worker, s.workers.count, s.use_vnni);
        for (std::size_t r = 0; r < rows; ++r)
            for (std::size_t c = worker * 8; c < I; c += s.workers.count * 8)
                for (std::size_t b = 0; b < 8; ++b) {
                    const auto j = r * I + c + b;
                    s.inner[j] = A(cpu_swiglu(s.gate[j], s.up[j], limit, mode));
                }
    });
    s.qd.prepare({s.inner.data(), rows * I});
    s.workers.run([&](auto worker) {
        project(w.down.packed, 4, s.qd, output, rows, H, I, worker, s.workers.count, s.use_vnni);
    });
}

int ling_cold_bench_main(int argc, char** argv) try {
    if (argc != 4) throw std::invalid_argument("usage: maya-ling-cold-bench PACK LAYER EXPERT");
    const auto layer = std::stoul(argv[2]), expert = std::stoul(argv[3]);
    if (layer < 2 || layer >= ling::layers || expert >= ling::expert_count) throw std::invalid_argument("invalid expert");
    const ling::Pack pack(argv[1]);
    const auto prefix = "l." + std::to_string(layer) + ".e." + std::to_string(expert) + ".";
    const auto &g = pack.tensor(prefix + "g", I, H), &u = pack.tensor(prefix + "u", I, H),
               &d = pack.tensor(prefix + "d", H, I);
    const std::array ts{&g, &u, &d};
    for (auto t : ts) if (t->bits != 2 && t->bits != 4) throw std::invalid_argument("expected i2/i4 expert");
    const std::size_t bytes = g.bytes + u.bytes + d.bytes;
    const float limit = layer >= 35 ? 4.0f : 0.0f;
    const bool has_vnni = __builtin_cpu_supports("avxvnni");
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) throw std::runtime_error("AVX2/FMA required");
    const auto devices = ling::arc_devices();
    if (devices.empty()) throw std::runtime_error("no Arc GPU");
    Workers one(1), six(6);
    std::cout << "expert=" << layer << ':' << expert << " bits=" << g.bits << '/' << u.bits << '/' << d.bits
              << " compressed_bytes=" << bytes << " avx_vnni=" << has_vnni << '\n';
    for (std::size_t rows : {1, 2, 4, 8, 16}) {
        std::vector<A> input(rows * H), inner(rows * I);
        for (std::size_t j = 0; j < input.size(); ++j)
            input[j] = A(float(int((j * 71 + j / 127 * 81 + j / 17 * 13) % 255) - 127) / 128);
        std::vector<float> gate(rows * I), up(rows * I), cpu(rows * H), gpu(rows * H);
        Quant qi(rows * H), qd(rows * I);
        auto evaluate = [&](Workers& workers, bool use_vnni) {
            qi.prepare(input);
            workers.run([&](auto worker) {
                project(static_cast<const std::uint32_t*>(pack.data(g)), g.bits, qi, gate.data(), rows, I, H, worker, workers.count, use_vnni);
                project(static_cast<const std::uint32_t*>(pack.data(u)), u.bits, qi, up.data(), rows, I, H, worker, workers.count, use_vnni);
                for (std::size_t r = 0; r < rows; ++r)
                    for (std::size_t c = worker * 8; c < I; c += workers.count * 8)
                        for (std::size_t b = 0; b < 8; ++b) {
                            const auto j = r * I + c + b;
                            inner[j] = A(cpu_swiglu(gate[j], up[j], limit, ling::SwiGluLimit::checkpoint));
                        }
            });
            qd.prepare(inner);
            workers.run([&](auto worker) {
                project(static_cast<const std::uint32_t*>(pack.data(d)), d.bits, qd, cpu.data(), rows, H, I, worker, workers.count, use_vnni);
            });
        };
        const auto avx2 = measure([&] { evaluate(six, false); });
        const auto cpu_reference = cpu;
        const auto avx1 = measure([&] { evaluate(one, false); });
        if (cpu != cpu_reference) throw std::runtime_error("CPU worker counts differ");
        const auto avxv = has_vnni ? measure([&] { evaluate(six, true); }) : 0;
        if (cpu != cpu_reference) throw std::runtime_error("CPU SIMD paths differ");
        std::cout << "rows=" << rows << " avx2_1t_us=" << avx1 << " avx2_6t_us=" << avx2 << " vnni_6t_us=" << avxv << '\n';
        for (const auto& dev : devices) {
            sycl::queue q(dev, sycl::property::queue::in_order{});
            auto host = memory<std::uint32_t>(q, bytes / 4, true), w = memory<std::uint32_t>(q, bytes / 4);
            auto a = memory<A>(q, rows * H), inter = memory<A>(q, rows * I);
            auto sg = memory<float>(q, rows * I), su = memory<float>(q, rows * I), y = memory<float>(q, rows * H);
            auto act = memory<std::int8_t>(q, 2 * rows * H);
            auto scales = memory<float>(q, 2 * rows * H / 128);
            xmx::IntegerScratch scratch{act.get(), scales.get(), 2 * rows * H / 128};
            std::size_t offset = 0;
            std::array<ling::Projection, 3> p{};
            for (std::size_t j = 0; j < ts.size(); ++j) {
                const auto* t = ts[j];
                std::memcpy(host.get() + offset, pack.data(*t), t->bytes);
                p[j] = {t->bits == 2 ? xmx::Bits::i2 : xmx::Bits::i4, w.get() + offset};
                offset += t->bytes / 4;
            }
            q.memcpy(a.get(), input.data(), input.size() * sizeof(A)).wait_and_throw();
            if (rows == 1) {
                // The first 16 output columns' packed groups are contiguous.
                // Test increasing K prefixes against exactly the same words;
                // group zero alone distinguishes multiplication from reduction.
                q.memcpy(w.get(), host.get(), bytes).wait_and_throw();
                for (std::size_t k : std::array<std::size_t, 5>{128, 256, 384, 768, H}) {
                    Quant in(k);
                    in.prepare(std::span(input).first(k));
                    std::array<float, xmx::tile_n> cpu_prefix{}, gpu_prefix{};
                    project(host.get(), g.bits, in, cpu_prefix.data(), 1, xmx::tile_n, k, 0, 1, false);
                    std::vector<float> trace_sum(k / xmx::group_k * xmx::tile_n);
                    std::vector<float> trace_scale(trace_sum.size());
                    std::array<float, xmx::tile_n> traced_prefix{};
                    project<true>(host.get(), g.bits, in, traced_prefix.data(), 1, xmx::tile_n, k, 0, 1, false,
                                  trace_sum.data(), trace_scale.data());
                    if (traced_prefix != cpu_prefix) throw std::runtime_error("AVX tracing changed the result");
                    const xmx::Job prefix{a.get(), w.get(), sg.get(), 1};
                    xmx::multiply_indirect(q, p[0].bits, 1, xmx::tile_n, k, std::span(&prefix, 1),
                                           {}, xmx::Dot::subbyte, &scratch).wait_and_throw();
                    q.memcpy(gpu_prefix.data(), sg.get(), sizeof(gpu_prefix)).wait_and_throw();
                    std::vector<std::int8_t> device_q(k);
                    std::vector<float> device_scale(k / xmx::group_k);
                    q.memcpy(device_q.data(), act.get(), k);
                    q.memcpy(device_scale.data(), scales.get(), device_scale.size() * sizeof(float)).wait_and_throw();
                    std::size_t differing = 0, qdiff = 0, sdiff = 0;
                    std::array<std::size_t, 4> arithmetic_diff{};
                    double max_error = 0;
                    for (std::size_t i = 0; i < cpu_prefix.size(); ++i) {
                        differing += std::bit_cast<std::uint32_t>(cpu_prefix[i]) !=
                                     std::bit_cast<std::uint32_t>(gpu_prefix[i]);
                        max_error = std::max(max_error, std::abs(double(cpu_prefix[i]) - double(gpu_prefix[i])));
                        std::array<float, 4> accum{};
                        std::array<std::int32_t, 2> first_dots{};
                        const auto per_word = 32 / g.bits;
                        const auto block_words = xmx::tile_n * (1 + xmx::group_k / per_word);
                        for (std::size_t group = 0; group < k / xmx::group_k; ++group) {
                            const auto* block = host.get() + group * block_words;
                            const float ws = std::bit_cast<float>(block[i]);
                            const float as = in.scale[group];
                            std::int32_t dot = 0;
                            for (std::size_t t = 0; t < xmx::group_k; ++t) {
                                const auto word = block[xmx::tile_n + t / per_word * xmx::tile_n + i];
                                const auto code = (word >> ((t % per_word) * g.bits)) & ((1u << g.bits) - 1);
                                const auto sign = 1u << (g.bits - 1);
                                dot += in.q[group * xmx::group_k + t] * (int(code ^ sign) - int(sign));
                            }
                            const float value = static_cast<float>(dot);
                            if (group < first_dots.size()) first_dots[group] = dot;
                            volatile float scale = ws * as;
                            volatile float term = value * scale;
                            volatile float weighted = value * ws;
                            volatile float activated = value * as;
                            accum[0] = std::fma(value, scale, accum[0]);
                            accum[1] = accum[1] + term;
                            accum[2] = std::fma(weighted, as, accum[2]);
                            accum[3] = std::fma(activated, ws, accum[3]);
                        }
                        for (std::size_t variant = 0; variant < accum.size(); ++variant)
                            arithmetic_diff[variant] += std::bit_cast<std::uint32_t>(accum[variant]) !=
                                                        std::bit_cast<std::uint32_t>(gpu_prefix[i]);
                        if (k == 256 && cpu_prefix[i] != gpu_prefix[i] && differing == 1) {
                            std::cout << "  first_diff col=" << i << std::hex
                                      << " avx=0x" << std::bit_cast<std::uint32_t>(cpu_prefix[i])
                                      << " gpu=0x" << std::bit_cast<std::uint32_t>(gpu_prefix[i])
                                      << " scalar=0x" << std::bit_cast<std::uint32_t>(accum[0]) << std::dec << '\n';
                            std::array<float, 2> group_output{}, group_scale{};
                            for (std::size_t group = 0; group < k / xmx::group_k; ++group) {
                                const auto per_word = 32 / g.bits;
                                const auto block_words = xmx::tile_n * (1 + xmx::group_k / per_word);
                                const auto* block = host.get() + group * block_words;
                                const auto dots = debug_group_dots(block + (i / 8) * 8, g.bits,
                                                                  in.q.data() + group * xmx::group_k);
                                Quant one(xmx::group_k);
                                std::copy_n(in.q.data() + group * xmx::group_k, xmx::group_k, one.q.data());
                                one.scale[0] = in.scale[group];
                                std::array<float, xmx::tile_n> output{};
                                project(block, g.bits, one, output.data(), 1, xmx::tile_n, xmx::group_k, 0, 1, false);
                                group_output[group] = output[i];
                                group_scale[group] = std::bit_cast<float>(block[i]) * one.scale[0];
                                std::cout << "  group=" << group << " avx_dot=" << dots[i % 8]
                                          << " scalar_dot=" << first_dots[group] << std::hex
                                          << " single=0x" << std::bit_cast<std::uint32_t>(output[i])
                                          << " scale=0x" << std::bit_cast<std::uint32_t>(group_scale[group])
                                          << " avx_accum=0x" << std::bit_cast<std::uint32_t>(trace_sum[group * 16 + i])
                                          << " avx_scale=0x" << std::bit_cast<std::uint32_t>(trace_scale[group * 16 + i])
                                          << std::dec << '\n';
                            }
                            const auto combined = std::fma(static_cast<float>(first_dots[1]), group_scale[1], group_output[0]);
                            std::cout << "  reconstructed=0x" << std::hex
                                      << std::bit_cast<std::uint32_t>(combined) << std::dec << '\n';
                        }
                    }
                    for (std::size_t i = 0; i < k; ++i) qdiff += in.q[i] != device_q[i];
                    for (std::size_t i = 0; i < device_scale.size(); ++i)
                        sdiff += std::bit_cast<std::uint32_t>(in.scale[i]) !=
                                 std::bit_cast<std::uint32_t>(device_scale[i]);
                    std::cout << "  prefix_k=" << k << " unequal=" << differing << '/' << xmx::tile_n
                              << " max_abs=" << max_error << " q_diff=" << qdiff << " scale_diff=" << sdiff
                              << " math_diff_fma_scale/separate/fma_w/fma_a="
                              << arithmetic_diff[0] << '/' << arithmetic_diff[1] << '/'
                              << arithmetic_diff[2] << '/' << arithmetic_diff[3] << '\n';
                }
            }
            ling::ExpertJob job{{p[0], p[1], p[2]}, a.get(), {sg.get(), su.get(), inter.get()}, y.get(), limit, rows};
            auto ff = [&] {
                ling::expert_ffn_batch(q, std::span(&job, 1), rows, H, I, ling::SwiGluLimit::checkpoint,
                    {}, xmx::Dot::subbyte, &scratch).wait_and_throw();
            };
            const auto cold = measure([&] { q.memcpy(w.get(), host.get(), bytes); ff(); });
            const auto hot = measure(ff);
            q.memcpy(gpu.data(), y.get(), gpu.size() * sizeof(float)).wait_and_throw();
            std::vector<float> gpu_gate(rows * I), gpu_up(rows * I);
            std::vector<A> gpu_inner(rows * I);
            q.memcpy(gpu_gate.data(), sg.get(), gpu_gate.size() * sizeof(float));
            q.memcpy(gpu_up.data(), su.get(), gpu_up.size() * sizeof(float));
            q.memcpy(gpu_inner.data(), inter.get(), gpu_inner.size() * sizeof(A)).wait_and_throw();
            auto compare = [](std::string_view label, const auto& expected, const auto& actual) {
                std::size_t different = 0;
                double max_error = 0;
                for (std::size_t j = 0; j < expected.size(); ++j) {
                    const auto a = float(expected[j]), b = float(actual[j]);
                    if (!std::isfinite(a) || !std::isfinite(b))
                        throw std::runtime_error("nonfinite intermediate");
                    different += std::bit_cast<std::uint32_t>(a) != std::bit_cast<std::uint32_t>(b);
                    max_error = std::max(max_error, std::abs(double(a) - double(b)));
                }
                std::cout << "  " << label << " unequal=" << different << '/' << expected.size()
                          << " max_abs=" << max_error << '\n';
            };
            compare("gate", gate, gpu_gate);
            compare("up", up, gpu_up);
            compare("swiglu_bf16", inner, gpu_inner);
            Quant gpu_qd(rows * I);
            gpu_qd.prepare(gpu_inner);
            compare("down_input_cpu_requant_q8", qd.q, gpu_qd.q);
            compare("down_input_cpu_requant_scale", qd.scale, gpu_qd.scale);
            std::vector<std::int8_t> device_q(rows * I);
            std::vector<float> device_scale(rows * I / xmx::group_k);
            q.memcpy(device_q.data(), act.get(), device_q.size());
            q.memcpy(device_scale.data(), scales.get(), device_scale.size() * sizeof(float)).wait_and_throw();
            compare("down_input_device_q8", qd.q, device_q);
            compare("down_input_device_scale", qd.scale, device_scale);
            double error = 0, dot = 0, cn = 0, gn = 0;
            std::size_t different = 0;
            for (std::size_t j = 0; j < gpu.size(); ++j) {
                const double x = cpu[j], v = gpu[j];
                if (!std::isfinite(x) || !std::isfinite(v)) throw std::runtime_error("nonfinite result");
                different += std::bit_cast<std::uint32_t>(cpu[j]) != std::bit_cast<std::uint32_t>(gpu[j]);
                error = std::max(error, std::abs(x - v));
                dot += x * v; cn += x * x; gn += v * v;
            }
            const auto cosine = dot / std::sqrt(cn * gn);
            std::cout << dev.get_info<sycl::info::device::name>() << " cold_us=" << cold << " hot_us=" << hot
                      << " different=" << different << '/' << gpu.size() << " max_abs=" << error
                      << " cosine=" << cosine << std::endl;
            if (!(cosine > 0.999)) throw std::runtime_error("CPU/DPAS parity failed");
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
