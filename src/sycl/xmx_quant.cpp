#include "xmx_quant.hpp"
#include "xmx_vq4d_lut.hpp"

#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace maya::xmx {
namespace {

namespace mx = sycl::ext::oneapi::experimental::matrix;
namespace es = sycl::ext::intel::esimd;
constexpr std::size_t tile_k = 16;
constexpr std::size_t sg_size = 16;
constexpr std::size_t vnni = 2; // bfloat16: interleave pairs of K rows.
constexpr std::size_t split_k_parts = 4;

static_assert(group_k % tile_k == 0 && sg_size == tile_n);

constexpr std::size_t blocks(std::size_t x, std::size_t width) {
    return x / width + (x % width != 0);
}

std::size_t checked_product(std::size_t a, std::size_t b) {
    if (!a || !b) {
        throw std::invalid_argument("empty XMX matrix");
    }
    if (a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error("XMX matrix size overflow");
    }
    return a * b;
}

unsigned bit_count(Bits bits) {
    switch (bits) {
        case Bits::i2: return 2;
        case Bits::i4: return 4;
        case Bits::i8: return 8;
        case Bits::bf16: break; // not a group-scaled integer format
    }
    throw std::invalid_argument("unsupported XMX weight bit width");
}

template <std::size_t M>
struct alignas(64) TileStorage {
    alignas(64) Activation a[M * tile_k];
    alignas(64) Activation b[tile_k * tile_n];
    alignas(64) float c[M * tile_n];
};

struct Jobs {
    std::array<Job, max_jobs> items{};
    std::array<std::uint8_t, max_jobs> input_slot{}, input_source{};
    std::size_t input_count = 0;

    const Job& operator[](std::size_t i) const { return items[i]; }
};
static_assert(max_jobs <= 255);

struct PreparedJobs {
    std::array<PreparedJob, max_jobs> items{};
    const PreparedJob& operator[](std::size_t i) const { return items[i]; }
};

struct ActivationSlots {
    std::array<ActivationSlot, max_jobs> items{};
    const ActivationSlot& operator[](std::size_t i) const { return items[i]; }
};

struct FusedJobs {
    std::array<FusedSwigluJob, max_jobs> items{};
    const FusedSwigluJob& operator[](std::size_t i) const { return items[i]; }
};

struct DevPreparedJobs {
    const PreparedJob* ptr{};
    const PreparedJob& operator[](std::size_t i) const { return ptr[i]; }
};

struct DevFusedJobs {
    const FusedSwigluJob* ptr{};
    const FusedSwigluJob& operator[](std::size_t i) const { return ptr[i]; }
};

template <typename Group>
float quantize_group(Group sg, const Activation* source, std::size_t count, std::int8_t* packed) {
    const auto lane = sg.get_local_linear_id();
    float values[group_k / sg_size], peak = 0;
    bool bad = false;
    for (std::size_t t = 0; t < group_k / sg_size; ++t) {
        const auto k = t * sg_size + lane;
        const float v = k < count ? static_cast<float>(source[k]) : 0.0f;
        values[t] = v;
        bad |= !sycl::isfinite(v);
        peak = sycl::fmax(peak, sycl::fabs(v));
    }
    peak = sycl::reduce_over_group(sg, peak, sycl::maximum<float>());
    const bool invalid = sycl::any_of_group(sg, bad);
    const float inv = peak > 0 ? 127.0f / peak : 0.0f;
    for (std::size_t t = 0; t < group_k / sg_size; ++t) {
        packed[t * sg_size + lane] = peak > 0 && !invalid
            ? static_cast<std::int8_t>(sycl::rint(values[t] * inv)) : 0;
    }
    return invalid ? sycl::nan(0u) : peak / 127.0f;
}

template <int Mode> // 0 = single/strided, 1 = Jobs, 2 = ActivationSlots
sycl::event prepare_integer_impl(sycl::queue& queue, std::size_t matrices, std::size_t rows,
                                 std::size_t inputs, const Activation* a_base, std::size_t a_stride,
                                 const Jobs& jobs, const ActivationSlots& slots, IntegerScratch& scratch,
                                 const std::vector<sycl::event>& deps) {
    const auto groups = blocks(inputs, group_k);
    const auto padded = row_pad(rows);
    const auto sources = Mode == 1 ? jobs.input_count : matrices;
    const auto count = checked_product(checked_product(sources, padded), groups);
    if (!scratch.values || !scratch.scales || count > scratch.groups ||
        reinterpret_cast<std::uintptr_t>(scratch.values) % 16) {
        throw std::invalid_argument("insufficient or unaligned integer XMX activation scratch");
    }
    auto* q = scratch.values;
    auto* scales = scratch.scales;
    auto dependencies = deps;
    if (scratch.busy) dependencies.push_back(*scratch.busy);
    constexpr std::size_t wg_groups = 8;
    const auto total_groups = blocks(count, wg_groups) * wg_groups;
    const auto work = checked_product(total_groups, sg_size);
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(dependencies);
        handler.parallel_for(sycl::nd_range<1>(work, wg_groups * sg_size),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_size)]] {
                const auto sg = item.get_sub_group();
                const auto i = item.get_group_linear_id() * wg_groups + sg.get_group_linear_id();
                if (i >= count) return;
                const auto r = i / groups % padded;
                const auto batch = i / groups / padded;
                const auto k = (i % groups) * group_k;
                const auto* a = Mode == 1 ? jobs[jobs.input_source[batch]].input
                              : Mode == 2 ? slots[batch].input
                              : a_base + batch * a_stride;
                const auto live_rows = Mode == 1 ? jobs[jobs.input_source[batch]].rows
                                     : Mode == 2 ? slots[batch].rows
                                     : rows;
                const auto len = r < live_rows ? sycl::min(group_k, inputs - k) : 0;
                const auto* source = r < live_rows ? a + r * inputs + k : a;
                const float scale = quantize_group(sg, source, len, q + i * group_k);
                if (sg.leader()) scales[i] = scale;
            });
    });
}

template <unsigned B, std::size_t M, bool Indirect, bool Prepared = false>
sycl::event submit_integer(sycl::queue& queue, std::size_t matrices, std::size_t rows, std::size_t outputs,
                           std::size_t inputs, const Activation* a_base, std::size_t a_stride,
                           const std::uint32_t* weights, float* c_base, std::size_t c_stride,
                           const std::vector<sycl::event>& deps, const Jobs& jobs,
                           const std::int8_t* prepared = nullptr, const float* scales = nullptr) {
    constexpr unsigned values_per_word = 32 / B, mask = (1u << B) - 1;
    constexpr std::size_t k_tile = 32, interleave = 4, block_words = tile_n * (1 + group_k / values_per_word);
    static_assert(k_tile % values_per_word == 0 && group_k % k_tile == 0);
    struct alignas(64) Storage {
        alignas(64) std::int8_t a[(Prepared && M > 1) ? 1 : M * group_k];
        alignas(64) std::uint32_t b[B == 8 ? 1 : group_k * tile_n / interleave];
        alignas(64) std::int32_t c[M * tile_n];
    };
    const auto groups = blocks(inputs, group_k);
    const auto n_tiles = blocks(outputs, tile_n);
    const auto work_items = checked_product(n_tiles, sg_size);
    const auto m_tiles = blocks(rows, M);
    const auto padded = row_pad(rows);
#ifdef MAYA_SYCL_NO_JOINT_MATRIX
    (void)queue; (void)matrices; (void)outputs; (void)inputs; (void)a_base; (void)a_stride;
    (void)weights; (void)c_base; (void)c_stride; (void)deps; (void)jobs; (void)prepared; (void)scales;
    (void)groups; (void)n_tiles; (void)work_items; (void)m_tiles; (void)padded;
    throw std::runtime_error("legacy joint_matrix integer path disabled for arl-h/Xe-LPG+ AOT builds; use --xmx-dot subbyte");
#else
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        sycl::local_accessor<Storage, 1> slm(1, handler);
        handler.parallel_for(sycl::nd_range<3>({matrices, m_tiles, work_items}, {1, 1, sg_size}),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(sg_size)]] {
                using Group = sycl::sub_group;
                using sycl::access::address_space;
                using sycl::access::decorated;
                const auto sg = item.get_sub_group();
                const auto lane = sg.get_local_linear_id();
                const auto batch = item.get_group(0), row = item.get_group(1) * M;
                const auto live_rows = Indirect ? jobs[batch].rows : rows;
                if (row >= live_rows) return;
                const auto nt = item.get_group(2), col = nt * tile_n;
                const auto* a = Indirect ? jobs[batch].input : a_base + batch * a_stride;
                const auto* w_base = Indirect ? jobs[batch].weights : weights + batch * n_tiles * groups * block_words;
                auto* c = Indirect ? jobs[batch].output : c_base + batch * c_stride;
                auto& local = slm[0];
                auto c_slm = sycl::address_space_cast<address_space::local_space, decorated::no>(local.c);
                mx::joint_matrix<Group, std::int8_t, mx::use::a, M, k_tile, mx::layout::row_major> x;
                mx::joint_matrix<Group, std::int8_t, mx::use::b, k_tile, tile_n, mx::layout::ext_intel_packed> w;
                mx::joint_matrix<Group, std::int32_t, mx::use::accumulator, M, tile_n> acc;
                float total[M]{};
                for (std::size_t g = 0; g < groups; ++g) {
                    const auto* block = w_base + (nt * groups + g) * block_words;
                    const auto base = g * group_k;
                    const auto count = sycl::min(group_k, inputs - base);
                    const float w_scale = sycl::bit_cast<float>(block[lane]);
                    float a_scale[M];
                    const auto a_matrix = Prepared && Indirect ? jobs.input_slot[batch] : batch;
                    const auto a_group = (a_matrix * padded + row) * groups + g;
                    for (std::size_t r = 0; r < M; ++r) {
                        if constexpr (Prepared) {
                            a_scale[r] = scales[a_group + r * groups];
                        } else {
                            const bool valid_row = r < live_rows - row;
                            const auto* source = valid_row ? a + (row + r) * inputs + base : a;
                            a_scale[r] = quantize_group(sg, source, valid_row ? count : 0,
                                                        local.a + r * group_k);
                        }
                    }
                    mx::joint_matrix_fill(sg, acc, 0);
                    if constexpr (B != 8) {
                        const auto words = blocks(count, k_tile) * k_tile / values_per_word;
                        for (std::size_t p = 0; p < words; ++p) {
                            const auto word = block[tile_n + p * tile_n + lane];
                            constexpr auto vnni_words = values_per_word / interleave;
                            constexpr auto signs = (1u << (B - 1)) * 0x01010101u;
                            constexpr auto guard = 0x80808080u;
                            for (std::size_t j = 0; j < vnni_words; ++j) {
                                const auto four = word >> (j * interleave * B);
                                const auto bytes = (four & mask) |
                                    (((four >> B) & mask) << 8) |
                                    (((four >> (2 * B)) & mask) << 16) |
                                    (((four >> (3 * B)) & mask) << 24);
                                local.b[(p * vnni_words + j) * tile_n + lane] =
                                    (((bytes ^ signs) | guard) - signs) ^ guard;
                            }
                        }
                    }
                    if constexpr (Prepared && M == 1) {
                        for (std::size_t t = 0; t < group_k / sg_size; ++t) {
                            const auto idx = t * sg_size + lane;
                            local.a[idx] = prepared[a_group * group_k + idx];
                        }
                    }
                    if (!Prepared || M == 1 || B != 8) sycl::group_barrier(sg);
                    for (std::size_t k = 0; k < count; k += k_tile) {
                        if constexpr (Prepared && M > 1) {
                            const auto a_ptr = sycl::address_space_cast<address_space::global_space, decorated::no>(
                                prepared + a_group * group_k + k);
                            mx::joint_matrix_load(sg, x, a_ptr, groups * group_k);
                        } else {
                            const auto a_slm = sycl::address_space_cast<address_space::local_space, decorated::no>(
                                local.a + k);
                            mx::joint_matrix_load(sg, x, a_slm, group_k);
                        }
                        if constexpr (B == 8) {
                            const auto* tile = reinterpret_cast<const std::int8_t*>(
                                block + tile_n + k / interleave * tile_n);
                            const auto ptr = sycl::address_space_cast<address_space::global_space, decorated::no>(tile);
                            mx::joint_matrix_load(sg, w, ptr, tile_n * interleave);
                        } else {
                            const auto ptr = sycl::address_space_cast<address_space::local_space, decorated::no>(
                                reinterpret_cast<const std::int8_t*>(local.b + k / interleave * tile_n));
                            mx::joint_matrix_load(sg, w, ptr, tile_n * interleave);
                        }
                        mx::joint_matrix_mad(sg, acc, x, w, acc);
                    }
                    mx::joint_matrix_store(sg, acc, c_slm, tile_n, mx::layout::row_major);
                    sycl::group_barrier(sg);
                    for (std::size_t r = 0; r < M; ++r) {
                        total[r] = sycl::fma(static_cast<float>(local.c[r * tile_n + lane]),
                                             w_scale * a_scale[r], total[r]);
                    }
                }
                if (lane < outputs - col) {
                    for (std::size_t r = 0; r < M && r < live_rows - row; ++r) {
                        c[(row + r) * outputs + col + lane] = total[r];
                    }
                }
            });
    });
#endif
}

template <int Words>
ESIMD_INLINE es::simd<std::uint32_t, Words> load_b_tile(const std::uint32_t* ptr) {
    if constexpr (Words <= 64) {
        return es::block_load<std::uint32_t, Words>(ptr);
    } else {
        es::simd<std::uint32_t, Words> out;
        out.template select<64, 1>(0) = es::block_load<std::uint32_t, 64>(ptr);
        out.template select<Words - 64, 1>(64) = es::block_load<std::uint32_t, Words - 64>(ptr + 64);
        return out;
    }
}

// Battlemage Xe2 ESIMD integer DPAS kernel for s2, s4, and s8 weights.
// Supports MR (1 or 2) M_DPAS-row tiles and NR (1, 2, or 4) 16-col N-tiles per thread.
ESIMD_INLINE es::simd<float, tile_n> scaled_accumulate(
    es::simd<float, tile_n> value, es::simd<float, tile_n> scale, es::simd<float, tile_n> acc) {
    // Do not let M=1 and M=4 code generation choose different multiply/add
    // contraction. Tiny differences can cross the next BF16/INT8 boundary.
    return sycl::ext::intel::experimental::esimd::fma(value, scale, acc);
}

template <unsigned B, int M_DPAS, int MR, int NR, int IndirectMode, typename PJobs = PreparedJobs>
sycl::event submit_esimd_quant(sycl::queue& queue, std::size_t matrices, std::size_t rows, std::size_t outputs,
                               std::size_t inputs, const std::uint32_t* weights, float* c_base, std::size_t c_stride,
                               const Jobs& jobs, const PJobs& pjobs, const IntegerScratch& scratch,
                               const std::vector<sycl::event>& deps, std::size_t a_slot_base = 0) {
    static_assert(B == 2 || B == 4 || B == 8);
    static_assert(MR == 1 || (MR == 2 && M_DPAS == 8));
    using Precision = es::xmx::dpas_argument_type;
    constexpr auto precision = B == 2 ? Precision::s2 : B == 4 ? Precision::s4 : Precision::s8;
    constexpr int k_tile = 32, pack = 32 / B;
    constexpr int block_words = tile_n * (1 + group_k / pack);
    constexpr int a_words = k_tile / 4, b_words = k_tile * tile_n / pack;
    constexpr int m_block = MR * M_DPAS;
    const auto groups = blocks(inputs, group_k);
    const auto n_tiles = blocks(outputs, tile_n);
    const auto n_blocks = blocks(n_tiles, NR);
    const auto m_blocks = blocks(rows, m_block);
    const auto padded = row_pad(rows);
    const std::size_t wg_n = (n_blocks >= 4 && n_blocks % 4 == 0) ? 4 : (n_blocks >= 2 && n_blocks % 2 == 0) ? 2 : 1;
    const auto* a = scratch.values;
    const auto* a_scales = scratch.scales;
    const auto grf_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<(MR == 2 || NR >= 2) ? 256 : 128>};
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<3>({matrices, m_blocks, n_blocks}, {1, 1, wg_n}), grf_props,
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
                const auto batch = item.get_group(0);
                const auto row = item.get_group(1) * m_block;
                const auto live_rows = IndirectMode == 1 ? jobs[batch].rows
                                     : IndirectMode == 2 ? pjobs[batch].rows
                                     : rows;
                if (row >= live_rows) return;
                const auto nt_base = item.get_global_id(2) * NR;
                if (nt_base >= n_tiles) return;
                const auto* b = IndirectMode == 1 ? jobs[batch].weights
                              : IndirectMode == 2 ? pjobs[batch].weights
                              : weights + batch * n_tiles * groups * block_words;
                auto* c = IndirectMode == 1 ? jobs[batch].output
                        : IndirectMode == 2 ? pjobs[batch].output
                        : c_base + batch * c_stride;
                const auto a_matrix = IndirectMode == 1 ? jobs.input_slot[batch]
                                    : IndirectMode == 2 ? pjobs[batch].input_slot
                                    : a_slot_base + batch;
                const bool has_hi = (MR == 2) && (row + M_DPAS < live_rows);

                es::simd<float, MR * NR * M_DPAS * tile_n> total(0.0f);
                for (std::size_t g = 0; g < groups; ++g) {
                    const auto group_lo = (a_matrix * padded + row) * groups + g;
                    const auto group_hi = group_lo + M_DPAS * groups;

                    es::simd<float, MR * M_DPAS> a_scale;
                    #pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        if (m == 0 || has_hi) {
                            const auto grp = m == 0 ? group_lo : group_hi;
                            #pragma unroll
                            for (int r = 0; r < M_DPAS; ++r) {
                                a_scale[m * M_DPAS + r] = a_scales[grp + r * groups];
                            }
                        }
                    }

                    es::simd<float, NR * tile_n> w_scale;
                    #pragma unroll
                    for (int n = 0; n < NR; ++n) {
                        const auto nt = nt_base + n;
                        if (nt < n_tiles) {
                            const auto* blk = b + (nt * groups + g) * block_words;
                            w_scale.template select<tile_n, 1>(n * tile_n) =
                                es::block_load<float, tile_n>(reinterpret_cast<const float*>(blk));
                        }
                    }

                    es::simd<std::int32_t, MR * NR * M_DPAS * tile_n> acc(0);
                    if constexpr (M_DPAS == 1 && MR == 1 && NR == 1 && (B == 2 || B == 4)) {
                        // Batch-1 decode fast path: 128B single load of A + 4-way parallel B loads for max GDDR6 MLP.
                        const auto* a_ptr = reinterpret_cast<const std::uint32_t*>(a + group_lo * group_k);
                        auto ax_all = es::block_load<std::uint32_t, 4 * a_words>(a_ptr);
                        const auto* blk = b + (nt_base * groups + g) * block_words + tile_n;
                        constexpr int step_w = k_tile / pack * tile_n;
                        auto bw0 = load_b_tile<b_words>(blk);
                        auto bw1 = load_b_tile<b_words>(blk + step_w);
                        auto bw2 = load_b_tile<b_words>(blk + 2 * step_w);
                        auto bw3 = load_b_tile<b_words>(blk + 3 * step_w);
                        acc = es::xmx::dpas<8, 1, std::int32_t, std::int32_t, std::uint32_t, std::uint32_t,
                                            precision, Precision::s8>(acc, bw0, ax_all.template select<a_words, 1>(0).read());
                        acc = es::xmx::dpas<8, 1, std::int32_t, std::int32_t, std::uint32_t, std::uint32_t,
                                            precision, Precision::s8>(acc, bw1, ax_all.template select<a_words, 1>(a_words).read());
                        acc = es::xmx::dpas<8, 1, std::int32_t, std::int32_t, std::uint32_t, std::uint32_t,
                                            precision, Precision::s8>(acc, bw2, ax_all.template select<a_words, 1>(2 * a_words).read());
                        acc = es::xmx::dpas<8, 1, std::int32_t, std::int32_t, std::uint32_t, std::uint32_t,
                                            precision, Precision::s8>(acc, bw3, ax_all.template select<a_words, 1>(3 * a_words).read());
                    } else if constexpr (M_DPAS == 1 && MR == 1 && NR == 1 && B == 8) {
                        // Batch-1 int8 decode fast path: single 128B A load + 2-stage pipelined B loads.
                        const auto* a_ptr = reinterpret_cast<const std::uint32_t*>(a + group_lo * group_k);
                        auto ax_all = es::block_load<std::uint32_t, 4 * a_words>(a_ptr);
                        const auto* blk = b + (nt_base * groups + g) * block_words + tile_n;
                        constexpr int step_w = k_tile / pack * tile_n;
                        auto bw0 = load_b_tile<b_words>(blk);
                        auto bw1 = load_b_tile<b_words>(blk + step_w);
                        acc = es::xmx::dpas<8, 1, std::int32_t, std::int32_t, std::uint32_t, std::uint32_t,
                                            precision, Precision::s8>(acc, bw0, ax_all.template select<a_words, 1>(0).read());
                        acc = es::xmx::dpas<8, 1, std::int32_t, std::int32_t, std::uint32_t, std::uint32_t,
                                            precision, Precision::s8>(acc, bw1, ax_all.template select<a_words, 1>(a_words).read());
                        auto bw2 = load_b_tile<b_words>(blk + 2 * step_w);
                        auto bw3 = load_b_tile<b_words>(blk + 3 * step_w);
                        acc = es::xmx::dpas<8, 1, std::int32_t, std::int32_t, std::uint32_t, std::uint32_t,
                                            precision, Precision::s8>(acc, bw2, ax_all.template select<a_words, 1>(2 * a_words).read());
                        acc = es::xmx::dpas<8, 1, std::int32_t, std::int32_t, std::uint32_t, std::uint32_t,
                                            precision, Precision::s8>(acc, bw3, ax_all.template select<a_words, 1>(3 * a_words).read());
                    } else if constexpr (M_DPAS == 1 && MR == 1 && NR == 2) {
                        // Batch-1 wide-N decode fast path (lm_head, qkv, q_gate, hc_up):
                        // single 128B A load reused across both N-tiles + paired B-tile loads per k-step.
                        const auto* a_ptr = reinterpret_cast<const std::uint32_t*>(a + group_lo * group_k);
                        auto ax_all = es::block_load<std::uint32_t, 4 * a_words>(a_ptr);
                        const auto* blk0 = b + (nt_base * groups + g) * block_words + tile_n;
                        const bool has_nt1 = (nt_base + 1) < n_tiles;
                        const auto* blk1 = has_nt1 ? (b + ((nt_base + 1) * groups + g) * block_words + tile_n) : blk0;
                        constexpr int step_w = k_tile / pack * tile_n;
                        #pragma unroll
                        for (int ks = 0; ks < 4; ++ks) {
                            auto a_slice = ax_all.template select<a_words, 1>(ks * a_words).read();
                            auto bw0 = load_b_tile<b_words>(blk0 + ks * step_w);
                            auto bw1 = has_nt1 ? load_b_tile<b_words>(blk1 + ks * step_w) : bw0;
                            auto c0 = acc.template select<tile_n, 1>(0);
                            c0 = es::xmx::dpas<8, 1, std::int32_t, std::int32_t, std::uint32_t, std::uint32_t,
                                               precision, Precision::s8>(c0.read(), bw0, a_slice);
                            if (has_nt1) {
                                auto c1 = acc.template select<tile_n, 1>(tile_n);
                                c1 = es::xmx::dpas<8, 1, std::int32_t, std::int32_t, std::uint32_t, std::uint32_t,
                                                   precision, Precision::s8>(c1.read(), bw1, a_slice);
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int k = 0; k < static_cast<int>(group_k); k += k_tile) {
                            es::simd<std::uint32_t, MR * M_DPAS * a_words> ax(0u);
                            #pragma unroll
                            for (int m = 0; m < MR; ++m) {
                                if (m == 0 || has_hi) {
                                    const auto grp = m == 0 ? group_lo : group_hi;
                                    const auto row_base = row + m * M_DPAS;
                                    #pragma unroll
                                    for (int r = 0; r < M_DPAS; ++r) {
                                        if (row_base + r < live_rows) {
                                            const auto* ptr = reinterpret_cast<const std::uint32_t*>(
                                                a + (grp + r * groups) * group_k + k);
                                            ax.template select<a_words, 1>((m * M_DPAS + r) * a_words) =
                                                es::block_load<std::uint32_t, a_words>(ptr);
                                        }
                                    }
                                }
                            }
                            #pragma unroll
                            for (int n = 0; n < NR; ++n) {
                                const auto nt = nt_base + n;
                                if (nt < n_tiles) {
                                    const auto* blk = b + (nt * groups + g) * block_words;
                                    auto bw = load_b_tile<b_words>(blk + tile_n + k / pack * tile_n);
                                    #pragma unroll
                                    for (int m = 0; m < MR; ++m) {
                                        if (m == 0 || has_hi) {
                                            auto c_slice = acc.template select<M_DPAS * tile_n, 1>(
                                                (m * NR + n) * M_DPAS * tile_n);
                                            auto a_slice = ax.template select<M_DPAS * a_words, 1>(
                                                m * M_DPAS * a_words);
                                            c_slice = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                                                    std::uint32_t, std::uint32_t,
                                                                    precision, Precision::s8>(
                                                c_slice.read(), bw, a_slice.read());
                                        }
                                    }
                                }
                            }
                        }
                    }

                    #pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        if (m == 0 || has_hi) {
                            #pragma unroll
                            for (int n = 0; n < NR; ++n) {
                                const auto nt = nt_base + n;
                                if (nt < n_tiles) {
                                    auto ws = w_scale.template select<tile_n, 1>(n * tile_n);
                                    #pragma unroll
                                    for (int r = 0; r < M_DPAS; ++r) {
                                        const int idx = ((m * NR + n) * M_DPAS + r) * tile_n;
                                        es::simd<float, tile_n> val = acc.template select<tile_n, 1>(idx).read();
                                        total.template select<tile_n, 1>(idx) = scaled_accumulate(
                                            val, ws * a_scale[m * M_DPAS + r],
                                            total.template select<tile_n, 1>(idx).read());
                                    }
                                }
                            }
                        }
                    }
                }

                const bool c_aligned = (reinterpret_cast<std::uintptr_t>(c) % 16 == 0) && (outputs % 4 == 0);
                es::simd<std::uint32_t, tile_n> lanes(0, 1);
                #pragma unroll
                for (int n = 0; n < NR; ++n) {
                    const auto nt = nt_base + n;
                    if (nt >= n_tiles) break;
                    const auto col = nt * tile_n;
                    const auto rem = outputs - col;
                    const bool full_tile = c_aligned && (rem >= tile_n);
                    es::simd_mask<tile_n> valid = lanes < static_cast<std::uint32_t>(rem > tile_n ? tile_n : rem);
                    #pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        if (m == 1 && !has_hi) break;
                        const auto row_base = row + m * M_DPAS;
                        #pragma unroll
                        for (int r = 0; r < M_DPAS; ++r) {
                            if (row_base + r < live_rows) {
                                const int idx = ((m * NR + n) * M_DPAS + r) * tile_n;
                                es::simd<float, tile_n> val = total.template select<tile_n, 1>(idx).read();
                                float* dst = c + (row_base + r) * outputs + col;
                                if (full_tile) {
                                    es::block_store<float, tile_n>(dst, val);
                                } else {
                                    es::scatter<float, tile_n>(dst, lanes * sizeof(float), val, valid);
                                }
                            }
                        }
                    }
                }
            });
    });
}

template <int Words>
ESIMD_INLINE void slm_store_b_tile(std::uint32_t byte_off, es::simd<std::uint32_t, Words>& v) {
    if constexpr (Words <= 64) {
        es::slm_block_store<std::uint32_t, Words>(byte_off, v);
    } else {
        es::slm_block_store<std::uint32_t, 64>(byte_off, v.template select<64, 1>(0).read());
        es::slm_block_store<std::uint32_t, Words - 64>(byte_off + 256u, v.template select<Words - 64, 1>(64).read());
    }
}

template <int Words>
ESIMD_INLINE es::simd<std::uint32_t, Words> slm_load_b_tile(std::uint32_t byte_off) {
    if constexpr (Words <= 64) {
        return es::slm_block_load<std::uint32_t, Words>(byte_off);
    } else {
        es::simd<std::uint32_t, Words> out;
        out.template select<64, 1>(0) = es::slm_block_load<std::uint32_t, 64>(byte_off);
        out.template select<Words - 64, 1>(64) = es::slm_block_load<std::uint32_t, Words - 64>(byte_off + 256u);
        return out;
    }
}

// Battlemage Xe2 2D Workgroup (WG_M x 4 threads, WG_M*16 rows x 128 cols, MR=2, NR=2) + double-buffered SLM
// cooperative tiling for Prefill. WG_M=4 (64x128) doubles B-tile SLM reuse across 4 M-threads at batch >= 64.
template <unsigned B, int IndirectMode, int WG_M = 2, typename PJobs = PreparedJobs>
sycl::event submit_esimd_quant_slm(sycl::queue& queue, std::size_t matrices, std::size_t rows, std::size_t outputs,
                                   std::size_t inputs, const std::uint32_t* weights, float* c_base, std::size_t c_stride,
                                   const Jobs& jobs, const PJobs& pjobs, const IntegerScratch& scratch,
                                   const std::vector<sycl::event>& deps, std::size_t a_slot_base = 0) {
    static_assert(B == 2 || B == 4 || B == 8);
    static_assert(WG_M == 2 || WG_M == 4);
    using Precision = es::xmx::dpas_argument_type;
    constexpr auto precision = B == 2 ? Precision::s2 : B == 4 ? Precision::s4 : Precision::s8;
    constexpr int M_DPAS = 8, MR = 2, NR = 2, WG_N = 4;
    constexpr int m_block = MR * M_DPAS;          // 16 rows/thread
    constexpr int wg_rows = WG_M * m_block;       // 32 or 64 rows/wg
    constexpr int wg_ntiles = WG_N * NR;          // 8 N-tiles (128 cols)/wg
    constexpr int k_tile = 32, pack = 32 / B;
    constexpr int K_UNROLL = (WG_M == 4) ? 2 : 1; // WG_M=4: 16 threads load 2x8 B-tiles (64 K / barrier)
    constexpr int block_words = tile_n * (1 + group_k / pack);
    constexpr int a_words = k_tile / 4;           // 8 uint32/row (32 B)
    constexpr int b_words = k_tile * tile_n / pack;
    constexpr std::uint32_t a_step_bytes = wg_rows * a_words * sizeof(std::uint32_t);      // 1024 or 2048 B
    constexpr std::uint32_t b_step_bytes = wg_ntiles * b_words * sizeof(std::uint32_t);    // 1/2/4 KB
    constexpr std::uint32_t a_slm_bytes = K_UNROLL * a_step_bytes;
    constexpr std::uint32_t b_slm_bytes = K_UNROLL * b_step_bytes;
    constexpr std::uint32_t buf_stride = a_slm_bytes + b_slm_bytes;
    constexpr std::uint32_t total_slm = 2u * buf_stride;

    const auto groups = blocks(inputs, group_k);
    const auto n_tiles = blocks(outputs, tile_n);
    const auto m_wgs = blocks(rows, wg_rows);
    const auto n_wgs = blocks(n_tiles, wg_ntiles);
    const auto padded = row_pad(rows);
    const auto* a = scratch.values;
    const auto* a_scales = scratch.scales;

    const auto grf256 = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<256>};
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<3>({matrices, m_wgs * WG_M, n_wgs * WG_N}, {1, WG_M, WG_N}), grf256,
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
                es::slm_init<total_slm>();
                const auto batch = item.get_group(0);
                const auto tm = item.get_local_id(1);
                const auto tn = item.get_local_id(2);
                const auto tid = tm * WG_N + tn; // 0..7
                const auto row_wg = item.get_group(1) * wg_rows;
                const auto nt_wg = item.get_group(2) * wg_ntiles;
                const auto row = row_wg + tm * m_block;
                const auto nt_base = nt_wg + tn * NR;

                const auto live_rows = IndirectMode == 1 ? jobs[batch].rows
                                     : IndirectMode == 2 ? pjobs[batch].rows
                                     : rows;
                if (row_wg >= live_rows) return;
                const auto* b = IndirectMode == 1 ? jobs[batch].weights
                              : IndirectMode == 2 ? pjobs[batch].weights
                              : weights + batch * n_tiles * groups * block_words;
                auto* c = IndirectMode == 1 ? jobs[batch].output
                        : IndirectMode == 2 ? pjobs[batch].output
                        : c_base + batch * c_stride;
                const auto a_matrix = IndirectMode == 1 ? jobs.input_slot[batch]
                                    : IndirectMode == 2 ? pjobs[batch].input_slot
                                    : a_slot_base + batch;
                const bool active_row = row < live_rows;
                const bool has_hi = row + M_DPAS < live_rows;

                es::simd<float, MR * NR * M_DPAS * tile_n> total(0.0f);
                std::uint32_t step = 0;
                for (std::size_t g = 0; g < groups; ++g) {
                    const auto group_lo = (a_matrix * padded + row) * groups + g;
                    const auto group_hi = group_lo + M_DPAS * groups;

                    es::simd<float, MR * M_DPAS> a_scale(0.0f);
                    if (active_row) {
                        #pragma unroll
                        for (int m = 0; m < MR; ++m) {
                            if (m == 0 || has_hi) {
                                const auto grp = m == 0 ? group_lo : group_hi;
                                #pragma unroll
                                for (int r = 0; r < M_DPAS; ++r) {
                                    a_scale[m * M_DPAS + r] = a_scales[grp + r * groups];
                                }
                            }
                        }
                    }

                    es::simd<float, NR * tile_n> w_scale(0.0f);
                    #pragma unroll
                    for (int n = 0; n < NR; ++n) {
                        const auto nt = nt_base + n;
                        if (nt < n_tiles) {
                            const auto* blk = b + (nt * groups + g) * block_words;
                            w_scale.template select<tile_n, 1>(n * tile_n) =
                                es::block_load<float, tile_n>(reinterpret_cast<const float*>(blk));
                        }
                    }

                    es::simd<std::int32_t, MR * NR * M_DPAS * tile_n> acc(0);
                    // When K_UNROLL=2 (WG_M=4, 16 threads): tid 0..7 load ku=0 B-tiles, tid 8..15 load ku=1 B-tiles!
                    const bool loads_b = (K_UNROLL == 2) ? true : (tid < wg_ntiles);
                    const auto b_nt = nt_wg + (tid & 7u);
                    const int b_ku_off = (K_UNROLL == 2) ? static_cast<int>(tid >> 3) : 0;
                    const std::uint32_t* b_blk = (loads_b && b_nt < n_tiles) ? (b + (b_nt * groups + g) * block_words) : nullptr;
                    auto load_stage = [&](int k_off, es::simd<std::uint32_t, K_UNROLL * 4 * a_words>& av_out,
                                          es::simd<std::uint32_t, b_words>& bv_out) SYCL_ESIMD_FUNCTION {
                        #pragma unroll
                        for (int ku = 0; ku < K_UNROLL; ++ku) {
                            const int ko = k_off + ku * k_tile;
                            #pragma unroll
                            for (int ar = 0; ar < 4; ++ar) {
                                const auto local_r = tid * 4 + ar;
                                const auto global_r = row_wg + local_r;
                                es::simd<std::uint32_t, a_words> av(0u);
                                if (global_r < live_rows) {
                                    const auto* ptr = reinterpret_cast<const std::uint32_t*>(
                                        a + ((a_matrix * padded + global_r) * groups + g) * group_k + ko);
                                    av = es::block_load<std::uint32_t, a_words>(ptr);
                                }
                                av_out.template select<a_words, 1>((ku * 4 + ar) * a_words) = av;
                            }
                        }
                        if (b_blk) {
                            bv_out = load_b_tile<b_words>(b_blk + tile_n + (k_off + b_ku_off * k_tile) / pack * tile_n);
                        } else {
                            bv_out = 0u;
                        }
                    };
                    auto store_stage = [&](std::uint32_t buf_base,
                                           es::simd<std::uint32_t, K_UNROLL * 4 * a_words>& av_in,
                                           es::simd<std::uint32_t, b_words>& bv_in) SYCL_ESIMD_FUNCTION {
                        #pragma unroll
                        for (int ku = 0; ku < K_UNROLL; ++ku) {
                            #pragma unroll
                            for (int ar = 0; ar < 4; ++ar) {
                                const auto local_r = tid * 4 + ar;
                                es::slm_block_store<std::uint32_t, a_words>(
                                    buf_base + static_cast<std::uint32_t>(ku) * a_step_bytes + local_r * a_words * 4u,
                                    av_in.template select<a_words, 1>((ku * 4 + ar) * a_words).read());
                            }
                        }
                        if (loads_b) {
                            slm_store_b_tile<b_words>(
                                buf_base + a_slm_bytes + static_cast<std::uint32_t>(b_ku_off) * b_step_bytes +
                                static_cast<std::uint32_t>((tid & 7u) * b_words * 4u), bv_in);
                        }
                    };

                    // Software-pipelined K-loop: prefetch next stage from GDDR6 into registers while XMX DPAS runs.
                    constexpr int k_iters = 4 / K_UNROLL;
                    es::simd<std::uint32_t, K_UNROLL * 4 * a_words> av_reg;
                    es::simd<std::uint32_t, b_words> bv_reg;
                    load_stage(0, av_reg, bv_reg);
                    store_stage((step & 1u) * buf_stride, av_reg, bv_reg);
                    es::barrier();

                    #pragma unroll
                    for (int ki = 0; ki < k_iters; ++ki) {
                        const std::uint32_t cur_base = (step & 1u) * buf_stride;
                        ++step;
                        const std::uint32_t next_base = (step & 1u) * buf_stride;
                        if (ki + 1 < k_iters) {
                            load_stage((ki + 1) * K_UNROLL * k_tile, av_reg, bv_reg);
                        }
                        if (active_row) {
                            #pragma unroll
                            for (int ku = 0; ku < K_UNROLL; ++ku) {
                                const std::uint32_t a_off = cur_base + static_cast<std::uint32_t>(ku) * a_step_bytes;
                                const std::uint32_t b_off = cur_base + a_slm_bytes + static_cast<std::uint32_t>(ku) * b_step_bytes;
                                auto a_lo = es::slm_block_load<std::uint32_t, M_DPAS * a_words>(
                                    a_off + static_cast<std::uint32_t>((tm * m_block) * a_words * 4u));
                                es::simd<std::uint32_t, M_DPAS * a_words> a_hi;
                                if (has_hi) {
                                    a_hi = es::slm_block_load<std::uint32_t, M_DPAS * a_words>(
                                        a_off + static_cast<std::uint32_t>((tm * m_block + M_DPAS) * a_words * 4u));
                                }
                                #pragma unroll
                                for (int n = 0; n < NR; ++n) {
                                    const auto nt = nt_base + n;
                                    if (nt < n_tiles) {
                                        auto bw = slm_load_b_tile<b_words>(
                                            b_off + static_cast<std::uint32_t>((tn * NR + n) * b_words * 4u));
                                        auto c0 = acc.template select<M_DPAS * tile_n, 1>(n * M_DPAS * tile_n);
                                        c0 = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                                           std::uint32_t, std::uint32_t,
                                                           precision, Precision::s8>(c0.read(), bw, a_lo);
                                        if (has_hi) {
                                            auto c1 = acc.template select<M_DPAS * tile_n, 1>((NR + n) * M_DPAS * tile_n);
                                            c1 = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                                               std::uint32_t, std::uint32_t,
                                                               precision, Precision::s8>(c1.read(), bw, a_hi);
                                        }
                                    }
                                }
                            }
                        }
                        if (ki + 1 < k_iters) {
                            store_stage(next_base, av_reg, bv_reg);
                            es::barrier();
                        }
                    }

                    if (active_row) {
                        #pragma unroll
                        for (int m = 0; m < MR; ++m) {
                            if (m == 0 || has_hi) {
                                #pragma unroll
                                for (int n = 0; n < NR; ++n) {
                                    const auto nt = nt_base + n;
                                    if (nt < n_tiles) {
                                        auto ws = w_scale.template select<tile_n, 1>(n * tile_n);
                                        #pragma unroll
                                        for (int r = 0; r < M_DPAS; ++r) {
                                            const int idx = ((m * NR + n) * M_DPAS + r) * tile_n;
                                            es::simd<float, tile_n> val = acc.template select<tile_n, 1>(idx).read();
                                            total.template select<tile_n, 1>(idx) = scaled_accumulate(
                                                val, ws * a_scale[m * M_DPAS + r],
                                                total.template select<tile_n, 1>(idx).read());
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if (!active_row) return;
                const bool c_aligned = (reinterpret_cast<std::uintptr_t>(c) % 16 == 0) && (outputs % 4 == 0);
                es::simd<std::uint32_t, tile_n> lanes(0, 1);
                #pragma unroll
                for (int n = 0; n < NR; ++n) {
                    const auto nt = nt_base + n;
                    if (nt >= n_tiles) break;
                    const auto col = nt * tile_n;
                    const auto rem = outputs - col;
                    const bool full_tile = c_aligned && (rem >= tile_n);
                    es::simd_mask<tile_n> valid = lanes < static_cast<std::uint32_t>(rem > tile_n ? tile_n : rem);
                    #pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        if (m == 1 && !has_hi) break;
                        const auto row_base = row + m * M_DPAS;
                        #pragma unroll
                        for (int r = 0; r < M_DPAS; ++r) {
                            if (row_base + r < live_rows) {
                                const int idx = ((m * NR + n) * M_DPAS + r) * tile_n;
                                es::simd<float, tile_n> val = total.template select<tile_n, 1>(idx).read();
                                float* dst = c + (row_base + r) * outputs + col;
                                if (full_tile) {
                                    es::block_store<float, tile_n>(dst, val);
                                } else {
                                    es::scatter<float, tile_n>(dst, lanes * sizeof(float), val, valid);
                                }
                            }
                        }
                    }
                }
            });
    });
}

// Split-K kernel for narrow-N, wide-K matrices on Battlemage (decode M <= 4 and prefill M > 4).
template <unsigned B, int M_DPAS, std::size_t SK_PARTS = split_k_parts>
sycl::event submit_esimd_splitk(sycl::queue& queue, std::size_t matrices, std::size_t rows, std::size_t outputs,
                                std::size_t inputs, const std::uint32_t* weights, float* c_base, std::size_t c_stride,
                                const IntegerScratch& scratch, const std::vector<sycl::event>& deps,
                                std::size_t a_slot_base) {
    static_assert(B == 2 || B == 4 || B == 8);
    static_assert(SK_PARTS == 4 || SK_PARTS == 8);
    using Precision = es::xmx::dpas_argument_type;
    constexpr auto precision = B == 2 ? Precision::s2 : B == 4 ? Precision::s4 : Precision::s8;
    constexpr int k_tile = 32, pack = 32 / B;
    constexpr int block_words = tile_n * (1 + group_k / pack);
    constexpr int a_words = k_tile / 4, b_words = k_tile * tile_n / pack;
    const auto groups = blocks(inputs, group_k);
    const auto n_tiles = blocks(outputs, tile_n);
    const auto m_blocks = blocks(rows, M_DPAS);
    const auto padded = row_pad(rows);
    const auto* a = scratch.values;
    const auto* a_scales = scratch.scales;
    float* partials = scratch.split_k;
    const auto slice_stride = matrices * rows * outputs;

    auto part = queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<3>({matrices * m_blocks, SK_PARTS, n_tiles}, {1, 1, 1}),
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
                const auto bm = item.get_group(0);
                const auto batch = bm / m_blocks;
                const auto row = (bm % m_blocks) * M_DPAS;
                const auto sk = item.get_group(1);
                const auto nt = item.get_group(2);
                const auto col = nt * tile_n;
                const auto g_begin = sk * groups / SK_PARTS;
                const auto g_end = (sk + 1) * groups / SK_PARTS;
                if (g_begin >= g_end) return;

                const auto* b = weights + batch * n_tiles * groups * block_words;
                const auto a_matrix = a_slot_base + batch;
                es::simd<float, M_DPAS * tile_n> total(0.0f);

                for (std::size_t g = g_begin; g < g_end; ++g) {
                    const auto* blk = b + (nt * groups + g) * block_words;
                    es::simd<float, tile_n> w_scale =
                        es::block_load<float, tile_n>(reinterpret_cast<const float*>(blk));
                    const auto group = (a_matrix * padded + row) * groups + g;
                    es::simd<std::int32_t, M_DPAS * tile_n> acc(0);
                    #pragma unroll
                    for (int k = 0; k < static_cast<int>(group_k); k += k_tile) {
                        es::simd<std::uint32_t, M_DPAS * a_words> ax;
                        #pragma unroll
                        for (int r = 0; r < M_DPAS; ++r) {
                            const auto* ptr = reinterpret_cast<const std::uint32_t*>(
                                a + (group + r * groups) * group_k + k);
                            ax.template select<a_words, 1>(r * a_words) = es::block_load<std::uint32_t, a_words>(ptr);
                        }
                        auto bw = load_b_tile<b_words>(blk + tile_n + k / pack * tile_n);
                        acc = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t, std::uint32_t, std::uint32_t,
                                            precision, Precision::s8>(acc, bw, ax);
                    }
                    #pragma unroll
                    for (int r = 0; r < M_DPAS; ++r) {
                        es::simd<float, tile_n> val = acc.template select<tile_n, 1>(r * tile_n).read();
                        total.template select<tile_n, 1>(r * tile_n) = scaled_accumulate(
                            val, w_scale * a_scales[group + r * groups],
                            total.template select<tile_n, 1>(r * tile_n).read());
                    }
                }

                float* dst_base = partials + sk * slice_stride + (matrices > 1 ? batch * rows * outputs : 0);
                const bool c_aligned = (reinterpret_cast<std::uintptr_t>(dst_base) % 16 == 0) && (outputs % 4 == 0);
                const auto rem = outputs - col;
                es::simd<std::uint32_t, tile_n> lanes(0, 1);
                es::simd_mask<tile_n> valid = lanes < static_cast<std::uint32_t>(rem > tile_n ? tile_n : rem);
                for (std::size_t r = 0; r < static_cast<std::size_t>(M_DPAS) && row + r < rows; ++r) {
                    es::simd<float, tile_n> val = total.template select<tile_n, 1>(r * tile_n).read();
                    float* dst = dst_base + (row + r) * outputs + col;
                    if (c_aligned && rem >= tile_n) {
                        es::block_store<float, tile_n>(dst, val);
                    } else {
                        es::scatter<float, tile_n>(dst, lanes * sizeof(float), val, valid);
                    }
                }
            });
    });

    const auto total_out = checked_product(matrices, checked_product(rows, outputs));
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(part);
        handler.parallel_for(sycl::range<1>(total_out), [=](sycl::id<1> idx) {
            const auto i = idx[0];
            const auto batch = i / (rows * outputs);
            const auto rem = i % (rows * outputs);
            float sum = 0.0f;
            for (std::size_t sk = 0; sk < SK_PARTS; ++sk) {
                sum += partials[sk * slice_stride + i];
            }
            c_base[batch * c_stride + rem] = sum;
        });
    });
}

// Aligned Battlemage ESIMD BF16 DPAS kernel.
template <int M_DPAS, int MR, int NR, bool Indirect>
sycl::event submit_esimd_bf16(sycl::queue& queue, std::size_t matrices, std::size_t rows, std::size_t outputs,
                              std::size_t inputs, const Activation* a_base, std::size_t a_stride,
                              const std::uint32_t* weights, float* c_base, std::size_t c_stride,
                              const std::vector<sycl::event>& deps, const Jobs& jobs) {
    static_assert(MR == 1 || (MR == 2 && M_DPAS == 8));
    constexpr int k_tile = 16; // 8 pairs of BF16
    constexpr int a_words = k_tile / 2;
    constexpr int b_words = k_tile * tile_n / 2; // 128 dwords
    constexpr int block_words = group_k * tile_n / 2;
    constexpr int m_block = MR * M_DPAS;
    const auto groups = blocks(inputs, group_k);
    const auto n_tiles = blocks(outputs, tile_n);
    const auto n_blocks = blocks(n_tiles, NR);
    const auto m_blocks = blocks(rows, m_block);
    const std::size_t wg_n = (n_blocks >= 4 && n_blocks % 4 == 0) ? 4 : (n_blocks >= 2 && n_blocks % 2 == 0) ? 2 : 1;

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<3>({matrices, m_blocks, n_blocks}, {1, 1, wg_n}),
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
                const auto batch = item.get_group(0);
                const auto row = item.get_group(1) * m_block;
                const auto live_rows = Indirect ? jobs[batch].rows : rows;
                if (row >= live_rows) return;
                const auto nt_base = item.get_global_id(2) * NR;
                if (nt_base >= n_tiles) return;
                const auto* a = Indirect ? jobs[batch].input : a_base + batch * a_stride;
                const auto* b = Indirect ? jobs[batch].weights : weights + batch * n_tiles * groups * block_words;
                auto* c = Indirect ? jobs[batch].output : c_base + batch * c_stride;
                const bool has_hi = (MR == 2) && (row + M_DPAS < live_rows);

                es::simd<float, MR * NR * M_DPAS * tile_n> acc(0.0f);
                for (std::size_t g = 0; g < groups; ++g) {
                    for (int k = 0; k < static_cast<int>(group_k); k += k_tile) {
                        const auto col_k = g * group_k + k;
                        if (col_k >= inputs) break;
                        es::simd<Activation, MR * M_DPAS * k_tile> ax;
                        #pragma unroll
                        for (int m = 0; m < MR; ++m) {
                            if (m == 0 || has_hi) {
                                const auto row_base = row + m * M_DPAS;
                                #pragma unroll
                                for (int r = 0; r < M_DPAS; ++r) {
                                    if (row_base + r < live_rows) {
                                        ax.template select<k_tile, 1>((m * M_DPAS + r) * k_tile) =
                                            es::block_load<Activation, k_tile>(a + (row_base + r) * inputs + col_k);
                                    } else {
                                        ax.template select<k_tile, 1>((m * M_DPAS + r) * k_tile) = Activation(0.0f);
                                    }
                                }
                            }
                        }
                        #pragma unroll
                        for (int n = 0; n < NR; ++n) {
                            const auto nt = nt_base + n;
                            if (nt < n_tiles) {
                                const auto* blk = b + (nt * groups + g) * block_words;
                                auto bw_u = load_b_tile<b_words>(blk + k / 2 * tile_n);
                                auto bw = bw_u.template bit_cast_view<Activation>().read();
                                #pragma unroll
                                for (int m = 0; m < MR; ++m) {
                                    if (m == 0 || has_hi) {
                                        auto c_slice = acc.template select<M_DPAS * tile_n, 1>(
                                            (m * NR + n) * M_DPAS * tile_n);
                                        auto a_slice = ax.template select<M_DPAS * k_tile, 1>(
                                            m * M_DPAS * k_tile);
                                        c_slice = es::xmx::dpas<8, M_DPAS, float, float, Activation, Activation,
                                                                es::xmx::dpas_argument_type::bf16,
                                                                es::xmx::dpas_argument_type::bf16>(
                                            c_slice.read(), bw, a_slice.read());
                                    }
                                }
                            }
                        }
                    }
                }

                const bool c_aligned = (reinterpret_cast<std::uintptr_t>(c) % 16 == 0) && (outputs % 4 == 0);
                es::simd<std::uint32_t, tile_n> lanes(0, 1);
                #pragma unroll
                for (int n = 0; n < NR; ++n) {
                    const auto nt = nt_base + n;
                    if (nt >= n_tiles) break;
                    const auto col = nt * tile_n;
                    const auto rem = outputs - col;
                    const bool full_tile = c_aligned && (rem >= tile_n);
                    es::simd_mask<tile_n> valid = lanes < static_cast<std::uint32_t>(rem > tile_n ? tile_n : rem);
                    #pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        if (m == 1 && !has_hi) break;
                        const auto row_base = row + m * M_DPAS;
                        #pragma unroll
                        for (int r = 0; r < M_DPAS; ++r) {
                            if (row_base + r < live_rows) {
                                const int idx = ((m * NR + n) * M_DPAS + r) * tile_n;
                                es::simd<float, tile_n> val = acc.template select<tile_n, 1>(idx).read();
                                float* dst = c + (row_base + r) * outputs + col;
                                if (full_tile) {
                                    es::block_store<float, tile_n>(dst, val);
                                } else {
                                    es::scatter<float, tile_n>(dst, lanes * sizeof(float), val, valid);
                                }
                            }
                        }
                    }
                }
            });
    });
}

template <unsigned B, int IndirectMode, typename PJobs = PreparedJobs>
sycl::event dispatch_esimd_quant(sycl::queue& queue, std::size_t matrices, std::size_t rows, std::size_t outputs,
                                 std::size_t inputs, const std::uint32_t* weights, float* c_base, std::size_t c_stride,
                                 const Jobs& jobs, const PJobs& pjobs, const IntegerScratch& scratch,
                                 const std::vector<sycl::event>& deps, std::size_t a_slot_base = 0) {
    const auto n_tiles = blocks(outputs, tile_n);
    const auto groups = blocks(inputs, group_k);
    if (rows == 1) {
        if constexpr (IndirectMode == 0) {
            if (scratch.split_k && matrices <= 2 && n_tiles <= 16 && groups >= 16 &&
                scratch.split_k_floats >= 8 * matrices * rows * outputs) {
                return submit_esimd_splitk<B, 1, 8>(queue, matrices, rows, outputs, inputs, weights, c_base, c_stride,
                                                    scratch, deps, a_slot_base);
            }
            if (scratch.split_k && matrices <= 2 && n_tiles < 32 && groups >= 16 &&
                scratch.split_k_floats >= split_k_parts * matrices * rows * outputs) {
                return submit_esimd_splitk<B, 1, 4>(queue, matrices, rows, outputs, inputs, weights, c_base, c_stride,
                                                    scratch, deps, a_slot_base);
            }
        }
        if (n_tiles >= 512 && n_tiles % 2 == 0) {
            return submit_esimd_quant<B, 1, 1, 2, IndirectMode>(
                queue, matrices, rows, outputs, inputs, weights, c_base, c_stride, jobs, pjobs, scratch, deps, a_slot_base);
        }
        return submit_esimd_quant<B, 1, 1, 1, IndirectMode>(
            queue, matrices, rows, outputs, inputs, weights, c_base, c_stride, jobs, pjobs, scratch, deps, a_slot_base);
    }
    if (rows == 2) {
        if constexpr (IndirectMode == 0) {
            if (scratch.split_k && matrices <= 2 && n_tiles <= 16 && groups >= 16 &&
                scratch.split_k_floats >= 8 * matrices * rows * outputs) {
                return submit_esimd_splitk<B, 2, 8>(queue, matrices, rows, outputs, inputs, weights, c_base, c_stride,
                                                    scratch, deps, a_slot_base);
            }
            if (scratch.split_k && matrices <= 2 && n_tiles < 32 && groups >= 16 &&
                scratch.split_k_floats >= split_k_parts * matrices * rows * outputs) {
                return submit_esimd_splitk<B, 2, 4>(queue, matrices, rows, outputs, inputs, weights, c_base, c_stride,
                                                    scratch, deps, a_slot_base);
            }
        }
        if (n_tiles % 2 == 0 && matrices * n_tiles >= 512) {
            return submit_esimd_quant<B, 2, 1, 2, IndirectMode>(
                queue, matrices, rows, outputs, inputs, weights, c_base, c_stride, jobs, pjobs, scratch, deps, a_slot_base);
        }
        return submit_esimd_quant<B, 2, 1, 1, IndirectMode>(
            queue, matrices, rows, outputs, inputs, weights, c_base, c_stride, jobs, pjobs, scratch, deps, a_slot_base);
    }
    if (rows <= 4) {
        if constexpr (IndirectMode == 0) {
            if (scratch.split_k && matrices <= 2 && n_tiles <= 16 && groups >= 16 &&
                scratch.split_k_floats >= 8 * matrices * rows * outputs) {
                return submit_esimd_splitk<B, 4, 8>(queue, matrices, rows, outputs, inputs, weights, c_base, c_stride,
                                                    scratch, deps, a_slot_base);
            }
            if (scratch.split_k && matrices <= 2 && n_tiles < 32 && groups >= 16 &&
                scratch.split_k_floats >= split_k_parts * matrices * rows * outputs) {
                return submit_esimd_splitk<B, 4, 4>(queue, matrices, rows, outputs, inputs, weights, c_base, c_stride,
                                                    scratch, deps, a_slot_base);
            }
        }
        if (n_tiles % 2 == 0 && matrices * n_tiles >= 256) {
            return submit_esimd_quant<B, 4, 1, 2, IndirectMode>(
                queue, matrices, rows, outputs, inputs, weights, c_base, c_stride, jobs, pjobs, scratch, deps, a_slot_base);
        }
        return submit_esimd_quant<B, 4, 1, 1, IndirectMode>(
            queue, matrices, rows, outputs, inputs, weights, c_base, c_stride, jobs, pjobs, scratch, deps, a_slot_base);
    }
    if (rows <= 8) {
        if (n_tiles % 4 == 0 && matrices * n_tiles >= 128) {
            return submit_esimd_quant<B, 8, 1, 4, IndirectMode>(
                queue, matrices, rows, outputs, inputs, weights, c_base, c_stride, jobs, pjobs, scratch, deps, a_slot_base);
        }
        if (n_tiles % 2 == 0) {
            return submit_esimd_quant<B, 8, 1, 2, IndirectMode>(
                queue, matrices, rows, outputs, inputs, weights, c_base, c_stride, jobs, pjobs, scratch, deps, a_slot_base);
        }
        return submit_esimd_quant<B, 8, 1, 1, IndirectMode>(
            queue, matrices, rows, outputs, inputs, weights, c_base, c_stride, jobs, pjobs, scratch, deps, a_slot_base);
    }
    // Test before SLM dispatch: actual HC rank 256 has exactly 16 N tiles.
    // Use split-K only for narrow M (rows < 64); at rows >= 64, 64x128 SLM cooperative
    // tiling already saturates all Xe2 cores with 4x better weight reuse and zero split-K partials.
    if constexpr (IndirectMode == 0) {
        if (rows < 64 && scratch.split_k && matrices <= 2 && n_tiles <= 16 && groups >= 16 &&
            scratch.split_k_floats >= 8 * matrices * rows * outputs) {
            return submit_esimd_splitk<B, 8, 8>(queue, matrices, rows, outputs, inputs, weights, c_base, c_stride,
                                                scratch, deps, a_slot_base);
        }
    }
    // Prefill (rows >= 64, n_tiles >= 16): 4x4 workgroup (64x128) doubles B-tile SLM reuse across 4 M-threads.
    if (rows >= 64 && n_tiles >= 16) {
        return submit_esimd_quant_slm<B, IndirectMode, 4>(
            queue, matrices, rows, outputs, inputs, weights, c_base, c_stride, jobs, pjobs, scratch, deps, a_slot_base);
    }
    // Prefill (rows >= 32, n_tiles >= 16): 2x4 workgroup (32x128) + double-buffered SLM cooperative tiling.
    if (rows >= 32 && n_tiles >= 16) {
        return submit_esimd_quant_slm<B, IndirectMode, 2>(
            queue, matrices, rows, outputs, inputs, weights, c_base, c_stride, jobs, pjobs, scratch, deps, a_slot_base);
    }
    // Prefill (rows >= 9): 2D register-blocked MR=2 (16 rows) x NR=4/2/1 (up to 64 cols) per thread.
    if (n_tiles % 4 == 0) {
        return submit_esimd_quant<B, 8, 2, 4, IndirectMode>(
            queue, matrices, rows, outputs, inputs, weights, c_base, c_stride, jobs, pjobs, scratch, deps, a_slot_base);
    }
    if (n_tiles % 2 == 0) {
        return submit_esimd_quant<B, 8, 2, 2, IndirectMode>(
            queue, matrices, rows, outputs, inputs, weights, c_base, c_stride, jobs, pjobs, scratch, deps, a_slot_base);
    }
    return submit_esimd_quant<B, 8, 2, 1, IndirectMode>(
        queue, matrices, rows, outputs, inputs, weights, c_base, c_stride, jobs, pjobs, scratch, deps, a_slot_base);
}

template <unsigned B, std::size_t M, bool Indirect = false>
sycl::event submit(sycl::queue& queue, std::size_t matrices, std::size_t rows, std::size_t outputs,
                   std::size_t inputs, const Activation* a_base, std::size_t a_stride,
                   const std::uint32_t* weights, float* c_base, std::size_t c_stride,
                   const std::vector<sycl::event>& deps, Dot dot, const Jobs& jobs = {},
                   IntegerScratch* scratch = nullptr) {
    if constexpr (B != 16) {
        if (dot != Dot::bf16) {
            if (dot == Dot::subbyte && !scratch) {
                throw std::invalid_argument("native subbyte DPAS requires integer activation scratch");
            }
            if (scratch) {
                scratch->prepared = prepare_integer_impl<Indirect ? 1 : 0>(
                    queue, matrices, rows, inputs, a_base, a_stride, jobs, {}, *scratch, deps);
                scratch->busy = scratch->prepared;
                auto run = [&] {
                    const bool use_esimd = (dot == Dot::subbyte) || (B == 8 && dot == Dot::integer);
                    if (use_esimd) {
                        return dispatch_esimd_quant<B, Indirect ? 1 : 0>(
                            queue, matrices, rows, outputs, inputs, weights, c_base, c_stride,
                            jobs, {}, *scratch, {*scratch->prepared});
                    }
                    return submit_integer<B, M, Indirect, true>(
                        queue, matrices, rows, outputs, inputs, a_base, a_stride, weights, c_base, c_stride,
                        {*scratch->prepared}, jobs, scratch->values, scratch->scales);
                };
                auto done = run();
                scratch->busy = done;
                return done;
            }
            return submit_integer<B, M, Indirect>(queue, matrices, rows, outputs, inputs, a_base, a_stride,
                                                  weights, c_base, c_stride, deps, jobs);
        }
    }
    constexpr unsigned values_per_word = 32 / B;
    constexpr unsigned mask = (1u << B) - 1;
    constexpr int sign = 1 << (B - 1);
    constexpr std::size_t header_words = B == 16 ? 0 : tile_n;
    constexpr std::size_t block_words = header_words + tile_n * group_k / values_per_word;
    const auto groups = blocks(inputs, group_k);
    const auto n_tiles = blocks(outputs, tile_n);
    const auto m_tiles = blocks(rows, M);
    const auto work_items = checked_product(n_tiles, sg_size);
    constexpr auto io_alignment = 16;
    const bool aligned_a = inputs % (io_alignment / sizeof(Activation)) == 0 && (Indirect ?
        std::all_of(jobs.items.begin(), jobs.items.begin() + matrices, [](const Job& j) {
            return reinterpret_cast<std::uintptr_t>(j.input) % io_alignment == 0;
        }) : (reinterpret_cast<std::uintptr_t>(a_base) % io_alignment == 0 &&
              (matrices == 1 || a_stride % (io_alignment / sizeof(Activation)) == 0)));
    const bool aligned_c = outputs % (io_alignment / sizeof(float)) == 0 && (Indirect ?
        std::all_of(jobs.items.begin(), jobs.items.begin() + matrices, [](const Job& j) {
            return reinterpret_cast<std::uintptr_t>(j.output) % io_alignment == 0;
        }) : (reinterpret_cast<std::uintptr_t>(c_base) % io_alignment == 0 &&
              (matrices == 1 || c_stride % (io_alignment / sizeof(float)) == 0)));

    if constexpr (B == 16) {
        if (aligned_a && inputs % tile_k == 0) {
            if (rows == 1) {
                return submit_esimd_bf16<1, 1, 1, Indirect>(queue, matrices, rows, outputs, inputs, a_base, a_stride,
                                                            weights, c_base, c_stride, deps, jobs);
            }
            if (rows <= 4) {
                return submit_esimd_bf16<4, 1, 2, Indirect>(queue, matrices, rows, outputs, inputs, a_base, a_stride,
                                                            weights, c_base, c_stride, deps, jobs);
            }
            if (rows <= 8) {
                return submit_esimd_bf16<8, 1, 2, Indirect>(queue, matrices, rows, outputs, inputs, a_base, a_stride,
                                                            weights, c_base, c_stride, deps, jobs);
            }
            return submit_esimd_bf16<8, 2, 4, Indirect>(queue, matrices, rows, outputs, inputs, a_base, a_stride,
                                                        weights, c_base, c_stride, deps, jobs);
        }
    }

#ifdef MAYA_SYCL_NO_JOINT_MATRIX
    (void)queue; (void)matrices; (void)rows; (void)outputs; (void)inputs; (void)a_base; (void)a_stride;
    (void)weights; (void)c_base; (void)c_stride; (void)deps; (void)jobs;
    throw std::runtime_error("legacy joint_matrix bf16 fallback disabled for arl-h/Xe-LPG+ AOT builds; use --xmx-dot subbyte");
#else
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        sycl::local_accessor<TileStorage<M>, 1> slm(1, handler);
        handler.parallel_for(sycl::nd_range<3>({matrices, m_tiles, work_items}, {1, 1, sg_size}),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(sg_size)]] {
                using Group = sycl::sub_group;
                using sycl::access::address_space;
                using sycl::access::decorated;
                const auto sg = item.get_sub_group();
                const auto lane = sg.get_local_linear_id();
                const auto batch = item.get_group(0);
                const auto row = item.get_group(1) * M;
                const auto live_rows = Indirect ? jobs[batch].rows : rows;
                if (row >= live_rows) return;
                const auto col = item.get_group(2) * tile_n;
                const auto* a = Indirect ? jobs[batch].input : a_base + batch * a_stride;
                auto* c = Indirect ? jobs[batch].output : c_base + batch * c_stride;
                const auto* w_base = Indirect ? jobs[batch].weights : weights + batch * n_tiles * groups * block_words;
                const auto* weight_tile = w_base + item.get_group(2) * groups * block_words;
                auto& local = slm[0];
                auto a_slm = sycl::address_space_cast<address_space::local_space, decorated::no>(local.a);
                auto b_slm = sycl::address_space_cast<address_space::local_space, decorated::no>(local.b);
                auto c_slm = sycl::address_space_cast<address_space::local_space, decorated::no>(local.c);
                mx::joint_matrix<Group, Activation, mx::use::a, M, tile_k, mx::layout::row_major> x;
                mx::joint_matrix<Group, Activation, mx::use::b, tile_k, tile_n, mx::layout::ext_intel_packed> w;
                mx::joint_matrix<Group, float, mx::use::accumulator, M, tile_n> acc;
                mx::joint_matrix_fill(sg, acc, 0.0f);
                const bool full_rows = live_rows - row >= M;
                for (std::size_t g = 0; g < groups; ++g) {
                    const auto* group = weight_tile + g * block_words;
                    const auto group_start = g * group_k;
                    const auto available = sycl::min(group_k, inputs - group_start);
                    for (std::size_t offset = 0; offset < available; offset += tile_k) {
                        if constexpr (B != 16) {
                            const float scale = sycl::bit_cast<float>(group[lane]);
                            static_assert(tile_k % values_per_word == 0);
                            for (std::size_t widx = 0; widx < tile_k / values_per_word; ++widx) {
                                const auto p = offset / values_per_word + widx;
                                const auto word = group[header_words + p * tile_n + lane];
                                for (std::size_t j = 0; j < values_per_word; ++j) {
                                    const auto kk = widx * values_per_word + j;
                                    const auto code = static_cast<int>((word >> (j * B)) & mask);
                                    const int quant = (code ^ sign) - sign;
                                    local.b[(kk / vnni) * tile_n * vnni + lane * vnni + kk % vnni] =
                                        Activation(scale * static_cast<float>(quant));
                                }
                            }
                        }
                        const auto base = group_start + offset;
                        const bool direct_a = aligned_a && full_rows && inputs - base >= tile_k;
                        if (!direct_a) {
                            for (std::size_t r = 0; r < M; ++r) {
                                local.a[r * tile_k + lane] = r < live_rows - row && lane < inputs - base
                                    ? a[(row + r) * inputs + base + lane] : Activation(0.0f);
                            }
                        }
                        if (B != 16 || !direct_a) sycl::group_barrier(sg);
                        if (direct_a) {
                            auto a_global = sycl::address_space_cast<address_space::global_space, decorated::no>(
                                a + row * inputs + base);
                            mx::joint_matrix_load(sg, x, a_global, inputs);
                        } else {
                            mx::joint_matrix_load(sg, x, a_slm, tile_k);
                        }
                        if constexpr (B == 16) {
                            const auto* tile = reinterpret_cast<const Activation*>(group + offset / vnni * tile_n);
                            const auto ptr = sycl::address_space_cast<address_space::global_space, decorated::no>(tile);
                            mx::joint_matrix_load(sg, w, ptr, tile_n * vnni);
                        } else {
                            mx::joint_matrix_load(sg, w, b_slm, tile_n * vnni);
                        }
                        mx::joint_matrix_mad(sg, acc, x, w, acc);
                        if (B != 16 || !direct_a) sycl::group_barrier(sg);
                    }
                }
                if (aligned_c && full_rows && outputs - col >= tile_n) {
                    auto c_global = sycl::address_space_cast<address_space::global_space, decorated::no>(
                        c + row * outputs + col);
                    mx::joint_matrix_store(sg, acc, c_global, outputs, mx::layout::row_major);
                } else {
                    mx::joint_matrix_store(sg, acc, c_slm, tile_n, mx::layout::row_major);
                    sycl::group_barrier(sg);
                    if (lane < outputs - col) {
                        for (std::size_t r = 0; r < M && r < live_rows - row; ++r) {
                            c[(row + r) * outputs + col + lane] = local.c[r * tile_n + lane];
                        }
                    }
                }
            });
    });
#endif
}

template <unsigned B>
sycl::event submit_rows(sycl::queue& queue, std::size_t matrices, std::size_t rows, std::size_t outputs,
                        std::size_t inputs, const Activation* a, std::size_t a_stride,
                        const std::uint32_t* weights, float* c, std::size_t c_stride,
                        const std::vector<sycl::event>& deps, Dot dot, IntegerScratch* scratch = nullptr) {
    if (rows == 1) {
        return submit<B, 1>(queue, matrices, rows, outputs, inputs, a, a_stride, weights, c, c_stride, deps, dot, {}, scratch);
    }
    if (rows <= 4) {
        return submit<B, 4>(queue, matrices, rows, outputs, inputs, a, a_stride, weights, c, c_stride, deps, dot, {}, scratch);
    }
    return submit<B, 8>(queue, matrices, rows, outputs, inputs, a, a_stride, weights, c, c_stride, deps, dot, {}, scratch);
}

ESIMD_INLINE es::simd<float, tile_n> eval_sigmoid(es::simd<float, tile_n> x) {
    es::simd<float, tile_n> z = es::exp2(-es::abs(x) * 1.4426950408889634f);
    es::simd<float, tile_n> sig = z / (1.0f + z);
    sig.merge(1.0f / (1.0f + z), x >= 0.0f);
    return sig;
}

ESIMD_INLINE es::simd<float, tile_n> eval_swiglu_bf16(
    es::simd<float, tile_n> gv, es::simd<float, tile_n> uv, float limit, bool clamp_product) {
    es::simd<float, tile_n> z = es::exp2(-es::abs(gv) * 1.4426950408889634f);
    es::simd<float, tile_n> sig = z / (1.0f + z);
    sig.merge(1.0f / (1.0f + z), gv >= 0.0f);
    es::simd<float, tile_n> g_act = gv * sig;
    es::simd<float, tile_n> res;
    if (limit == 0.0f) {
        res = g_act * uv;
    } else if (clamp_product) {
        res = es::min(es::max(g_act * uv, -limit), limit);
    } else {
        res = es::min(g_act, limit) * es::min(es::max(uv, -limit), limit);
    }
    es::simd<Activation, tile_n> bf = res;
    es::simd<float, tile_n> out = bf;
    return out;
}

template <unsigned B, int M_DPAS, int MR = 1, typename JobView = FusedJobs>
sycl::event submit_fused_swiglu_quant(
    sycl::queue& queue, std::size_t rows, std::size_t intermediate, std::size_t inputs,
    std::size_t job_count, const JobView& jobs,
    const IntegerScratch& in_scratch, IntegerScratch& out_scratch,
    bool clamp_product, const std::vector<sycl::event>& deps) {
    static_assert(B == 2 || B == 4 || B == 8);
    static_assert(MR == 1 || (MR == 2 && M_DPAS == 8));
    using Precision = es::xmx::dpas_argument_type;
    constexpr auto precision = B == 2 ? Precision::s2 : B == 4 ? Precision::s4 : Precision::s8;
    constexpr int k_tile = 32, pack = 32 / B;
    constexpr int block_words = tile_n * (1 + group_k / pack);
    constexpr int a_words = k_tile / 4, b_words = k_tile * tile_n / pack;
    constexpr int threads_per_group = 4;
    constexpr int m_block = MR * M_DPAS;
    const auto in_groups = blocks(inputs, group_k);
    const auto out_groups = intermediate / group_k;
    const auto m_tiles = blocks(rows, m_block);
    const auto padded = row_pad(rows);
    const auto* a = in_scratch.values;
    const auto* a_scales = in_scratch.scales;
    auto* out_q = out_scratch.values;
    auto* out_s = out_scratch.scales;

    const auto grf_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<(M_DPAS >= 4) ? 256 : 128>};
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<3>({job_count, m_tiles, out_groups * threads_per_group}, {1, 1, threads_per_group}), grf_props,
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
                constexpr std::uint32_t meta_slm_bytes = M_DPAS * 16 * sizeof(float);
                constexpr std::uint32_t a_slm_bytes = (M_DPAS == 8) ? (m_block * a_words * sizeof(std::uint32_t)) : 0u;
                es::slm_init<meta_slm_bytes + a_slm_bytes>();
                const auto batch = item.get_group(0);
                const auto row = item.get_group(1) * m_block;
                const auto ig = item.get_group(2);
                const auto tid = item.get_local_id(2);
                const auto& job = jobs[batch];
                const auto live_rows = job.rows;
                if (!live_rows) return;
                if (row >= live_rows) {
                    for (int r = 0; r < m_block && row + r < padded; ++r) {
                        const auto out_g = (job.output_slot * padded + row + r) * out_groups + ig;
                        auto* dst = reinterpret_cast<std::uint32_t*>(out_q + out_g * group_k + tid * 32);
                        es::block_store<std::uint32_t, 8>(dst, es::simd<std::uint32_t, 8>(0));
                        if (tid == 0) out_s[out_g] = 0.0f;
                    }
                    return;
                }

                const bool has_hi = (MR == 2) && (row + M_DPAS < live_rows);
                const auto nt0 = ig * 8 + tid * 2;
                const auto nt1 = nt0 + 1;
                es::simd<float, MR * 2 * M_DPAS * tile_n> g_total(0.0f);
                es::simd<float, MR * 2 * M_DPAS * tile_n> u_total(0.0f);

                for (std::size_t g = 0; g < in_groups; ++g) {
                    const auto a_grp_lo = (job.input_slot * padded + row) * in_groups + g;
                    const auto a_grp_hi = a_grp_lo + M_DPAS * in_groups;
                    es::simd<float, MR * M_DPAS> a_scale(0.0f);
                    #pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        if (m == 0 || has_hi) {
                            const auto a_grp = m == 0 ? a_grp_lo : a_grp_hi;
                            #pragma unroll
                            for (int r = 0; r < M_DPAS; ++r) {
                                a_scale[m * M_DPAS + r] = a_scales[a_grp + r * in_groups];
                            }
                        }
                    }
                    const auto* gb0 = job.gate_weights + (nt0 * in_groups + g) * block_words;
                    const auto* gb1 = job.gate_weights + (nt1 * in_groups + g) * block_words;
                    const auto* ub0 = job.up_weights + (nt0 * in_groups + g) * block_words;
                    const auto* ub1 = job.up_weights + (nt1 * in_groups + g) * block_words;

                    es::simd<float, tile_n> gs0 = es::block_load<float, tile_n>(reinterpret_cast<const float*>(gb0));
                    es::simd<float, tile_n> gs1 = es::block_load<float, tile_n>(reinterpret_cast<const float*>(gb1));
                    es::simd<float, tile_n> us0 = es::block_load<float, tile_n>(reinterpret_cast<const float*>(ub0));
                    es::simd<float, tile_n> us1 = es::block_load<float, tile_n>(reinterpret_cast<const float*>(ub1));

                    es::simd<std::int32_t, MR * M_DPAS * tile_n> gacc0(0), gacc1(0), uacc0(0), uacc1(0);
                    #pragma unroll
                    for (int k = 0; k < static_cast<int>(group_k); k += k_tile) {
                        es::simd<std::uint32_t, M_DPAS * a_words> ax_lo;
                        es::simd<std::uint32_t, M_DPAS * a_words> ax_hi;
                        if constexpr (M_DPAS == 8) {
                            #pragma unroll
                            for (int m = 0; m < MR; ++m) {
                                if (m == 0 || has_hi) {
                                    const auto a_grp = m == 0 ? a_grp_lo : a_grp_hi;
                                    #pragma unroll
                                    for (int lr = 0; lr < 2; ++lr) {
                                        const int r = static_cast<int>(tid) * 2 + lr;
                                        const auto* ptr = reinterpret_cast<const std::uint32_t*>(
                                            a + (a_grp + r * in_groups) * group_k + k);
                                        auto av = es::block_load<std::uint32_t, a_words>(ptr);
                                        es::slm_block_store<std::uint32_t, a_words>(
                                            meta_slm_bytes + static_cast<std::uint32_t>((m * M_DPAS + r) * a_words * 4u), av);
                                    }
                                }
                            }
                            es::barrier();
                            ax_lo = es::slm_block_load<std::uint32_t, M_DPAS * a_words>(meta_slm_bytes);
                            if constexpr (MR == 2) {
                                if (has_hi) {
                                    ax_hi = es::slm_block_load<std::uint32_t, M_DPAS * a_words>(
                                        meta_slm_bytes + static_cast<std::uint32_t>(M_DPAS * a_words * 4u));
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int r = 0; r < M_DPAS; ++r) {
                                const auto* ptr = reinterpret_cast<const std::uint32_t*>(
                                    a + (a_grp_lo + r * in_groups) * group_k + k);
                                ax_lo.template select<a_words, 1>(r * a_words) = es::block_load<std::uint32_t, a_words>(ptr);
                            }
                        }
                        const auto off = tile_n + k / pack * tile_n;
                        if constexpr (B == 2 || B == 4) {
                            // Issue all 4 B-tile loads in parallel for max GDDR6 MLP on subbyte weights.
                            auto bg0 = load_b_tile<b_words>(gb0 + off);
                            auto bg1 = load_b_tile<b_words>(gb1 + off);
                            auto bu0 = load_b_tile<b_words>(ub0 + off);
                            auto bu1 = load_b_tile<b_words>(ub1 + off);
                            gacc0.template select<M_DPAS * tile_n, 1>(0) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                gacc0.template select<M_DPAS * tile_n, 1>(0).read(), bg0, ax_lo);
                            gacc1.template select<M_DPAS * tile_n, 1>(0) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                gacc1.template select<M_DPAS * tile_n, 1>(0).read(), bg1, ax_lo);
                            uacc0.template select<M_DPAS * tile_n, 1>(0) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                uacc0.template select<M_DPAS * tile_n, 1>(0).read(), bu0, ax_lo);
                            uacc1.template select<M_DPAS * tile_n, 1>(0) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                uacc1.template select<M_DPAS * tile_n, 1>(0).read(), bu1, ax_lo);
                            if constexpr (MR == 2) if (has_hi) {
                                gacc0.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                    std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                    gacc0.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n).read(), bg0, ax_hi);
                                gacc1.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                    std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                    gacc1.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n).read(), bg1, ax_hi);
                                uacc0.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                    std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                    uacc0.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n).read(), bu0, ax_hi);
                                uacc1.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                    std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                    uacc1.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n).read(), bu1, ax_hi);
                            }
                        } else {
                            auto bg0 = load_b_tile<b_words>(gb0 + off);
                            gacc0.template select<M_DPAS * tile_n, 1>(0) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                gacc0.template select<M_DPAS * tile_n, 1>(0).read(), bg0, ax_lo);
                            if constexpr (MR == 2) if (has_hi) {
                                gacc0.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                    std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                    gacc0.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n).read(), bg0, ax_hi);
                            }
                            auto bg1 = load_b_tile<b_words>(gb1 + off);
                            gacc1.template select<M_DPAS * tile_n, 1>(0) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                gacc1.template select<M_DPAS * tile_n, 1>(0).read(), bg1, ax_lo);
                            if constexpr (MR == 2) if (has_hi) {
                                gacc1.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                    std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                    gacc1.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n).read(), bg1, ax_hi);
                            }
                            auto bu0 = load_b_tile<b_words>(ub0 + off);
                            uacc0.template select<M_DPAS * tile_n, 1>(0) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                uacc0.template select<M_DPAS * tile_n, 1>(0).read(), bu0, ax_lo);
                            if constexpr (MR == 2) if (has_hi) {
                                uacc0.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                    std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                    uacc0.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n).read(), bu0, ax_hi);
                            }
                            auto bu1 = load_b_tile<b_words>(ub1 + off);
                            uacc1.template select<M_DPAS * tile_n, 1>(0) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                uacc1.template select<M_DPAS * tile_n, 1>(0).read(), bu1, ax_lo);
                            if constexpr (MR == 2) if (has_hi) {
                                uacc1.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                    std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                    uacc1.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n).read(), bu1, ax_hi);
                            }
                        }
                        if constexpr (M_DPAS == 8) es::barrier();
                    }
                    #pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        if (m == 0 || has_hi) {
                            #pragma unroll
                            for (int r = 0; r < M_DPAS; ++r) {
                                const float as = a_scale[m * M_DPAS + r];
                                const int src_idx = (m * M_DPAS + r) * tile_n;
                                const int dst0 = (m * 2 * M_DPAS + r) * tile_n;
                                const int dst1 = ((m * 2 + 1) * M_DPAS + r) * tile_n;
                                es::simd<float, tile_n> gv0 = gacc0.template select<tile_n, 1>(src_idx).read();
                                es::simd<float, tile_n> gv1 = gacc1.template select<tile_n, 1>(src_idx).read();
                                es::simd<float, tile_n> uv0 = uacc0.template select<tile_n, 1>(src_idx).read();
                                es::simd<float, tile_n> uv1 = uacc1.template select<tile_n, 1>(src_idx).read();
                                g_total.template select<tile_n, 1>(dst0) = scaled_accumulate(
                                    gv0, gs0 * as, g_total.template select<tile_n, 1>(dst0).read());
                                g_total.template select<tile_n, 1>(dst1) = scaled_accumulate(
                                    gv1, gs1 * as, g_total.template select<tile_n, 1>(dst1).read());
                                u_total.template select<tile_n, 1>(dst0) = scaled_accumulate(
                                    uv0, us0 * as, u_total.template select<tile_n, 1>(dst0).read());
                                u_total.template select<tile_n, 1>(dst1) = scaled_accumulate(
                                    uv1, us1 * as, u_total.template select<tile_n, 1>(dst1).read());
                            }
                        }
                    }
                }

                const float limit = job.limit;
                #pragma unroll
                for (int m = 0; m < MR; ++m) {
                    const auto row_base = row + m * M_DPAS;
                    es::simd<float, 2 * M_DPAS * tile_n> act_vals;
                    for (int r = 0; r < M_DPAS; ++r) {
                        if (row_base + r < live_rows) {
                            const int idx0 = (m * 2 * M_DPAS + r) * tile_n;
                            const int idx1 = ((m * 2 + 1) * M_DPAS + r) * tile_n;
                            auto r0 = eval_swiglu_bf16(g_total.template select<tile_n, 1>(idx0).read(),
                                                       u_total.template select<tile_n, 1>(idx0).read(),
                                                       limit, clamp_product);
                            auto r1 = eval_swiglu_bf16(g_total.template select<tile_n, 1>(idx1).read(),
                                                       u_total.template select<tile_n, 1>(idx1).read(),
                                                       limit, clamp_product);
                            act_vals.template select<tile_n, 1>(r * tile_n) = r0;
                            act_vals.template select<tile_n, 1>((M_DPAS + r) * tile_n) = r1;
                            const float p0 = es::hmax<float>(es::abs(r0));
                            const float p1 = es::hmax<float>(es::abs(r1));
                            const float lpeak = p0 > p1 ? p0 : p1;
                            const bool bad = (r0 != r0).any() || (r1 != r1).any() ||
                                             (es::abs(r0) == std::numeric_limits<float>::infinity()).any() ||
                                             (es::abs(r1) == std::numeric_limits<float>::infinity()).any();
                            es::simd<float, 4> meta(0.0f);
                            meta[0] = lpeak;
                            meta[1] = bad ? 1.0f : 0.0f;
                            es::slm_block_store<float, 4>((r * 16 + tid * 4) * sizeof(float), meta);
                        }
                    }
                    es::barrier();

                    for (int r = 0; r < M_DPAS; ++r) {
                        const auto out_g = (job.output_slot * padded + row_base + r) * out_groups + ig;
                        auto* dst = reinterpret_cast<std::uint32_t*>(out_q + out_g * group_k + tid * 32);
                        if (row_base + r < live_rows) {
                            auto meta = es::slm_block_load<float, 16>(r * 16 * sizeof(float));
                            float peak = meta[0];
                            if (meta[4] > peak) peak = meta[4];
                            if (meta[8] > peak) peak = meta[8];
                            if (meta[12] > peak) peak = meta[12];
                            const bool invalid = (meta[1] + meta[5] + meta[9] + meta[13]) > 0.0f;
                            const float inv = (peak > 0.0f && !invalid) ? (127.0f / peak) : 0.0f;
                            auto r0 = act_vals.template select<tile_n, 1>(r * tile_n).read();
                            auto r1 = act_vals.template select<tile_n, 1>((M_DPAS + r) * tile_n).read();
                            es::simd<std::int8_t, 32> q32(0);
                            if (peak > 0.0f && !invalid) {
                                q32.template select<tile_n, 1>(0) = es::rnde<float>(
                                    es::min(es::max(r0 * inv, -127.0f), 127.0f));
                                q32.template select<tile_n, 1>(tile_n) = es::rnde<float>(
                                    es::min(es::max(r1 * inv, -127.0f), 127.0f));
                            }
                            es::block_store<std::uint32_t, 8>(dst, q32.template bit_cast_view<std::uint32_t>().read());
                            if (tid == 0) out_s[out_g] = invalid ? std::numeric_limits<float>::quiet_NaN() : peak / 127.0f;
                        } else if (row_base + r < padded) {
                            es::block_store<std::uint32_t, 8>(dst, es::simd<std::uint32_t, 8>(0));
                            if (tid == 0) out_s[out_g] = 0.0f;
                        }
                    }
                    if constexpr (MR == 2) {
                        if (m == 0) es::barrier();
                    }
                }
            });
    });
}

} // namespace

std::size_t packed_word_count(std::size_t outputs, std::size_t inputs, Bits bits) {
    const auto tiles = checked_product(blocks(outputs, tile_n), blocks(inputs, group_k));
    return checked_product(tiles, tile_n * (1 + group_k * bit_count(bits) / 32));
}

std::size_t per_channel_word_count(std::size_t outputs, std::size_t inputs, Bits bits) {
    const auto n_tiles = blocks(outputs, tile_n);
    const auto k_pad = checked_product(blocks(inputs, 32), std::size_t{32});
    const auto data_words_per_lane = k_pad * bit_count(bits) / 32;
    return checked_product(n_tiles, tile_n * (1 + data_words_per_lane));
}

std::size_t bf16_word_count(std::size_t outputs, std::size_t inputs) {
    return checked_product(checked_product(blocks(outputs, tile_n), blocks(inputs, group_k)),
                           tile_n * group_k / 2);
}

sycl::event prepare_integer(sycl::queue& queue, std::size_t rows, std::size_t inputs,
                            const Activation* a, IntegerScratch& scratch,
                            const std::vector<sycl::event>& deps) {
    if (!a || !rows || !inputs) throw std::invalid_argument("invalid XMX activation preparation");
    auto done = prepare_integer_impl<0>(queue, 1, rows, inputs, a, 0, {}, {}, scratch, deps);
    scratch.prepared = done;
    scratch.busy = done;
    return done;
}

sycl::event prepare_integer_slots(sycl::queue& queue, std::size_t rows, std::size_t inputs,
                                  std::span<const ActivationSlot> slots, IntegerScratch& scratch,
                                  const std::vector<sycl::event>& deps) {
    if (slots.empty() || slots.size() > max_jobs || !rows || rows > max_indirect_rows || !inputs) {
        throw std::invalid_argument("invalid XMX activation slot preparation");
    }
    ActivationSlots copy{};
    for (std::size_t i = 0; i < slots.size(); ++i) {
        if (!slots[i].input || slots[i].rows > rows) throw std::invalid_argument("invalid XMX activation slot");
        copy.items[i] = slots[i];
        if (!copy.items[i].rows) copy.items[i].rows = rows;
    }
    auto done = prepare_integer_impl<2>(queue, slots.size(), rows, inputs, nullptr, 0, {}, copy, scratch, deps);
    scratch.prepared = done;
    scratch.busy = done;
    return done;
}

sycl::event multiply_prepared(sycl::queue& queue, Bits bits, std::size_t matrices,
                              std::size_t rows, std::size_t outputs, std::size_t inputs,
                              const std::uint32_t* weights, float* c, std::size_t c_stride,
                              const std::vector<sycl::event>& deps, Dot dot,
                              const IntegerScratch& scratch, std::size_t matrix_slot) {
    if (queue.get_backend() != sycl::backend::ext_oneapi_level_zero || !queue.get_device().is_gpu()) {
        throw std::invalid_argument("XMX GEMM requires a Level Zero GPU queue");
    }
    if (!weights || !c || !scratch.values || !scratch.scales || bits == Bits::bf16 || dot == Dot::bf16) {
        throw std::invalid_argument("invalid prepared XMX GEMM arguments");
    }
    if ((dot == Dot::subbyte || bits == Bits::i8) && reinterpret_cast<std::uintptr_t>(weights) % 16) {
        throw std::invalid_argument("direct XMX payload must be 16-byte aligned");
    }
    const auto c_elements = checked_product(rows, outputs);
    checked_product(matrices, packed_word_count(outputs, inputs, bits));
    if (matrices > 1 && c_stride < c_elements) {
        throw std::invalid_argument("XMX grouped output stride too short");
    }
    const auto groups = blocks(inputs, group_k);
    const auto need_groups = checked_product(checked_product(matrix_slot + matrices, row_pad(rows)), groups);
    if (need_groups > scratch.groups) {
        throw std::invalid_argument("prepared XMX scratch out of bounds");
    }
    if (dot == Dot::subbyte || bits == Bits::i8) {
        switch (bits) {
            case Bits::i2: return dispatch_esimd_quant<2, 0>(queue, matrices, rows, outputs, inputs, weights, c, c_stride, {}, {}, scratch, deps, matrix_slot);
            case Bits::i4: return dispatch_esimd_quant<4, 0>(queue, matrices, rows, outputs, inputs, weights, c, c_stride, {}, {}, scratch, deps, matrix_slot);
            case Bits::i8: return dispatch_esimd_quant<8, 0>(queue, matrices, rows, outputs, inputs, weights, c, c_stride, {}, {}, scratch, deps, matrix_slot);
            case Bits::bf16: break;
        }
    }
    Jobs dummy{};
    auto run_s8 = [&]<unsigned B>() {
        if (rows == 1) return submit_integer<B, 1, false, true>(queue, matrices, rows, outputs, inputs, nullptr, 0, weights, c, c_stride, deps, dummy, scratch.values, scratch.scales);
        if (rows <= 4) return submit_integer<B, 4, false, true>(queue, matrices, rows, outputs, inputs, nullptr, 0, weights, c, c_stride, deps, dummy, scratch.values, scratch.scales);
        return submit_integer<B, 8, false, true>(queue, matrices, rows, outputs, inputs, nullptr, 0, weights, c, c_stride, deps, dummy, scratch.values, scratch.scales);
    };
    if (matrix_slot != 0) throw std::invalid_argument("widened prepared fallback requires slot 0");
    if (bits == Bits::i2) return run_s8.template operator()<2>();
    if (bits == Bits::i4) return run_s8.template operator()<4>();
    throw std::invalid_argument("unsupported prepared XMX bit width");
}

sycl::event multiply_indirect_prepared(sycl::queue& queue, Bits bits, std::size_t rows,
                                       std::size_t outputs, std::size_t inputs,
                                       std::span<const PreparedJob> jobs,
                                       const IntegerScratch& scratch,
                                       const std::vector<sycl::event>& deps, Dot dot) {
    if (queue.get_backend() != sycl::backend::ext_oneapi_level_zero || !queue.get_device().is_gpu() ||
        jobs.empty() || jobs.size() > max_jobs || rows == 0 || rows > max_indirect_rows ||
        bits == Bits::bf16 || dot == Dot::bf16 || !scratch.values || !scratch.scales) {
        throw std::invalid_argument("invalid prepared indirect XMX submission");
    }
    checked_product(rows, inputs);
    checked_product(rows, outputs);
    packed_word_count(outputs, inputs, bits);
    const auto groups = blocks(inputs, group_k);
    const auto padded = row_pad(rows);
    PreparedJobs copy{};
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        copy.items[i] = jobs[i];
        if (!copy.items[i].weights || !copy.items[i].output || copy.items[i].rows > rows) {
            throw std::invalid_argument("invalid prepared XMX job");
        }
        if (!copy.items[i].rows) copy.items[i].rows = rows;
        if (reinterpret_cast<std::uintptr_t>(copy.items[i].weights) % 16) {
            throw std::invalid_argument("direct XMX payload must be 16-byte aligned");
        }
        if ((copy.items[i].input_slot + 1) * padded * groups > scratch.groups) {
            throw std::invalid_argument("prepared indirect XMX scratch slot out of bounds");
        }
    }
    if (dot == Dot::subbyte || bits == Bits::i8) {
        switch (bits) {
            case Bits::i2: return dispatch_esimd_quant<2, 2>(queue, jobs.size(), rows, outputs, inputs, nullptr, nullptr, 0, {}, copy, scratch, deps);
            case Bits::i4: return dispatch_esimd_quant<4, 2>(queue, jobs.size(), rows, outputs, inputs, nullptr, nullptr, 0, {}, copy, scratch, deps);
            case Bits::i8: return dispatch_esimd_quant<8, 2>(queue, jobs.size(), rows, outputs, inputs, nullptr, nullptr, 0, {}, copy, scratch, deps);
            case Bits::bf16: break;
        }
    }
    Jobs widened{};
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        widened.items[i] = {nullptr, copy.items[i].weights, copy.items[i].output, copy.items[i].rows};
        widened.input_slot[i] = static_cast<std::uint8_t>(copy.items[i].input_slot);
    }
    auto run_s8 = [&]<unsigned B>() {
        if (rows == 1) return submit_integer<B, 1, true, true>(queue, jobs.size(), rows, outputs, inputs, nullptr, 0, nullptr, nullptr, 0, deps, widened, scratch.values, scratch.scales);
        if (rows <= 4) return submit_integer<B, 4, true, true>(queue, jobs.size(), rows, outputs, inputs, nullptr, 0, nullptr, nullptr, 0, deps, widened, scratch.values, scratch.scales);
        return submit_integer<B, 8, true, true>(queue, jobs.size(), rows, outputs, inputs, nullptr, 0, nullptr, nullptr, 0, deps, widened, scratch.values, scratch.scales);
    };
    if (bits == Bits::i2) return run_s8.template operator()<2>();
    if (bits == Bits::i4) return run_s8.template operator()<4>();
    throw std::invalid_argument("unsupported prepared indirect XMX bit width");
}

sycl::event multiply_indirect_prepared_dev(sycl::queue& queue, Bits bits, std::size_t rows,
                                           std::size_t outputs, std::size_t inputs,
                                           const PreparedJob* jobs_dev, std::size_t job_count,
                                           const IntegerScratch& scratch,
                                           const std::vector<sycl::event>& deps, Dot dot) {
    if (queue.get_backend() != sycl::backend::ext_oneapi_level_zero || !queue.get_device().is_gpu() ||
        !jobs_dev || job_count == 0 || rows == 0 || rows > max_indirect_rows ||
        bits == Bits::bf16 || dot == Dot::bf16 || !scratch.values || !scratch.scales) {
        throw std::invalid_argument("invalid XMX device-USM prepared indirect submission");
    }
    checked_product(rows, inputs);
    checked_product(rows, outputs);
    packed_word_count(outputs, inputs, bits);
    auto dependencies = deps;
    if (scratch.prepared) dependencies.push_back(*scratch.prepared);
    const DevPreparedJobs view{jobs_dev};
    switch (bits) {
        case Bits::i2: return dispatch_esimd_quant<2, 2>(queue, job_count, rows, outputs, inputs, nullptr, nullptr, 0, {}, view, scratch, dependencies);
        case Bits::i4: return dispatch_esimd_quant<4, 2>(queue, job_count, rows, outputs, inputs, nullptr, nullptr, 0, {}, view, scratch, dependencies);
        case Bits::i8: return dispatch_esimd_quant<8, 2>(queue, job_count, rows, outputs, inputs, nullptr, nullptr, 0, {}, view, scratch, dependencies);
        case Bits::bf16: throw std::invalid_argument("bf16 prepared indirect unsupported");
    }
    throw std::invalid_argument("unsupported XMX bit width");
}

sycl::event fused_swiglu_quant_indirect(
    sycl::queue& queue, Bits bits, std::size_t rows, std::size_t intermediate,
    std::size_t inputs, std::span<const FusedSwigluJob> jobs,
    const IntegerScratch& in_scratch, IntegerScratch& out_scratch,
    bool clamp_product, const std::vector<sycl::event>& deps) {
    if (queue.get_backend() != sycl::backend::ext_oneapi_level_zero || !queue.get_device().is_gpu() ||
        jobs.empty() || jobs.size() > max_jobs || rows == 0 || rows > max_indirect_rows ||
        intermediate == 0 || intermediate % group_k != 0 || bits == Bits::bf16 ||
        !in_scratch.values || !in_scratch.scales || !out_scratch.values || !out_scratch.scales) {
        throw std::invalid_argument("invalid fused SwiGLU XMX submission");
    }
    checked_product(rows, inputs);
    packed_word_count(intermediate, inputs, bits);
    const auto in_groups = blocks(inputs, group_k);
    const auto out_groups = intermediate / group_k;
    const auto padded = row_pad(rows);
    FusedJobs copy{};
    for (std::size_t i = 0; i < jobs.size(); ++i) {
        copy.items[i] = jobs[i];
        auto& j = copy.items[i];
        if (!j.gate_weights || !j.up_weights || !(j.limit >= 0.0f) || j.rows > rows) {
            throw std::invalid_argument("invalid fused SwiGLU job");
        }
        if (!j.rows) j.rows = rows;
        if (reinterpret_cast<std::uintptr_t>(j.gate_weights) % 16 ||
            reinterpret_cast<std::uintptr_t>(j.up_weights) % 16) {
            throw std::invalid_argument("direct XMX payload must be 16-byte aligned");
        }
        if ((j.input_slot + 1) * padded * in_groups > in_scratch.groups ||
            (j.output_slot + 1) * padded * out_groups > out_scratch.groups) {
            throw std::invalid_argument("fused SwiGLU scratch out of bounds");
        }
    }
    auto dependencies = deps;
    if (out_scratch.busy) dependencies.push_back(*out_scratch.busy);

    auto launch = [&]<unsigned B>() {
        if (rows == 1) {
            return submit_fused_swiglu_quant<B, 1>(queue, rows, intermediate, inputs, jobs.size(), copy,
                                                   in_scratch, out_scratch, clamp_product, dependencies);
        }
        if (rows == 2) {
            return submit_fused_swiglu_quant<B, 2>(queue, rows, intermediate, inputs, jobs.size(), copy,
                                                   in_scratch, out_scratch, clamp_product, dependencies);
        }
        if (rows <= 4) {
            return submit_fused_swiglu_quant<B, 4>(queue, rows, intermediate, inputs, jobs.size(), copy,
                                                   in_scratch, out_scratch, clamp_product, dependencies);
        }
        if (rows <= 8) {
            return submit_fused_swiglu_quant<B, 8, 1>(queue, rows, intermediate, inputs, jobs.size(), copy,
                                                      in_scratch, out_scratch, clamp_product, dependencies);
        }
        return submit_fused_swiglu_quant<B, 8, 2>(queue, rows, intermediate, inputs, jobs.size(), copy,
                                                  in_scratch, out_scratch, clamp_product, dependencies);
    };
    sycl::event done;
    switch (bits) {
        case Bits::i2: done = launch.template operator()<2>(); break;
        case Bits::i4: done = launch.template operator()<4>(); break;
        case Bits::i8: done = launch.template operator()<8>(); break;
        case Bits::bf16: throw std::invalid_argument("bf16 fused SwiGLU unsupported");
    }
    out_scratch.prepared = done;
    out_scratch.busy = done;
    return done;
}

sycl::event fused_swiglu_quant_indirect_dev(
    sycl::queue& queue, Bits bits, std::size_t rows, std::size_t intermediate,
    std::size_t inputs, const FusedSwigluJob* jobs_dev, std::size_t job_count,
    const IntegerScratch& in_scratch, IntegerScratch& out_scratch,
    bool clamp_product, const std::vector<sycl::event>& deps) {
    if (queue.get_backend() != sycl::backend::ext_oneapi_level_zero || !queue.get_device().is_gpu() ||
        !jobs_dev || job_count == 0 || rows == 0 || rows > max_indirect_rows ||
        intermediate == 0 || intermediate % group_k != 0 || bits == Bits::bf16 ||
        !in_scratch.values || !in_scratch.scales || !out_scratch.values || !out_scratch.scales) {
        throw std::invalid_argument("invalid device-USM fused SwiGLU XMX submission");
    }
    checked_product(rows, inputs);
    packed_word_count(intermediate, inputs, bits);
    auto dependencies = deps;
    if (out_scratch.busy) dependencies.push_back(*out_scratch.busy);
    const DevFusedJobs view{jobs_dev};

    auto launch = [&]<unsigned B>() {
        if (rows == 1) {
            return submit_fused_swiglu_quant<B, 1>(queue, rows, intermediate, inputs, job_count, view,
                                                   in_scratch, out_scratch, clamp_product, dependencies);
        }
        if (rows == 2) {
            return submit_fused_swiglu_quant<B, 2>(queue, rows, intermediate, inputs, job_count, view,
                                                   in_scratch, out_scratch, clamp_product, dependencies);
        }
        if (rows <= 4) {
            return submit_fused_swiglu_quant<B, 4>(queue, rows, intermediate, inputs, job_count, view,
                                                   in_scratch, out_scratch, clamp_product, dependencies);
        }
        if (rows <= 8) {
            return submit_fused_swiglu_quant<B, 8, 1>(queue, rows, intermediate, inputs, job_count, view,
                                                      in_scratch, out_scratch, clamp_product, dependencies);
        }
        return submit_fused_swiglu_quant<B, 8, 2>(queue, rows, intermediate, inputs, job_count, view,
                                                  in_scratch, out_scratch, clamp_product, dependencies);
    };
    sycl::event done;
    switch (bits) {
        case Bits::i2: done = launch.template operator()<2>(); break;
        case Bits::i4: done = launch.template operator()<4>(); break;
        case Bits::i8: done = launch.template operator()<8>(); break;
        case Bits::bf16: throw std::invalid_argument("bf16 fused SwiGLU unsupported");
    }
    out_scratch.prepared = done;
    out_scratch.busy = done;
    return done;
}

namespace {

template <std::size_t KS>
sycl::event submit_bf16_xve_gemv(sycl::queue& queue, std::size_t outputs, std::size_t inputs,
                                 const Activation* a, const std::uint32_t* weights, float* c,
                                 const std::vector<sycl::event>& deps) {
    const std::size_t tiles = blocks(outputs, tile_n);
    const std::size_t k_pad = blocks(inputs, group_k) * group_k;
    const std::size_t k_pairs = k_pad / 2u;
    const std::size_t tile_words = k_pairs * tile_n;
    const std::size_t k_chunks = k_pairs / 8u; // each chunk = 16 K elements = 8 uint32 words

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        sycl::local_accessor<float, 2> slm(sycl::range<2>(KS, tile_n), handler);
        handler.parallel_for(
            sycl::nd_range<2>({tiles, KS * tile_n}, {1, KS * tile_n}),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t nt = item.get_global_id(0);
                const std::size_t lid = item.get_local_id(1);
                const std::size_t ks = lid / tile_n;
                const std::size_t nl = lid % tile_n;
                auto sg = item.get_sub_group();

                const std::uint32_t* w_data = weights + nt * tile_words;
                const std::size_t slice = (k_chunks + KS - 1u) / KS;
                const std::size_t ch_begin = ks * slice;
                const std::size_t ch_end = sycl::min(ch_begin + slice, k_chunks);

                float acc = 0.0f;
                for (std::size_t ch = ch_begin; ch < ch_end; ++ch) {
                    const std::size_t kp = ch * 8u;
                    const std::uint32_t w0 = w_data[(kp + 0u) * tile_n + nl];
                    const std::uint32_t w1 = w_data[(kp + 1u) * tile_n + nl];
                    const std::uint32_t w2 = w_data[(kp + 2u) * tile_n + nl];
                    const std::uint32_t w3 = w_data[(kp + 3u) * tile_n + nl];
                    const std::uint32_t w4 = w_data[(kp + 4u) * tile_n + nl];
                    const std::uint32_t w5 = w_data[(kp + 5u) * tile_n + nl];
                    const std::uint32_t w6 = w_data[(kp + 6u) * tile_n + nl];
                    const std::uint32_t w7 = w_data[(kp + 7u) * tile_n + nl];
                    const std::size_t k_idx = ch * 16u + nl;
                    const float av = (k_idx < inputs) ? static_cast<float>(a[k_idx]) : 0.0f;
                    const std::uint32_t ws[8] = {w0, w1, w2, w3, w4, w5, w6, w7};
                    #pragma unroll
                    for (unsigned p = 0; p < 8; ++p) {
                        const float blo = static_cast<float>(sycl::bit_cast<Activation>(static_cast<std::uint16_t>(ws[p] & 0xFFFFu)));
                        const float bhi = static_cast<float>(sycl::bit_cast<Activation>(static_cast<std::uint16_t>(ws[p] >> 16)));
                        acc = sycl::fma(sycl::select_from_group(sg, av, p * 2u), blo, acc);
                        acc = sycl::fma(sycl::select_from_group(sg, av, p * 2u + 1u), bhi, acc);
                    }
                }
                slm[ks][nl] = acc;
                sycl::group_barrier(item.get_group());
                if (ks == 0) {
                    const std::size_t out_col = nt * tile_n + nl;
                    if (out_col < outputs) {
                        float sum = 0.0f;
                        #pragma unroll
                        for (std::size_t s = 0; s < KS; ++s) sum += slm[s][nl];
                        c[out_col] = sum;
                    }
                }
            });
    });
}

} // namespace

sycl::event multiply_bf16(sycl::queue& queue, std::size_t rows, std::size_t outputs,
                          std::size_t inputs, const Activation* a, const std::uint32_t* weights,
                          float* c, const std::vector<sycl::event>& deps) {
    if (rows == 1 && outputs && inputs && a && weights && c &&
        queue.get_backend() == sycl::backend::ext_oneapi_level_zero && queue.get_device().is_gpu()) {
        const std::size_t tiles = blocks(outputs, tile_n);
        if (tiles >= 64) return submit_bf16_xve_gemv<4>(queue, outputs, inputs, a, weights, c, deps);
        return submit_bf16_xve_gemv<16>(queue, outputs, inputs, a, weights, c, deps);
    }
    return multiply_grouped(queue, Bits::bf16, 1, rows, outputs, inputs, a, 0, weights, c, 0, deps);
}

sycl::event multiply_indirect(sycl::queue& queue, Bits bits, std::size_t rows,
                              std::size_t outputs, std::size_t inputs, std::span<const Job> jobs,
                              const std::vector<sycl::event>& deps, Dot dot, IntegerScratch* scratch) {
    if (queue.get_backend() != sycl::backend::ext_oneapi_level_zero || !queue.get_device().is_gpu() ||
        jobs.empty() || jobs.size() > max_jobs || rows == 0 || rows > max_indirect_rows) {
        throw std::invalid_argument("invalid XMX grouped expert submission");
    }
    checked_product(rows, inputs);
    checked_product(rows, outputs);
    if (bits == Bits::bf16) bf16_word_count(outputs, inputs);
    else packed_word_count(outputs, inputs, bits);
    Jobs copy{};
    std::copy(jobs.begin(), jobs.end(), copy.items.begin());
    for (auto& job : std::span(copy.items).first(jobs.size())) {
        if (job.rows > rows) throw std::invalid_argument("XMX job exceeds submission row count");
        if (!job.rows) job.rows = rows;
    }
    for (const auto& job : jobs) {
        if (!job.input || !job.weights || !job.output) throw std::invalid_argument("null grouped XMX operand");
        if ((bits == Bits::bf16 || (dot == Dot::integer && bits == Bits::i8) || dot == Dot::subbyte) &&
            reinterpret_cast<std::uintptr_t>(job.weights) % 16) {
            throw std::invalid_argument("direct XMX payload must be 16-byte aligned");
        }
    }
    if (scratch && dot != Dot::bf16 && bits != Bits::bf16) {
        for (std::size_t i = 0; i < jobs.size(); ++i) {
            std::size_t slot = 0;
            for (; slot < copy.input_count; ++slot) {
                const auto& source = copy.items[copy.input_source[slot]];
                if (source.input == copy.items[i].input && source.rows == copy.items[i].rows) break;
            }
            if (slot == copy.input_count) {
                copy.input_source[copy.input_count++] = static_cast<std::uint8_t>(i);
            }
            copy.input_slot[i] = static_cast<std::uint8_t>(slot);
        }
    }
    auto launch = [&]<unsigned B>() {
        if (rows == 1) {
            return submit<B, 1, true>(queue, jobs.size(), rows, outputs, inputs, nullptr, 0, nullptr,
                                       nullptr, 0, deps, dot, copy, scratch);
        }
        if (rows > 4) {
            return submit<B, 8, true>(queue, jobs.size(), rows, outputs, inputs, nullptr, 0, nullptr,
                                       nullptr, 0, deps, dot, copy, scratch);
        }
        return submit<B, 4, true>(queue, jobs.size(), rows, outputs, inputs, nullptr, 0, nullptr,
                                   nullptr, 0, deps, dot, copy, scratch);
    };
    switch (bits) {
        case Bits::i2: return launch.template operator()<2>();
        case Bits::i4: return launch.template operator()<4>();
        case Bits::i8: return launch.template operator()<8>();
        case Bits::bf16: return launch.template operator()<16>();
    }
    throw std::invalid_argument("unsupported XMX weight bit width");
}

PackedMatrix pack_weights(std::span<const float> weights, std::size_t outputs,
                          std::size_t inputs, Bits bits) {
    if (weights.size() != checked_product(outputs, inputs)) {
        throw std::invalid_argument("weight size must match outputs * inputs");
    }
    PackedMatrix packed{bits, outputs, inputs, std::vector<std::uint32_t>(packed_word_count(outputs, inputs, bits))};
    const unsigned b = bit_count(bits);
    const auto values_per_word = 32 / b;
    const auto mask = (1u << b) - 1;
    const int qmin = -(1 << (b - 1));
    const int qmax = -qmin - 1;
    const auto groups = blocks(inputs, group_k);
    const auto block_words = tile_n * (1 + group_k / values_per_word);

    for (std::size_t n = 0; n < outputs; ++n) {
        const auto lane = n % tile_n;
        for (std::size_t g = 0; g < groups; ++g) {
            const auto base = g * group_k;
            const auto count = std::min(group_k, inputs - base);
            const auto offset = (n / tile_n * groups + g) * block_words;
            const auto src = weights.subspan(n * inputs + base, count);
            float lo = 0.0f;
            float hi = 0.0f;
            for (const auto value : src) {
                if (!std::isfinite(value)) {
                    throw std::invalid_argument("non-finite XMX source weight");
                }
                lo = std::min(lo, value);
                hi = std::max(hi, value);
            }
            const float scale = std::max(lo / static_cast<float>(qmin), hi / static_cast<float>(qmax));
            packed.words[offset + lane] = std::bit_cast<std::uint32_t>(scale);
            if (scale == 0.0f) {
                continue;
            }
            for (std::size_t k = 0; k < count; ++k) {
                const int q = std::clamp(static_cast<int>(std::round(src[k] / scale)), qmin, qmax);
                auto& word = packed.words[offset + tile_n + k / values_per_word * tile_n + lane];
                word |= (static_cast<std::uint32_t>(q) & mask) << (k % values_per_word * b);
            }
        }
    }
    return packed;
}

PackedMatrix pack_weights_per_channel(std::span<const float> weights, std::size_t outputs,
                                      std::size_t inputs, Bits bits) {
    if (weights.size() != checked_product(outputs, inputs)) {
        throw std::invalid_argument("weight size must match outputs * inputs");
    }
    PackedMatrix packed{bits, outputs, inputs,
                        std::vector<std::uint32_t>(per_channel_word_count(outputs, inputs, bits))};
    const unsigned b = bit_count(bits);
    const auto values_per_word = 32 / b;
    const auto mask = (1u << b) - 1;
    const int qmin = -(1 << (b - 1));
    const int qmax = -qmin - 1;
    const auto k_pad = blocks(inputs, 32) * 32;
    const auto tile_words = tile_n * (1 + k_pad / values_per_word);

    for (std::size_t n = 0; n < outputs; ++n) {
        const auto lane = n % tile_n;
        const auto offset = (n / tile_n) * tile_words;
        const auto src = weights.subspan(n * inputs, inputs);
        float lo = 0.0f;
        float hi = 0.0f;
        for (const auto value : src) {
            if (!std::isfinite(value)) {
                throw std::invalid_argument("non-finite XMX source weight");
            }
            lo = std::min(lo, value);
            hi = std::max(hi, value);
        }
        const float scale = std::max(lo / static_cast<float>(qmin), hi / static_cast<float>(qmax));
        packed.words[offset + lane] = std::bit_cast<std::uint32_t>(scale);
        if (scale == 0.0f) {
            continue;
        }
        for (std::size_t k = 0; k < inputs; ++k) {
            const int q = std::clamp(static_cast<int>(std::round(src[k] / scale)), qmin, qmax);
            auto& word = packed.words[offset + tile_n + (k / values_per_word) * tile_n + lane];
            word |= (static_cast<std::uint32_t>(q) & mask) << ((k % values_per_word) * b);
        }
    }
    return packed;
}

sycl::event multiply(sycl::queue& queue, Bits bits, std::size_t rows, std::size_t outputs,
                     std::size_t inputs, const Activation* a, const std::uint32_t* weights,
                     float* c, const std::vector<sycl::event>& deps, Dot dot, IntegerScratch* scratch) {
    return multiply_grouped(queue, bits, 1, rows, outputs, inputs, a, 0, weights, c, 0, deps, dot, scratch);
}

sycl::event multiply_grouped(sycl::queue& queue, Bits bits, std::size_t matrices,
                             std::size_t rows, std::size_t outputs, std::size_t inputs,
                             const Activation* a, std::size_t a_stride, const std::uint32_t* weights,
                             float* c, std::size_t c_stride, const std::vector<sycl::event>& deps, Dot dot,
                             IntegerScratch* scratch) {
    if (queue.get_backend() != sycl::backend::ext_oneapi_level_zero || !queue.get_device().is_gpu()) {
        throw std::invalid_argument("XMX GEMM requires a Level Zero GPU queue");
    }
    if (!a || !weights || !c) {
        throw std::invalid_argument("XMX GEMM requires non-null matrix pointers");
    }
    if ((bits == Bits::bf16 || (dot == Dot::integer && bits == Bits::i8) || dot == Dot::subbyte) &&
        reinterpret_cast<std::uintptr_t>(weights) % 16) {
        throw std::invalid_argument("direct XMX payload must be 16-byte aligned");
    }
    const auto a_elements = checked_product(rows, inputs);
    const auto c_elements = checked_product(rows, outputs);
    checked_product(matrices, bits == Bits::bf16 ? bf16_word_count(outputs, inputs) :
                                                  packed_word_count(outputs, inputs, bits));
    if (matrices > 1) {
        if (a_stride < a_elements || c_stride < c_elements) {
            throw std::invalid_argument("XMX grouped matrix stride too short");
        }
        checked_product(matrices, a_stride);
        checked_product(matrices, c_stride);
    }
    switch (bits) {
        case Bits::i2: return submit_rows<2>(queue, matrices, rows, outputs, inputs, a, a_stride, weights, c, c_stride, deps, dot, scratch);
        case Bits::i4: return submit_rows<4>(queue, matrices, rows, outputs, inputs, a, a_stride, weights, c, c_stride, deps, dot, scratch);
        case Bits::i8: return submit_rows<8>(queue, matrices, rows, outputs, inputs, a, a_stride, weights, c, c_stride, deps, dot, scratch);
        case Bits::bf16: return submit_rows<16>(queue, matrices, rows, outputs, inputs, a, a_stride, weights, c, c_stride, deps, Dot::bf16);
    }
    throw std::invalid_argument("unsupported XMX weight bit width");
}

sycl::event gather_int8(sycl::queue& queue, std::size_t rows, std::size_t width, std::size_t row,
                        const std::uint32_t* weights, float* output, const std::vector<sycl::event>& deps) {
    packed_word_count(rows, width, Bits::i8);
    if (row >= rows || !weights || !output) {
        throw std::invalid_argument("invalid XMX embedding row");
    }
    constexpr auto block_words = tile_n * (1 + group_k / 4);
    const auto tile_base = row / tile_n * blocks(width, group_k) * block_words;
    const auto column = row % tile_n;
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::range<1>(width), [=](sycl::id<1> index) {
            const auto k = index[0];
            const auto i = k % group_k;
            const auto* group = weights + tile_base + k / group_k * block_words;
            const auto packed = group[tile_n + i / 4 * tile_n + column];
            const auto code = static_cast<int>((packed >> (i % 4 * 8)) & 255);
            output[k] = sycl::bit_cast<float>(group[column]) * static_cast<float>((code ^ 128) - 128);
        });
    });
}

sycl::event gather_int8_batch(sycl::queue& queue, std::size_t rows, std::size_t width,
                              std::size_t count, const std::uint32_t* row_ids,
                              const std::uint32_t* weights, float* output,
                              const std::vector<sycl::event>& deps) {
    packed_word_count(rows, width, Bits::i8);
    if (!count) {
        return deps.empty() ? queue.submit([](sycl::handler& h) { h.single_task([]() {}); }) : deps.front();
    }
    if (!row_ids || !weights || !output) {
        throw std::invalid_argument("invalid XMX batched embedding arguments");
    }
    constexpr auto block_words = tile_n * (1 + group_k / 4);
    const auto k_blocks = blocks(width, group_k);
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::range<2>(count, width), [=](sycl::id<2> index) {
            const auto r_idx = index[0];
            const auto row = static_cast<std::size_t>(row_ids[r_idx]);
            if (row >= rows) return; // sentinel skips vision image_token_id slots
            const auto k = index[1];
            const auto tile_base = (row / tile_n) * k_blocks * block_words;
            const auto column = row % tile_n;
            const auto i = k % group_k;
            const auto* group = weights + tile_base + (k / group_k) * block_words;
            const auto packed = group[tile_n + (i / 4) * tile_n + column];
            const auto code = static_cast<int>((packed >> ((i % 4) * 8)) & 255);
            output[r_idx * width + k] = sycl::bit_cast<float>(group[column]) * static_cast<float>((code ^ 128) - 128);
        });
    });
}


template <unsigned B, int M_DPAS, int MR = 1, typename HcNormT = float, bool DoQuant = true>
sycl::event submit_hc_up_pre_mix_quant(
    sycl::queue& queue, std::size_t rows, std::size_t hidden, std::size_t hc_streams, std::size_t inputs,
    const std::uint32_t* up_weights, const HcNormT* hc_normed,
    float* layer_in, Activation* bf_out,
    const IntegerScratch& in_scratch, IntegerScratch& out_scratch,
    const std::vector<sycl::event>& deps) {
    static_assert(B == 2 || B == 4 || B == 8);
    static_assert(MR == 1 || (MR == 2 && M_DPAS == 8));
    using Precision = es::xmx::dpas_argument_type;
    constexpr auto precision = B == 2 ? Precision::s2 : B == 4 ? Precision::s4 : Precision::s8;
    constexpr int k_tile = 32, pack = 32 / B;
    constexpr int a_words = k_tile / 4;                  // 8 u32s
    constexpr int b_words = k_tile / pack * tile_n;      // 32 / 64 / 128 u32s
    constexpr auto block_words = tile_n * (1 + group_k / pack);
    constexpr int m_block = MR * M_DPAS;

    const auto in_groups = blocks(inputs, group_k);
    const auto out_groups = blocks(hidden, group_k);
    const auto padded = row_pad(rows);
    const auto m_tiles = (padded + m_block - 1) / m_block;
    const auto hc_width = hc_streams * hidden;
    const float inv_streams = 1.0f / static_cast<float>(hc_streams);

    const std::int8_t* a = in_scratch.values;
    const float* a_scales = in_scratch.scales;
    std::int8_t* out_q = out_scratch.values;
    float* out_s = out_scratch.scales;

    std::vector<sycl::event> wait = deps;
    if (in_scratch.prepared) wait.push_back(*in_scratch.prepared);
    if constexpr (DoQuant) {
        if (out_scratch.busy) wait.push_back(*out_scratch.busy);
    }

    const auto grf_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<(M_DPAS >= 4) ? 256 : 128>};
    auto ev = queue.submit([&](sycl::handler& handler) {
        handler.depends_on(wait);
        handler.parallel_for(
            sycl::nd_range<2>({out_groups, m_tiles * 4}, {1, 4}), grf_props,
            [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                constexpr std::uint32_t meta_slm_bytes = M_DPAS * 16 * sizeof(float);
                // When M_DPAS == 8 and inputs == 256 (in_groups == 2), cache the entire [m_block, 256]
                // INT8 input in 4 KiB SLM once before looping over hc_streams.
                constexpr std::uint32_t a_slm_bytes = (M_DPAS == 8) ? (2u * m_block * group_k) : 0u;
                es::slm_init<meta_slm_bytes + a_slm_bytes>();

                const auto ig = item.get_group(0);
                const auto tm = item.get_group(1);
                const auto tid = item.get_local_id(1); // 0..3
                const auto row = tm * m_block;

                if (row >= rows) {
                    es::simd<std::uint32_t, 8> z8(0u);
                    for (int r = 0; r < m_block; ++r) {
                        if (row + static_cast<std::size_t>(r) < padded) {
                            const auto out_g = (row + static_cast<std::size_t>(r)) * out_groups + ig;
                            auto* dst = reinterpret_cast<std::uint32_t*>(out_q + out_g * group_k + tid * 32);
                            es::block_store<std::uint32_t, 8>(dst, z8);
                            if (tid == 0) out_s[out_g] = 0.0f;
                        }
                    }
                    return;
                }

                const bool has_hi = (MR == 2) && (row + M_DPAS < rows);
                const std::size_t col0 = ig * group_k + tid * 32;
                const std::size_t col1 = col0 + tile_n;
                const bool use_a_slm = (M_DPAS == 8 && in_groups <= 2);

                if constexpr (M_DPAS == 8) {
                    if (use_a_slm) {
                        for (std::size_t g = 0; g < in_groups; ++g) {
                            #pragma unroll
                            for (int m = 0; m < MR; ++m) {
                                if (m == 0 || has_hi) {
                                    const std::size_t a_grp = (row + m * M_DPAS) * in_groups + g;
                                    #pragma unroll
                                    for (int lr = 0; lr < 2; ++lr) {
                                        const int r = static_cast<int>(tid) * 2 + lr;
                                        const auto* ptr = reinterpret_cast<const std::uint32_t*>(
                                            a + (a_grp + r * in_groups) * group_k);
                                        auto av = es::block_load<std::uint32_t, group_k / 4>(ptr);
                                        const std::uint32_t slm_off = meta_slm_bytes +
                                            static_cast<std::uint32_t>((g * m_block + m * M_DPAS + r) * group_k);
                                        es::slm_block_store<std::uint32_t, group_k / 4>(slm_off, av);
                                    }
                                }
                            }
                        }
                        es::barrier();
                    }
                }

                es::simd<float, MR * M_DPAS * tile_n> mix0(0.0f);
                es::simd<float, MR * M_DPAS * tile_n> mix1(0.0f);

                for (std::size_t s = 0; s < hc_streams; ++s) {
                    const std::size_t nt0 = (s * hidden + col0) / tile_n;
                    const std::size_t nt1 = nt0 + 1;
                    es::simd<float, MR * M_DPAS * tile_n> u0_tot(0.0f);
                    es::simd<float, MR * M_DPAS * tile_n> u1_tot(0.0f);

                    for (std::size_t g = 0; g < in_groups; ++g) {
                        const std::size_t a_grp_lo = row * in_groups + g;
                        const std::size_t a_grp_hi = a_grp_lo + M_DPAS * in_groups;
                        es::simd<float, MR * M_DPAS> a_scale(0.0f);
                        #pragma unroll
                        for (int m = 0; m < MR; ++m) {
                            if (m == 0 || has_hi) {
                                const std::size_t a_grp = (m == 0) ? a_grp_lo : a_grp_hi;
                                #pragma unroll
                                for (int r = 0; r < M_DPAS; ++r) {
                                    a_scale[m * M_DPAS + r] = a_scales[a_grp + r * in_groups];
                                }
                            }
                        }

                        const auto* wb0 = up_weights + (nt0 * in_groups + g) * block_words;
                        const auto* wb1 = up_weights + (nt1 * in_groups + g) * block_words;
                        es::simd<float, tile_n> ws0 = es::block_load<float, tile_n>(reinterpret_cast<const float*>(wb0));
                        es::simd<float, tile_n> ws1 = es::block_load<float, tile_n>(reinterpret_cast<const float*>(wb1));

                        es::simd<std::int32_t, MR * M_DPAS * tile_n> acc0(0), acc1(0);
                        #pragma unroll
                        for (int k = 0; k < static_cast<int>(group_k); k += k_tile) {
                            es::simd<std::uint32_t, M_DPAS * a_words> ax_lo;
                            es::simd<std::uint32_t, M_DPAS * a_words> ax_hi;
                            if constexpr (M_DPAS == 8) {
                                if (use_a_slm) {
                                    #pragma unroll
                                    for (int r = 0; r < M_DPAS; ++r) {
                                        const std::uint32_t slm_off = meta_slm_bytes +
                                            static_cast<std::uint32_t>((g * m_block + r) * group_k + k);
                                        ax_lo.template select<a_words, 1>(r * a_words) =
                                            es::slm_block_load<std::uint32_t, a_words>(slm_off);
                                    }
                                    if constexpr (MR == 2) {
                                        if (has_hi) {
                                            #pragma unroll
                                            for (int r = 0; r < M_DPAS; ++r) {
                                                const std::uint32_t slm_off = meta_slm_bytes +
                                                    static_cast<std::uint32_t>((g * m_block + M_DPAS + r) * group_k + k);
                                                ax_hi.template select<a_words, 1>(r * a_words) =
                                                    es::slm_block_load<std::uint32_t, a_words>(slm_off);
                                            }
                                        }
                                    }
                                } else {
                                    #pragma unroll
                                    for (int r = 0; r < M_DPAS; ++r) {
                                        const auto* ptr = reinterpret_cast<const std::uint32_t*>(
                                            a + (a_grp_lo + r * in_groups) * group_k + k);
                                        ax_lo.template select<a_words, 1>(r * a_words) = es::block_load<std::uint32_t, a_words>(ptr);
                                    }
                                    if constexpr (MR == 2) {
                                        if (has_hi) {
                                            #pragma unroll
                                            for (int r = 0; r < M_DPAS; ++r) {
                                                const auto* ptr = reinterpret_cast<const std::uint32_t*>(
                                                    a + (a_grp_hi + r * in_groups) * group_k + k);
                                                ax_hi.template select<a_words, 1>(r * a_words) = es::block_load<std::uint32_t, a_words>(ptr);
                                            }
                                        }
                                    }
                                }
                            } else {
                                #pragma unroll
                                for (int r = 0; r < M_DPAS; ++r) {
                                    const auto* ptr = reinterpret_cast<const std::uint32_t*>(
                                        a + (a_grp_lo + r * in_groups) * group_k + k);
                                    ax_lo.template select<a_words, 1>(r * a_words) = es::block_load<std::uint32_t, a_words>(ptr);
                                }
                            }

                            const auto off = tile_n + k / pack * tile_n;
                            auto bw0 = load_b_tile<b_words>(wb0 + off);
                            auto bw1 = load_b_tile<b_words>(wb1 + off);
                            acc0.template select<M_DPAS * tile_n, 1>(0) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                acc0.template select<M_DPAS * tile_n, 1>(0).read(), bw0, ax_lo);
                            acc1.template select<M_DPAS * tile_n, 1>(0) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                acc1.template select<M_DPAS * tile_n, 1>(0).read(), bw1, ax_lo);
                            if constexpr (MR == 2) {
                                if (has_hi) {
                                    acc0.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                        std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                        acc0.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n).read(), bw0, ax_hi);
                                    acc1.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                        std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                        acc1.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n).read(), bw1, ax_hi);
                                }
                            }
                        }

                        #pragma unroll
                        for (int m = 0; m < MR; ++m) {
                            if (m == 0 || has_hi) {
                                #pragma unroll
                                for (int r = 0; r < M_DPAS; ++r) {
                                    const float as = a_scale[m * M_DPAS + r];
                                    const int idx = (m * M_DPAS + r) * tile_n;
                                    es::simd<float, tile_n> v0 = acc0.template select<tile_n, 1>(idx).read();
                                    es::simd<float, tile_n> v1 = acc1.template select<tile_n, 1>(idx).read();
                                    u0_tot.template select<tile_n, 1>(idx) = scaled_accumulate(
                                        v0, ws0 * as, u0_tot.template select<tile_n, 1>(idx).read());
                                    u1_tot.template select<tile_n, 1>(idx) = scaled_accumulate(
                                        v1, ws1 * as, u1_tot.template select<tile_n, 1>(idx).read());
                                }
                            }
                        }
                    }

                    // Epilogue fusion for stream s: mix += sigmoid(u_s) * hc_normed[row, s, col]
                    #pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        const std::size_t row_base = row + m * M_DPAS;
                        #pragma unroll
                        for (int r = 0; r < M_DPAS; ++r) {
                            const std::size_t gr = row_base + static_cast<std::size_t>(r);
                            if (gr < rows) {
                                const int idx = (m * M_DPAS + r) * tile_n;
                                const HcNormT* h_ptr = hc_normed + gr * hc_width + s * hidden;
                                es::simd<float, tile_n> hn0;
                                es::simd<float, tile_n> hn1;
                                if constexpr (std::is_same_v<HcNormT, Activation>) {
                                    auto hbf = es::block_load<Activation, 2 * tile_n>(h_ptr + col0);
                                    hn0 = hbf.template select<tile_n, 1>(0);
                                    hn1 = hbf.template select<tile_n, 1>(tile_n);
                                } else {
                                    hn0 = es::block_load<float, tile_n>(h_ptr + col0);
                                    hn1 = es::block_load<float, tile_n>(h_ptr + col1);
                                }
                                es::simd<float, tile_n> s0 = eval_sigmoid(u0_tot.template select<tile_n, 1>(idx).read());
                                es::simd<float, tile_n> s1 = eval_sigmoid(u1_tot.template select<tile_n, 1>(idx).read());
                                mix0.template select<tile_n, 1>(idx) += s0 * hn0;
                                mix1.template select<tile_n, 1>(idx) += s1 * hn1;
                            }
                        }
                    }
                }

                // Store layer_in (FP32), optional bf_out (BF16), and optional group-128 INT8 quantize into out_scratch.
                if constexpr (!DoQuant) {
                    #pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        const std::size_t row_base = row + m * M_DPAS;
                        for (int r = 0; r < M_DPAS; ++r) {
                            const std::size_t gr = row_base + static_cast<std::size_t>(r);
                            if (gr < rows) {
                                const int idx = (m * M_DPAS + r) * tile_n;
                                es::simd<float, tile_n> v0 = mix0.template select<tile_n, 1>(idx).read() * inv_streams;
                                es::simd<float, tile_n> v1 = mix1.template select<tile_n, 1>(idx).read() * inv_streams;
                                if (layer_in) {
                                    es::block_store<float, tile_n>(layer_in + gr * hidden + col0, v0);
                                    es::block_store<float, tile_n>(layer_in + gr * hidden + col1, v1);
                                }
                                if (bf_out) {
                                    es::simd<Activation, tile_n> bf0 = v0;
                                    es::simd<Activation, tile_n> bf1 = v1;
                                    es::block_store<Activation, tile_n>(bf_out + gr * hidden + col0, bf0);
                                    es::block_store<Activation, tile_n>(bf_out + gr * hidden + col1, bf1);
                                }
                            }
                        }
                    }
                    return;
                }
                #pragma unroll
                for (int m = 0; m < MR; ++m) {
                    const std::size_t row_base = row + m * M_DPAS;
                    es::simd<float, 2 * M_DPAS * tile_n> q_vals_f;
                    for (int r = 0; r < M_DPAS; ++r) {
                        const std::size_t gr = row_base + static_cast<std::size_t>(r);
                        if (gr < rows) {
                            const int idx = (m * M_DPAS + r) * tile_n;
                            es::simd<float, tile_n> v0 = mix0.template select<tile_n, 1>(idx).read() * inv_streams;
                            es::simd<float, tile_n> v1 = mix1.template select<tile_n, 1>(idx).read() * inv_streams;
                            if (layer_in) {
                                es::block_store<float, tile_n>(layer_in + gr * hidden + col0, v0);
                                es::block_store<float, tile_n>(layer_in + gr * hidden + col1, v1);
                            }
                            es::simd<Activation, tile_n> bf0 = v0;
                            es::simd<Activation, tile_n> bf1 = v1;
                            if (bf_out) {
                                es::block_store<Activation, tile_n>(bf_out + gr * hidden + col0, bf0);
                                es::block_store<Activation, tile_n>(bf_out + gr * hidden + col1, bf1);
                            }
                            es::simd<float, tile_n> r0 = bf0;
                            es::simd<float, tile_n> r1 = bf1;
                            q_vals_f.template select<tile_n, 1>(r * tile_n) = r0;
                            q_vals_f.template select<tile_n, 1>((M_DPAS + r) * tile_n) = r1;
                            const float p0 = es::hmax<float>(es::abs(r0));
                            const float p1 = es::hmax<float>(es::abs(r1));
                            const float lpeak = p0 > p1 ? p0 : p1;
                            const bool bad = (r0 != r0).any() || (r1 != r1).any() ||
                                             (es::abs(r0) == std::numeric_limits<float>::infinity()).any() ||
                                             (es::abs(r1) == std::numeric_limits<float>::infinity()).any();
                            es::simd<float, 4> meta(0.0f);
                            meta[0] = lpeak;
                            meta[1] = bad ? 1.0f : 0.0f;
                            es::slm_block_store<float, 4>((r * 16 + tid * 4) * sizeof(float), meta);
                        }
                    }
                    es::barrier();

                    for (int r = 0; r < M_DPAS; ++r) {
                        const std::size_t gr = row_base + static_cast<std::size_t>(r);
                        if (gr >= padded) continue;
                        const auto out_g = gr * out_groups + ig;
                        auto* dst = reinterpret_cast<std::uint32_t*>(out_q + out_g * group_k + tid * 32);
                        if (gr < rows) {
                            auto meta = es::slm_block_load<float, 16>(r * 16 * sizeof(float));
                            float peak = meta[0];
                            if (meta[4] > peak) peak = meta[4];
                            if (meta[8] > peak) peak = meta[8];
                            if (meta[12] > peak) peak = meta[12];
                            const bool invalid = (meta[1] + meta[5] + meta[9] + meta[13]) > 0.0f;
                            const float inv = (peak > 0.0f && !invalid) ? (127.0f / peak) : 0.0f;
                            auto r0 = q_vals_f.template select<tile_n, 1>(r * tile_n).read();
                            auto r1 = q_vals_f.template select<tile_n, 1>((M_DPAS + r) * tile_n).read();
                            es::simd<std::int8_t, 32> q32(0);
                            if (peak > 0.0f && !invalid) {
                                q32.template select<tile_n, 1>(0) = es::rnde<float>(
                                    es::min(es::max(r0 * inv, -127.0f), 127.0f));
                                q32.template select<tile_n, 1>(tile_n) = es::rnde<float>(
                                    es::min(es::max(r1 * inv, -127.0f), 127.0f));
                            }
                            es::block_store<std::uint32_t, 8>(dst, q32.template bit_cast_view<std::uint32_t>().read());
                            if (tid == 0) {
                                out_s[out_g] = invalid ? std::numeric_limits<float>::quiet_NaN() : (peak / 127.0f);
                            }
                        } else {
                            es::simd<std::uint32_t, 8> z8(0u);
                            es::block_store<std::uint32_t, 8>(dst, z8);
                            if (tid == 0) out_s[out_g] = 0.0f;
                        }
                    }
                    if constexpr (MR == 2) {
                        if (m == 0) es::barrier();
                    }
                }
            });
    });
    if constexpr (DoQuant) {
        out_scratch.prepared = ev;
        out_scratch.busy = ev;
    }
    return ev;
}

template <std::size_t R>
sycl::event submit_hc_up_pre_mix_dp4a(
    sycl::queue& queue, std::size_t hidden, std::size_t hc_streams, std::size_t inputs,
    const std::uint32_t* up_weights, const float* hc_normed,
    float* layer_in, Activation* bf_out,
    const IntegerScratch& in_scratch,
    const std::vector<sycl::event>& deps) {
    static_assert(R >= 1 && R <= 6);
    constexpr std::size_t block_words = tile_n * (1u + group_k / 4u); // 16 + 512 = 528 u32s
    const std::size_t in_groups = blocks(inputs, group_k);
    const std::size_t n_tiles = hidden / tile_n; // 128 tiles x 4 streams = 512 threads (4 WGs/Xe2-core)
    const std::size_t hc_width = hc_streams * hidden;
    const float inv_streams = 1.0f / static_cast<float>(hc_streams);
    const std::int8_t* a = in_scratch.values;
    const float* a_scales = in_scratch.scales;

    std::vector<sycl::event> wait = deps;
    if (in_scratch.prepared) wait.push_back(*in_scratch.prepared);

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(wait);
        handler.parallel_for(
            sycl::nd_range<2>({n_tiles, 4u}, {1u, 4u}),
            [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                constexpr std::uint32_t slm_bytes = static_cast<std::uint32_t>(4u * R * tile_n * sizeof(float));
                es::slm_init<slm_bytes>();

                const std::size_t nt = item.get_group(0);
                const std::size_t s = item.get_local_id(1); // 0..3 = hc_stream
                const std::size_t col = nt * tile_n;
                const std::size_t w_nt = (s * hidden + col) / tile_n;

                es::simd<float, tile_n> u_tot[R];
                #pragma unroll
                for (std::size_t r = 0; r < R; ++r) u_tot[r] = 0.0f;

                for (std::size_t g = 0; g < in_groups; ++g) {
                    const auto* wb = up_weights + (w_nt * in_groups + g) * block_words;
                    es::simd<float, tile_n> ws = es::block_load<float, tile_n>(reinterpret_cast<const float*>(wb));
                    const std::int32_t* w_data = reinterpret_cast<const std::int32_t*>(wb + tile_n);

                    es::simd<std::int32_t, tile_n> acc[R];
                    #pragma unroll
                    for (std::size_t r = 0; r < R; ++r) acc[r] = 0;

                    for (std::size_t ch = 0; ch < 8u; ++ch) {
                        auto w64 = es::block_load<std::int32_t, 64>(w_data + ch * 64u);
                        auto w0 = w64.template select<16, 1>(0).read();
                        auto w1 = w64.template select<16, 1>(16).read();
                        auto w2 = w64.template select<16, 1>(32).read();
                        auto w3 = w64.template select<16, 1>(48).read();
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) {
                            const std::size_t a_grp = r * in_groups + g;
                            auto a4 = es::block_load<std::int32_t, 4>(
                                reinterpret_cast<const std::int32_t*>(a + a_grp * group_k + ch * 16u));
                            acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                acc[r], w0, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[0])));
                            acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                acc[r], w1, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[1])));
                            acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                acc[r], w2, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[2])));
                            acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                acc[r], w3, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[3])));
                        }
                    }

                    #pragma unroll
                    for (std::size_t r = 0; r < R; ++r) {
                        const float as = a_scales[r * in_groups + g];
                        u_tot[r] = scaled_accumulate(es::simd<float, tile_n>(acc[r]), ws * as, u_tot[r]);
                    }
                }

                #pragma unroll
                for (std::size_t r = 0; r < R; ++r) {
                    es::simd<float, tile_n> hn = es::block_load<float, tile_n>(
                        hc_normed + r * hc_width + s * hidden + col);
                    es::simd<float, tile_n> contrib = eval_sigmoid(u_tot[r]) * hn;
                    es::slm_block_store<float, tile_n>(
                        static_cast<std::uint32_t>((s * R + r) * tile_n * sizeof(float)), contrib);
                }
                es::barrier();

                if (s == 0) {
                    #pragma unroll
                    for (std::size_t r = 0; r < R; ++r) {
                        es::simd<float, tile_n> sum = es::slm_block_load<float, tile_n>(
                            static_cast<std::uint32_t>(r * tile_n * sizeof(float)));
                        #pragma unroll
                        for (std::size_t st = 1; st < 4u; ++st) {
                            sum += es::slm_block_load<float, tile_n>(
                                static_cast<std::uint32_t>((st * R + r) * tile_n * sizeof(float)));
                        }
                        es::simd<float, tile_n> v = sum * inv_streams;
                        if (layer_in) es::block_store<float, tile_n>(layer_in + r * hidden + col, v);
                        if (bf_out) {
                            es::simd<Activation, tile_n> bf = v;
                            es::block_store<Activation, tile_n>(bf_out + r * hidden + col, bf);
                        }
                    }
                }
            });
    });
}

// High-bandwidth 2-N-tile (32 cols/thread = 64B full-cache-line BF16 loads/stores,
// 4 threads/WG = 128 cols/WG) Prefill HC Up + Pre-Mix kernel when skip_quant == true.
// Halves hc_normed cache-line transactions and halves ax SLM loads vs 1-N-tile while staying 0-spill.
template <unsigned B, typename HcNormT = float>
sycl::event submit_hc_up_pre_mix_noquant_prefill(
    sycl::queue& queue, std::size_t rows, std::size_t hidden, std::size_t hc_streams, std::size_t inputs,
    const std::uint32_t* up_weights, const HcNormT* hc_normed,
    float* layer_in, Activation* bf_out,
    const IntegerScratch& in_scratch,
    const std::vector<sycl::event>& deps) {
    static_assert(B == 2 || B == 4 || B == 8);
    using Precision = es::xmx::dpas_argument_type;
    constexpr auto precision = B == 2 ? Precision::s2 : B == 4 ? Precision::s4 : Precision::s8;
    constexpr int M_DPAS = 8, MR = 2, m_block = MR * M_DPAS; // 16 rows/WG
    constexpr int k_tile = 32, pack = 32 / B;
    constexpr int a_words = k_tile / 4;                  // 8 u32s
    constexpr int b_words = k_tile / pack * tile_n;      // 32 / 64 / 128 u32s
    constexpr auto block_words = tile_n * (1 + group_k / pack);

    const auto in_groups = blocks(inputs, group_k);
    const auto out_groups = blocks(hidden, group_k); // 16 groups of 128 cols (4 threads/WG x 32 cols)
    const auto m_tiles = (rows + m_block - 1) / m_block;
    const auto hc_width = hc_streams * hidden;
    const float inv_streams = 1.0f / static_cast<float>(hc_streams);
    const std::int8_t* a = in_scratch.values;
    const float* a_scales = in_scratch.scales;

    std::vector<sycl::event> wait = deps;
    if (in_scratch.prepared) wait.push_back(*in_scratch.prepared);

    const auto grf_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<256>};
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(wait);
        handler.parallel_for(
            sycl::nd_range<2>({out_groups, m_tiles * 4u}, {1u, 4u}), grf_props,
            [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                // 4 KiB SLM caches entire [16, 256] INT8 input shared across all 4 threads (each handles 32 cols).
                constexpr std::uint32_t a_slm_bytes = 2u * m_block * group_k;
                es::slm_init<a_slm_bytes>();

                const auto ig = item.get_group(0);
                const auto tm = item.get_group(1);
                const auto tid = item.get_local_id(1); // 0..3
                const auto row = tm * m_block;
                if (row >= rows) return;

                const bool has_hi = (row + M_DPAS < rows);
                const std::size_t col = ig * group_k + tid * (2u * tile_n);
                const bool use_a_slm = (in_groups <= 2);

                if (use_a_slm) {
                    for (std::size_t g = 0; g < in_groups; ++g) {
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const std::size_t lr = tid * 4u + static_cast<std::size_t>(p);
                            if (row + lr < rows) {
                                const std::size_t a_grp = (row + lr) * in_groups + g;
                                const auto* ptr = reinterpret_cast<const std::uint32_t*>(a + a_grp * group_k);
                                auto av = es::block_load<std::uint32_t, group_k / 4>(ptr);
                                const std::uint32_t slm_off = static_cast<std::uint32_t>((g * m_block + lr) * group_k);
                                es::slm_block_store<std::uint32_t, group_k / 4>(slm_off, av);
                            }
                        }
                    }
                    es::barrier();
                }

                es::simd<float, m_block * tile_n> mix0(0.0f), mix1(0.0f);

                for (std::size_t s = 0; s < hc_streams; ++s) {
                    const std::size_t nt0 = (s * hidden + col) / tile_n;
                    const std::size_t nt1 = nt0 + 1u;
                    es::simd<float, m_block * tile_n> u0(0.0f), u1(0.0f);

                    for (std::size_t g = 0; g < in_groups; ++g) {
                        es::simd<float, m_block> a_scale(0.0f);
                        #pragma unroll
                        for (int m = 0; m < MR; ++m) {
                            if (m == 0 || has_hi) {
                                const std::size_t a_grp = (row + m * M_DPAS) * in_groups + g;
                                #pragma unroll
                                for (int r = 0; r < M_DPAS; ++r) {
                                    a_scale[m * M_DPAS + r] = a_scales[a_grp + r * in_groups];
                                }
                            }
                        }

                        const auto* wb0 = up_weights + (nt0 * in_groups + g) * block_words;
                        const auto* wb1 = up_weights + (nt1 * in_groups + g) * block_words;
                        es::simd<float, tile_n> ws0 = es::block_load<float, tile_n>(reinterpret_cast<const float*>(wb0));
                        es::simd<float, tile_n> ws1 = es::block_load<float, tile_n>(reinterpret_cast<const float*>(wb1));
                        es::simd<std::int32_t, m_block * tile_n> acc0(0), acc1(0);

                        #pragma unroll
                        for (int k = 0; k < static_cast<int>(group_k); k += k_tile) {
                            es::simd<std::uint32_t, M_DPAS * a_words> ax_lo, ax_hi;
                            if (use_a_slm) {
                                #pragma unroll
                                for (int r = 0; r < M_DPAS; ++r) {
                                    ax_lo.template select<a_words, 1>(r * a_words) =
                                        es::slm_block_load<std::uint32_t, a_words>(
                                            static_cast<std::uint32_t>((g * m_block + r) * group_k + k));
                                }
                                if (has_hi) {
                                    #pragma unroll
                                    for (int r = 0; r < M_DPAS; ++r) {
                                        ax_hi.template select<a_words, 1>(r * a_words) =
                                            es::slm_block_load<std::uint32_t, a_words>(
                                                static_cast<std::uint32_t>((g * m_block + M_DPAS + r) * group_k + k));
                                    }
                                }
                            } else {
                                #pragma unroll
                                for (int r = 0; r < M_DPAS; ++r) {
                                    ax_lo.template select<a_words, 1>(r * a_words) =
                                        es::block_load<std::uint32_t, a_words>(
                                            reinterpret_cast<const std::uint32_t*>(a + ((row + r) * in_groups + g) * group_k + k));
                                }
                                if (has_hi) {
                                    #pragma unroll
                                    for (int r = 0; r < M_DPAS; ++r) {
                                        ax_hi.template select<a_words, 1>(r * a_words) =
                                            es::block_load<std::uint32_t, a_words>(
                                                reinterpret_cast<const std::uint32_t*>(a + ((row + M_DPAS + r) * in_groups + g) * group_k + k));
                                    }
                                }
                            }
                            const auto off = tile_n + k / pack * tile_n;
                            auto bw0 = load_b_tile<b_words>(wb0 + off);
                            acc0.template select<M_DPAS * tile_n, 1>(0) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                acc0.template select<M_DPAS * tile_n, 1>(0).read(), bw0, ax_lo);
                            if (has_hi) {
                                acc0.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                    std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                    acc0.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n).read(), bw0, ax_hi);
                            }
                            auto bw1 = load_b_tile<b_words>(wb1 + off);
                            acc1.template select<M_DPAS * tile_n, 1>(0) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                acc1.template select<M_DPAS * tile_n, 1>(0).read(), bw1, ax_lo);
                            if (has_hi) {
                                acc1.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n) = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                    std::uint32_t, std::uint32_t, precision, Precision::s8>(
                                    acc1.template select<M_DPAS * tile_n, 1>(M_DPAS * tile_n).read(), bw1, ax_hi);
                            }
                        }

                        #pragma unroll
                        for (int r = 0; r < m_block; ++r) {
                            if (r < M_DPAS || has_hi) {
                                const int idx = r * tile_n;
                                const float as = float(a_scale[r]);
                                es::simd<float, tile_n> v0 = acc0.template select<tile_n, 1>(idx).read();
                                es::simd<float, tile_n> v1 = acc1.template select<tile_n, 1>(idx).read();
                                u0.template select<tile_n, 1>(idx) = scaled_accumulate(v0, ws0 * as, u0.template select<tile_n, 1>(idx).read());
                                u1.template select<tile_n, 1>(idx) = scaled_accumulate(v1, ws1 * as, u1.template select<tile_n, 1>(idx).read());
                            }
                        }
                    }

                    #pragma unroll
                    for (int r = 0; r < m_block; ++r) {
                        const std::size_t gr = row + static_cast<std::size_t>(r);
                        if (gr < rows) {
                            const int idx = r * tile_n;
                            const HcNormT* h_ptr = hc_normed + gr * hc_width + s * hidden + col;
                            es::simd<float, 2 * tile_n> hn;
                            if constexpr (std::is_same_v<HcNormT, Activation>) {
                                // Full 64-byte cache-line BF16 load!
                                hn = es::block_load<Activation, 2 * tile_n>(h_ptr);
                            } else {
                                hn = es::block_load<float, 2 * tile_n>(h_ptr);
                            }
                            mix0.template select<tile_n, 1>(idx) += eval_sigmoid(u0.template select<tile_n, 1>(idx).read()) * hn.template select<tile_n, 1>(0).read();
                            mix1.template select<tile_n, 1>(idx) += eval_sigmoid(u1.template select<tile_n, 1>(idx).read()) * hn.template select<tile_n, 1>(tile_n).read();
                        }
                    }
                }

                #pragma unroll
                for (int r = 0; r < m_block; ++r) {
                    const std::size_t gr = row + static_cast<std::size_t>(r);
                    if (gr < rows) {
                        es::simd<float, 2 * tile_n> v;
                        v.template select<tile_n, 1>(0) = mix0.template select<tile_n, 1>(r * tile_n).read() * inv_streams;
                        v.template select<tile_n, 1>(tile_n) = mix1.template select<tile_n, 1>(r * tile_n).read() * inv_streams;
                        if (layer_in) es::block_store<float, 2 * tile_n>(layer_in + gr * hidden + col, v);
                        if (bf_out) {
                            es::simd<Activation, 2 * tile_n> bf = v;
                            es::block_store<Activation, 2 * tile_n>(bf_out + gr * hidden + col, bf);
                        }
                    }
                }
            });
    });
}

template <typename HcNormT>
sycl::event dispatch_hc_up_pre_mix_quant(sycl::queue& queue, Bits bits, std::size_t rows,
                                         std::size_t hidden, std::size_t hc_streams, std::size_t inputs,
                                         const std::uint32_t* up_weights, const HcNormT* hc_normed,
                                         float* layer_in, Activation* bf_out,
                                         const IntegerScratch& in_scratch, IntegerScratch& out_scratch,
                                         const std::vector<sycl::event>& deps,
                                         bool skip_quant = false) {
    if (queue.get_backend() != sycl::backend::ext_oneapi_level_zero || !queue.get_device().is_gpu()) {
        throw std::invalid_argument("XMX fused HC requires a Level Zero GPU queue");
    }
    if (!rows || !hidden || !hc_streams || !inputs || hidden % group_k != 0 || inputs % group_k != 0 ||
        !up_weights || !hc_normed || !in_scratch.values || !in_scratch.scales ||
        (!skip_quant && (!out_scratch.values || !out_scratch.scales)) || bits == Bits::bf16) {
        throw std::invalid_argument("invalid XMX fused HC arguments");
    }
    packed_word_count(hc_streams * hidden, inputs, bits);
    const auto padded = row_pad(rows);
    if (padded * blocks(inputs, group_k) > in_scratch.groups ||
        (!skip_quant && padded * blocks(hidden, group_k) > out_scratch.groups)) {
        throw std::invalid_argument("XMX fused HC scratch out of bounds");
    }
    if constexpr (std::is_same_v<HcNormT, float>) {
        if (skip_quant && rows <= 6 && bits == Bits::i8 && hc_streams == 4) {
            if (rows == 1) return submit_hc_up_pre_mix_dp4a<1>(queue, hidden, hc_streams, inputs, up_weights, hc_normed, layer_in, bf_out, in_scratch, deps);
            if (rows == 2) return submit_hc_up_pre_mix_dp4a<2>(queue, hidden, hc_streams, inputs, up_weights, hc_normed, layer_in, bf_out, in_scratch, deps);
            if (rows == 3) return submit_hc_up_pre_mix_dp4a<3>(queue, hidden, hc_streams, inputs, up_weights, hc_normed, layer_in, bf_out, in_scratch, deps);
            if (rows == 4) return submit_hc_up_pre_mix_dp4a<4>(queue, hidden, hc_streams, inputs, up_weights, hc_normed, layer_in, bf_out, in_scratch, deps);
            if (rows == 5) return submit_hc_up_pre_mix_dp4a<5>(queue, hidden, hc_streams, inputs, up_weights, hc_normed, layer_in, bf_out, in_scratch, deps);
            return submit_hc_up_pre_mix_dp4a<6>(queue, hidden, hc_streams, inputs, up_weights, hc_normed, layer_in, bf_out, in_scratch, deps);
        }
    }
    auto dispatch = [&]<unsigned B, bool DoQ>() {
        if (rows == 1) return submit_hc_up_pre_mix_quant<B, 1, 1, HcNormT, DoQ>(queue, rows, hidden, hc_streams, inputs, up_weights, hc_normed, layer_in, bf_out, in_scratch, out_scratch, deps);
        if (rows == 2) return submit_hc_up_pre_mix_quant<B, 2, 1, HcNormT, DoQ>(queue, rows, hidden, hc_streams, inputs, up_weights, hc_normed, layer_in, bf_out, in_scratch, out_scratch, deps);
        if (rows <= 4) return submit_hc_up_pre_mix_quant<B, 4, 1, HcNormT, DoQ>(queue, rows, hidden, hc_streams, inputs, up_weights, hc_normed, layer_in, bf_out, in_scratch, out_scratch, deps);
        if (rows <= 8) return submit_hc_up_pre_mix_quant<B, 8, 1, HcNormT, DoQ>(queue, rows, hidden, hc_streams, inputs, up_weights, hc_normed, layer_in, bf_out, in_scratch, out_scratch, deps);
        if constexpr (!DoQ) {
            return submit_hc_up_pre_mix_noquant_prefill<B, HcNormT>(queue, rows, hidden, hc_streams, inputs, up_weights, hc_normed, layer_in, bf_out, in_scratch, deps);
        }
        return submit_hc_up_pre_mix_quant<B, 8, 2, HcNormT, DoQ>(queue, rows, hidden, hc_streams, inputs, up_weights, hc_normed, layer_in, bf_out, in_scratch, out_scratch, deps);
    };
    switch (bits) {
        case Bits::i2: return skip_quant ? dispatch.template operator()<2, false>() : dispatch.template operator()<2, true>();
        case Bits::i4: return skip_quant ? dispatch.template operator()<4, false>() : dispatch.template operator()<4, true>();
        case Bits::i8: return skip_quant ? dispatch.template operator()<8, false>() : dispatch.template operator()<8, true>();
        case Bits::bf16: break;
    }
    throw std::invalid_argument("unsupported bits for XMX fused HC");
}

sycl::event hc_up_pre_mix_quant(sycl::queue& queue, Bits bits, std::size_t rows,
                                std::size_t hidden, std::size_t hc_streams, std::size_t inputs,
                                const std::uint32_t* up_weights, const float* hc_normed,
                                float* layer_in, Activation* bf_out,
                                const IntegerScratch& in_scratch, IntegerScratch& out_scratch,
                                const std::vector<sycl::event>& deps,
                                bool skip_quant) {
    return dispatch_hc_up_pre_mix_quant<float>(queue, bits, rows, hidden, hc_streams, inputs,
                                               up_weights, hc_normed, layer_in, bf_out,
                                               in_scratch, out_scratch, deps, skip_quant);
}

sycl::event hc_up_pre_mix_quant(sycl::queue& queue, Bits bits, std::size_t rows,
                                std::size_t hidden, std::size_t hc_streams, std::size_t inputs,
                                const std::uint32_t* up_weights, const Activation* hc_normed,
                                float* layer_in, Activation* bf_out,
                                const IntegerScratch& in_scratch, IntegerScratch& out_scratch,
                                const std::vector<sycl::event>& deps,
                                bool skip_quant) {
    return dispatch_hc_up_pre_mix_quant<Activation>(queue, bits, rows, hidden, hc_streams, inputs,
                                                    up_weights, hc_normed, layer_in, bf_out,
                                                    in_scratch, out_scratch, deps, skip_quant);
}

template <unsigned B, std::size_t M, std::size_t KS = 8>
sycl::event submit_xve_gemv(sycl::queue& queue, std::size_t rows, std::size_t outputs, std::size_t inputs,
                            const Activation* a, const std::uint32_t* b, float* c,
                            const std::vector<sycl::event>& deps) {
    const std::size_t tiles = blocks(outputs, tile_n);
    const std::size_t groups = blocks(inputs, group_k);
    constexpr std::size_t per_word = 32u / B;
    constexpr std::size_t k_words = group_k / per_word;
    constexpr std::size_t block_words = (1u + k_words) * tile_n;

    if constexpr (KS == 1) {
        constexpr std::size_t tiles_per_wg = 8u;
        const std::size_t tile_wgs = blocks(tiles, tiles_per_wg);
        return queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            handler.parallel_for(
                sycl::nd_range<1>({tile_wgs * tiles_per_wg * tile_n}, {tiles_per_wg * tile_n}),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t g0 = item.get_global_id(0);
                    const std::size_t nt = g0 / tile_n;
                    if (nt >= tiles) return;
                    const std::size_t nl = g0 % tile_n;
                    auto sg = item.get_sub_group();

                    float acc[M]{};
                    const std::uint32_t* tile_ptr = b + nt * groups * block_words;

                    for (std::size_t g = 0; g < groups; ++g) {
                        const std::uint32_t* blk = tile_ptr + g * block_words;
                        const float ws = *reinterpret_cast<const float*>(blk + nl);
                        float g_acc[M]{};

                        if constexpr (B == 4) {
                            for (std::size_t kw_base = 0; kw_base < k_words; kw_base += 2) {
                                const std::uint32_t w0 = blk[(1u + kw_base) * tile_n + nl];
                                const std::uint32_t w1 = blk[(1u + kw_base + 1u) * tile_n + nl];
                                const std::size_t k_base = g * group_k + kw_base * 8u;
                                #pragma unroll
                                for (std::size_t m = 0; m < M; ++m) {
                                    const std::size_t k_idx = k_base + nl;
                                    const float a_val = (k_idx < inputs) ? static_cast<float>(a[m * inputs + k_idx]) : 0.0f;
                                    float m_sum = 0.0f;
                                    #pragma unroll
                                    for (unsigned p = 0; p < 8; ++p) {
                                        m_sum += sycl::select_from_group(sg, a_val, p) *
                                                 static_cast<float>(static_cast<int>(w0 << (28u - p * 4u)) >> 28);
                                    }
                                    #pragma unroll
                                    for (unsigned p = 0; p < 8; ++p) {
                                        m_sum += sycl::select_from_group(sg, a_val, 8u + p) *
                                                 static_cast<float>(static_cast<int>(w1 << (28u - p * 4u)) >> 28);
                                    }
                                    g_acc[m] += m_sum;
                                }
                            }
                        } else if constexpr (B == 8) {
                            for (std::size_t kw_base = 0; kw_base < k_words; kw_base += 4) {
                                const std::uint32_t w0 = blk[(1u + kw_base) * tile_n + nl];
                                const std::uint32_t w1 = blk[(1u + kw_base + 1u) * tile_n + nl];
                                const std::uint32_t w2 = blk[(1u + kw_base + 2u) * tile_n + nl];
                                const std::uint32_t w3 = blk[(1u + kw_base + 3u) * tile_n + nl];
                                const std::size_t k_base = g * group_k + kw_base * 4u;
                                #pragma unroll
                                for (std::size_t m = 0; m < M; ++m) {
                                    const std::size_t k_idx = k_base + nl;
                                    const float a_val = (k_idx < inputs) ? static_cast<float>(a[m * inputs + k_idx]) : 0.0f;
                                    float m_sum = 0.0f;
                                    #pragma unroll
                                    for (unsigned p = 0; p < 4; ++p) {
                                        m_sum += sycl::select_from_group(sg, a_val, p) *
                                                 static_cast<float>(static_cast<std::int8_t>((w0 >> (p * 8u)) & 0xFFu));
                                        m_sum += sycl::select_from_group(sg, a_val, 4u + p) *
                                                 static_cast<float>(static_cast<std::int8_t>((w1 >> (p * 8u)) & 0xFFu));
                                        m_sum += sycl::select_from_group(sg, a_val, 8u + p) *
                                                 static_cast<float>(static_cast<std::int8_t>((w2 >> (p * 8u)) & 0xFFu));
                                        m_sum += sycl::select_from_group(sg, a_val, 12u + p) *
                                                 static_cast<float>(static_cast<std::int8_t>((w3 >> (p * 8u)) & 0xFFu));
                                    }
                                    g_acc[m] += m_sum;
                                }
                            }
                        }
                        #pragma unroll
                        for (std::size_t m = 0; m < M; ++m) acc[m] += g_acc[m] * ws;
                    }

                    const std::size_t out_row = nt * tile_n + nl;
                    if (out_row < outputs) {
                        #pragma unroll
                        for (std::size_t m = 0; m < M; ++m) {
                            c[m * outputs + out_row] = acc[m];
                        }
                    }
                });
        });
    }

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        sycl::local_accessor<float, 2> slm(sycl::range<2>(KS, M * tile_n), handler);
        handler.parallel_for(
            sycl::nd_range<2>({tiles, KS * tile_n}, {1, KS * tile_n}),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t nt = item.get_global_id(0);
                const std::size_t lid = item.get_local_id(1);
                const std::size_t ks = lid / tile_n;
                const std::size_t nl = lid % tile_n;
                auto sg = item.get_sub_group();

                float acc[M]{};
                const std::uint32_t* tile_ptr = b + nt * groups * block_words;

                for (std::size_t g = ks; g < groups; g += KS) {
                    const std::uint32_t* blk = tile_ptr + g * block_words;
                    const float ws = *reinterpret_cast<const float*>(blk + nl);
                    float g_acc[M]{};

                    if constexpr (B == 4) {
                        // 16 words * 8 int4 = 128 K elements; load 16 BF16s per 2 words via sg shuffle
                        for (std::size_t kw_base = 0; kw_base < k_words; kw_base += 2) {
                            const std::uint32_t w0 = blk[(1u + kw_base) * tile_n + nl];
                            const std::uint32_t w1 = blk[(1u + kw_base + 1u) * tile_n + nl];
                            const std::size_t k_base = g * group_k + kw_base * 8u;
                            for (std::size_t m = 0; m < M; ++m) {
                                const std::size_t r = (m < rows) ? m : 0;
                                const std::size_t k_idx = k_base + nl;
                                const float a_val = (k_idx < inputs) ? static_cast<float>(a[r * inputs + k_idx]) : 0.0f;
                                float m_sum = 0.0f;
                                #pragma unroll
                                for (unsigned p = 0; p < 8; ++p) {
                                    const float a0 = sycl::select_from_group(sg, a_val, p);
                                    const int q0 = (static_cast<int>(w0 << (28u - p * 4u)) >> 28);
                                    m_sum += a0 * static_cast<float>(q0);
                                }
                                #pragma unroll
                                for (unsigned p = 0; p < 8; ++p) {
                                    const float a1 = sycl::select_from_group(sg, a_val, 8u + p);
                                    const int q1 = (static_cast<int>(w1 << (28u - p * 4u)) >> 28);
                                    m_sum += a1 * static_cast<float>(q1);
                                }
                                g_acc[m] += m_sum;
                            }
                        }
                    } else if constexpr (B == 8) {
                        for (std::size_t kw_base = 0; kw_base < k_words; kw_base += 4) {
                            const std::uint32_t w0 = blk[(1u + kw_base) * tile_n + nl];
                            const std::uint32_t w1 = blk[(1u + kw_base + 1u) * tile_n + nl];
                            const std::uint32_t w2 = blk[(1u + kw_base + 2u) * tile_n + nl];
                            const std::uint32_t w3 = blk[(1u + kw_base + 3u) * tile_n + nl];
                            const std::size_t k_base = g * group_k + kw_base * 4u;
                            for (std::size_t m = 0; m < M; ++m) {
                                const std::size_t r = (m < rows) ? m : 0;
                                const std::size_t k_idx = k_base + nl;
                                const float a_val = (k_idx < inputs) ? static_cast<float>(a[r * inputs + k_idx]) : 0.0f;
                                float m_sum = 0.0f;
                                #pragma unroll
                                for (unsigned p = 0; p < 4; ++p) {
                                    m_sum += sycl::select_from_group(sg, a_val, p) *
                                             static_cast<float>(static_cast<std::int8_t>((w0 >> (p * 8u)) & 0xFFu));
                                    m_sum += sycl::select_from_group(sg, a_val, 4u + p) *
                                             static_cast<float>(static_cast<std::int8_t>((w1 >> (p * 8u)) & 0xFFu));
                                    m_sum += sycl::select_from_group(sg, a_val, 8u + p) *
                                             static_cast<float>(static_cast<std::int8_t>((w2 >> (p * 8u)) & 0xFFu));
                                    m_sum += sycl::select_from_group(sg, a_val, 12u + p) *
                                             static_cast<float>(static_cast<std::int8_t>((w3 >> (p * 8u)) & 0xFFu));
                                }
                                g_acc[m] += m_sum;
                            }
                        }
                    }
                    for (std::size_t m = 0; m < M; ++m) acc[m] += g_acc[m] * ws;
                }

                for (std::size_t m = 0; m < M; ++m) slm[ks][m * tile_n + nl] = acc[m];
                sycl::group_barrier(item.get_group());

                if (ks == 0) {
                    const std::size_t out_row = nt * tile_n + nl;
                    if (out_row < outputs) {
                        for (std::size_t m = 0; m < rows; ++m) {
                            float sum = 0.0f;
                            #pragma unroll
                            for (std::size_t s = 0; s < KS; ++s) sum += slm[s][m * tile_n + nl];
                            c[m * outputs + out_row] = sum;
                        }
                    }
                }
            });
    });
}

namespace {
template <unsigned B, std::size_t M>
sycl::event submit_esimd_dp4a_gemv(
    sycl::queue& queue, std::size_t outputs, std::size_t inputs,
    const Activation* a, const std::uint32_t* b, float* c,
    const std::vector<sycl::event>& deps);
} // namespace

sycl::event multiply_xve_gemv(sycl::queue& queue, Bits bits, std::size_t rows,
                              std::size_t outputs, std::size_t inputs,
                              const Activation* a, const std::uint32_t* b, float* c,
                              const std::vector<sycl::event>& deps) {
    if (!rows || rows > 6 || !outputs || !inputs || !a || !b || !c) {
        throw std::invalid_argument("invalid XVE GEMV arguments");
    }
    if (inputs == 2048u && (bits == Bits::i4 || bits == Bits::i8)) {
        auto dispatch_esimd = [&]<unsigned B>() {
            if (rows == 1) return submit_esimd_dp4a_gemv<B, 1>(queue, outputs, inputs, a, b, c, deps);
            if (rows == 2) return submit_esimd_dp4a_gemv<B, 2>(queue, outputs, inputs, a, b, c, deps);
            if (rows == 3) return submit_esimd_dp4a_gemv<B, 3>(queue, outputs, inputs, a, b, c, deps);
            if (rows == 4) return submit_esimd_dp4a_gemv<B, 4>(queue, outputs, inputs, a, b, c, deps);
            if (rows == 5) return submit_esimd_dp4a_gemv<B, 5>(queue, outputs, inputs, a, b, c, deps);
            return submit_esimd_dp4a_gemv<B, 6>(queue, outputs, inputs, a, b, c, deps);
        };
        if (bits == Bits::i4) return dispatch_esimd.template operator()<4>();
        return dispatch_esimd.template operator()<8>();
    }
    const bool use_ks1 = blocks(outputs, tile_n) >= 256;
    auto dispatch = [&]<unsigned B>() {
        if (use_ks1) {
            if (rows == 1) return submit_xve_gemv<B, 1, 1>(queue, rows, outputs, inputs, a, b, c, deps);
            if (rows == 2) return submit_xve_gemv<B, 2, 1>(queue, rows, outputs, inputs, a, b, c, deps);
            if (rows == 3) return submit_xve_gemv<B, 3, 1>(queue, rows, outputs, inputs, a, b, c, deps);
            if (rows == 4) return submit_xve_gemv<B, 4, 1>(queue, rows, outputs, inputs, a, b, c, deps);
            if (rows == 5) return submit_xve_gemv<B, 5, 1>(queue, rows, outputs, inputs, a, b, c, deps);
            return submit_xve_gemv<B, 6, 1>(queue, rows, outputs, inputs, a, b, c, deps);
        }
        if (rows == 1) return submit_xve_gemv<B, 1, 8>(queue, rows, outputs, inputs, a, b, c, deps);
        if (rows == 2) return submit_xve_gemv<B, 2, 8>(queue, rows, outputs, inputs, a, b, c, deps);
        if (rows == 3) return submit_xve_gemv<B, 3, 8>(queue, rows, outputs, inputs, a, b, c, deps);
        if (rows == 4) return submit_xve_gemv<B, 4, 8>(queue, rows, outputs, inputs, a, b, c, deps);
        if (rows == 5) return submit_xve_gemv<B, 5, 8>(queue, rows, outputs, inputs, a, b, c, deps);
        return submit_xve_gemv<B, 6, 8>(queue, rows, outputs, inputs, a, b, c, deps);
    };
    if (bits == Bits::i4) return dispatch.template operator()<4>();
    if (bits == Bits::i8) return dispatch.template operator()<8>();
    throw std::invalid_argument("multiply_xve_gemv supports i4 and i8 only");
}

template <unsigned B, std::size_t M>
sycl::event submit_xve_gemv_argmax(sycl::queue& queue, std::size_t outputs, std::size_t inputs,
                                   const Activation* a, const std::uint32_t* b,
                                   std::uint32_t* out_ids,
                                   float* scratch_vals, std::uint32_t* scratch_ids,
                                   const std::vector<sycl::event>& deps,
                                   float* out_top1_prob = nullptr,
                                   float* scratch_sums = nullptr) {
    const std::size_t tiles = blocks(outputs, tile_n);
    const std::size_t groups = blocks(inputs, group_k);
    constexpr std::size_t per_word = 32u / B;
    constexpr std::size_t k_words = group_k / per_word;
    constexpr std::size_t block_words = (1u + k_words) * tile_n;
    constexpr std::size_t tiles_per_wg = 8u;
    const std::size_t tile_wgs = blocks(tiles, tiles_per_wg);

    auto stage1 = queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        sycl::local_accessor<float, 1> slm_v(M * tiles_per_wg, handler);
        sycl::local_accessor<std::uint32_t, 1> slm_i(M * tiles_per_wg, handler);
        sycl::local_accessor<float, 1> slm_s(M * tiles_per_wg, handler);
        handler.parallel_for(
            sycl::nd_range<1>({tile_wgs * tiles_per_wg * tile_n}, {tiles_per_wg * tile_n}),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t wg_id = item.get_group(0);
                const std::size_t lid = item.get_local_id(0);
                const std::size_t sg_id = lid / tile_n;
                const std::size_t nl = lid % tile_n;
                const std::size_t nt = wg_id * tiles_per_wg + sg_id;
                auto sg = item.get_sub_group();

                float acc[M]{};
                if (nt < tiles) {
                    const std::uint32_t* tile_ptr = b + nt * groups * block_words;
                    for (std::size_t g = 0; g < groups; ++g) {
                        const std::uint32_t* blk = tile_ptr + g * block_words;
                        const float ws = *reinterpret_cast<const float*>(blk + nl);
                        float g_acc[M]{};

                        if constexpr (B == 4) {
                            for (std::size_t kw_base = 0; kw_base < k_words; kw_base += 4) {
                                const std::uint32_t w0 = blk[(1u + kw_base) * tile_n + nl];
                                const std::uint32_t w1 = blk[(1u + kw_base + 1u) * tile_n + nl];
                                const std::uint32_t w2 = blk[(1u + kw_base + 2u) * tile_n + nl];
                                const std::uint32_t w3 = blk[(1u + kw_base + 3u) * tile_n + nl];
                                const std::size_t k_base = g * group_k + kw_base * 8u;
                                #pragma unroll
                                for (std::size_t m = 0; m < M; ++m) {
                                    const std::size_t k0 = k_base + nl;
                                    const std::size_t k1 = k_base + 16u + nl;
                                    const float a0 = (k0 < inputs) ? static_cast<float>(a[m * inputs + k0]) : 0.0f;
                                    const float a1 = (k1 < inputs) ? static_cast<float>(a[m * inputs + k1]) : 0.0f;
                                    float m_sum = 0.0f;
                                    #pragma unroll
                                    for (unsigned p = 0; p < 8; ++p) {
                                        m_sum += sycl::select_from_group(sg, a0, p) *
                                                 static_cast<float>(static_cast<int>(w0 << (28u - p * 4u)) >> 28);
                                        m_sum += sycl::select_from_group(sg, a0, 8u + p) *
                                                 static_cast<float>(static_cast<int>(w1 << (28u - p * 4u)) >> 28);
                                        m_sum += sycl::select_from_group(sg, a1, p) *
                                                 static_cast<float>(static_cast<int>(w2 << (28u - p * 4u)) >> 28);
                                        m_sum += sycl::select_from_group(sg, a1, 8u + p) *
                                                 static_cast<float>(static_cast<int>(w3 << (28u - p * 4u)) >> 28);
                                    }
                                    g_acc[m] += m_sum;
                                }
                            }
                        } else if constexpr (B == 8) {
                            for (std::size_t kw_base = 0; kw_base < k_words; kw_base += 4) {
                                const std::uint32_t w0 = blk[(1u + kw_base) * tile_n + nl];
                                const std::uint32_t w1 = blk[(1u + kw_base + 1u) * tile_n + nl];
                                const std::uint32_t w2 = blk[(1u + kw_base + 2u) * tile_n + nl];
                                const std::uint32_t w3 = blk[(1u + kw_base + 3u) * tile_n + nl];
                                const std::size_t k_base = g * group_k + kw_base * 4u;
                                #pragma unroll
                                for (std::size_t m = 0; m < M; ++m) {
                                    const std::size_t k_idx = k_base + nl;
                                    const float a_val = (k_idx < inputs) ? static_cast<float>(a[m * inputs + k_idx]) : 0.0f;
                                    float m_sum = 0.0f;
                                    #pragma unroll
                                    for (unsigned p = 0; p < 4; ++p) {
                                        m_sum += sycl::select_from_group(sg, a_val, p) *
                                                 static_cast<float>(static_cast<std::int8_t>((w0 >> (p * 8u)) & 0xFFu));
                                        m_sum += sycl::select_from_group(sg, a_val, 4u + p) *
                                                 static_cast<float>(static_cast<std::int8_t>((w1 >> (p * 8u)) & 0xFFu));
                                        m_sum += sycl::select_from_group(sg, a_val, 8u + p) *
                                                 static_cast<float>(static_cast<std::int8_t>((w2 >> (p * 8u)) & 0xFFu));
                                        m_sum += sycl::select_from_group(sg, a_val, 12u + p) *
                                                 static_cast<float>(static_cast<std::int8_t>((w3 >> (p * 8u)) & 0xFFu));
                                    }
                                    g_acc[m] += m_sum;
                                }
                            }
                        }
                        #pragma unroll
                        for (std::size_t m = 0; m < M; ++m) acc[m] += g_acc[m] * ws;
                    }
                }

                const std::size_t out_row = nt * tile_n + nl;
                const bool valid = (nt < tiles) && (out_row < outputs);
                const std::uint32_t out_u32 = valid ? static_cast<std::uint32_t>(out_row) : static_cast<std::uint32_t>(outputs);
                #pragma unroll
                for (std::size_t m = 0; m < M; ++m) {
                    const float v = valid ? acc[m] : -1e38f;
                    const float sg_max = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                    const std::uint32_t cand = (v == sg_max) ? out_u32 : static_cast<std::uint32_t>(outputs);
                    const std::uint32_t sg_pick = sycl::reduce_over_group(sg, cand, sycl::minimum<std::uint32_t>());
                    float sg_sum = 0.0f;
                    if (scratch_sums) {
                        const float ev = (valid && sg_max > -1e30f) ? sycl::exp(v - sg_max) : 0.0f;
                        sg_sum = sycl::reduce_over_group(sg, ev, sycl::plus<float>());
                    }
                    if (nl == 0) {
                        slm_v[m * tiles_per_wg + sg_id] = sg_max;
                        slm_i[m * tiles_per_wg + sg_id] = sg_pick;
                        if (scratch_sums) slm_s[m * tiles_per_wg + sg_id] = sg_sum;
                    }
                }
                sycl::group_barrier(item.get_group());
                if (lid < M) {
                    const std::size_t m = lid;
                    float best_v = slm_v[m * tiles_per_wg];
                    std::uint32_t best_i = slm_i[m * tiles_per_wg];
                    #pragma unroll
                    for (std::size_t s = 1; s < tiles_per_wg; ++s) {
                        const float sv = slm_v[m * tiles_per_wg + s];
                        const std::uint32_t si = slm_i[m * tiles_per_wg + s];
                        if (sv > best_v || (sv == best_v && si < best_i)) {
                            best_v = sv;
                            best_i = si;
                        }
                    }
                    scratch_vals[m * tile_wgs + wg_id] = best_v;
                    scratch_ids[m * tile_wgs + wg_id] = best_i;
                    if (scratch_sums) {
                        float wg_sum = 0.0f;
                        if (best_v > -1e30f) {
                            #pragma unroll
                            for (std::size_t s = 0; s < tiles_per_wg; ++s) {
                                const float sv = slm_v[m * tiles_per_wg + s];
                                if (sv > -1e30f) {
                                    wg_sum += slm_s[m * tiles_per_wg + s] * sycl::exp(sv - best_v);
                                }
                            }
                        }
                        scratch_sums[m * tile_wgs + wg_id] = wg_sum;
                    }
                }
            });
    });

    constexpr std::size_t threads = 256u;
    constexpr std::size_t num_sg = threads / tile_n;
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(stage1);
        sycl::local_accessor<float, 1> sg_val(num_sg, handler);
        sycl::local_accessor<std::uint32_t, 1> sg_idx(num_sg, handler);
        handler.parallel_for(
            sycl::nd_range<1>({M * threads}, {threads}),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t row = item.get_group_linear_id();
                const std::size_t lane = item.get_local_linear_id();
                auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_linear_id();
                const float* vals_ptr = scratch_vals + row * tile_wgs;
                const std::uint32_t* ids_ptr = scratch_ids + row * tile_wgs;

                float best_v = -1e38f;
                std::uint32_t best_i = static_cast<std::uint32_t>(outputs);
                for (std::size_t j = lane; j < tile_wgs; j += threads) {
                    const float v = vals_ptr[j];
                    const std::uint32_t idx = ids_ptr[j];
                    if (v > best_v || (v == best_v && idx < best_i)) {
                        best_v = v;
                        best_i = idx;
                    }
                }
                const float sg_max = sycl::reduce_over_group(sg, best_v, sycl::maximum<float>());
                const std::uint32_t cand = (best_v == sg_max) ? best_i : static_cast<std::uint32_t>(outputs);
                const std::uint32_t sg_pick = sycl::reduce_over_group(sg, cand, sycl::minimum<std::uint32_t>());
                if (sg.leader()) {
                    sg_val[sg_id] = sg_max;
                    sg_idx[sg_id] = sg_pick;
                }
                sycl::group_barrier(item.get_group());
                if (lane == 0) {
                    float top_v = sg_val[0];
                    std::uint32_t top_i = sg_idx[0];
                    for (std::size_t s = 1; s < num_sg; ++s) {
                        if (sg_val[s] > top_v || (sg_val[s] == top_v && sg_idx[s] < top_i)) {
                            top_v = sg_val[s];
                            top_i = sg_idx[s];
                        }
                    }
                    out_ids[row] = top_i;
                    sg_val[0] = top_v;
                }
                if (out_top1_prob && scratch_sums) {
                    sycl::group_barrier(item.get_group());
                    const float row_max = sg_val[0];
                    const float* sums_ptr = scratch_sums + row * tile_wgs;
                    float local_sum = 0.0f;
                    for (std::size_t j = lane; j < tile_wgs; j += threads) {
                        const float vj = vals_ptr[j];
                        if (vj > -1e30f) {
                            local_sum += sums_ptr[j] * sycl::exp(vj - row_max);
                        }
                    }
                    const float sg_sum = sycl::reduce_over_group(sg, local_sum, sycl::plus<float>());
                    if (sg.leader()) sg_val[sg_id] = sg_sum;
                    sycl::group_barrier(item.get_group());
                    if (lane == 0) {
                        float total = 0.0f;
                        for (std::size_t s = 0; s < num_sg; ++s) total += sg_val[s];
                        out_top1_prob[row] = (total > 0.0f) ? (1.0f / total) : 0.0f;
                    }
                }
            });
    });
}

sycl::event multiply_xve_gemv_argmax(sycl::queue& queue, Bits bits, std::size_t rows,
                                     std::size_t outputs, std::size_t inputs,
                                     const Activation* a, const std::uint32_t* b,
                                     std::uint32_t* out_ids,
                                     float* scratch_vals, std::uint32_t* scratch_ids,
                                     const std::vector<sycl::event>& deps,
                                     float* out_top1_prob,
                                     float* scratch_sums);

namespace {
template <unsigned B, std::size_t M>
sycl::event submit_esimd_dp4a_gemv_argmax(
    sycl::queue& queue, std::size_t outputs, std::size_t inputs,
    const Activation* a, const std::uint32_t* b,
    std::uint32_t* out_ids, float* scratch_vals, std::uint32_t* scratch_ids,
    const std::vector<sycl::event>& deps,
    float* out_top1_prob = nullptr,
    float* scratch_sums = nullptr);
} // namespace

sycl::event multiply_xve_gemv_argmax(sycl::queue& queue, Bits bits, std::size_t rows,
                                     std::size_t outputs, std::size_t inputs,
                                     const Activation* a, const std::uint32_t* b,
                                     std::uint32_t* out_ids,
                                     float* scratch_vals, std::uint32_t* scratch_ids,
                                     const std::vector<sycl::event>& deps,
                                     float* out_top1_prob,
                                     float* scratch_sums) {
    if (!rows || rows > 6 || !outputs || !inputs || !a || !b || !out_ids || !scratch_vals || !scratch_ids) {
        throw std::invalid_argument("invalid XVE GEMV argmax arguments");
    }
    if (inputs == 2048u && (bits == Bits::i4 || bits == Bits::i8)) {
        auto dispatch_esimd = [&]<unsigned B>() {
            if (rows == 1) return submit_esimd_dp4a_gemv_argmax<B, 1>(queue, outputs, inputs, a, b, out_ids, scratch_vals, scratch_ids, deps, out_top1_prob, scratch_sums);
            if (rows == 2) return submit_esimd_dp4a_gemv_argmax<B, 2>(queue, outputs, inputs, a, b, out_ids, scratch_vals, scratch_ids, deps, out_top1_prob, scratch_sums);
            if (rows == 3) return submit_esimd_dp4a_gemv_argmax<B, 3>(queue, outputs, inputs, a, b, out_ids, scratch_vals, scratch_ids, deps, out_top1_prob, scratch_sums);
            if (rows == 4) return submit_esimd_dp4a_gemv_argmax<B, 4>(queue, outputs, inputs, a, b, out_ids, scratch_vals, scratch_ids, deps, out_top1_prob, scratch_sums);
            if (rows == 5) return submit_esimd_dp4a_gemv_argmax<B, 5>(queue, outputs, inputs, a, b, out_ids, scratch_vals, scratch_ids, deps, out_top1_prob, scratch_sums);
            return submit_esimd_dp4a_gemv_argmax<B, 6>(queue, outputs, inputs, a, b, out_ids, scratch_vals, scratch_ids, deps, out_top1_prob, scratch_sums);
        };
        if (bits == Bits::i4) return dispatch_esimd.template operator()<4>();
        return dispatch_esimd.template operator()<8>();
    }
    auto dispatch = [&]<unsigned B>() {
        if (rows == 1) return submit_xve_gemv_argmax<B, 1>(queue, outputs, inputs, a, b, out_ids, scratch_vals, scratch_ids, deps, out_top1_prob, scratch_sums);
        if (rows == 2) return submit_xve_gemv_argmax<B, 2>(queue, outputs, inputs, a, b, out_ids, scratch_vals, scratch_ids, deps, out_top1_prob, scratch_sums);
        if (rows == 3) return submit_xve_gemv_argmax<B, 3>(queue, outputs, inputs, a, b, out_ids, scratch_vals, scratch_ids, deps, out_top1_prob, scratch_sums);
        if (rows == 4) return submit_xve_gemv_argmax<B, 4>(queue, outputs, inputs, a, b, out_ids, scratch_vals, scratch_ids, deps, out_top1_prob, scratch_sums);
        if (rows == 5) return submit_xve_gemv_argmax<B, 5>(queue, outputs, inputs, a, b, out_ids, scratch_vals, scratch_ids, deps, out_top1_prob, scratch_sums);
        return submit_xve_gemv_argmax<B, 6>(queue, outputs, inputs, a, b, out_ids, scratch_vals, scratch_ids, deps, out_top1_prob, scratch_sums);
    };
    if (bits == Bits::i4) return dispatch.template operator()<4>();
    if (bits == Bits::i8) return dispatch.template operator()<8>();
    throw std::invalid_argument("multiply_xve_gemv_argmax supports i4 and i8 only");
}

sycl::event requantize_i8_to_i4(sycl::queue& queue, std::size_t outputs, std::size_t inputs,
                                const std::uint32_t* src_i8, std::uint32_t* dst_i4,
                                const std::vector<sycl::event>& deps) {
    if (!outputs || !inputs || !src_i8 || !dst_i4) {
        throw std::invalid_argument("invalid requantize_i8_to_i4 arguments");
    }
    const std::size_t tiles = blocks(outputs, tile_n);
    const std::size_t groups = blocks(inputs, group_k);
    constexpr std::size_t k_words_i8 = group_k / 4u;  // 32
    constexpr std::size_t k_words_i4 = group_k / 8u;  // 16
    constexpr std::size_t block_words_i8 = (1u + k_words_i8) * tile_n;
    constexpr std::size_t block_words_i4 = (1u + k_words_i4) * tile_n;
    const std::size_t total_blocks = tiles * groups;
    const std::size_t wgs = blocks(total_blocks, 16u);
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<1>({wgs * 16u * tile_n}, {16u * tile_n}),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t g0 = item.get_global_id(0);
                const std::size_t blk_idx = g0 / tile_n;
                if (blk_idx >= total_blocks) return;
                const std::size_t nl = g0 % tile_n;
                const std::uint32_t* s_blk = src_i8 + blk_idx * block_words_i8;
                std::uint32_t* d_blk = dst_i4 + blk_idx * block_words_i4;

                const float ws = *reinterpret_cast<const float*>(s_blk + nl);
                int max_q = 0;
                for (std::size_t kw = 0; kw < k_words_i8; ++kw) {
                    const std::uint32_t w = s_blk[(1u + kw) * tile_n + nl];
                    #pragma unroll
                    for (unsigned p = 0; p < 4; ++p) {
                        const int q = static_cast<int>(static_cast<std::int8_t>((w >> (p * 8u)) & 0xFFu));
                        const int aq = q < 0 ? -q : q;
                        if (aq > max_q) max_q = aq;
                    }
                }
                if (max_q == 0 || ws == 0.0f) {
                    *reinterpret_cast<float*>(d_blk + nl) = 0.0f;
                    for (std::size_t kw4 = 0; kw4 < k_words_i4; ++kw4) {
                        d_blk[(1u + kw4) * tile_n + nl] = 0u;
                    }
                    return;
                }
                const float new_ws = ws * (static_cast<float>(max_q) / 7.0f);
                const float inv_s = 7.0f / static_cast<float>(max_q);
                *reinterpret_cast<float*>(d_blk + nl) = new_ws;
                for (std::size_t kw4 = 0; kw4 < k_words_i4; ++kw4) {
                    const std::uint32_t w0 = s_blk[(1u + kw4 * 2u) * tile_n + nl];
                    const std::uint32_t w1 = s_blk[(1u + kw4 * 2u + 1u) * tile_n + nl];
                    std::uint32_t out_w = 0u;
                    #pragma unroll
                    for (unsigned p = 0; p < 4; ++p) {
                        const int q0 = static_cast<int>(static_cast<std::int8_t>((w0 >> (p * 8u)) & 0xFFu));
                        int r0 = static_cast<int>(sycl::rint(static_cast<float>(q0) * inv_s));
                        if (r0 > 7) r0 = 7;
                        if (r0 < -7) r0 = -7;
                        out_w |= (static_cast<std::uint32_t>(r0) & 0xFu) << (p * 4u);

                        const int q1 = static_cast<int>(static_cast<std::int8_t>((w1 >> (p * 8u)) & 0xFFu));
                        int r1 = static_cast<int>(sycl::rint(static_cast<float>(q1) * inv_s));
                        if (r1 > 7) r1 = 7;
                        if (r1 < -7) r1 = -7;
                        out_w |= (static_cast<std::uint32_t>(r1) & 0xFu) << ((4u + p) * 4u);
                    }
                    d_blk[(1u + kw4) * tile_n + nl] = out_w;
                }
            });
    });
}

template <unsigned B, std::size_t KS = 8>
sycl::event submit_fused_swiglu_xve_gemv_dev(
    sycl::queue& queue, std::size_t intermediate, std::size_t inputs,
    const XveSwigluJob* jobs_dev, std::size_t job_count,
    const Activation* a_slots, Activation* mid_bf_slots,
    const std::vector<sycl::event>& deps) {
    const std::size_t tiles = blocks(intermediate, tile_n);
    const std::size_t groups = blocks(inputs, group_k);
    constexpr std::size_t per_word = 32u / B;
    constexpr std::size_t k_words = group_k / per_word;
    constexpr std::size_t block_words = (1u + k_words) * tile_n;

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        sycl::local_accessor<float, 2> slm(sycl::range<2>(KS, 2 * tile_n), handler);
        handler.parallel_for(
            sycl::nd_range<3>({job_count, tiles, KS * tile_n}, {1, 1, KS * tile_n}),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t ji = item.get_global_id(0);
                const std::size_t nt = item.get_global_id(1);
                const std::size_t lid = item.get_local_id(2);
                const std::size_t ks = lid / tile_n;
                const std::size_t nl = lid % tile_n;
                auto sg = item.get_sub_group();

                const auto job = jobs_dev[ji];
                if (!job.gate_weights || !job.up_weights) return;
                const Activation* a = a_slots + job.input_slot * inputs;

                float acc_g = 0.0f, acc_u = 0.0f;
                const std::uint32_t* g_tile = job.gate_weights + nt * groups * block_words;
                const std::uint32_t* u_tile = job.up_weights + nt * groups * block_words;

                for (std::size_t g = ks; g < groups; g += KS) {
                    const std::uint32_t* gb = g_tile + g * block_words;
                    const std::uint32_t* ub = u_tile + g * block_words;
                    const float ws_g = *reinterpret_cast<const float*>(gb + nl);
                    const float ws_u = *reinterpret_cast<const float*>(ub + nl);
                    float gg = 0.0f, gu = 0.0f;

                    if constexpr (B == 4) {
                        for (std::size_t kw_base = 0; kw_base < k_words; kw_base += 2) {
                            const std::uint32_t gw0 = gb[(1u + kw_base) * tile_n + nl];
                            const std::uint32_t gw1 = gb[(1u + kw_base + 1u) * tile_n + nl];
                            const std::uint32_t uw0 = ub[(1u + kw_base) * tile_n + nl];
                            const std::uint32_t uw1 = ub[(1u + kw_base + 1u) * tile_n + nl];
                            const std::size_t k_idx = g * group_k + kw_base * 8u + nl;
                            const float a_val = (k_idx < inputs) ? static_cast<float>(a[k_idx]) : 0.0f;
                            #pragma unroll
                            for (unsigned p = 0; p < 8; ++p) {
                                const float a0 = sycl::select_from_group(sg, a_val, p);
                                gg += a0 * static_cast<float>(static_cast<int>(gw0 << (28u - p * 4u)) >> 28);
                                gu += a0 * static_cast<float>(static_cast<int>(uw0 << (28u - p * 4u)) >> 28);
                            }
                            #pragma unroll
                            for (unsigned p = 0; p < 8; ++p) {
                                const float a1 = sycl::select_from_group(sg, a_val, 8u + p);
                                gg += a1 * static_cast<float>(static_cast<int>(gw1 << (28u - p * 4u)) >> 28);
                                gu += a1 * static_cast<float>(static_cast<int>(uw1 << (28u - p * 4u)) >> 28);
                            }
                        }
                    } else if constexpr (B == 8) {
                        for (std::size_t kw_base = 0; kw_base < k_words; kw_base += 4) {
                            const std::size_t k_idx = g * group_k + kw_base * 4u + nl;
                            const float a_val = (k_idx < inputs) ? static_cast<float>(a[k_idx]) : 0.0f;
                            #pragma unroll
                            for (unsigned w = 0; w < 4; ++w) {
                                const std::uint32_t gw = gb[(1u + kw_base + w) * tile_n + nl];
                                const std::uint32_t uw = ub[(1u + kw_base + w) * tile_n + nl];
                                #pragma unroll
                                for (unsigned p = 0; p < 4; ++p) {
                                    const float av = sycl::select_from_group(sg, a_val, w * 4u + p);
                                    gg += av * static_cast<float>(static_cast<std::int8_t>((gw >> (p * 8u)) & 0xFFu));
                                    gu += av * static_cast<float>(static_cast<std::int8_t>((uw >> (p * 8u)) & 0xFFu));
                                }
                            }
                        }
                    }
                    acc_g += gg * ws_g;
                    acc_u += gu * ws_u;
                }

                slm[ks][nl] = acc_g;
                slm[ks][tile_n + nl] = acc_u;
                sycl::group_barrier(item.get_group());

                if (ks == 0) {
                    const std::size_t out_col = nt * tile_n + nl;
                    if (out_col < intermediate) {
                        float sg_sum = 0.0f, su_sum = 0.0f;
                        #pragma unroll
                        for (std::size_t s = 0; s < KS; ++s) {
                            sg_sum += slm[s][nl];
                            su_sum += slm[s][tile_n + nl];
                        }
                        const float silu = sg_sum / (1.0f + sycl::exp(-sg_sum));
                        float prod = silu * su_sum;
                        if (!sycl::isfinite(prod)) prod = 0.0f;
                        mid_bf_slots[job.output_slot * intermediate + out_col] = Activation(prod);
                    }
                }
            });
    });
}

sycl::event fused_swiglu_xve_gemv_dev(
    sycl::queue& queue, Bits bits, std::size_t rows, std::size_t intermediate,
    std::size_t inputs, const XveSwigluJob* jobs_dev, std::size_t job_count,
    const Activation* a_slots, Activation* mid_bf_slots,
    const std::vector<sycl::event>& deps) {
    if (rows != 1 || !job_count || !intermediate || !inputs || !jobs_dev || !a_slots || !mid_bf_slots) {
        throw std::invalid_argument("invalid fused_swiglu_xve_gemv_dev arguments");
    }
    if (bits == Bits::i4) return submit_fused_swiglu_xve_gemv_dev<4>(queue, intermediate, inputs, jobs_dev, job_count, a_slots, mid_bf_slots, deps);
    if (bits == Bits::i8) return submit_fused_swiglu_xve_gemv_dev<8>(queue, intermediate, inputs, jobs_dev, job_count, a_slots, mid_bf_slots, deps);
    throw std::invalid_argument("fused_swiglu_xve_gemv_dev supports i4 and i8 only");
}

template <unsigned B, std::size_t KS = 8>
sycl::event submit_multiply_indirect_xve_gemv_dev(
    sycl::queue& queue, std::size_t outputs, std::size_t inputs,
    const XveDownJob* jobs_dev, std::size_t job_count,
    const Activation* mid_bf_slots, const std::vector<sycl::event>& deps) {
    const std::size_t tiles = blocks(outputs, tile_n);
    const std::size_t groups = blocks(inputs, group_k);
    constexpr std::size_t per_word = 32u / B;
    constexpr std::size_t k_words = group_k / per_word;
    constexpr std::size_t block_words = (1u + k_words) * tile_n;

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        sycl::local_accessor<float, 2> slm(sycl::range<2>(KS, tile_n), handler);
        handler.parallel_for(
            sycl::nd_range<3>({job_count, tiles, KS * tile_n}, {1, 1, KS * tile_n}),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t ji = item.get_global_id(0);
                const std::size_t nt = item.get_global_id(1);
                const std::size_t lid = item.get_local_id(2);
                const std::size_t ks = lid / tile_n;
                const std::size_t nl = lid % tile_n;
                auto sg = item.get_sub_group();

                const auto job = jobs_dev[ji];
                if (!job.down_weights || !job.output) return;
                const Activation* a = mid_bf_slots + job.input_slot * inputs;

                float acc = 0.0f;
                const std::uint32_t* tile_ptr = job.down_weights + nt * groups * block_words;

                for (std::size_t g = ks; g < groups; g += KS) {
                    const std::uint32_t* blk = tile_ptr + g * block_words;
                    const float ws = *reinterpret_cast<const float*>(blk + nl);
                    float g_acc = 0.0f;
                    if constexpr (B == 4) {
                        for (std::size_t kw_base = 0; kw_base < k_words; kw_base += 2) {
                            const std::uint32_t w0 = blk[(1u + kw_base) * tile_n + nl];
                            const std::uint32_t w1 = blk[(1u + kw_base + 1u) * tile_n + nl];
                            const std::size_t k_idx = g * group_k + kw_base * 8u + nl;
                            const float a_val = (k_idx < inputs) ? static_cast<float>(a[k_idx]) : 0.0f;
                            #pragma unroll
                            for (unsigned p = 0; p < 8; ++p) {
                                g_acc += sycl::select_from_group(sg, a_val, p) *
                                         static_cast<float>(static_cast<int>(w0 << (28u - p * 4u)) >> 28);
                            }
                            #pragma unroll
                            for (unsigned p = 0; p < 8; ++p) {
                                g_acc += sycl::select_from_group(sg, a_val, 8u + p) *
                                         static_cast<float>(static_cast<int>(w1 << (28u - p * 4u)) >> 28);
                            }
                        }
                    } else if constexpr (B == 8) {
                        for (std::size_t kw_base = 0; kw_base < k_words; kw_base += 4) {
                            const std::size_t k_idx = g * group_k + kw_base * 4u + nl;
                            const float a_val = (k_idx < inputs) ? static_cast<float>(a[k_idx]) : 0.0f;
                            #pragma unroll
                            for (unsigned w = 0; w < 4; ++w) {
                                const std::uint32_t gw = blk[(1u + kw_base + w) * tile_n + nl];
                                #pragma unroll
                                for (unsigned p = 0; p < 4; ++p) {
                                    g_acc += sycl::select_from_group(sg, a_val, w * 4u + p) *
                                             static_cast<float>(static_cast<std::int8_t>((gw >> (p * 8u)) & 0xFFu));
                                }
                            }
                        }
                    }
                    acc += g_acc * ws;
                }

                slm[ks][nl] = acc;
                sycl::group_barrier(item.get_group());

                if (ks == 0) {
                    const std::size_t out_row = nt * tile_n + nl;
                    if (out_row < outputs) {
                        float sum = 0.0f;
                        #pragma unroll
                        for (std::size_t s = 0; s < KS; ++s) sum += slm[s][nl];
                        job.output[out_row] = sum;
                    }
                }
            });
    });
}

sycl::event multiply_indirect_xve_gemv_dev(
    sycl::queue& queue, Bits bits, std::size_t rows, std::size_t outputs,
    std::size_t inputs, const XveDownJob* jobs_dev, std::size_t job_count,
    const Activation* mid_bf_slots, const std::vector<sycl::event>& deps) {
    if (rows != 1 || !job_count || !outputs || !inputs || !jobs_dev || !mid_bf_slots) {
        throw std::invalid_argument("invalid multiply_indirect_xve_gemv_dev arguments");
    }
    if (bits == Bits::i4) return submit_multiply_indirect_xve_gemv_dev<4>(queue, outputs, inputs, jobs_dev, job_count, mid_bf_slots, deps);
    if (bits == Bits::i8) return submit_multiply_indirect_xve_gemv_dev<8>(queue, outputs, inputs, jobs_dev, job_count, mid_bf_slots, deps);
    throw std::invalid_argument("multiply_indirect_xve_gemv_dev supports i4 and i8 only");
}

// ============================================================================
// XMX-Hadamard: Online FWHT + Group-less Per-Channel XMX DPAS & XVE GEMV
// ============================================================================

namespace {

inline bool is_power_of_two(std::size_t n) {
    return n > 0 && (n & (n - 1)) == 0;
}

template <int Mode> // 0: bf16 -> bf16, 1: bf16 -> int8+scale, 2: swiglu(gate,up) -> int8+scale, 3: f32 -> int8+scale
sycl::event submit_fwht_kernel(
    sycl::queue& queue, std::size_t rows, std::size_t width,
    const Activation* src_bf, Activation* dst_bf,
    const float* gate_f, const float* up_f,
    std::int8_t* out_q, float* out_scale,
    const std::vector<sycl::event>& deps) {
    if (!rows || !is_power_of_two(width) || width < 32 || width > 4096) {
        throw std::invalid_argument("FWHT requires rows > 0 and power-of-two width in [32, 4096]");
    }
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(width));

    // Fast 1-barrier tensor-product FWHT for width == 512 (H_4 x H_128), 1024 (H_8 x H_128), 2048 (H_16 x H_128).
    // Each SIMD16 sub-group computes a full 128-point FWHT in registers (3 reg stages + 4 SG-XOR stages, 0 barriers),
    // synchronizes once via SLM, then computes H_4 / H_8 (in registers) or H_16 (in SG-XOR) with 0 further barriers.
    if (width == 512 || width == 1024 || width == 2048) {
        const std::size_t M = width / 128; // 4, 8, or 16
        const std::size_t wg = M * 16;     // 64, 128, or 256
        return queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            sycl::local_accessor<float, 1> slm(sycl::range<1>(width), handler);
            handler.parallel_for(
                sycl::nd_range<2>({rows, wg}, {1, wg}),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t row = item.get_group(0);
                    const std::size_t lid = item.get_local_id(1);
                    auto sg = item.get_sub_group();
                    const std::size_t sg_id = lid >> 4;
                    const std::size_t lane = lid & 15u;
                    const std::size_t base = row * width;

                    // 1. Load 8 contiguous elements per lane -> 128 elements per sub-group
                    float v[8];
                    const std::size_t sg_base = base + sg_id * 128u + lane * 8u;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if constexpr (Mode == 2) {
                            const float g = gate_f[sg_base + j];
                            const float u = up_f[sg_base + j];
                            float val = (g / (1.0f + sycl::exp(-g))) * u;
                            v[j] = sycl::isfinite(val) ? val : 0.0f;
                        } else if constexpr (Mode == 3) {
                            v[j] = gate_f[sg_base + j];
                        } else {
                            float val = static_cast<float>(src_bf[sg_base + j]);
                            v[j] = sycl::isfinite(val) ? val : 0.0f;
                        }
                    }

                    // 2. Register 8-point FWHT (h = 1, 2, 4)
                    #pragma unroll
                    for (int i = 0; i < 8; i += 2) {
                        float a = v[i], b = v[i + 1];
                        v[i] = a + b; v[i + 1] = a - b;
                    }
                    #pragma unroll
                    for (int i = 0; i < 8; i += 4) {
                        float a0 = v[i], b0 = v[i + 2], a1 = v[i + 1], b1 = v[i + 3];
                        v[i] = a0 + b0; v[i + 2] = a0 - b0;
                        v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float a = v[i], b = v[i + 4];
                        v[i] = a + b; v[i + 4] = a - b;
                    }

                    // 3. Sub-group 16-lane XOR FWHT (h = 8, 16, 32, 64) -> completes H_128 in registers!
                    #pragma unroll
                    for (unsigned m = 1; m < 16; m <<= 1) {
                        const bool hi = (lane & m) != 0;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const float peer = sycl::permute_group_by_xor(sg, v[j], m);
                            v[j] = hi ? (peer - v[j]) : (v[j] + peer);
                        }
                    }

                    // 4. Write H_128 result to SLM (single barrier!)
                    const std::size_t slm_off = sg_id * 128u + lane * 8u;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) slm[slm_off + j] = v[j];
                    sycl::group_barrier(item.get_group());

                    // 5. Cross-subgroup FWHT: H_4 (for 512) or H_16 (for 2048), then normalize & emit
                    if (width == 512) {
                        // wg = 64 threads, each handles 2 columns c in [0, 128) across all 4 subgroups
                        float r0[4], r1[4];
                        const std::size_t c0 = lid * 2u;
                        const std::size_t c1 = c0 + 1u;
                        #pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            r0[s] = slm[s * 128u + c0];
                            r1[s] = slm[s * 128u + c1];
                        }
                        auto fwht4 = [&](float x[4]) {
                            float a0 = x[0] + x[1], a1 = x[0] - x[1];
                            float a2 = x[2] + x[3], a3 = x[2] - x[3];
                            x[0] = (a0 + a2) * inv_sqrt;
                            x[1] = (a1 + a3) * inv_sqrt;
                            x[2] = (a0 - a2) * inv_sqrt;
                            x[3] = (a1 - a3) * inv_sqrt;
                        };
                        fwht4(r0);
                        fwht4(r1);
                        if constexpr (Mode == 0) {
                            #pragma unroll
                            for (int s = 0; s < 4; ++s) {
                                dst_bf[base + s * 128u + c0] = Activation(r0[s]);
                                dst_bf[base + s * 128u + c1] = Activation(r1[s]);
                            }
                        } else {
                            float local_max = 0.0f;
                            #pragma unroll
                            for (int s = 0; s < 4; ++s) {
                                local_max = sycl::fmax(local_max, sycl::fabs(r0[s]));
                                local_max = sycl::fmax(local_max, sycl::fabs(r1[s]));
                            }
                            const float row_max = sycl::reduce_over_group(
                                item.get_group(), local_max, sycl::maximum<float>());
                            const bool ok = sycl::isfinite(row_max) && row_max > 0.0f;
                            const float scale = ok ? (row_max / 127.0f) : 0.0f;
                            const float inv_scale = ok ? (127.0f / row_max) : 0.0f;
                            if (lid == 0) out_scale[row] = scale;
                            #pragma unroll
                            for (int s = 0; s < 4; ++s) {
                                out_q[base + s * 128u + c0] = static_cast<std::int8_t>(
                                    std::clamp(static_cast<int>(sycl::rint(r0[s] * inv_scale)), -127, 127));
                                out_q[base + s * 128u + c1] = static_cast<std::int8_t>(
                                    std::clamp(static_cast<int>(sycl::rint(r1[s] * inv_scale)), -127, 127));
                            }
                        }
                    } else if (width == 1024) {
                        // wg = 128 threads, each handles 1 column c = lid in [0, 128) across all 8 subgroups
                        float r[8];
                        #pragma unroll
                        for (int s = 0; s < 8; ++s) r[s] = slm[s * 128u + lid];
                        #pragma unroll
                        for (int i = 0; i < 8; i += 2) {
                            float a = r[i], b = r[i + 1];
                            r[i] = a + b; r[i + 1] = a - b;
                        }
                        #pragma unroll
                        for (int i = 0; i < 8; i += 4) {
                            float a0 = r[i], b0 = r[i + 2], a1 = r[i + 1], b1 = r[i + 3];
                            r[i] = a0 + b0; r[i + 2] = a0 - b0;
                            r[i + 1] = a1 + b1; r[i + 3] = a1 - b1;
                        }
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float a = r[i], b = r[i + 4];
                            r[i] = (a + b) * inv_sqrt;
                            r[i + 4] = (a - b) * inv_sqrt;
                        }
                        if constexpr (Mode == 0) {
                            #pragma unroll
                            for (int s = 0; s < 8; ++s) {
                                dst_bf[base + s * 128u + lid] = Activation(r[s]);
                            }
                        } else {
                            float local_max = 0.0f;
                            #pragma unroll
                            for (int s = 0; s < 8; ++s) local_max = sycl::fmax(local_max, sycl::fabs(r[s]));
                            const float row_max = sycl::reduce_over_group(
                                item.get_group(), local_max, sycl::maximum<float>());
                            const bool ok = sycl::isfinite(row_max) && row_max > 0.0f;
                            const float scale = ok ? (row_max / 127.0f) : 0.0f;
                            const float inv_scale = ok ? (127.0f / row_max) : 0.0f;
                            if (lid == 0) out_scale[row] = scale;
                            #pragma unroll
                            for (int s = 0; s < 8; ++s) {
                                out_q[base + s * 128u + lid] = static_cast<std::int8_t>(
                                    std::clamp(static_cast<int>(sycl::rint(r[s] * inv_scale)), -127, 127));
                            }
                        }
                    } else {
                        // width == 2048: 16 subgroups, each handles 8 columns c = sg_id*8 + j across 16 lanes (lane = s)
                        float r[8];
                        const std::size_t col_base = sg_id * 8u;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) r[j] = slm[lane * 128u + col_base + j];
                        #pragma unroll
                        for (unsigned m = 1; m < 16; m <<= 1) {
                            const bool hi = (lane & m) != 0;
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const float peer = sycl::permute_group_by_xor(sg, r[j], m);
                                r[j] = hi ? (peer - r[j]) : (r[j] + peer);
                            }
                        }
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) r[j] *= inv_sqrt;
                        if constexpr (Mode == 0) {
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                dst_bf[base + lane * 128u + col_base + j] = Activation(r[j]);
                            }
                        } else {
                            float local_max = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) local_max = sycl::fmax(local_max, sycl::fabs(r[j]));
                            const float row_max = sycl::reduce_over_group(
                                item.get_group(), local_max, sycl::maximum<float>());
                            const bool ok = sycl::isfinite(row_max) && row_max > 0.0f;
                            const float scale = ok ? (row_max / 127.0f) : 0.0f;
                            const float inv_scale = ok ? (127.0f / row_max) : 0.0f;
                            if (lid == 0) out_scale[row] = scale;
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                out_q[base + lane * 128u + col_base + j] = static_cast<std::int8_t>(
                                    std::clamp(static_cast<int>(sycl::rint(r[j] * inv_scale)), -127, 127));
                            }
                        }
                    }
                });
        });
    }

    // Fast 1-barrier tensor-product FWHT for width == 4096 (H_32 x H_128, 16 subgroups, 2 blocks/SG).
    if (width == 4096) {
        constexpr std::size_t wg = 256;
        return queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            sycl::local_accessor<float, 1> slm(sycl::range<1>(4096), handler);
            handler.parallel_for(
                sycl::nd_range<2>({rows, wg}, {1, wg}),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t row = item.get_group(0);
                    const std::size_t lid = item.get_local_id(1);
                    auto sg = item.get_sub_group();
                    const std::size_t sg_id = lid >> 4;
                    const std::size_t lane = lid & 15u;
                    const std::size_t base = row * 4096u;

                    // 1-4. Each subgroup processes 2 blocks of 128 elements (blk = sg_id*2 + b)
                    for (std::size_t b = 0; b < 2; ++b) {
                        const std::size_t blk = sg_id * 2u + b;
                        float v[8];
                        const std::size_t sg_base = base + blk * 128u + lane * 8u;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            if constexpr (Mode == 2) {
                                const float g = gate_f[sg_base + j];
                                const float u = up_f[sg_base + j];
                                float val = (g / (1.0f + sycl::exp(-g))) * u;
                                v[j] = sycl::isfinite(val) ? val : 0.0f;
                            } else if constexpr (Mode == 3) {
                                v[j] = gate_f[sg_base + j];
                            } else {
                                v[j] = static_cast<float>(src_bf[sg_base + j]);
                            }
                        }
                        #pragma unroll
                        for (int i = 0; i < 8; i += 2) {
                            float a = v[i], bb = v[i + 1];
                            v[i] = a + bb; v[i + 1] = a - bb;
                        }
                        #pragma unroll
                        for (int i = 0; i < 8; i += 4) {
                            float a0 = v[i], b0 = v[i + 2], a1 = v[i + 1], b1 = v[i + 3];
                            v[i] = a0 + b0; v[i + 2] = a0 - b0;
                            v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
                        }
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float a = v[i], bb = v[i + 4];
                            v[i] = a + bb; v[i + 4] = a - bb;
                        }
                        #pragma unroll
                        for (unsigned m = 1; m < 16; m <<= 1) {
                            const bool hi = (lane & m) != 0;
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const float peer = sycl::permute_group_by_xor(sg, v[j], m);
                                v[j] = hi ? (peer - v[j]) : (v[j] + peer);
                            }
                        }
                        const std::size_t slm_off = blk * 128u + lane * 8u;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) slm[slm_off + j] = v[j];
                    }
                    sycl::group_barrier(item.get_group());

                    // 5. Cross-block H_32: 16 subgroups, each handles 8 columns across 32 blocks (lane & lane+16)
                    float r0[8], r1[8];
                    const std::size_t col_base = sg_id * 8u;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float x0 = slm[lane * 128u + col_base + j];
                        const float x1 = slm[(lane + 16u) * 128u + col_base + j];
                        r0[j] = x0 + x1;
                        r1[j] = x0 - x1;
                    }
                    #pragma unroll
                    for (unsigned m = 1; m < 16; m <<= 1) {
                        const bool hi = (lane & m) != 0;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const float p0 = sycl::permute_group_by_xor(sg, r0[j], m);
                            const float p1 = sycl::permute_group_by_xor(sg, r1[j], m);
                            r0[j] = hi ? (p0 - r0[j]) : (r0[j] + p0);
                            r1[j] = hi ? (p1 - r1[j]) : (r1[j] + p1);
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        r0[j] *= inv_sqrt;
                        r1[j] *= inv_sqrt;
                    }
                    if constexpr (Mode == 0) {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            dst_bf[base + lane * 128u + col_base + j] = Activation(r0[j]);
                            dst_bf[base + (lane + 16u) * 128u + col_base + j] = Activation(r1[j]);
                        }
                    } else {
                        float local_max = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            local_max = sycl::fmax(local_max, sycl::fabs(r0[j]));
                            local_max = sycl::fmax(local_max, sycl::fabs(r1[j]));
                        }
                        const float row_max = sycl::reduce_over_group(
                            item.get_group(), local_max, sycl::maximum<float>());
                        const float scale = (row_max > 0.0f) ? (row_max / 127.0f) : 0.0f;
                        const float inv_scale = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
                        if (lid == 0) out_scale[row] = scale;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            out_q[base + lane * 128u + col_base + j] = static_cast<std::int8_t>(
                                std::clamp(static_cast<int>(sycl::rint(r0[j] * inv_scale)), -127, 127));
                            out_q[base + (lane + 16u) * 128u + col_base + j] = static_cast<std::int8_t>(
                                std::clamp(static_cast<int>(sycl::rint(r1[j] * inv_scale)), -127, 127));
                        }
                    }
                });
        });
    }

    const std::size_t wg = std::min<std::size_t>(256, width / 2);

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        sycl::local_accessor<float, 1> slm(sycl::range<1>(width), handler);
        handler.parallel_for(
            sycl::nd_range<2>({rows, wg}, {1, wg}),
            [=](sycl::nd_item<2> item) {
                const std::size_t row = item.get_group(0);
                const std::size_t lid = item.get_local_id(1);
                const std::size_t base = row * width;

                for (std::size_t i = lid; i < width; i += wg) {
                    float v = 0.0f;
                    if constexpr (Mode == 2) {
                        const float g = gate_f[base + i];
                        const float u = up_f[base + i];
                        v = (g / (1.0f + sycl::exp(-g))) * u;
                        if (!sycl::isfinite(v)) v = 0.0f;
                    } else if constexpr (Mode == 3) {
                        v = gate_f[base + i];
                    } else {
                        v = static_cast<float>(src_bf[base + i]);
                    }
                    slm[i] = v;
                }
                sycl::group_barrier(item.get_group());

                const std::size_t pairs = width >> 1;
                for (std::size_t h = 1; h < width; h <<= 1) {
                    const std::size_t mask = h - 1;
                    for (std::size_t p = lid; p < pairs; p += wg) {
                        const std::size_t i0 = ((p & ~mask) << 1) | (p & mask);
                        const std::size_t i1 = i0 + h;
                        const float a = slm[i0];
                        const float b = slm[i1];
                        slm[i0] = a + b;
                        slm[i1] = a - b;
                    }
                    sycl::group_barrier(item.get_group());
                }

                if constexpr (Mode == 0) {
                    for (std::size_t i = lid; i < width; i += wg) {
                        dst_bf[base + i] = Activation(slm[i] * inv_sqrt);
                    }
                } else {
                    float local_max = 0.0f;
                    for (std::size_t i = lid; i < width; i += wg) {
                        const float val = slm[i] * inv_sqrt;
                        slm[i] = val;
                        local_max = sycl::fmax(local_max, sycl::fabs(val));
                    }
                    const float row_max = sycl::reduce_over_group(
                        item.get_group(), local_max, sycl::maximum<float>());
                    const float scale = (row_max > 0.0f) ? (row_max / 127.0f) : 0.0f;
                    const float inv_scale = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
                    if (lid == 0) out_scale[row] = scale;
                    for (std::size_t i = lid; i < width; i += wg) {
                        const int q = std::clamp(static_cast<int>(sycl::rint(slm[i] * inv_scale)), -127, 127);
                        out_q[base + i] = static_cast<std::int8_t>(q);
                    }
                }
            });
    });
}

// Group-less Per-Channel XMX integer DPAS kernel:
// K-loop runs 100% in INT32 without any intermediate FP32 conversion or group scale loads.
SYCL_ESIMD_FUNCTION inline std::int32_t sum_i8_32(es::simd<std::uint32_t, 8> words) {
    es::simd<std::int32_t, 8> w_i32 = words.template bit_cast_view<std::int32_t>().read();
    es::simd<std::int32_t, 8> s = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 8>(
        es::simd<std::int32_t, 8>(0), w_i32, es::simd<std::int32_t, 8>(0x01010101));
    es::simd<std::int32_t, 4> s4 = s.template select<4, 1>(0) + s.template select<4, 1>(4);
    es::simd<std::int32_t, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
    return s2[0] + s2[1];
}

SYCL_ESIMD_FUNCTION inline es::simd<std::uint32_t, 128> unpack_vq4d_to_s8_tile(
    es::simd<std::uint32_t, 32> bw, std::uint32_t lut_slm_off) {
    es::simd<std::uint32_t, 128> out;
    es::simd<std::uint32_t, 16> w0 = bw.template select<16, 1>(0).read();
    es::simd<std::uint32_t, 16> w1 = bw.template select<16, 1>(16).read();
    #pragma unroll
    for (std::uint32_t p = 0; p < 4u; ++p) {
        out.template select<16, 1>(p * 16u) =
            es::slm_gather<std::uint32_t, 16>(((w0 >> (p * 8u)) & 0xFFu) * 4u + lut_slm_off);
        out.template select<16, 1>((4u + p) * 16u) =
            es::slm_gather<std::uint32_t, 16>(((w1 >> (p * 8u)) & 0xFFu) * 4u + lut_slm_off);
    }
    return out;
}

template <unsigned B, int M_DPAS, int MR, int NR, bool Indirect, bool OutBF16 = false, int I2Mode = 0>
sycl::event submit_per_channel_dpas(
    sycl::queue& queue, std::size_t job_count, std::size_t max_rows,
    std::size_t outputs, std::size_t inputs,
    const std::int8_t* a_q, const float* a_scale,
    const std::uint32_t* weights, float* c_base,
    const PcDpasJob* jobs_dev,
    const std::vector<sycl::event>& deps) {
    static_assert(B == 2 || B == 4 || B == 8);
    static_assert(MR == 1 || (MR == 2 && M_DPAS == 8));
    constexpr int k_tile = 32; // 32 int8 activations = 8 uint32 words per row
    constexpr int a_words = k_tile / 4; // 8
    constexpr int values_per_word = 32 / B;
    constexpr int b_words = (k_tile / values_per_word) * tile_n; // i2: 32, i4: 64, i8: 128
    constexpr int m_block = MR * M_DPAS;
    using Precision = es::xmx::dpas_argument_type;
    constexpr bool is_vq4d = (B == 2 && I2Mode == 2);
    constexpr auto precision = (B == 2) ? (is_vq4d ? Precision::s8 : Precision::s2)
                             : (B == 4) ? Precision::s4 : Precision::s8;

    const std::size_t k_pad = blocks(inputs, 32) * 32;
    const std::size_t k_steps = k_pad / k_tile;
    const std::size_t tile_words = tile_n * (1 + k_pad / values_per_word);
    const std::size_t n_tiles = blocks(outputs, tile_n);
    const std::size_t n_blocks = blocks(n_tiles, NR);
    const std::size_t m_blocks = blocks(max_rows, m_block);
    const std::size_t wg_n = (n_blocks >= 4 && n_blocks % 4 == 0) ? 4 :
                             (n_blocks >= 2 && n_blocks % 2 == 0) ? 2 : 1;

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<3>({job_count, m_blocks, n_blocks}, {1, 1, wg_n}),
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
                if constexpr (is_vq4d) {
                    es::slm_init<1024u>();
                    const std::uint32_t tid = static_cast<std::uint32_t>(item.get_local_id(2));
                    const std::uint32_t lsz = static_cast<std::uint32_t>(item.get_local_range(2));
                    for (std::uint32_t base = tid * 16u; base < 256u; base += lsz * 16u) {
                        es::simd<std::uint32_t, 16> chunk;
                        #pragma unroll
                        for (std::uint32_t i = 0; i < 16u; ++i) chunk[i] = k_vq4d_lut[base + i];
                        es::slm_block_store<std::uint32_t, 16>(base * 4u, chunk);
                    }
                    es::barrier();
                }
                const std::size_t ji = item.get_group(0);
                const std::size_t row = item.get_group(1) * m_block;
                std::size_t live_rows = max_rows;
                std::size_t row_off = 0;
                const std::uint32_t* b = weights;
                float* c = c_base;
                if constexpr (Indirect) {
                    const auto job = jobs_dev[ji];
                    live_rows = job.rows;
                    row_off = job.row_offset;
                    b = job.weights;
                    c = job.output;
                }
                if (!b || !c || row >= live_rows) return;
                const std::size_t nt_base = item.get_global_id(2) * NR;
                if (nt_base >= n_tiles) return;
                const bool has_hi = (MR == 2) && (row + M_DPAS < live_rows);

                es::simd<std::int32_t, MR * NR * M_DPAS * tile_n> acc(0);
                es::simd<std::int32_t, MR * M_DPAS> sum_a(0);

                for (std::size_t ks = 0; ks < k_steps; ++ks) {
                    const std::size_t col_k = ks * k_tile;
                    es::simd<std::uint32_t, MR * M_DPAS * a_words> ax(0u);
                    #pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        if (m == 0 || has_hi) {
                            const std::size_t rb = row + m * M_DPAS;
                            #pragma unroll
                            for (int r = 0; r < M_DPAS; ++r) {
                                if (rb + r < live_rows) {
                                    const auto* src = reinterpret_cast<const std::uint32_t*>(
                                        a_q + (row_off + rb + r) * inputs + col_k);
                                    auto av = es::block_load<std::uint32_t, a_words>(src);
                                    ax.template select<a_words, 1>((m * M_DPAS + r) * a_words) = av;
                                    if constexpr (B == 2 && I2Mode == 1) {
                                        sum_a[m * M_DPAS + r] = sum_a[m * M_DPAS + r] + sum_i8_32(av);
                                    }
                                }
                            }
                        }
                    }

                    #pragma unroll
                    for (int n = 0; n < NR; ++n) {
                        const std::size_t nt = nt_base + n;
                        if (nt < n_tiles) {
                            const std::uint32_t* blk = b + nt * tile_words + tile_n + ks * b_words;
                            auto bw_raw = load_b_tile<b_words>(blk);
                            #pragma unroll
                            for (int m = 0; m < MR; ++m) {
                                if (m == 0 || has_hi) {
                                    auto c_slice = acc.template select<M_DPAS * tile_n, 1>(
                                        (m * NR + n) * M_DPAS * tile_n);
                                    auto a_slice = ax.template select<M_DPAS * a_words, 1>(
                                        m * M_DPAS * a_words);
                                    if constexpr (is_vq4d) {
                                        auto bw_s8 = unpack_vq4d_to_s8_tile(bw_raw, 0u);
                                        c_slice = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                                                std::uint32_t, std::uint32_t,
                                                                Precision::s8, Precision::s8>(
                                            c_slice.read(), bw_s8, a_slice.read());
                                    } else {
                                        c_slice = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                                                std::uint32_t, std::uint32_t,
                                                                precision, Precision::s8>(
                                            c_slice.read(), bw_raw, a_slice.read());
                                    }
                                }
                            }
                        }
                    }
                }

                // Single epilogue scale per channel & per token
                es::simd<float, MR * M_DPAS> a_sc(0.0f);
                #pragma unroll
                for (int m = 0; m < MR; ++m) {
                    if (m == 0 || has_hi) {
                        const std::size_t rb = row + m * M_DPAS;
                        #pragma unroll
                        for (int r = 0; r < M_DPAS; ++r) {
                            if (rb + r < live_rows) {
                                a_sc[m * M_DPAS + r] = a_scale[row_off + rb + r];
                            }
                        }
                    }
                }

                const bool c_aligned = (reinterpret_cast<std::uintptr_t>(c) % 16 == 0) && (outputs % 4 == 0);
                es::simd<std::uint32_t, tile_n> lanes(0, 1);
                #pragma unroll
                for (int n = 0; n < NR; ++n) {
                    const std::size_t nt = nt_base + n;
                    if (nt >= n_tiles) break;
                    auto ws = es::block_load<float, tile_n>(
                        reinterpret_cast<const float*>(b + nt * tile_words));
                    const std::size_t col = nt * tile_n;
                    const std::size_t rem = outputs - col;
                    const bool full_tile = c_aligned && (rem >= tile_n);
                    es::simd_mask<tile_n> valid = lanes < static_cast<std::uint32_t>(rem > tile_n ? tile_n : rem);
                    #pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        if (m == 1 && !has_hi) break;
                        const std::size_t rb = row + m * M_DPAS;
                        #pragma unroll
                        for (int r = 0; r < M_DPAS; ++r) {
                            if (rb + r >= live_rows) break;
                            const int idx = ((m * NR + n) * M_DPAS + r) * tile_n;
                            es::simd<std::int32_t, tile_n> iv = acc.template select<tile_n, 1>(idx).read();
                            if constexpr (B == 2 && I2Mode == 1) {
                                iv = iv * 2 + static_cast<std::int32_t>(sum_a[m * M_DPAS + r]);
                            }
                            es::simd<float, tile_n> val = iv;
                            const float sc_a = a_sc[m * M_DPAS + r];
                            val *= ws * sc_a;
                            if constexpr (OutBF16) {
                                auto* dst_bf = reinterpret_cast<Activation*>(c) + (rb + r) * outputs + col;
                                es::simd<Activation, tile_n> val_bf = val;
                                es::block_store<Activation, tile_n>(dst_bf, val_bf);
                            } else {
                                float* dst = c + (rb + r) * outputs + col;
                                if (full_tile) {
                                    es::block_store<float, tile_n>(dst, val);
                                } else {
                                    es::scatter<float, tile_n>(dst, lanes * sizeof(float), val, valid);
                                }
                            }
                        }
                    }
                }
            });
    });
}

// High-throughput SLM double-buffered + software-pipelined Per-Channel XMX INT32 DPAS kernel.
// WG = WG_M x 4 (8 or 16 threads), tile = (WG_M*16) x 128 (MR=2, M_DPAS=8, NR=2).
// WG_M=4 (64x128) doubles B-weight reuse for prefill batches (avg ~64 rows/expert at M=2048).
template <unsigned B, int WG_M, bool Indirect, bool OutBF16 = false, int I2Mode = 0>
sycl::event submit_per_channel_dpas_slm(
    sycl::queue& queue, std::size_t job_count, std::size_t max_rows,
    std::size_t outputs, std::size_t inputs,
    const std::int8_t* a_q, const float* a_scale,
    const std::uint32_t* weights, float* c_base,
    const PcDpasJob* jobs_dev,
    const std::vector<sycl::event>& deps) {
    static_assert(B == 2 || B == 4 || B == 8);
    static_assert(WG_M == 2 || WG_M == 4);
    constexpr int M_DPAS = 8, MR = 2;
    constexpr int NR = (WG_M == 4) ? 4 : 2;
    constexpr int WG_N = 4;
    constexpr int m_block = MR * M_DPAS;     // 16
    constexpr int wg_rows = WG_M * m_block;  // 32 or 64
    constexpr int wg_ntiles = WG_N * NR;     // 8 (128 outputs) or 16 (256 outputs)
    constexpr int k_tile = 32;
    constexpr int K_UNROLL = (B <= 4) ? 2 : 1; // 2x K-step per barrier for INT2/INT4 (64 K / barrier); INT8 keeps 20KB SLM for 2 WGs/subslice
    constexpr int a_words = k_tile / 4;        // 8 uint32 per row per step
    constexpr int values_per_word = 32 / B;
    constexpr int b_words = (k_tile / values_per_word) * tile_n; // i2: 32, i4: 64, i8: 128
    constexpr std::uint32_t a_step_bytes = wg_rows * a_words * 4u;        // 1024 B
    constexpr std::uint32_t b_step_bytes = wg_ntiles * b_words * 4u;      // i2: 1024 B, i4: 2048 B, i8: 4096 B
    constexpr std::uint32_t a_slm_bytes = K_UNROLL * a_step_bytes;
    constexpr std::uint32_t b_slm_bytes = K_UNROLL * b_step_bytes;
    constexpr std::uint32_t buf_stride = a_slm_bytes + b_slm_bytes;
    constexpr bool is_vq4d = (B == 2 && I2Mode == 2);
    constexpr std::uint32_t lut_slm_off = 2u * buf_stride;
    constexpr std::uint32_t total_slm = 2u * buf_stride + (is_vq4d ? 1024u : 0u);

    using Precision = es::xmx::dpas_argument_type;
    constexpr auto precision = (B == 2) ? (is_vq4d ? Precision::s8 : Precision::s2)
                             : (B == 4) ? Precision::s4 : Precision::s8;

    const std::size_t k_pad = blocks(inputs, 32) * 32;
    const std::size_t k_steps = k_pad / k_tile;
    const std::size_t k_blks = blocks(k_steps, K_UNROLL);
    const std::size_t tile_words = tile_n * (1 + k_pad / values_per_word);
    const std::size_t n_tiles = blocks(outputs, tile_n);
    const std::size_t m_wgs = blocks(max_rows, wg_rows);
    const std::size_t n_wgs = blocks(n_tiles, wg_ntiles);

    const auto grf256 = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<256>};

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<3>({job_count, m_wgs * WG_M, n_wgs * WG_N}, {1, WG_M, WG_N}), grf256,
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
                es::slm_init<total_slm>();
                const std::size_t ji = item.get_group(0);
                const std::size_t tm = item.get_local_id(1);
                const std::size_t tn = item.get_local_id(2);
                const std::size_t tid = tm * WG_N + tn; // 0..7
                const std::size_t row_wg = item.get_group(1) * wg_rows;
                const std::size_t nt_wg = item.get_group(2) * wg_ntiles;
                const std::size_t row = row_wg + tm * m_block;
                const std::size_t nt_base = nt_wg + tn * NR;

                std::size_t live_rows = max_rows;
                std::size_t row_off = 0;
                const std::uint32_t* b = weights;
                float* c = c_base;
                if constexpr (Indirect) {
                    const auto job = jobs_dev[ji];
                    live_rows = job.rows;
                    row_off = job.row_offset;
                    b = job.weights;
                    c = job.output;
                }
                if (!b || !c || row_wg >= live_rows) return;
                if constexpr (is_vq4d) {
                    constexpr std::uint32_t wg_threads = WG_M * WG_N;
                    constexpr std::uint32_t per_t = 256u / wg_threads;
                    es::simd<std::uint32_t, per_t> chunk;
                    #pragma unroll
                    for (std::uint32_t i = 0; i < per_t; ++i) {
                        chunk[i] = k_vq4d_lut[static_cast<std::uint32_t>(tid) * per_t + i];
                    }
                    es::slm_block_store<std::uint32_t, per_t>(
                        lut_slm_off + static_cast<std::uint32_t>(tid) * per_t * 4u, chunk);
                }
                const bool active_row = row < live_rows;
                const bool has_hi = row + M_DPAS < live_rows;

                const bool loads_b = (tid < wg_ntiles);
                const std::size_t b_nt = nt_wg + tid;
                const std::uint32_t* b_tile_data = (loads_b && b_nt < n_tiles) ? (b + b_nt * tile_words + tile_n) : nullptr;

                auto load_stage = [&](std::size_t kb, es::simd<std::uint32_t, K_UNROLL * 4 * a_words>& av_out,
                                      es::simd<std::uint32_t, K_UNROLL * b_words>& bv_out) SYCL_ESIMD_FUNCTION {
                    #pragma unroll
                    for (int ku = 0; ku < K_UNROLL; ++ku) {
                        const std::size_t ks = kb * K_UNROLL + ku;
                        const std::size_t col_k = ks * k_tile;
                        #pragma unroll
                        for (int ar = 0; ar < 4; ++ar) {
                            const std::size_t local_r = tid * 4 + ar;
                            const std::size_t global_r = row_wg + local_r;
                            es::simd<std::uint32_t, a_words> av(0u);
                            if (ks < k_steps && global_r < live_rows) {
                                const auto* ptr = reinterpret_cast<const std::uint32_t*>(
                                    a_q + (row_off + global_r) * inputs + col_k);
                                av = es::block_load<std::uint32_t, a_words>(ptr);
                            }
                            av_out.template select<a_words, 1>((ku * 4 + ar) * a_words) = av;
                        }
                        if (b_tile_data && ks < k_steps) {
                            bv_out.template select<b_words, 1>(ku * b_words) =
                                load_b_tile<b_words>(b_tile_data + ks * b_words);
                        } else {
                            bv_out.template select<b_words, 1>(ku * b_words) = 0u;
                        }
                    }
                };
                auto store_stage = [&](std::uint32_t buf_base,
                                       es::simd<std::uint32_t, K_UNROLL * 4 * a_words>& av_in,
                                       es::simd<std::uint32_t, K_UNROLL * b_words>& bv_in) SYCL_ESIMD_FUNCTION {
                    #pragma unroll
                    for (int ku = 0; ku < K_UNROLL; ++ku) {
                        #pragma unroll
                        for (int ar = 0; ar < 4; ++ar) {
                            const std::size_t local_r = tid * 4 + ar;
                            es::slm_block_store<std::uint32_t, a_words>(
                                buf_base + static_cast<std::uint32_t>(ku) * a_step_bytes +
                                static_cast<std::uint32_t>(local_r * a_words * 4u),
                                av_in.template select<a_words, 1>((ku * 4 + ar) * a_words).read());
                        }
                        if (loads_b) {
                            es::simd<std::uint32_t, b_words> btmp =
                                bv_in.template select<b_words, 1>(ku * b_words).read();
                            slm_store_b_tile<b_words>(
                                buf_base + a_slm_bytes + static_cast<std::uint32_t>(ku) * b_step_bytes +
                                static_cast<std::uint32_t>(tid * b_words * 4u),
                                btmp);
                        }
                    }
                };

                es::simd<std::int32_t, MR * NR * M_DPAS * tile_n> acc(0);
                es::simd<std::int32_t, MR * M_DPAS> sum_a(0);
                es::simd<std::uint32_t, K_UNROLL * 4 * a_words> av_reg;
                es::simd<std::uint32_t, K_UNROLL * b_words> bv_reg;

                load_stage(0, av_reg, bv_reg);
                store_stage(0u, av_reg, bv_reg);
                es::barrier();

                for (std::size_t kb = 0; kb < k_blks; ++kb) {
                    const std::uint32_t cur_base = static_cast<std::uint32_t>(kb & 1u) * buf_stride;
                    const std::uint32_t next_base = static_cast<std::uint32_t>((kb + 1u) & 1u) * buf_stride;
                    if (kb + 1 < k_blks) {
                        load_stage(kb + 1, av_reg, bv_reg);
                    }
                    if (active_row) {
                        #pragma unroll
                        for (int ku = 0; ku < K_UNROLL; ++ku) {
                            const std::uint32_t a_off = cur_base + static_cast<std::uint32_t>(ku) * a_step_bytes;
                            const std::uint32_t b_off = cur_base + a_slm_bytes + static_cast<std::uint32_t>(ku) * b_step_bytes;
                            auto a_lo = es::slm_block_load<std::uint32_t, M_DPAS * a_words>(
                                a_off + static_cast<std::uint32_t>((tm * m_block) * a_words * 4u));
                            es::simd<std::uint32_t, M_DPAS * a_words> a_hi;
                            if (has_hi) {
                                a_hi = es::slm_block_load<std::uint32_t, M_DPAS * a_words>(
                                    a_off + static_cast<std::uint32_t>((tm * m_block + M_DPAS) * a_words * 4u));
                            }
                            if constexpr (B == 2 && I2Mode == 1) {
                                #pragma unroll
                                for (int r = 0; r < M_DPAS; ++r) {
                                    sum_a[r] = sum_a[r] + sum_i8_32(a_lo.template select<a_words, 1>(r * a_words).read());
                                }
                                if (has_hi) {
                                    #pragma unroll
                                    for (int r = 0; r < M_DPAS; ++r) {
                                        sum_a[M_DPAS + r] = sum_a[M_DPAS + r] + sum_i8_32(a_hi.template select<a_words, 1>(r * a_words).read());
                                    }
                                }
                            }
                            #pragma unroll
                            for (int n = 0; n < NR; ++n) {
                                const std::size_t nt = nt_base + n;
                                if (nt < n_tiles) {
                                    auto bw_raw = slm_load_b_tile<b_words>(
                                        b_off + static_cast<std::uint32_t>((tn * NR + n) * b_words * 4u));
                                    auto c0 = acc.template select<M_DPAS * tile_n, 1>(n * M_DPAS * tile_n);
                                    if constexpr (is_vq4d) {
                                        auto bw_s8 = unpack_vq4d_to_s8_tile(bw_raw, lut_slm_off);
                                        c0 = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                                           std::uint32_t, std::uint32_t,
                                                           Precision::s8, Precision::s8>(c0.read(), bw_s8, a_lo);
                                        if (has_hi) {
                                            auto c1 = acc.template select<M_DPAS * tile_n, 1>((NR + n) * M_DPAS * tile_n);
                                            c1 = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                                               std::uint32_t, std::uint32_t,
                                                               Precision::s8, Precision::s8>(c1.read(), bw_s8, a_hi);
                                        }
                                    } else {
                                        c0 = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                                           std::uint32_t, std::uint32_t,
                                                           precision, Precision::s8>(c0.read(), bw_raw, a_lo);
                                        if (has_hi) {
                                            auto c1 = acc.template select<M_DPAS * tile_n, 1>((NR + n) * M_DPAS * tile_n);
                                            c1 = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                                               std::uint32_t, std::uint32_t,
                                                               precision, Precision::s8>(c1.read(), bw_raw, a_hi);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (kb + 1 < k_blks) {
                        store_stage(next_base, av_reg, bv_reg);
                        es::barrier();
                    }
                }

                if (!active_row) return;
                es::simd<float, MR * M_DPAS> a_sc(0.0f);
                #pragma unroll
                for (int m = 0; m < MR; ++m) {
                    if (m == 0 || has_hi) {
                        const std::size_t rb = row + m * M_DPAS;
                        #pragma unroll
                        for (int r = 0; r < M_DPAS; ++r) {
                            if (rb + r < live_rows) {
                                a_sc[m * M_DPAS + r] = a_scale[row_off + rb + r];
                            }
                        }
                    }
                }

                const bool c_aligned = (reinterpret_cast<std::uintptr_t>(c) % 16 == 0) && (outputs % 4 == 0);
                es::simd<std::uint32_t, tile_n> lanes(0, 1);
                #pragma unroll
                for (int n = 0; n < NR; ++n) {
                    const std::size_t nt = nt_base + n;
                    if (nt >= n_tiles) break;
                    auto ws = es::block_load<float, tile_n>(
                        reinterpret_cast<const float*>(b + nt * tile_words));
                    const std::size_t col = nt * tile_n;
                    const std::size_t rem = outputs - col;
                    const bool full_tile = c_aligned && (rem >= tile_n);
                    es::simd_mask<tile_n> valid = lanes < static_cast<std::uint32_t>(rem > tile_n ? tile_n : rem);
                    #pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        if (m == 1 && !has_hi) break;
                        const std::size_t rb = row + m * M_DPAS;
                        #pragma unroll
                        for (int r = 0; r < M_DPAS; ++r) {
                            if (rb + r >= live_rows) break;
                            const int idx = ((m * NR + n) * M_DPAS + r) * tile_n;
                            es::simd<std::int32_t, tile_n> iv = acc.template select<tile_n, 1>(idx).read();
                            if constexpr (B == 2 && I2Mode == 1) {
                                iv = iv * 2 + static_cast<std::int32_t>(sum_a[m * M_DPAS + r]);
                            }
                            es::simd<float, tile_n> val = iv;
                            const float sc_a = a_sc[m * M_DPAS + r];
                            val *= ws * sc_a;
                            if constexpr (OutBF16) {
                                auto* dst_bf = reinterpret_cast<Activation*>(c) + (rb + r) * outputs + col;
                                es::simd<Activation, tile_n> val_bf = val;
                                es::block_store<Activation, tile_n>(dst_bf, val_bf);
                            } else {
                                float* dst = c + (rb + r) * outputs + col;
                                if (full_tile) {
                                    es::block_store<float, tile_n>(dst, val);
                                } else {
                                    es::scatter<float, tile_n>(dst, lanes * sizeof(float), val, valid);
                                }
                            }
                        }
                    }
                }
            });
    });
}

template <unsigned B, bool Indirect, bool OutBF16 = false, int I2Mode = 0>
sycl::event dispatch_per_channel_dpas(
    sycl::queue& queue, std::size_t job_count, std::size_t max_rows,
    std::size_t outputs, std::size_t inputs,
    const std::int8_t* a_q, const float* a_scale,
    const std::uint32_t* weights, float* c_base,
    const PcDpasJob* jobs_dev,
    const std::vector<sycl::event>& deps) {
    if (!Indirect && max_rows > 32 && outputs <= 128) {
        return submit_per_channel_dpas_slm<B, 2, Indirect, OutBF16, I2Mode>(
            queue, job_count, max_rows, outputs, inputs, a_q, a_scale, weights, c_base, jobs_dev, deps);
    }
    if (max_rows > 32) {
        return submit_per_channel_dpas_slm<B, 4, Indirect, OutBF16, I2Mode>(
            queue, job_count, max_rows, outputs, inputs, a_q, a_scale, weights, c_base, jobs_dev, deps);
    }
    if (max_rows > 8) {
        return submit_per_channel_dpas_slm<B, 2, Indirect, OutBF16, I2Mode>(
            queue, job_count, max_rows, outputs, inputs, a_q, a_scale, weights, c_base, jobs_dev, deps);
    }
    if (max_rows == 1) {
        return submit_per_channel_dpas<B, 1, 1, 2, Indirect, OutBF16, I2Mode>(
            queue, job_count, max_rows, outputs, inputs, a_q, a_scale, weights, c_base, jobs_dev, deps);
    }
    if (max_rows <= 4) {
        return submit_per_channel_dpas<B, 4, 1, 2, Indirect, OutBF16, I2Mode>(
            queue, job_count, max_rows, outputs, inputs, a_q, a_scale, weights, c_base, jobs_dev, deps);
    }
    if (max_rows <= 8) {
        return submit_per_channel_dpas<B, 8, 1, 2, Indirect, OutBF16, I2Mode>(
            queue, job_count, max_rows, outputs, inputs, a_q, a_scale, weights, c_base, jobs_dev, deps);
    }
    return submit_per_channel_dpas<B, 8, 2, 2, Indirect, OutBF16, I2Mode>(
        queue, job_count, max_rows, outputs, inputs, a_q, a_scale, weights, c_base, jobs_dev, deps);
}

// Group-less Per-Channel XVE Grouped GEMV (Decode M=1):
// Single weight scale load outside the K-loop, contiguous K-slices for LSC prefetch, Split-K=4.
template <unsigned B, std::size_t KS = 4>
sycl::event submit_fused_swiglu_pc_xve_gemv_dev(
    sycl::queue& queue, std::size_t intermediate, std::size_t inputs,
    const XveSwigluJob* jobs_dev, std::size_t job_count,
    const Activation* a_slots, Activation* mid_bf_slots,
    const std::vector<sycl::event>& deps) {
    static_assert(B == 4 || B == 8);
    constexpr std::size_t per_word = 32u / B;
    const std::size_t tiles = blocks(intermediate, tile_n);
    const std::size_t k_pad = blocks(inputs, 32) * 32;
    const std::size_t k_words = k_pad / per_word;
    const std::size_t tile_words = (1u + k_words) * tile_n;

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        sycl::local_accessor<float, 2> slm(sycl::range<2>(KS, 2 * tile_n), handler);
        handler.parallel_for(
            sycl::nd_range<3>({job_count, tiles, KS * tile_n}, {1, 1, KS * tile_n}),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t ji = item.get_global_id(0);
                const std::size_t nt = item.get_global_id(1);
                const std::size_t lid = item.get_local_id(2);
                const std::size_t ks = lid / tile_n;
                const std::size_t nl = lid % tile_n;
                auto sg = item.get_sub_group();

                const auto job = jobs_dev[ji];
                if (!job.gate_weights || !job.up_weights) return;
                const Activation* a = a_slots + job.input_slot * inputs;

                const std::uint32_t* g_tile = job.gate_weights + nt * tile_words;
                const std::uint32_t* u_tile = job.up_weights + nt * tile_words;
                const float ws_g = *reinterpret_cast<const float*>(g_tile + nl);
                const float ws_u = *reinterpret_cast<const float*>(u_tile + nl);
                const std::uint32_t* g_data = g_tile + tile_n;
                const std::uint32_t* u_data = u_tile + tile_n;

                float gg = 0.0f, gu = 0.0f;
                if constexpr (B == 4) {
                    const std::size_t k_chunks = k_words / 2u; // each chunk = 16 K elements
                    const std::size_t slice = (k_chunks + KS - 1u) / KS;
                    const std::size_t ch_begin = ks * slice;
                    const std::size_t ch_end = sycl::min(ch_begin + slice, k_chunks);
                    for (std::size_t ch = ch_begin; ch < ch_end; ++ch) {
                        const std::size_t kw = ch * 2u;
                        const std::uint32_t gw0 = g_data[kw * tile_n + nl];
                        const std::uint32_t gw1 = g_data[(kw + 1u) * tile_n + nl];
                        const std::uint32_t uw0 = u_data[kw * tile_n + nl];
                        const std::uint32_t uw1 = u_data[(kw + 1u) * tile_n + nl];
                        const std::size_t k_idx = ch * 16u + nl;
                        const float a_val = (k_idx < inputs) ? static_cast<float>(a[k_idx]) : 0.0f;
                        #pragma unroll
                        for (unsigned p = 0; p < 8; ++p) {
                            const float a0 = sycl::select_from_group(sg, a_val, p);
                            gg += a0 * static_cast<float>(static_cast<int>(gw0 << (28u - p * 4u)) >> 28);
                            gu += a0 * static_cast<float>(static_cast<int>(uw0 << (28u - p * 4u)) >> 28);
                        }
                        #pragma unroll
                        for (unsigned p = 0; p < 8; ++p) {
                            const float a1 = sycl::select_from_group(sg, a_val, 8u + p);
                            gg += a1 * static_cast<float>(static_cast<int>(gw1 << (28u - p * 4u)) >> 28);
                            gu += a1 * static_cast<float>(static_cast<int>(uw1 << (28u - p * 4u)) >> 28);
                        }
                    }
                } else {
                    const std::size_t k_chunks = k_words / 4u; // each chunk = 16 K elements
                    const std::size_t slice = (k_chunks + KS - 1u) / KS;
                    const std::size_t ch_begin = ks * slice;
                    const std::size_t ch_end = sycl::min(ch_begin + slice, k_chunks);
                    for (std::size_t ch = ch_begin; ch < ch_end; ++ch) {
                        const std::size_t kw = ch * 4u;
                        const std::size_t k_idx = ch * 16u + nl;
                        const float a_val = (k_idx < inputs) ? static_cast<float>(a[k_idx]) : 0.0f;
                        #pragma unroll
                        for (unsigned w = 0; w < 4; ++w) {
                            const std::uint32_t gw = g_data[(kw + w) * tile_n + nl];
                            const std::uint32_t uw = u_data[(kw + w) * tile_n + nl];
                            #pragma unroll
                            for (unsigned p = 0; p < 4; ++p) {
                                const float av = sycl::select_from_group(sg, a_val, w * 4u + p);
                                gg += av * static_cast<float>(static_cast<std::int8_t>((gw >> (p * 8u)) & 0xFFu));
                                gu += av * static_cast<float>(static_cast<std::int8_t>((uw >> (p * 8u)) & 0xFFu));
                            }
                        }
                    }
                }

                slm[ks][nl] = gg * ws_g;
                slm[ks][tile_n + nl] = gu * ws_u;
                sycl::group_barrier(item.get_group());

                if (ks == 0) {
                    const std::size_t out_col = nt * tile_n + nl;
                    if (out_col < intermediate) {
                        float sg_sum = 0.0f, su_sum = 0.0f;
                        #pragma unroll
                        for (std::size_t s = 0; s < KS; ++s) {
                            sg_sum += slm[s][nl];
                            su_sum += slm[s][tile_n + nl];
                        }
                        const float silu = sg_sum / (1.0f + sycl::exp(-sg_sum));
                        float prod = silu * su_sum;
                        if (!sycl::isfinite(prod)) prod = 0.0f;
                        mid_bf_slots[job.output_slot * intermediate + out_col] = Activation(prod);
                    }
                }
            });
    });
}

template <unsigned B>
sycl::event submit_multiply_indirect_pc_xve_gemv_dev(
    sycl::queue& queue, std::size_t outputs, std::size_t inputs,
    const XveDownJob* jobs_dev, std::size_t job_count,
    const Activation* mid_bf_slots,
    const std::vector<sycl::event>& deps) {
    static_assert(B == 4 || B == 8);
    constexpr std::size_t per_word = 32u / B;
    const std::size_t tiles = blocks(outputs, tile_n);
    const std::size_t k_pad = blocks(inputs, 32) * 32;
    const std::size_t k_words = k_pad / per_word;
    const std::size_t tile_words = (1u + k_words) * tile_n;
    // Zero-SLM, zero-barrier contiguous K streaming: 8 tiles/WG -> 1024 subgroups for 8 experts x 128 tiles.
    constexpr std::size_t tiles_per_wg = 8u;
    const std::size_t tile_wgs = blocks(tiles, tiles_per_wg);

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<2>({job_count, tile_wgs * tiles_per_wg * tile_n}, {1, tiles_per_wg * tile_n}),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t ji = item.get_global_id(0);
                const std::size_t g1 = item.get_global_id(1);
                const std::size_t nt = g1 / tile_n;
                if (nt >= tiles) return;
                const std::size_t nl = g1 % tile_n;
                auto sg = item.get_sub_group();

                const auto job = jobs_dev[ji];
                if (!job.down_weights || !job.output) return;
                const Activation* a = mid_bf_slots + job.input_slot * inputs;

                const std::uint32_t* w_tile = job.down_weights + nt * tile_words;
                const float ws = *reinterpret_cast<const float*>(w_tile + nl);
                const std::uint32_t* w_data = w_tile + tile_n;

                float gd = 0.0f;
                if constexpr (B == 4) {
                    const std::size_t k_chunks = k_words / 2u;
                    for (std::size_t ch = 0; ch < k_chunks; ++ch) {
                        const std::size_t kw = ch * 2u;
                        const std::uint32_t w0 = w_data[kw * tile_n + nl];
                        const std::uint32_t w1 = w_data[(kw + 1u) * tile_n + nl];
                        const std::size_t k_idx = ch * 16u + nl;
                        const float a_val = (k_idx < inputs) ? static_cast<float>(a[k_idx]) : 0.0f;
                        #pragma unroll
                        for (unsigned p = 0; p < 8; ++p) {
                            gd += sycl::select_from_group(sg, a_val, p) *
                                  static_cast<float>(static_cast<int>(w0 << (28u - p * 4u)) >> 28);
                        }
                        #pragma unroll
                        for (unsigned p = 0; p < 8; ++p) {
                            gd += sycl::select_from_group(sg, a_val, 8u + p) *
                                  static_cast<float>(static_cast<int>(w1 << (28u - p * 4u)) >> 28);
                        }
                    }
                } else {
                    const std::size_t k_chunks = k_words / 4u;
                    for (std::size_t ch = 0; ch < k_chunks; ++ch) {
                        const std::size_t kw = ch * 4u;
                        const std::size_t k_idx = ch * 16u + nl;
                        const float a_val = (k_idx < inputs) ? static_cast<float>(a[k_idx]) : 0.0f;
                        #pragma unroll
                        for (unsigned w = 0; w < 4; ++w) {
                            const std::uint32_t ww = w_data[(kw + w) * tile_n + nl];
                            #pragma unroll
                            for (unsigned p = 0; p < 4; ++p) {
                                gd += sycl::select_from_group(sg, a_val, w * 4u + p) *
                                      static_cast<float>(static_cast<std::int8_t>((ww >> (p * 8u)) & 0xFFu));
                            }
                        }
                    }
                }

                const std::size_t out_row = nt * tile_n + nl;
                if (out_row < outputs) {
                    job.output[out_row] = gd * ws;
                }
            });
    });
}

} // namespace

sycl::event fwht_bf16(sycl::queue& queue, std::size_t rows, std::size_t width,
                      const Activation* src, Activation* dst,
                      const std::vector<sycl::event>& deps) {
    if (!src || !dst) throw std::invalid_argument("invalid fwht_bf16 pointers");
    return submit_fwht_kernel<0>(queue, rows, width, src, dst, nullptr, nullptr, nullptr, nullptr, deps);
}

sycl::event fwht_quantize_per_token(sycl::queue& queue, std::size_t rows, std::size_t width,
                                    const Activation* src, std::int8_t* out_q, float* out_scale,
                                    const std::vector<sycl::event>& deps) {
    if (!src || !out_q || !out_scale) throw std::invalid_argument("invalid fwht_quantize_per_token pointers");
    return submit_fwht_kernel<1>(queue, rows, width, src, nullptr, nullptr, nullptr, out_q, out_scale, deps);
}

sycl::event swiglu_fwht_quantize_per_token(sycl::queue& queue, std::size_t rows, std::size_t width,
                                           const float* gate, const float* up,
                                           std::int8_t* out_q, float* out_scale,
                                           const std::vector<sycl::event>& deps) {
    if (!gate || !up || !out_q || !out_scale) throw std::invalid_argument("invalid swiglu_fwht_quantize_per_token pointers");
    return submit_fwht_kernel<2>(queue, rows, width, nullptr, nullptr, gate, up, out_q, out_scale, deps);
}

sycl::event multiply_per_channel_dpas(sycl::queue& queue, Bits bits, std::size_t rows,
                                      std::size_t outputs, std::size_t inputs,
                                      const std::int8_t* a_q, const float* a_scale,
                                      const std::uint32_t* weights, float* c,
                                      const std::vector<sycl::event>& deps,
                                      int i2_mode) {
    if (!rows || !outputs || !inputs || !a_q || !a_scale || !weights || !c) {
        throw std::invalid_argument("invalid multiply_per_channel_dpas arguments");
    }
    if (bits == Bits::i2) {
        if (i2_mode == 2) return dispatch_per_channel_dpas<2, false, false, 2>(queue, 1, rows, outputs, inputs, a_q, a_scale, weights, c, nullptr, deps);
        if (i2_mode == 1) return dispatch_per_channel_dpas<2, false, false, 1>(queue, 1, rows, outputs, inputs, a_q, a_scale, weights, c, nullptr, deps);
        return dispatch_per_channel_dpas<2, false, false, 0>(queue, 1, rows, outputs, inputs, a_q, a_scale, weights, c, nullptr, deps);
    }
    if (bits == Bits::i4) {
        return dispatch_per_channel_dpas<4, false>(queue, 1, rows, outputs, inputs, a_q, a_scale, weights, c, nullptr, deps);
    }
    if (bits == Bits::i8) {
        return dispatch_per_channel_dpas<8, false>(queue, 1, rows, outputs, inputs, a_q, a_scale, weights, c, nullptr, deps);
    }
    throw std::invalid_argument("multiply_per_channel_dpas supports i2, i4, and i8 only");
}

sycl::event multiply_indirect_per_channel_dpas_dev(
    sycl::queue& queue, Bits bits, std::size_t max_rows, std::size_t outputs, std::size_t inputs,
    const PcDpasJob* jobs_dev, std::size_t job_count,
    const std::int8_t* a_q, const float* a_scale,
    const std::vector<sycl::event>& deps,
    bool bf16_out, int i2_mode) {
    if (!job_count || !max_rows || !outputs || !inputs || !jobs_dev || !a_q || !a_scale) {
        throw std::invalid_argument("invalid multiply_indirect_per_channel_dpas_dev arguments");
    }
    if (bits == Bits::i2) {
        if (i2_mode == 2) {
            return bf16_out
                ? dispatch_per_channel_dpas<2, true, true, 2>(queue, job_count, max_rows, outputs, inputs, a_q, a_scale, nullptr, nullptr, jobs_dev, deps)
                : dispatch_per_channel_dpas<2, true, false, 2>(queue, job_count, max_rows, outputs, inputs, a_q, a_scale, nullptr, nullptr, jobs_dev, deps);
        }
        if (i2_mode == 1) {
            return bf16_out
                ? dispatch_per_channel_dpas<2, true, true, 1>(queue, job_count, max_rows, outputs, inputs, a_q, a_scale, nullptr, nullptr, jobs_dev, deps)
                : dispatch_per_channel_dpas<2, true, false, 1>(queue, job_count, max_rows, outputs, inputs, a_q, a_scale, nullptr, nullptr, jobs_dev, deps);
        }
        return bf16_out
            ? dispatch_per_channel_dpas<2, true, true, 0>(queue, job_count, max_rows, outputs, inputs, a_q, a_scale, nullptr, nullptr, jobs_dev, deps)
            : dispatch_per_channel_dpas<2, true, false, 0>(queue, job_count, max_rows, outputs, inputs, a_q, a_scale, nullptr, nullptr, jobs_dev, deps);
    }
    if (bits == Bits::i4) {
        return bf16_out
            ? dispatch_per_channel_dpas<4, true, true>(queue, job_count, max_rows, outputs, inputs, a_q, a_scale, nullptr, nullptr, jobs_dev, deps)
            : dispatch_per_channel_dpas<4, true, false>(queue, job_count, max_rows, outputs, inputs, a_q, a_scale, nullptr, nullptr, jobs_dev, deps);
    }
    if (bits == Bits::i8) {
        return bf16_out
            ? dispatch_per_channel_dpas<8, true, true>(queue, job_count, max_rows, outputs, inputs, a_q, a_scale, nullptr, nullptr, jobs_dev, deps)
            : dispatch_per_channel_dpas<8, true, false>(queue, job_count, max_rows, outputs, inputs, a_q, a_scale, nullptr, nullptr, jobs_dev, deps);
    }
    throw std::invalid_argument("multiply_indirect_per_channel_dpas_dev supports i2, i4, and i8 only");
}

sycl::event fused_swiglu_pc_xve_gemv_dev(
    sycl::queue& queue, Bits bits, std::size_t rows, std::size_t intermediate,
    std::size_t inputs, const XveSwigluJob* jobs_dev, std::size_t job_count,
    const Activation* a_slots, Activation* mid_bf_slots,
    const std::vector<sycl::event>& deps) {
    if (!rows || !job_count || !intermediate || !inputs || !jobs_dev || !a_slots || !mid_bf_slots) {
        throw std::invalid_argument("invalid fused_swiglu_pc_xve_gemv_dev arguments");
    }
    if (bits == Bits::i4) return submit_fused_swiglu_pc_xve_gemv_dev<4>(queue, intermediate, inputs, jobs_dev, job_count, a_slots, mid_bf_slots, deps);
    if (bits == Bits::i8) return submit_fused_swiglu_pc_xve_gemv_dev<8>(queue, intermediate, inputs, jobs_dev, job_count, a_slots, mid_bf_slots, deps);
    throw std::invalid_argument("fused_swiglu_pc_xve_gemv_dev supports i4 and i8 only");
}

sycl::event multiply_indirect_pc_xve_gemv_dev(
    sycl::queue& queue, Bits bits, std::size_t rows, std::size_t outputs,
    std::size_t inputs, const XveDownJob* jobs_dev, std::size_t job_count,
    const Activation* mid_bf_slots, const std::vector<sycl::event>& deps) {
    if (!rows || !job_count || !outputs || !inputs || !jobs_dev || !mid_bf_slots) {
        throw std::invalid_argument("invalid multiply_indirect_pc_xve_gemv_dev arguments");
    }
    if (bits == Bits::i4) return submit_multiply_indirect_pc_xve_gemv_dev<4>(queue, outputs, inputs, jobs_dev, job_count, mid_bf_slots, deps);
    if (bits == Bits::i8) return submit_multiply_indirect_pc_xve_gemv_dev<8>(queue, outputs, inputs, jobs_dev, job_count, mid_bf_slots, deps);
    throw std::invalid_argument("multiply_indirect_pc_xve_gemv_dev supports i4 and i8 only");
}

sycl::event fwht_quantize_per_token_f32(sycl::queue& queue, std::size_t rows, std::size_t width,
                                        const float* src_f32, std::int8_t* out_q, float* out_scale,
                                        const std::vector<sycl::event>& deps) {
    if (!src_f32 || !out_q || !out_scale) throw std::invalid_argument("invalid fwht_quantize_per_token_f32 pointers");
    return submit_fwht_kernel<3>(queue, rows, width, nullptr, nullptr, src_f32, nullptr, out_q, out_scale, deps);
}

namespace {

// Fused Gate + Up + SwiGLU Per-Channel XMX INT32 DPAS (Prefill).
// Shares A loads across both Gate and Up weights, eliminating half of A traffic and pc_gate/pc_up VRAM traffic.
template <unsigned B, int M_DPAS, int MR, bool OutBF16 = false, int I2Mode = 0>
sycl::event submit_fused_swiglu_pc_dpas(
    sycl::queue& queue, std::size_t job_count, std::size_t max_rows,
    std::size_t intermediate, std::size_t inputs,
    const PcSwigluDpasJob* jobs_dev,
    const std::int8_t* a_q, const float* a_scale,
    const std::vector<sycl::event>& deps) {
    static_assert(B == 2 || B == 4 || B == 8);
    static_assert(MR == 1 || (MR == 2 && M_DPAS == 8));
    constexpr int k_tile = 32;
    constexpr int a_words = k_tile / 4; // 8
    constexpr int values_per_word = 32 / B;
    constexpr int b_words = (k_tile / values_per_word) * tile_n; // i2: 32, i4: 64, i8: 128
    constexpr int m_block = MR * M_DPAS;
    using Precision = es::xmx::dpas_argument_type;
    constexpr bool is_vq4d = (B == 2 && I2Mode == 2);
    constexpr auto precision = (B == 2) ? (is_vq4d ? Precision::s8 : Precision::s2)
                             : (B == 4) ? Precision::s4 : Precision::s8;

    const std::size_t k_pad = blocks(inputs, 32) * 32;
    const std::size_t k_steps = k_pad / k_tile;
    const std::size_t tile_words = tile_n * (1 + k_pad / values_per_word);
    const std::size_t n_tiles = blocks(intermediate, tile_n);
    const std::size_t m_blocks = blocks(max_rows, m_block);
    const std::size_t wg_n = (n_tiles >= 4 && n_tiles % 4 == 0) ? 4 :
                             (n_tiles >= 2 && n_tiles % 2 == 0) ? 2 : 1;

    const auto grf256 = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<256>};

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<3>({job_count, m_blocks, n_tiles}, {1, 1, wg_n}), grf256,
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
                if constexpr (is_vq4d) {
                    es::slm_init<1024u>();
                    const std::uint32_t tid = static_cast<std::uint32_t>(item.get_local_id(2));
                    const std::uint32_t lsz = static_cast<std::uint32_t>(item.get_local_range(2));
                    for (std::uint32_t base = tid * 16u; base < 256u; base += lsz * 16u) {
                        es::simd<std::uint32_t, 16> chunk;
                        #pragma unroll
                        for (std::uint32_t i = 0; i < 16u; ++i) chunk[i] = k_vq4d_lut[base + i];
                        es::slm_block_store<std::uint32_t, 16>(base * 4u, chunk);
                    }
                    es::barrier();
                }
                const std::size_t ji = item.get_group(0);
                const std::size_t row = item.get_group(1) * m_block;
                const auto job = jobs_dev[ji];
                if (!job.gate_weights || !job.up_weights || !job.output || row >= job.rows) return;
                const std::size_t nt = item.get_global_id(2);
                if (nt >= n_tiles) return;
                const bool has_hi = (MR == 2) && (row + M_DPAS < job.rows);

                const std::uint32_t* bg_data = job.gate_weights + nt * tile_words + tile_n;
                const std::uint32_t* bu_data = job.up_weights + nt * tile_words + tile_n;

                es::simd<std::int32_t, MR * M_DPAS * tile_n> acc_g(0);
                es::simd<std::int32_t, MR * M_DPAS * tile_n> acc_u(0);
                es::simd<std::int32_t, MR * M_DPAS> sum_a(0);

                for (std::size_t ks = 0; ks < k_steps; ++ks) {
                    const std::size_t col_k = ks * k_tile;
                    es::simd<std::uint32_t, MR * M_DPAS * a_words> ax(0u);
                    #pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        if (m == 0 || has_hi) {
                            const std::size_t rb = row + m * M_DPAS;
                            #pragma unroll
                            for (int r = 0; r < M_DPAS; ++r) {
                                if (rb + r < job.rows) {
                                    const auto* src = reinterpret_cast<const std::uint32_t*>(
                                        a_q + (job.row_offset + rb + r) * inputs + col_k);
                                    auto av = es::block_load<std::uint32_t, a_words>(src);
                                    ax.template select<a_words, 1>((m * M_DPAS + r) * a_words) = av;
                                    if constexpr (B == 2 && I2Mode == 1) {
                                        sum_a[m * M_DPAS + r] = sum_a[m * M_DPAS + r] + sum_i8_32(av);
                                    }
                                }
                            }
                        }
                    }
                    auto bwg_raw = load_b_tile<b_words>(bg_data + ks * b_words);
                    auto bwu_raw = load_b_tile<b_words>(bu_data + ks * b_words);
                    if constexpr (is_vq4d) {
                        auto bwg_s8 = unpack_vq4d_to_s8_tile(bwg_raw, 0u);
                        auto bwu_s8 = unpack_vq4d_to_s8_tile(bwu_raw, 0u);
                        #pragma unroll
                        for (int m = 0; m < MR; ++m) {
                            if (m == 0 || has_hi) {
                                auto a_slice = ax.template select<M_DPAS * a_words, 1>(m * M_DPAS * a_words).read();
                                auto cg = acc_g.template select<M_DPAS * tile_n, 1>(m * M_DPAS * tile_n);
                                auto cu = acc_u.template select<M_DPAS * tile_n, 1>(m * M_DPAS * tile_n);
                                cg = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                                   std::uint32_t, std::uint32_t,
                                                   Precision::s8, Precision::s8>(cg.read(), bwg_s8, a_slice);
                                cu = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                                   std::uint32_t, std::uint32_t,
                                                   Precision::s8, Precision::s8>(cu.read(), bwu_s8, a_slice);
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int m = 0; m < MR; ++m) {
                            if (m == 0 || has_hi) {
                                auto a_slice = ax.template select<M_DPAS * a_words, 1>(m * M_DPAS * a_words).read();
                                auto cg = acc_g.template select<M_DPAS * tile_n, 1>(m * M_DPAS * tile_n);
                                auto cu = acc_u.template select<M_DPAS * tile_n, 1>(m * M_DPAS * tile_n);
                                cg = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                                   std::uint32_t, std::uint32_t,
                                                   precision, Precision::s8>(cg.read(), bwg_raw, a_slice);
                                cu = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                                   std::uint32_t, std::uint32_t,
                                                   precision, Precision::s8>(cu.read(), bwu_raw, a_slice);
                            }
                        }
                    }
                }

                auto ws_g = es::block_load<float, tile_n>(
                    reinterpret_cast<const float*>(job.gate_weights + nt * tile_words));
                auto ws_u = es::block_load<float, tile_n>(
                    reinterpret_cast<const float*>(job.up_weights + nt * tile_words));
                const std::size_t col = nt * tile_n;
                const std::size_t rem = intermediate - col;
                const bool c_aligned = (reinterpret_cast<std::uintptr_t>(job.output) % 16 == 0) && (intermediate % 4 == 0);
                const bool full_tile = c_aligned && (rem >= tile_n);
                es::simd<std::uint32_t, tile_n> lanes(0, 1);
                es::simd_mask<tile_n> valid = lanes < static_cast<std::uint32_t>(rem > tile_n ? tile_n : rem);

                #pragma unroll
                for (int m = 0; m < MR; ++m) {
                    if (m == 1 && !has_hi) break;
                    const std::size_t rb = row + m * M_DPAS;
                    #pragma unroll
                    for (int r = 0; r < M_DPAS; ++r) {
                        if (rb + r >= job.rows) break;
                        const float sc_a = a_scale[job.row_offset + rb + r];
                        const int idx = (m * M_DPAS + r) * tile_n;
                        es::simd<std::int32_t, tile_n> ivg = acc_g.template select<tile_n, 1>(idx).read();
                        es::simd<std::int32_t, tile_n> ivu = acc_u.template select<tile_n, 1>(idx).read();
                        if constexpr (B == 2 && I2Mode == 1) {
                            const std::int32_t sa = static_cast<std::int32_t>(sum_a[m * M_DPAS + r]);
                            ivg = ivg * 2 + sa;
                            ivu = ivu * 2 + sa;
                        }
                        es::simd<float, tile_n> vg = ivg;
                        es::simd<float, tile_n> vu = ivu;
                        vg *= ws_g * sc_a;
                        vu *= ws_u * sc_a;
                        es::simd<float, tile_n> silu = vg / (1.0f + es::exp(-vg));
                        es::simd<float, tile_n> prod = silu * vu;
                        if constexpr (OutBF16) {
                            auto* dst_bf = reinterpret_cast<Activation*>(job.output) + (rb + r) * intermediate + col;
                            es::simd<Activation, tile_n> prod_bf = prod;
                            es::block_store<Activation, tile_n>(dst_bf, prod_bf);
                        } else {
                            float* dst = job.output + (rb + r) * intermediate + col;
                            if (full_tile) {
                                es::block_store<float, tile_n>(dst, prod);
                            } else {
                                es::scatter<float, tile_n>(dst, lanes * sizeof(float), prod, valid);
                            }
                        }
                    }
                }
            });
    });
}

// High-throughput SLM double-buffered Fused Gate + Up + SwiGLU Per-Channel DPAS (for max_rows > 8).
// WG = WG_M x 4 (8 or 16 threads), tile = (WG_M*16) x 64 (MR=2, M_DPAS=8, NR=1 for gate+up pair).
template <unsigned B, int WG_M, bool OutBF16 = false, int I2Mode = 0>
sycl::event submit_fused_swiglu_pc_dpas_slm(
    sycl::queue& queue, std::size_t job_count, std::size_t max_rows,
    std::size_t intermediate, std::size_t inputs,
    const PcSwigluDpasJob* jobs_dev,
    const std::int8_t* a_q, const float* a_scale,
    const std::vector<sycl::event>& deps) {
    static_assert(B == 2 || B == 4 || B == 8);
    static_assert(WG_M == 2 || WG_M == 4);
    constexpr int M_DPAS = 8, MR = 2;
    constexpr int NR = (WG_M == 4) ? 2 : 1;
    constexpr int WG_N = 4;
    constexpr int m_block = MR * M_DPAS;    // 16
    constexpr int wg_rows = WG_M * m_block; // 32 or 64
    constexpr int wg_ntiles = WG_N * NR;    // 4 (64 outputs) or 8 (128 outputs), x2 for gate+up = 8 or 16 B-tiles total
    constexpr int k_tile = 32;
    constexpr int K_UNROLL = (B <= 4) ? 2 : 1; // 2x K-step per barrier for INT2/INT4
    constexpr int a_words = k_tile / 4;        // 8
    constexpr int values_per_word = 32 / B;
    constexpr int b_words = (k_tile / values_per_word) * tile_n; // i2: 32, i4: 64, i8: 128
    constexpr std::uint32_t a_step_bytes = wg_rows * a_words * 4u;        // 1024 B
    constexpr std::uint32_t b_step_bytes = 2u * wg_ntiles * b_words * 4u; // 8 B-tiles: i2=1024B, i4=2048B, i8=4096B
    constexpr std::uint32_t a_slm_bytes = K_UNROLL * a_step_bytes;
    constexpr std::uint32_t b_slm_bytes = K_UNROLL * b_step_bytes;
    constexpr std::uint32_t buf_stride = a_slm_bytes + b_slm_bytes;
    constexpr bool is_vq4d = (B == 2 && I2Mode == 2);
    constexpr std::uint32_t lut_slm_off = 2u * buf_stride;
    constexpr std::uint32_t total_slm = 2u * buf_stride + (is_vq4d ? 1024u : 0u);

    using Precision = es::xmx::dpas_argument_type;
    constexpr auto precision = (B == 2) ? (is_vq4d ? Precision::s8 : Precision::s2)
                             : (B == 4) ? Precision::s4 : Precision::s8;

    const std::size_t k_pad = blocks(inputs, 32) * 32;
    const std::size_t k_steps = k_pad / k_tile;
    const std::size_t k_blks = blocks(k_steps, K_UNROLL);
    const std::size_t tile_words = tile_n * (1 + k_pad / values_per_word);
    const std::size_t n_tiles = blocks(intermediate, tile_n);
    const std::size_t m_wgs = blocks(max_rows, wg_rows);
    const std::size_t n_wgs = blocks(n_tiles, wg_ntiles);

    const auto grf256 = sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<256>};

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<3>({job_count, m_wgs * WG_M, n_wgs * WG_N}, {1, WG_M, WG_N}), grf256,
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
                es::slm_init<total_slm>();
                const std::size_t ji = item.get_group(0);
                const std::size_t tm = item.get_local_id(1);
                const std::size_t tn = item.get_local_id(2);
                const std::size_t tid = tm * WG_N + tn; // 0..7
                const std::size_t row_wg = item.get_group(1) * wg_rows;
                const std::size_t nt_wg = item.get_group(2) * wg_ntiles;
                const std::size_t row = row_wg + tm * m_block;
                const std::size_t nt_base = nt_wg + tn * NR;

                const auto job = jobs_dev[ji];
                if (!job.gate_weights || !job.up_weights || !job.output || row_wg >= job.rows) return;
                if constexpr (is_vq4d) {
                    constexpr std::uint32_t wg_threads = WG_M * WG_N;
                    constexpr std::uint32_t per_t = 256u / wg_threads;
                    es::simd<std::uint32_t, per_t> chunk;
                    #pragma unroll
                    for (std::uint32_t i = 0; i < per_t; ++i) {
                        chunk[i] = k_vq4d_lut[static_cast<std::uint32_t>(tid) * per_t + i];
                    }
                    es::slm_block_store<std::uint32_t, per_t>(
                        lut_slm_off + static_cast<std::uint32_t>(tid) * per_t * 4u, chunk);
                }
                const bool active_row = row < job.rows;
                const bool has_hi = row + M_DPAS < job.rows;

                // tid 0..wg_ntiles-1 load gate B-tiles; tid wg_ntiles..2*wg_ntiles-1 load up B-tiles (all 16 threads active when WG_M=4).
                const bool loads_b = (tid < static_cast<std::size_t>(2 * wg_ntiles));
                const std::size_t b_nt = nt_wg + (tid % static_cast<std::size_t>(wg_ntiles));
                const std::uint32_t* b_src = (tid < static_cast<std::size_t>(wg_ntiles)) ? job.gate_weights : job.up_weights;
                const std::uint32_t* b_tile_data = (loads_b && b_nt < n_tiles) ? (b_src + b_nt * tile_words + tile_n) : nullptr;

                auto load_stage = [&](std::size_t kb, es::simd<std::uint32_t, K_UNROLL * 4 * a_words>& av_out,
                                      es::simd<std::uint32_t, K_UNROLL * b_words>& bv_out) SYCL_ESIMD_FUNCTION {
                    #pragma unroll
                    for (int ku = 0; ku < K_UNROLL; ++ku) {
                        const std::size_t ks = kb * K_UNROLL + ku;
                        const std::size_t col_k = ks * k_tile;
                        #pragma unroll
                        for (int ar = 0; ar < 4; ++ar) {
                            const std::size_t local_r = tid * 4 + ar;
                            const std::size_t global_r = row_wg + local_r;
                            es::simd<std::uint32_t, a_words> av(0u);
                            if (ks < k_steps && global_r < job.rows) {
                                const auto* ptr = reinterpret_cast<const std::uint32_t*>(
                                    a_q + (job.row_offset + global_r) * inputs + col_k);
                                av = es::block_load<std::uint32_t, a_words>(ptr);
                            }
                            av_out.template select<a_words, 1>((ku * 4 + ar) * a_words) = av;
                        }
                        if (b_tile_data && ks < k_steps) {
                            bv_out.template select<b_words, 1>(ku * b_words) =
                                load_b_tile<b_words>(b_tile_data + ks * b_words);
                        } else {
                            bv_out.template select<b_words, 1>(ku * b_words) = 0u;
                        }
                    }
                };
                auto store_stage = [&](std::uint32_t buf_base,
                                       es::simd<std::uint32_t, K_UNROLL * 4 * a_words>& av_in,
                                       es::simd<std::uint32_t, K_UNROLL * b_words>& bv_in) SYCL_ESIMD_FUNCTION {
                    #pragma unroll
                    for (int ku = 0; ku < K_UNROLL; ++ku) {
                        #pragma unroll
                        for (int ar = 0; ar < 4; ++ar) {
                            const std::size_t local_r = tid * 4 + ar;
                            es::slm_block_store<std::uint32_t, a_words>(
                                buf_base + static_cast<std::uint32_t>(ku) * a_step_bytes +
                                static_cast<std::uint32_t>(local_r * a_words * 4u),
                                av_in.template select<a_words, 1>((ku * 4 + ar) * a_words).read());
                        }
                        if (loads_b) {
                            es::simd<std::uint32_t, b_words> btmp =
                                bv_in.template select<b_words, 1>(ku * b_words).read();
                            slm_store_b_tile<b_words>(
                                buf_base + a_slm_bytes + static_cast<std::uint32_t>(ku) * b_step_bytes +
                                static_cast<std::uint32_t>(tid * b_words * 4u),
                                btmp);
                        }
                    }
                };

                es::simd<std::int32_t, MR * NR * M_DPAS * tile_n> acc_g(0);
                es::simd<std::int32_t, MR * NR * M_DPAS * tile_n> acc_u(0);
                es::simd<std::int32_t, MR * M_DPAS> sum_a(0);
                es::simd<std::uint32_t, K_UNROLL * 4 * a_words> av_reg;
                es::simd<std::uint32_t, K_UNROLL * b_words> bv_reg;

                load_stage(0, av_reg, bv_reg);
                store_stage(0u, av_reg, bv_reg);
                es::barrier();

                for (std::size_t kb = 0; kb < k_blks; ++kb) {
                    const std::uint32_t cur_base = static_cast<std::uint32_t>(kb & 1u) * buf_stride;
                    const std::uint32_t next_base = static_cast<std::uint32_t>((kb + 1u) & 1u) * buf_stride;
                    if (kb + 1 < k_blks) {
                        load_stage(kb + 1, av_reg, bv_reg);
                    }
                    if (active_row) {
                        #pragma unroll
                        for (int ku = 0; ku < K_UNROLL; ++ku) {
                            const std::uint32_t a_off = cur_base + static_cast<std::uint32_t>(ku) * a_step_bytes;
                            const std::uint32_t b_off = cur_base + a_slm_bytes + static_cast<std::uint32_t>(ku) * b_step_bytes;
                            auto a_lo = es::slm_block_load<std::uint32_t, M_DPAS * a_words>(
                                a_off + static_cast<std::uint32_t>((tm * m_block) * a_words * 4u));
                            es::simd<std::uint32_t, M_DPAS * a_words> a_hi;
                            if (has_hi) {
                                a_hi = es::slm_block_load<std::uint32_t, M_DPAS * a_words>(
                                    a_off + static_cast<std::uint32_t>((tm * m_block + M_DPAS) * a_words * 4u));
                            }
                            if constexpr (B == 2 && I2Mode == 1) {
                                #pragma unroll
                                for (int r = 0; r < M_DPAS; ++r) {
                                    sum_a[r] = sum_a[r] + sum_i8_32(a_lo.template select<a_words, 1>(r * a_words).read());
                                }
                                if (has_hi) {
                                    #pragma unroll
                                    for (int r = 0; r < M_DPAS; ++r) {
                                        sum_a[M_DPAS + r] = sum_a[M_DPAS + r] + sum_i8_32(a_hi.template select<a_words, 1>(r * a_words).read());
                                    }
                                }
                            }
                            #pragma unroll
                            for (int n = 0; n < NR; ++n) {
                                const std::size_t nt = nt_base + n;
                                if (nt < n_tiles) {
                                    auto bwg_raw = slm_load_b_tile<b_words>(
                                        b_off + static_cast<std::uint32_t>((tn * NR + n) * b_words * 4u));
                                    auto bwu_raw = slm_load_b_tile<b_words>(
                                        b_off + static_cast<std::uint32_t>((wg_ntiles + tn * NR + n) * b_words * 4u));
                                    auto cg0 = acc_g.template select<M_DPAS * tile_n, 1>(n * M_DPAS * tile_n);
                                    auto cu0 = acc_u.template select<M_DPAS * tile_n, 1>(n * M_DPAS * tile_n);
                                    if constexpr (is_vq4d) {
                                        auto bwg_s8 = unpack_vq4d_to_s8_tile(bwg_raw, lut_slm_off);
                                        auto bwu_s8 = unpack_vq4d_to_s8_tile(bwu_raw, lut_slm_off);
                                        cg0 = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                                            std::uint32_t, std::uint32_t,
                                                            Precision::s8, Precision::s8>(cg0.read(), bwg_s8, a_lo);
                                        cu0 = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                                            std::uint32_t, std::uint32_t,
                                                            Precision::s8, Precision::s8>(cu0.read(), bwu_s8, a_lo);
                                        if (has_hi) {
                                            auto cg1 = acc_g.template select<M_DPAS * tile_n, 1>((NR + n) * M_DPAS * tile_n);
                                            auto cu1 = acc_u.template select<M_DPAS * tile_n, 1>((NR + n) * M_DPAS * tile_n);
                                            cg1 = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                                                std::uint32_t, std::uint32_t,
                                                                Precision::s8, Precision::s8>(cg1.read(), bwg_s8, a_hi);
                                            cu1 = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                                                std::uint32_t, std::uint32_t,
                                                                Precision::s8, Precision::s8>(cu1.read(), bwu_s8, a_hi);
                                        }
                                    } else {
                                        cg0 = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                                            std::uint32_t, std::uint32_t,
                                                            precision, Precision::s8>(cg0.read(), bwg_raw, a_lo);
                                        cu0 = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                                            std::uint32_t, std::uint32_t,
                                                            precision, Precision::s8>(cu0.read(), bwu_raw, a_lo);
                                        if (has_hi) {
                                            auto cg1 = acc_g.template select<M_DPAS * tile_n, 1>((NR + n) * M_DPAS * tile_n);
                                            auto cu1 = acc_u.template select<M_DPAS * tile_n, 1>((NR + n) * M_DPAS * tile_n);
                                            cg1 = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                                                std::uint32_t, std::uint32_t,
                                                                precision, Precision::s8>(cg1.read(), bwg_raw, a_hi);
                                            cu1 = es::xmx::dpas<8, M_DPAS, std::int32_t, std::int32_t,
                                                                std::uint32_t, std::uint32_t,
                                                                precision, Precision::s8>(cu1.read(), bwu_raw, a_hi);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (kb + 1 < k_blks) {
                        store_stage(next_base, av_reg, bv_reg);
                        es::barrier();
                    }
                }

                if (!active_row) return;
                const bool c_aligned = (reinterpret_cast<std::uintptr_t>(job.output) % 16 == 0) && (intermediate % 4 == 0);
                es::simd<std::uint32_t, tile_n> lanes(0, 1);
                #pragma unroll
                for (int n = 0; n < NR; ++n) {
                    const std::size_t nt = nt_base + n;
                    if (nt >= n_tiles) break;
                    auto ws_g = es::block_load<float, tile_n>(
                        reinterpret_cast<const float*>(job.gate_weights + nt * tile_words));
                    auto ws_u = es::block_load<float, tile_n>(
                        reinterpret_cast<const float*>(job.up_weights + nt * tile_words));
                    const std::size_t col = nt * tile_n;
                    const std::size_t rem = intermediate - col;
                    const bool full_tile = c_aligned && (rem >= tile_n);
                    es::simd_mask<tile_n> valid = lanes < static_cast<std::uint32_t>(rem > tile_n ? tile_n : rem);

                    #pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        if (m == 1 && !has_hi) break;
                        const std::size_t rb = row + m * M_DPAS;
                        #pragma unroll
                        for (int r = 0; r < M_DPAS; ++r) {
                            if (rb + r >= job.rows) break;
                            const float sc_a = a_scale[job.row_offset + rb + r];
                            const int idx = ((m * NR + n) * M_DPAS + r) * tile_n;
                            es::simd<std::int32_t, tile_n> ivg = acc_g.template select<tile_n, 1>(idx).read();
                            es::simd<std::int32_t, tile_n> ivu = acc_u.template select<tile_n, 1>(idx).read();
                            if constexpr (B == 2 && I2Mode == 1) {
                                const std::int32_t sa = static_cast<std::int32_t>(sum_a[m * M_DPAS + r]);
                                ivg = ivg * 2 + sa;
                                ivu = ivu * 2 + sa;
                            }
                            es::simd<float, tile_n> vg = ivg;
                            es::simd<float, tile_n> vu = ivu;
                            vg *= ws_g * sc_a;
                            vu *= ws_u * sc_a;
                            es::simd<float, tile_n> silu = vg / (1.0f + es::exp(-vg));
                            es::simd<float, tile_n> prod = silu * vu;
                            if constexpr (OutBF16) {
                                auto* dst_bf = reinterpret_cast<Activation*>(job.output) + (rb + r) * intermediate + col;
                                es::simd<Activation, tile_n> prod_bf = prod;
                                es::block_store<Activation, tile_n>(dst_bf, prod_bf);
                            } else {
                                float* dst = job.output + (rb + r) * intermediate + col;
                                if (full_tile) {
                                    es::block_store<float, tile_n>(dst, prod);
                                } else {
                                    es::scatter<float, tile_n>(dst, lanes * sizeof(float), prod, valid);
                                }
                            }
                        }
                    }
                }
            });
    });
}

template <unsigned B, bool OutBF16 = false, int I2Mode = 0>
sycl::event dispatch_fused_swiglu_pc_dpas(
    sycl::queue& queue, std::size_t job_count, std::size_t max_rows,
    std::size_t intermediate, std::size_t inputs,
    const PcSwigluDpasJob* jobs_dev,
    const std::int8_t* a_q, const float* a_scale,
    const std::vector<sycl::event>& deps) {
    if (max_rows > 32) {
        return submit_fused_swiglu_pc_dpas_slm<B, 4, OutBF16, I2Mode>(
            queue, job_count, max_rows, intermediate, inputs, jobs_dev, a_q, a_scale, deps);
    }
    if (max_rows > 8) {
        return submit_fused_swiglu_pc_dpas_slm<B, 2, OutBF16, I2Mode>(
            queue, job_count, max_rows, intermediate, inputs, jobs_dev, a_q, a_scale, deps);
    }
    if (max_rows == 1) {
        return submit_fused_swiglu_pc_dpas<B, 1, 1, OutBF16, I2Mode>(
            queue, job_count, max_rows, intermediate, inputs, jobs_dev, a_q, a_scale, deps);
    }
    if (max_rows <= 4) {
        return submit_fused_swiglu_pc_dpas<B, 4, 1, OutBF16, I2Mode>(
            queue, job_count, max_rows, intermediate, inputs, jobs_dev, a_q, a_scale, deps);
    }
    return submit_fused_swiglu_pc_dpas<B, 8, 1, OutBF16, I2Mode>(
        queue, job_count, max_rows, intermediate, inputs, jobs_dev, a_q, a_scale, deps);
}

} // namespace

sycl::event fused_swiglu_indirect_pc_dpas_dev(
    sycl::queue& queue, Bits bits, std::size_t max_rows, std::size_t intermediate, std::size_t inputs,
    const PcSwigluDpasJob* jobs_dev, std::size_t job_count,
    const std::int8_t* a_q, const float* a_scale,
    const std::vector<sycl::event>& deps,
    bool bf16_out, int i2_mode) {
    if (!job_count || !max_rows || !intermediate || !inputs || !jobs_dev || !a_q || !a_scale) {
        throw std::invalid_argument("invalid fused_swiglu_indirect_pc_dpas_dev arguments");
    }
    if (bits == Bits::i2) {
        if (i2_mode == 2) {
            return bf16_out
                ? dispatch_fused_swiglu_pc_dpas<2, true, 2>(queue, job_count, max_rows, intermediate, inputs, jobs_dev, a_q, a_scale, deps)
                : dispatch_fused_swiglu_pc_dpas<2, false, 2>(queue, job_count, max_rows, intermediate, inputs, jobs_dev, a_q, a_scale, deps);
        }
        if (i2_mode == 1) {
            return bf16_out
                ? dispatch_fused_swiglu_pc_dpas<2, true, 1>(queue, job_count, max_rows, intermediate, inputs, jobs_dev, a_q, a_scale, deps)
                : dispatch_fused_swiglu_pc_dpas<2, false, 1>(queue, job_count, max_rows, intermediate, inputs, jobs_dev, a_q, a_scale, deps);
        }
        return bf16_out
            ? dispatch_fused_swiglu_pc_dpas<2, true, 0>(queue, job_count, max_rows, intermediate, inputs, jobs_dev, a_q, a_scale, deps)
            : dispatch_fused_swiglu_pc_dpas<2, false, 0>(queue, job_count, max_rows, intermediate, inputs, jobs_dev, a_q, a_scale, deps);
    }
    if (bits == Bits::i4) {
        return bf16_out
            ? dispatch_fused_swiglu_pc_dpas<4, true>(queue, job_count, max_rows, intermediate, inputs, jobs_dev, a_q, a_scale, deps)
            : dispatch_fused_swiglu_pc_dpas<4, false>(queue, job_count, max_rows, intermediate, inputs, jobs_dev, a_q, a_scale, deps);
    }
    if (bits == Bits::i8) {
        return bf16_out
            ? dispatch_fused_swiglu_pc_dpas<8, true>(queue, job_count, max_rows, intermediate, inputs, jobs_dev, a_q, a_scale, deps)
            : dispatch_fused_swiglu_pc_dpas<8, false>(queue, job_count, max_rows, intermediate, inputs, jobs_dev, a_q, a_scale, deps);
    }
    throw std::invalid_argument("fused_swiglu_indirect_pc_dpas_dev supports i2, i4, and i8 only");
}

sycl::event fused_swiglu_pc_xve_mixed_dev(
    sycl::queue& queue, std::size_t intermediate, std::size_t inputs,
    const XveMixedSwigluJob* jobs_dev, std::size_t job_count,
    const Activation* a_slots, Activation* mid_bf_slots,
    const std::vector<sycl::event>& deps) {
    if (!job_count || !intermediate || !inputs || !jobs_dev || !a_slots || !mid_bf_slots) {
        throw std::invalid_argument("invalid fused_swiglu_pc_xve_mixed_dev arguments");
    }
    constexpr std::size_t KS = 8;
    const std::size_t tiles = blocks(intermediate, tile_n);
    const std::size_t k_pad = blocks(inputs, 32) * 32;
    const std::size_t k_words4 = k_pad / 8u;
    const std::size_t k_words8 = k_pad / 4u;
    const std::size_t tile_words4 = (1u + k_words4) * tile_n;
    const std::size_t tile_words8 = (1u + k_words8) * tile_n;

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        sycl::local_accessor<float, 2> slm(sycl::range<2>(KS, 2 * tile_n), handler);
        handler.parallel_for(
            sycl::nd_range<3>({job_count, tiles, KS * tile_n}, {1, 1, KS * tile_n}),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t ji = item.get_global_id(0);
                const std::size_t nt = item.get_global_id(1);
                const std::size_t lid = item.get_local_id(2);
                const std::size_t ks = lid / tile_n;
                const std::size_t nl = lid % tile_n;
                auto sg = item.get_sub_group();

                const auto job = jobs_dev[ji];
                if (!job.gate_weights || !job.up_weights) return;
                const Activation* a = a_slots + job.input_slot * inputs;

                float gg = 0.0f, gu = 0.0f;
                float ws_g = 0.0f, ws_u = 0.0f;
                if (job.bits == 4) {
                    const std::uint32_t* g_tile = job.gate_weights + nt * tile_words4;
                    const std::uint32_t* u_tile = job.up_weights + nt * tile_words4;
                    ws_g = *reinterpret_cast<const float*>(g_tile + nl);
                    ws_u = *reinterpret_cast<const float*>(u_tile + nl);
                    const std::uint32_t* g_data = g_tile + tile_n;
                    const std::uint32_t* u_data = u_tile + tile_n;
                    const std::size_t k_chunks = k_words4 / 2u;
                    for (std::size_t ch = ks; ch < k_chunks; ch += KS) {
                        const std::size_t kw = ch * 2u;
                        const std::uint32_t gw0 = g_data[kw * tile_n + nl];
                        const std::uint32_t gw1 = g_data[(kw + 1u) * tile_n + nl];
                        const std::uint32_t uw0 = u_data[kw * tile_n + nl];
                        const std::uint32_t uw1 = u_data[(kw + 1u) * tile_n + nl];
                        const std::size_t k_idx = ch * 16u + nl;
                        const float a_val = (k_idx < inputs) ? static_cast<float>(a[k_idx]) : 0.0f;
                        #pragma unroll
                        for (unsigned p = 0; p < 8; ++p) {
                            const float a0 = sycl::select_from_group(sg, a_val, p);
                            gg += a0 * static_cast<float>(static_cast<int>(gw0 << (28u - p * 4u)) >> 28);
                            gu += a0 * static_cast<float>(static_cast<int>(uw0 << (28u - p * 4u)) >> 28);
                        }
                        #pragma unroll
                        for (unsigned p = 0; p < 8; ++p) {
                            const float a1 = sycl::select_from_group(sg, a_val, 8u + p);
                            gg += a1 * static_cast<float>(static_cast<int>(gw1 << (28u - p * 4u)) >> 28);
                            gu += a1 * static_cast<float>(static_cast<int>(uw1 << (28u - p * 4u)) >> 28);
                        }
                    }
                } else {
                    const std::uint32_t* g_tile = job.gate_weights + nt * tile_words8;
                    const std::uint32_t* u_tile = job.up_weights + nt * tile_words8;
                    ws_g = *reinterpret_cast<const float*>(g_tile + nl);
                    ws_u = *reinterpret_cast<const float*>(u_tile + nl);
                    const std::uint32_t* g_data = g_tile + tile_n;
                    const std::uint32_t* u_data = u_tile + tile_n;
                    const std::size_t k_chunks = k_words8 / 4u;
                    for (std::size_t ch = ks; ch < k_chunks; ch += KS) {
                        const std::size_t kw = ch * 4u;
                        const std::size_t k_idx = ch * 16u + nl;
                        const float a_val = (k_idx < inputs) ? static_cast<float>(a[k_idx]) : 0.0f;
                        #pragma unroll
                        for (unsigned w = 0; w < 4; ++w) {
                            const std::uint32_t gw = g_data[(kw + w) * tile_n + nl];
                            const std::uint32_t uw = u_data[(kw + w) * tile_n + nl];
                            #pragma unroll
                            for (unsigned p = 0; p < 4; ++p) {
                                const float av = sycl::select_from_group(sg, a_val, w * 4u + p);
                                gg += av * static_cast<float>(static_cast<std::int8_t>((gw >> (p * 8u)) & 0xFFu));
                                gu += av * static_cast<float>(static_cast<std::int8_t>((uw >> (p * 8u)) & 0xFFu));
                            }
                        }
                    }
                }

                slm[ks][nl] = gg * ws_g;
                slm[ks][tile_n + nl] = gu * ws_u;
                sycl::group_barrier(item.get_group());

                if (ks == 0) {
                    const std::size_t out_col = nt * tile_n + nl;
                    if (out_col < intermediate) {
                        float sg_sum = 0.0f, su_sum = 0.0f;
                        #pragma unroll
                        for (std::size_t s = 0; s < KS; ++s) {
                            sg_sum += slm[s][nl];
                            su_sum += slm[s][tile_n + nl];
                        }
                        const float silu = sg_sum / (1.0f + sycl::exp(-sg_sum));
                        float prod = silu * su_sum;
                        if (!sycl::isfinite(prod)) prod = 0.0f;
                        mid_bf_slots[job.output_slot * intermediate + out_col] = Activation(prod);
                    }
                }
            });
    });
}

// Mixed 4/8-bit Down GEMV (Decode M=1..4, MTP verify included).
// Expects mid_bf_slots already rotated by a single lightweight fwht_bf16(total_jobs, 512) launch.
sycl::event multiply_indirect_pc_xve_mixed_dev(
    sycl::queue& queue, std::size_t outputs, std::size_t inputs,
    const XveMixedDownJob* jobs_dev, std::size_t job_count,
    const Activation* mid_bf_slots,
    const std::vector<sycl::event>& deps) {
    if (!job_count || !outputs || !inputs || !jobs_dev || !mid_bf_slots) {
        throw std::invalid_argument("invalid multiply_indirect_pc_xve_mixed_dev arguments");
    }
    constexpr std::size_t KS = 4;
    constexpr std::size_t WG = KS * tile_n; // 64
    const std::size_t tiles = blocks(outputs, tile_n);
    const std::size_t k_pad = blocks(inputs, 32) * 32;
    const std::size_t k_words4 = k_pad / 8u;
    const std::size_t k_words8 = k_pad / 4u;
    const std::size_t tile_words4 = (1u + k_words4) * tile_n;
    const std::size_t tile_words8 = (1u + k_words8) * tile_n;

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        sycl::local_accessor<float, 2> slm(sycl::range<2>(KS, tile_n), handler);
        handler.parallel_for(
            sycl::nd_range<3>({job_count, tiles, WG}, {1, 1, WG}),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t ji = item.get_global_id(0);
                const std::size_t nt = item.get_global_id(1);
                const std::size_t lid = item.get_local_id(2);
                const std::size_t ks = lid / tile_n;
                const std::size_t nl = lid % tile_n;
                auto sg = item.get_sub_group();

                const auto job = jobs_dev[ji];
                if (!job.down_weights || !job.output) return;
                const Activation* a_in = mid_bf_slots + job.input_slot * inputs;

                float gd = 0.0f;
                float ws = 0.0f;
                if (job.bits == 4) {
                    const std::uint32_t* w_tile = job.down_weights + nt * tile_words4;
                    ws = *reinterpret_cast<const float*>(w_tile + nl);
                    const std::uint32_t* w_data = w_tile + tile_n;
                    const std::size_t k_chunks = k_words4 / 2u;
                    for (std::size_t ch = ks; ch < k_chunks; ch += KS) {
                        const std::size_t kw = ch * 2u;
                        const std::uint32_t w0 = w_data[kw * tile_n + nl];
                        const std::uint32_t w1 = w_data[(kw + 1u) * tile_n + nl];
                        const std::size_t k_idx = ch * 16u + nl;
                        const float a_val = (k_idx < inputs) ? static_cast<float>(a_in[k_idx]) : 0.0f;
                        #pragma unroll
                        for (unsigned p = 0; p < 8; ++p) {
                            gd += sycl::select_from_group(sg, a_val, p) *
                                  static_cast<float>(static_cast<int>(w0 << (28u - p * 4u)) >> 28);
                        }
                        #pragma unroll
                        for (unsigned p = 0; p < 8; ++p) {
                            gd += sycl::select_from_group(sg, a_val, 8u + p) *
                                  static_cast<float>(static_cast<int>(w1 << (28u - p * 4u)) >> 28);
                        }
                    }
                } else {
                    const std::uint32_t* w_tile = job.down_weights + nt * tile_words8;
                    ws = *reinterpret_cast<const float*>(w_tile + nl);
                    const std::uint32_t* w_data = w_tile + tile_n;
                    const std::size_t k_chunks = k_words8 / 4u;
                    for (std::size_t ch = ks; ch < k_chunks; ch += KS) {
                        const std::size_t kw = ch * 4u;
                        const std::size_t k_idx = ch * 16u + nl;
                        const float a_val = (k_idx < inputs) ? static_cast<float>(a_in[k_idx]) : 0.0f;
                        #pragma unroll
                        for (unsigned w = 0; w < 4; ++w) {
                            const std::uint32_t ww = w_data[(kw + w) * tile_n + nl];
                            #pragma unroll
                            for (unsigned p = 0; p < 4; ++p) {
                                gd += sycl::select_from_group(sg, a_val, w * 4u + p) *
                                      static_cast<float>(static_cast<std::int8_t>((ww >> (p * 8u)) & 0xFFu));
                            }
                        }
                    }
                }

                slm[ks][nl] = gd * ws;
                sycl::group_barrier(item.get_group());

                if (ks == 0) {
                    const std::size_t out_row = nt * tile_n + nl;
                    if (out_row < outputs) {
                        float sum = 0.0f;
                        #pragma unroll
                        for (std::size_t s = 0; s < KS; ++s) sum += slm[s][nl];
                        job.output[out_row] = sum;
                    }
                }
            });
    });
}

namespace {

template <unsigned B, std::size_t R, std::size_t KS>
sycl::event submit_pc_xve_gemv(
    sycl::queue& queue, std::size_t outputs, std::size_t inputs,
    const Activation* a, const std::uint32_t* weights, float* c,
    const std::vector<sycl::event>& deps) {
    static_assert(B == 4 || B == 8);
    static_assert(R >= 1 && R <= 4);
    constexpr std::size_t per_word = 32u / B;
    const std::size_t tiles = blocks(outputs, tile_n);
    const std::size_t k_pad = blocks(inputs, 32) * 32;
    const std::size_t k_words = k_pad / per_word;
    const std::size_t tile_words = (1u + k_words) * tile_n;

    if constexpr (KS == 1) {
        constexpr std::size_t tiles_per_wg = 4u;
        const std::size_t tile_wgs = blocks(tiles, tiles_per_wg);
        return queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            handler.parallel_for(
                sycl::nd_range<1>({tile_wgs * tiles_per_wg * tile_n}, {tiles_per_wg * tile_n}),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t g0 = item.get_global_id(0);
                    const std::size_t nt = g0 / tile_n;
                    if (nt >= tiles) return;
                    const std::size_t nl = g0 % tile_n;
                    auto sg = item.get_sub_group();

                    const std::uint32_t* w_tile = weights + nt * tile_words;
                    const float ws = *reinterpret_cast<const float*>(w_tile + nl);
                    const std::uint32_t* w_data = w_tile + tile_n;

                    float acc[R];
                    #pragma unroll
                    for (std::size_t r = 0; r < R; ++r) acc[r] = 0.0f;

                    if constexpr (B == 4) {
                        const std::size_t k_chunks = k_words / 2u;
                        for (std::size_t ch = 0; ch < k_chunks; ++ch) {
                            const std::size_t kw = ch * 2u;
                            const std::uint32_t w0 = w_data[kw * tile_n + nl];
                            const std::uint32_t w1 = w_data[(kw + 1u) * tile_n + nl];
                            const std::size_t k_idx = ch * 16u + nl;
                            float av[R];
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                av[r] = (k_idx < inputs) ? static_cast<float>(a[r * inputs + k_idx]) : 0.0f;
                            }
                            #pragma unroll
                            for (unsigned p = 0; p < 8; ++p) {
                                const float wf = static_cast<float>(static_cast<int>(w0 << (28u - p * 4u)) >> 28);
                                #pragma unroll
                                for (std::size_t r = 0; r < R; ++r) {
                                    acc[r] += sycl::select_from_group(sg, av[r], p) * wf;
                                }
                            }
                            #pragma unroll
                            for (unsigned p = 0; p < 8; ++p) {
                                const float wf = static_cast<float>(static_cast<int>(w1 << (28u - p * 4u)) >> 28);
                                #pragma unroll
                                for (std::size_t r = 0; r < R; ++r) {
                                    acc[r] += sycl::select_from_group(sg, av[r], 8u + p) * wf;
                                }
                            }
                        }
                    } else {
                        const std::size_t k_chunks = k_words / 4u;
                        for (std::size_t ch = 0; ch < k_chunks; ++ch) {
                            const std::size_t kw = ch * 4u;
                            const std::uint32_t w0 = w_data[(kw + 0u) * tile_n + nl];
                            const std::uint32_t w1 = w_data[(kw + 1u) * tile_n + nl];
                            const std::uint32_t w2 = w_data[(kw + 2u) * tile_n + nl];
                            const std::uint32_t w3 = w_data[(kw + 3u) * tile_n + nl];
                            const std::size_t k_idx = ch * 16u + nl;
                            float av[R];
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                av[r] = (k_idx < inputs) ? static_cast<float>(a[r * inputs + k_idx]) : 0.0f;
                            }
                            const std::uint32_t ws_arr[4] = {w0, w1, w2, w3};
                            #pragma unroll
                            for (unsigned w = 0; w < 4; ++w) {
                                const std::uint32_t ww = ws_arr[w];
                                #pragma unroll
                                for (unsigned p = 0; p < 4; ++p) {
                                    const float wf = static_cast<float>(static_cast<std::int8_t>((ww >> (p * 8u)) & 0xFFu));
                                    #pragma unroll
                                    for (std::size_t r = 0; r < R; ++r) {
                                        acc[r] += sycl::select_from_group(sg, av[r], w * 4u + p) * wf;
                                    }
                                }
                            }
                        }
                    }

                    const std::size_t out_col = nt * tile_n + nl;
                    if (out_col < outputs) {
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) {
                            c[r * outputs + out_col] = acc[r] * ws;
                        }
                    }
                });
        });
    } else {
        return queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            sycl::local_accessor<float, 2> slm(sycl::range<2>(KS, R * tile_n), handler);
            handler.parallel_for(
                sycl::nd_range<2>({tiles, KS * tile_n}, {1, KS * tile_n}),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t nt = item.get_global_id(0);
                    const std::size_t lid = item.get_local_id(1);
                    const std::size_t ks = lid / tile_n;
                    const std::size_t nl = lid % tile_n;
                    auto sg = item.get_sub_group();

                    const std::uint32_t* w_tile = weights + nt * tile_words;
                    const float ws = *reinterpret_cast<const float*>(w_tile + nl);
                    const std::uint32_t* w_data = w_tile + tile_n;

                    float acc[R];
                    #pragma unroll
                    for (std::size_t r = 0; r < R; ++r) acc[r] = 0.0f;

                    if constexpr (B == 4) {
                        const std::size_t k_chunks = k_words / 2u;
                        const std::size_t slice = (k_chunks + KS - 1u) / KS;
                        const std::size_t ch_begin = ks * slice;
                        const std::size_t ch_end = sycl::min(ch_begin + slice, k_chunks);
                        for (std::size_t ch = ch_begin; ch < ch_end; ++ch) {
                            const std::size_t kw = ch * 2u;
                            const std::uint32_t w0 = w_data[kw * tile_n + nl];
                            const std::uint32_t w1 = w_data[(kw + 1u) * tile_n + nl];
                            const std::size_t k_idx = ch * 16u + nl;
                            float av[R];
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                av[r] = (k_idx < inputs) ? static_cast<float>(a[r * inputs + k_idx]) : 0.0f;
                            }
                            #pragma unroll
                            for (unsigned p = 0; p < 8; ++p) {
                                const float wf = static_cast<float>(static_cast<int>(w0 << (28u - p * 4u)) >> 28);
                                #pragma unroll
                                for (std::size_t r = 0; r < R; ++r) {
                                    acc[r] += sycl::select_from_group(sg, av[r], p) * wf;
                                }
                            }
                            #pragma unroll
                            for (unsigned p = 0; p < 8; ++p) {
                                const float wf = static_cast<float>(static_cast<int>(w1 << (28u - p * 4u)) >> 28);
                                #pragma unroll
                                for (std::size_t r = 0; r < R; ++r) {
                                    acc[r] += sycl::select_from_group(sg, av[r], 8u + p) * wf;
                                }
                            }
                        }
                    } else {
                        const std::size_t k_chunks = k_words / 4u;
                        const std::size_t slice = (k_chunks + KS - 1u) / KS;
                        const std::size_t ch_begin = ks * slice;
                        const std::size_t ch_end = sycl::min(ch_begin + slice, k_chunks);
                        for (std::size_t ch = ch_begin; ch < ch_end; ++ch) {
                            const std::size_t kw = ch * 4u;
                            const std::uint32_t w0 = w_data[(kw + 0u) * tile_n + nl];
                            const std::uint32_t w1 = w_data[(kw + 1u) * tile_n + nl];
                            const std::uint32_t w2 = w_data[(kw + 2u) * tile_n + nl];
                            const std::uint32_t w3 = w_data[(kw + 3u) * tile_n + nl];
                            const std::size_t k_idx = ch * 16u + nl;
                            float av[R];
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                av[r] = (k_idx < inputs) ? static_cast<float>(a[r * inputs + k_idx]) : 0.0f;
                            }
                            const std::uint32_t ws_arr[4] = {w0, w1, w2, w3};
                            #pragma unroll
                            for (unsigned w = 0; w < 4; ++w) {
                                const std::uint32_t ww = ws_arr[w];
                                #pragma unroll
                                for (unsigned p = 0; p < 4; ++p) {
                                    const float wf = static_cast<float>(static_cast<std::int8_t>((ww >> (p * 8u)) & 0xFFu));
                                    #pragma unroll
                                    for (std::size_t r = 0; r < R; ++r) {
                                        acc[r] += sycl::select_from_group(sg, av[r], w * 4u + p) * wf;
                                    }
                                }
                            }
                        }
                    }

                    #pragma unroll
                    for (std::size_t r = 0; r < R; ++r) {
                        slm[ks][r * tile_n + nl] = acc[r] * ws;
                    }
                    sycl::group_barrier(item.get_group());

                    if (ks == 0) {
                        const std::size_t out_col = nt * tile_n + nl;
                        if (out_col < outputs) {
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                float sum = 0.0f;
                                #pragma unroll
                                for (std::size_t s = 0; s < KS; ++s) sum += slm[s][r * tile_n + nl];
                                c[r * outputs + out_col] = sum;
                            }
                        }
                    }
                });
        });
    }
}

template <unsigned B, std::size_t R>
sycl::event dispatch_pc_xve_gemv_ks(
    sycl::queue& queue, std::size_t outputs, std::size_t inputs,
    const Activation* a, const std::uint32_t* weights, float* c,
    const std::vector<sycl::event>& deps) {
    const std::size_t tiles = blocks(outputs, tile_n);
    if (tiles >= 128) return submit_pc_xve_gemv<B, R, 4>(queue, outputs, inputs, a, weights, c, deps);
    if (tiles >= 32)  return submit_pc_xve_gemv<B, R, 8>(queue, outputs, inputs, a, weights, c, deps);
    return submit_pc_xve_gemv<B, R, 16>(queue, outputs, inputs, a, weights, c, deps);
}

template <unsigned B, std::size_t R, std::size_t KS = 4>
sycl::event submit_fused_swiglu_pc_xve_single(
    sycl::queue& queue, std::size_t intermediate, std::size_t inputs,
    const Activation* a, const std::uint32_t* gate_weights, const std::uint32_t* up_weights,
    Activation* mid_bf, const std::vector<sycl::event>& deps) {
    static_assert(B == 4 || B == 8);
    static_assert(R >= 1 && R <= 4);
    constexpr std::size_t per_word = 32u / B;
    const std::size_t tiles = blocks(intermediate, tile_n);
    const std::size_t k_pad = blocks(inputs, 32) * 32;
    const std::size_t k_words = k_pad / per_word;
    const std::size_t tile_words = (1u + k_words) * tile_n;

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        sycl::local_accessor<float, 2> slm(sycl::range<2>(KS, 2 * R * tile_n), handler);
        handler.parallel_for(
            sycl::nd_range<2>({tiles, KS * tile_n}, {1, KS * tile_n}),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t nt = item.get_global_id(0);
                const std::size_t lid = item.get_local_id(1);
                const std::size_t ks = lid / tile_n;
                const std::size_t nl = lid % tile_n;
                auto sg = item.get_sub_group();

                const std::uint32_t* g_tile = gate_weights + nt * tile_words;
                const std::uint32_t* u_tile = up_weights + nt * tile_words;
                const float ws_g = *reinterpret_cast<const float*>(g_tile + nl);
                const float ws_u = *reinterpret_cast<const float*>(u_tile + nl);
                const std::uint32_t* g_data = g_tile + tile_n;
                const std::uint32_t* u_data = u_tile + tile_n;

                float gg[R], gu[R];
                #pragma unroll
                for (std::size_t r = 0; r < R; ++r) { gg[r] = 0.0f; gu[r] = 0.0f; }

                if constexpr (B == 4) {
                    const std::size_t k_chunks = k_words / 2u;
                    const std::size_t slice = (k_chunks + KS - 1u) / KS;
                    const std::size_t ch_begin = ks * slice;
                    const std::size_t ch_end = sycl::min(ch_begin + slice, k_chunks);
                    for (std::size_t ch = ch_begin; ch < ch_end; ++ch) {
                        const std::size_t kw = ch * 2u;
                        const std::uint32_t gw0 = g_data[kw * tile_n + nl];
                        const std::uint32_t gw1 = g_data[(kw + 1u) * tile_n + nl];
                        const std::uint32_t uw0 = u_data[kw * tile_n + nl];
                        const std::uint32_t uw1 = u_data[(kw + 1u) * tile_n + nl];
                        const std::size_t k_idx = ch * 16u + nl;
                        float av[R];
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) {
                            av[r] = (k_idx < inputs) ? static_cast<float>(a[r * inputs + k_idx]) : 0.0f;
                        }
                        #pragma unroll
                        for (unsigned p = 0; p < 8; ++p) {
                            const float wgf = static_cast<float>(static_cast<int>(gw0 << (28u - p * 4u)) >> 28);
                            const float wuf = static_cast<float>(static_cast<int>(uw0 << (28u - p * 4u)) >> 28);
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                const float a0 = sycl::select_from_group(sg, av[r], p);
                                gg[r] += a0 * wgf;
                                gu[r] += a0 * wuf;
                            }
                        }
                        #pragma unroll
                        for (unsigned p = 0; p < 8; ++p) {
                            const float wgf = static_cast<float>(static_cast<int>(gw1 << (28u - p * 4u)) >> 28);
                            const float wuf = static_cast<float>(static_cast<int>(uw1 << (28u - p * 4u)) >> 28);
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                const float a1 = sycl::select_from_group(sg, av[r], 8u + p);
                                gg[r] += a1 * wgf;
                                gu[r] += a1 * wuf;
                            }
                        }
                    }
                } else {
                    const std::size_t k_chunks = k_words / 4u;
                    const std::size_t slice = (k_chunks + KS - 1u) / KS;
                    const std::size_t ch_begin = ks * slice;
                    const std::size_t ch_end = sycl::min(ch_begin + slice, k_chunks);
                    for (std::size_t ch = ch_begin; ch < ch_end; ++ch) {
                        const std::size_t kw = ch * 4u;
                        const std::size_t k_idx = ch * 16u + nl;
                        float av[R];
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) {
                            av[r] = (k_idx < inputs) ? static_cast<float>(a[r * inputs + k_idx]) : 0.0f;
                        }
                        #pragma unroll
                        for (unsigned w = 0; w < 4; ++w) {
                            const std::uint32_t gw = g_data[(kw + w) * tile_n + nl];
                            const std::uint32_t uw = u_data[(kw + w) * tile_n + nl];
                            #pragma unroll
                            for (unsigned p = 0; p < 4; ++p) {
                                const float wgf = static_cast<float>(static_cast<std::int8_t>((gw >> (p * 8u)) & 0xFFu));
                                const float wuf = static_cast<float>(static_cast<std::int8_t>((uw >> (p * 8u)) & 0xFFu));
                                #pragma unroll
                                for (std::size_t r = 0; r < R; ++r) {
                                    const float a0 = sycl::select_from_group(sg, av[r], w * 4u + p);
                                    gg[r] += a0 * wgf;
                                    gu[r] += a0 * wuf;
                                }
                            }
                        }
                    }
                }

                #pragma unroll
                for (std::size_t r = 0; r < R; ++r) {
                    slm[ks][(2 * r) * tile_n + nl] = gg[r] * ws_g;
                    slm[ks][(2 * r + 1) * tile_n + nl] = gu[r] * ws_u;
                }
                sycl::group_barrier(item.get_group());

                if (ks == 0) {
                    const std::size_t out_col = nt * tile_n + nl;
                    if (out_col < intermediate) {
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) {
                            float sg_sum = 0.0f, su_sum = 0.0f;
                            #pragma unroll
                            for (std::size_t s = 0; s < KS; ++s) {
                                sg_sum += slm[s][(2 * r) * tile_n + nl];
                                su_sum += slm[s][(2 * r + 1) * tile_n + nl];
                            }
                            const float silu = sg_sum / (1.0f + sycl::exp(-sg_sum));
                            float prod = silu * su_sum;
                            if (!sycl::isfinite(prod)) prod = 0.0f;
                            mid_bf[r * intermediate + out_col] = Activation(prod);
                        }
                    }
                }
            });
    });
}

template <unsigned B, std::size_t KS = 4>
sycl::event submit_fused_swiglu_pc_xve_multi_dev(
    sycl::queue& queue, std::size_t intermediate, std::size_t inputs,
    const XveMultiSwigluJob* jobs_dev, std::size_t job_count,
    const Activation* a_slots, Activation* mid_bf_slots,
    const std::vector<sycl::event>& deps) {
    static_assert(B == 4 || B == 8);
    constexpr std::size_t per_word = 32u / B;
    const std::size_t tiles = blocks(intermediate, tile_n);
    const std::size_t k_pad = blocks(inputs, 32) * 32;
    const std::size_t k_words = k_pad / per_word;
    const std::size_t tile_words = (1u + k_words) * tile_n;

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        sycl::local_accessor<float, 2> slm(sycl::range<2>(KS, 8 * tile_n), handler);
        handler.parallel_for(
            sycl::nd_range<3>({job_count, tiles, KS * tile_n}, {1, 1, KS * tile_n}),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t ji = item.get_global_id(0);
                const std::size_t nt = item.get_global_id(1);
                const std::size_t lid = item.get_local_id(2);
                const std::size_t ks = lid / tile_n;
                const std::size_t nl = lid % tile_n;
                auto sg = item.get_sub_group();

                const auto job = jobs_dev[ji];
                const unsigned cnt = job.count;
                if (cnt == 0 || !job.gate_weights || !job.up_weights) return;

                const std::uint32_t* g_tile = job.gate_weights + nt * tile_words;
                const std::uint32_t* u_tile = job.up_weights + nt * tile_words;
                const float ws_g = *reinterpret_cast<const float*>(g_tile + nl);
                const float ws_u = *reinterpret_cast<const float*>(u_tile + nl);
                const std::uint32_t* g_data = g_tile + tile_n;
                const std::uint32_t* u_data = u_tile + tile_n;

                auto run_cnt = [&]<unsigned R>() {
                    float gg[R], gu[R];
                    #pragma unroll
                    for (unsigned r = 0; r < R; ++r) { gg[r] = 0.0f; gu[r] = 0.0f; }

                    if constexpr (B == 4) {
                        const std::size_t k_chunks = k_words / 2u;
                        const std::size_t slice = (k_chunks + KS - 1u) / KS;
                        const std::size_t ch_begin = ks * slice;
                        const std::size_t ch_end = sycl::min(ch_begin + slice, k_chunks);
                        for (std::size_t ch = ch_begin; ch < ch_end; ++ch) {
                            const std::size_t kw = ch * 2u;
                            const std::uint32_t gw0 = g_data[kw * tile_n + nl];
                            const std::uint32_t gw1 = g_data[(kw + 1u) * tile_n + nl];
                            const std::uint32_t uw0 = u_data[kw * tile_n + nl];
                            const std::uint32_t uw1 = u_data[(kw + 1u) * tile_n + nl];
                            const std::size_t k_idx = ch * 16u + nl;
                            float av[R];
                            #pragma unroll
                            for (unsigned r = 0; r < R; ++r) {
                                av[r] = (k_idx < inputs) ? static_cast<float>(a_slots[std::size_t(job.in_slot[r]) * inputs + k_idx]) : 0.0f;
                            }
                            #pragma unroll
                            for (unsigned p = 0; p < 8; ++p) {
                                const float wgf = static_cast<float>(static_cast<int>(gw0 << (28u - p * 4u)) >> 28);
                                const float wuf = static_cast<float>(static_cast<int>(uw0 << (28u - p * 4u)) >> 28);
                                #pragma unroll
                                for (unsigned r = 0; r < R; ++r) {
                                    const float a0 = sycl::select_from_group(sg, av[r], p);
                                    gg[r] += a0 * wgf;
                                    gu[r] += a0 * wuf;
                                }
                            }
                            #pragma unroll
                            for (unsigned p = 0; p < 8; ++p) {
                                const float wgf = static_cast<float>(static_cast<int>(gw1 << (28u - p * 4u)) >> 28);
                                const float wuf = static_cast<float>(static_cast<int>(uw1 << (28u - p * 4u)) >> 28);
                                #pragma unroll
                                for (unsigned r = 0; r < R; ++r) {
                                    const float a1 = sycl::select_from_group(sg, av[r], 8u + p);
                                    gg[r] += a1 * wgf;
                                    gu[r] += a1 * wuf;
                                }
                            }
                        }
                    } else {
                        const std::size_t k_chunks = k_words / 4u;
                        const std::size_t slice = (k_chunks + KS - 1u) / KS;
                        const std::size_t ch_begin = ks * slice;
                        const std::size_t ch_end = sycl::min(ch_begin + slice, k_chunks);
                        for (std::size_t ch = ch_begin; ch < ch_end; ++ch) {
                            const std::size_t kw = ch * 4u;
                            const std::size_t k_idx = ch * 16u + nl;
                            float av[R];
                            #pragma unroll
                            for (unsigned r = 0; r < R; ++r) {
                                av[r] = (k_idx < inputs) ? static_cast<float>(a_slots[std::size_t(job.in_slot[r]) * inputs + k_idx]) : 0.0f;
                            }
                            #pragma unroll
                            for (unsigned w = 0; w < 4; ++w) {
                                const std::uint32_t gw = g_data[(kw + w) * tile_n + nl];
                                const std::uint32_t uw = u_data[(kw + w) * tile_n + nl];
                                #pragma unroll
                                for (unsigned p = 0; p < 4; ++p) {
                                    const float wgf = static_cast<float>(static_cast<std::int8_t>((gw >> (p * 8u)) & 0xFFu));
                                    const float wuf = static_cast<float>(static_cast<std::int8_t>((uw >> (p * 8u)) & 0xFFu));
                                    #pragma unroll
                                    for (unsigned r = 0; r < R; ++r) {
                                        const float a0 = sycl::select_from_group(sg, av[r], w * 4u + p);
                                        gg[r] += a0 * wgf;
                                        gu[r] += a0 * wuf;
                                    }
                                }
                            }
                        }
                    }

                    #pragma unroll
                    for (unsigned r = 0; r < R; ++r) {
                        slm[ks][(2 * r) * tile_n + nl] = gg[r] * ws_g;
                        slm[ks][(2 * r + 1) * tile_n + nl] = gu[r] * ws_u;
                    }
                    sycl::group_barrier(item.get_group());

                    if (ks == 0) {
                        const std::size_t out_col = nt * tile_n + nl;
                        if (out_col < intermediate) {
                            #pragma unroll
                            for (unsigned r = 0; r < R; ++r) {
                                float sg_sum = 0.0f, su_sum = 0.0f;
                                #pragma unroll
                                for (std::size_t s = 0; s < KS; ++s) {
                                    sg_sum += slm[s][(2 * r) * tile_n + nl];
                                    su_sum += slm[s][(2 * r + 1) * tile_n + nl];
                                }
                                const float silu = sg_sum / (1.0f + sycl::exp(-sg_sum));
                                float prod = silu * su_sum;
                                if (!sycl::isfinite(prod)) prod = 0.0f;
                                mid_bf_slots[std::size_t(job.out_slot[r]) * intermediate + out_col] = Activation(prod);
                            }
                        }
                    }
                };
                if (cnt == 1) run_cnt.template operator()<1>();
                else if (cnt == 2) run_cnt.template operator()<2>();
                else if (cnt == 3) run_cnt.template operator()<3>();
                else run_cnt.template operator()<4>();
            });
    });
}

template <unsigned B>
sycl::event submit_multiply_indirect_pc_xve_multi_dev(
    sycl::queue& queue, std::size_t outputs, std::size_t inputs,
    const XveMultiDownJob* jobs_dev, std::size_t job_count,
    const Activation* mid_bf_slots, float* exp_out_base,
    const std::vector<sycl::event>& deps) {
    static_assert(B == 4 || B == 8);
    constexpr std::size_t per_word = 32u / B;
    const std::size_t tiles = blocks(outputs, tile_n);
    const std::size_t k_pad = blocks(inputs, 32) * 32;
    const std::size_t k_words = k_pad / per_word;
    const std::size_t tile_words = (1u + k_words) * tile_n;
    constexpr std::size_t tiles_per_wg = 8u;
    const std::size_t tile_wgs = blocks(tiles, tiles_per_wg);

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<2>({job_count, tile_wgs * tiles_per_wg * tile_n}, {1, tiles_per_wg * tile_n}),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t ji = item.get_global_id(0);
                const std::size_t g1 = item.get_global_id(1);
                const std::size_t nt = g1 / tile_n;
                if (nt >= tiles) return;
                const std::size_t nl = g1 % tile_n;
                auto sg = item.get_sub_group();

                const auto job = jobs_dev[ji];
                const unsigned cnt = job.count;
                if (cnt == 0 || !job.down_weights) return;

                const std::uint32_t* w_tile = job.down_weights + nt * tile_words;
                const float ws = *reinterpret_cast<const float*>(w_tile + nl);
                const std::uint32_t* w_data = w_tile + tile_n;

                auto run_cnt = [&]<unsigned R>() {
                    float gd[R];
                    #pragma unroll
                    for (unsigned r = 0; r < R; ++r) gd[r] = 0.0f;
                    if constexpr (B == 4) {
                        const std::size_t k_chunks = k_words / 2u;
                        for (std::size_t ch = 0; ch < k_chunks; ++ch) {
                            const std::size_t kw = ch * 2u;
                            const std::uint32_t w0 = w_data[kw * tile_n + nl];
                            const std::uint32_t w1 = w_data[(kw + 1u) * tile_n + nl];
                            const std::size_t k_idx = ch * 16u + nl;
                            float av[R];
                            #pragma unroll
                            for (unsigned r = 0; r < R; ++r) {
                                av[r] = (k_idx < inputs) ? static_cast<float>(mid_bf_slots[std::size_t(job.in_slot[r]) * inputs + k_idx]) : 0.0f;
                            }
                            #pragma unroll
                            for (unsigned p = 0; p < 8; ++p) {
                                const float wf = static_cast<float>(static_cast<int>(w0 << (28u - p * 4u)) >> 28);
                                #pragma unroll
                                for (unsigned r = 0; r < R; ++r) {
                                    gd[r] += sycl::select_from_group(sg, av[r], p) * wf;
                                }
                            }
                            #pragma unroll
                            for (unsigned p = 0; p < 8; ++p) {
                                const float wf = static_cast<float>(static_cast<int>(w1 << (28u - p * 4u)) >> 28);
                                #pragma unroll
                                for (unsigned r = 0; r < R; ++r) {
                                    gd[r] += sycl::select_from_group(sg, av[r], 8u + p) * wf;
                                }
                            }
                        }
                    } else {
                        const std::size_t k_chunks = k_words / 4u;
                        for (std::size_t ch = 0; ch < k_chunks; ++ch) {
                            const std::size_t kw = ch * 4u;
                            const std::size_t k_idx = ch * 16u + nl;
                            float av[R];
                            #pragma unroll
                            for (unsigned r = 0; r < R; ++r) {
                                av[r] = (k_idx < inputs) ? static_cast<float>(mid_bf_slots[std::size_t(job.in_slot[r]) * inputs + k_idx]) : 0.0f;
                            }
                            #pragma unroll
                            for (unsigned w = 0; w < 4; ++w) {
                                const std::uint32_t ww = w_data[(kw + w) * tile_n + nl];
                                #pragma unroll
                                for (unsigned p = 0; p < 4; ++p) {
                                    const float wf = static_cast<float>(static_cast<std::int8_t>((ww >> (p * 8u)) & 0xFFu));
                                    #pragma unroll
                                    for (unsigned r = 0; r < R; ++r) {
                                        gd[r] += sycl::select_from_group(sg, av[r], w * 4u + p) * wf;
                                    }
                                }
                            }
                        }
                    }
                    const std::size_t out_row = nt * tile_n + nl;
                    if (out_row < outputs) {
                        #pragma unroll
                        for (unsigned r = 0; r < R; ++r) {
                            exp_out_base[std::size_t(job.out_slot[r]) * outputs + out_row] = gd[r] * ws;
                        }
                    }
                };
                if (cnt == 1) run_cnt.template operator()<1>();
                else if (cnt == 2) run_cnt.template operator()<2>();
                else if (cnt == 3) run_cnt.template operator()<3>();
                else run_cnt.template operator()<4>();
            });
    });
}

} // namespace

sycl::event multiply_per_channel_xve_gemv(
    sycl::queue& queue, Bits bits, std::size_t rows,
    std::size_t outputs, std::size_t inputs,
    const Activation* a, const std::uint32_t* weights, float* c,
    const std::vector<sycl::event>& deps) {
    if (!rows || rows > 4 || !outputs || !inputs || !a || !weights || !c) {
        throw std::invalid_argument("invalid multiply_per_channel_xve_gemv arguments");
    }
    if (bits == Bits::i4) {
        if (rows == 1) return dispatch_pc_xve_gemv_ks<4, 1>(queue, outputs, inputs, a, weights, c, deps);
        if (rows == 2) return dispatch_pc_xve_gemv_ks<4, 2>(queue, outputs, inputs, a, weights, c, deps);
        if (rows == 3) return dispatch_pc_xve_gemv_ks<4, 3>(queue, outputs, inputs, a, weights, c, deps);
        return dispatch_pc_xve_gemv_ks<4, 4>(queue, outputs, inputs, a, weights, c, deps);
    }
    if (bits == Bits::i8) {
        if (rows == 1) return dispatch_pc_xve_gemv_ks<8, 1>(queue, outputs, inputs, a, weights, c, deps);
        if (rows == 2) return dispatch_pc_xve_gemv_ks<8, 2>(queue, outputs, inputs, a, weights, c, deps);
        if (rows == 3) return dispatch_pc_xve_gemv_ks<8, 3>(queue, outputs, inputs, a, weights, c, deps);
        return dispatch_pc_xve_gemv_ks<8, 4>(queue, outputs, inputs, a, weights, c, deps);
    }
    throw std::invalid_argument("multiply_per_channel_xve_gemv supports i4 and i8 only");
}

sycl::event fused_swiglu_pc_xve_gemv(
    sycl::queue& queue, Bits bits, std::size_t rows,
    std::size_t intermediate, std::size_t inputs,
    const Activation* a, const std::uint32_t* gate_weights, const std::uint32_t* up_weights,
    Activation* mid_bf, const std::vector<sycl::event>& deps) {
    if (!rows || rows > 4 || !intermediate || !inputs || !a || !gate_weights || !up_weights || !mid_bf) {
        throw std::invalid_argument("invalid fused_swiglu_pc_xve_gemv arguments");
    }
    if (bits == Bits::i4) {
        if (rows == 1) return submit_fused_swiglu_pc_xve_single<4, 1>(queue, intermediate, inputs, a, gate_weights, up_weights, mid_bf, deps);
        if (rows == 2) return submit_fused_swiglu_pc_xve_single<4, 2>(queue, intermediate, inputs, a, gate_weights, up_weights, mid_bf, deps);
        if (rows == 3) return submit_fused_swiglu_pc_xve_single<4, 3>(queue, intermediate, inputs, a, gate_weights, up_weights, mid_bf, deps);
        return submit_fused_swiglu_pc_xve_single<4, 4>(queue, intermediate, inputs, a, gate_weights, up_weights, mid_bf, deps);
    }
    if (bits == Bits::i8) {
        if (rows == 1) return submit_fused_swiglu_pc_xve_single<8, 1>(queue, intermediate, inputs, a, gate_weights, up_weights, mid_bf, deps);
        if (rows == 2) return submit_fused_swiglu_pc_xve_single<8, 2>(queue, intermediate, inputs, a, gate_weights, up_weights, mid_bf, deps);
        if (rows == 3) return submit_fused_swiglu_pc_xve_single<8, 3>(queue, intermediate, inputs, a, gate_weights, up_weights, mid_bf, deps);
        return submit_fused_swiglu_pc_xve_single<8, 4>(queue, intermediate, inputs, a, gate_weights, up_weights, mid_bf, deps);
    }
    throw std::invalid_argument("fused_swiglu_pc_xve_gemv supports i4 and i8 only");
}

sycl::event fused_swiglu_pc_xve_multi_dev(
    sycl::queue& queue, Bits bits, std::size_t intermediate, std::size_t inputs,
    const XveMultiSwigluJob* jobs_dev, std::size_t job_count,
    const Activation* a_slots, Activation* mid_bf_slots,
    const std::vector<sycl::event>& deps) {
    if (!job_count || !intermediate || !inputs || !jobs_dev || !a_slots || !mid_bf_slots) {
        throw std::invalid_argument("invalid fused_swiglu_pc_xve_multi_dev arguments");
    }
    if (bits == Bits::i4) return submit_fused_swiglu_pc_xve_multi_dev<4>(queue, intermediate, inputs, jobs_dev, job_count, a_slots, mid_bf_slots, deps);
    if (bits == Bits::i8) return submit_fused_swiglu_pc_xve_multi_dev<8>(queue, intermediate, inputs, jobs_dev, job_count, a_slots, mid_bf_slots, deps);
    throw std::invalid_argument("fused_swiglu_pc_xve_multi_dev supports i4 and i8 only");
}

sycl::event multiply_indirect_pc_xve_multi_dev(
    sycl::queue& queue, Bits bits, std::size_t outputs, std::size_t inputs,
    const XveMultiDownJob* jobs_dev, std::size_t job_count,
    const Activation* mid_bf_slots, float* exp_out_base,
    const std::vector<sycl::event>& deps) {
    if (!job_count || !outputs || !inputs || !jobs_dev || !mid_bf_slots || !exp_out_base) {
        throw std::invalid_argument("invalid multiply_indirect_pc_xve_multi_dev arguments");
    }
    if (bits == Bits::i4) return submit_multiply_indirect_pc_xve_multi_dev<4>(queue, outputs, inputs, jobs_dev, job_count, mid_bf_slots, exp_out_base, deps);
    if (bits == Bits::i8) return submit_multiply_indirect_pc_xve_multi_dev<8>(queue, outputs, inputs, jobs_dev, job_count, mid_bf_slots, exp_out_base, deps);
    throw std::invalid_argument("multiply_indirect_pc_xve_multi_dev supports i4 and i8 only");
}

namespace {

template <unsigned B, std::size_t R, std::size_t KS = 4>
sycl::event submit_pc_xve_gemv_multi4(
    sycl::queue& queue, std::size_t inputs, const Activation* a,
    const PcXveProj& p0, const PcXveProj& p1, const PcXveProj& p2, const PcXveProj& p3,
    const std::vector<sycl::event>& deps) {
    static_assert(B == 4 || B == 8);
    static_assert(R >= 1 && R <= 4);
    constexpr std::size_t per_word = 32u / B;
    const std::size_t t0 = blocks(p0.outputs, tile_n);
    const std::size_t t1 = blocks(p1.outputs, tile_n);
    const std::size_t t2 = blocks(p2.outputs, tile_n);
    const std::size_t t3 = blocks(p3.outputs, tile_n);
    const std::size_t total_tiles = t0 + t1 + t2 + t3;
    const std::size_t k_pad = blocks(inputs, 32) * 32;
    const std::size_t k_words = k_pad / per_word;
    const std::size_t tile_words = (1u + k_words) * tile_n;

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        sycl::local_accessor<float, 2> slm(sycl::range<2>(KS, R * tile_n), handler);
        handler.parallel_for(
            sycl::nd_range<2>({total_tiles, KS * tile_n}, {1, KS * tile_n}),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t gnt = item.get_global_id(0);
                const std::size_t lid = item.get_local_id(1);
                const std::size_t ks = lid / tile_n;
                const std::size_t nl = lid % tile_n;
                auto sg = item.get_sub_group();

                const std::uint32_t* weights = nullptr;
                float* out = nullptr;
                std::size_t outputs = 0;
                std::size_t nt = 0;
                if (gnt < t0) {
                    weights = p0.weights; out = p0.out; outputs = p0.outputs; nt = gnt;
                } else if (gnt < t0 + t1) {
                    weights = p1.weights; out = p1.out; outputs = p1.outputs; nt = gnt - t0;
                } else if (gnt < t0 + t1 + t2) {
                    weights = p2.weights; out = p2.out; outputs = p2.outputs; nt = gnt - t0 - t1;
                } else {
                    weights = p3.weights; out = p3.out; outputs = p3.outputs; nt = gnt - t0 - t1 - t2;
                }

                const std::uint32_t* w_tile = weights + nt * tile_words;
                const float ws = *reinterpret_cast<const float*>(w_tile + nl);
                const std::uint32_t* w_data = w_tile + tile_n;

                float acc[R];
                #pragma unroll
                for (std::size_t r = 0; r < R; ++r) acc[r] = 0.0f;

                if constexpr (B == 4) {
                    const std::size_t k_chunks = k_words / 2u;
                    for (std::size_t ch = ks; ch < k_chunks; ch += KS) {
                        const std::size_t kw = ch * 2u;
                        const std::uint32_t w0 = w_data[kw * tile_n + nl];
                        const std::uint32_t w1 = w_data[(kw + 1u) * tile_n + nl];
                        const std::size_t k_idx = ch * 16u + nl;
                        float av[R];
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) {
                            av[r] = (k_idx < inputs) ? static_cast<float>(a[r * inputs + k_idx]) : 0.0f;
                        }
                        #pragma unroll
                        for (unsigned p = 0; p < 8; ++p) {
                            const float wf = static_cast<float>(static_cast<int>(w0 << (28u - p * 4u)) >> 28);
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                acc[r] += sycl::select_from_group(sg, av[r], p) * wf;
                            }
                        }
                        #pragma unroll
                        for (unsigned p = 0; p < 8; ++p) {
                            const float wf = static_cast<float>(static_cast<int>(w1 << (28u - p * 4u)) >> 28);
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                acc[r] += sycl::select_from_group(sg, av[r], 8u + p) * wf;
                            }
                        }
                    }
                } else {
                    const std::size_t k_chunks = k_words / 4u;
                    for (std::size_t ch = ks; ch < k_chunks; ch += KS) {
                        const std::size_t kw = ch * 4u;
                        const std::uint32_t w0 = w_data[(kw + 0u) * tile_n + nl];
                        const std::uint32_t w1 = w_data[(kw + 1u) * tile_n + nl];
                        const std::uint32_t w2 = w_data[(kw + 2u) * tile_n + nl];
                        const std::uint32_t w3 = w_data[(kw + 3u) * tile_n + nl];
                        const std::size_t k_idx = ch * 16u + nl;
                        float av[R];
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) {
                            av[r] = (k_idx < inputs) ? static_cast<float>(a[r * inputs + k_idx]) : 0.0f;
                        }
                        const std::uint32_t ws_arr[4] = {w0, w1, w2, w3};
                        #pragma unroll
                        for (unsigned w = 0; w < 4; ++w) {
                            const std::uint32_t ww = ws_arr[w];
                            #pragma unroll
                            for (unsigned p = 0; p < 4; ++p) {
                                const float wf = static_cast<float>(static_cast<std::int8_t>((ww >> (p * 8u)) & 0xFFu));
                                #pragma unroll
                                for (std::size_t r = 0; r < R; ++r) {
                                    acc[r] += sycl::select_from_group(sg, av[r], w * 4u + p) * wf;
                                }
                            }
                        }
                    }
                }

                #pragma unroll
                for (std::size_t r = 0; r < R; ++r) slm[ks][r * tile_n + nl] = acc[r];
                sycl::group_barrier(item.get_group());

                if (ks == 0) {
                    const std::size_t out_col = nt * tile_n + nl;
                    if (out_col < outputs) {
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) {
                            float sum = 0.0f;
                            #pragma unroll
                            for (std::size_t s = 0; s < KS; ++s) sum += slm[s][r * tile_n + nl];
                            out[r * outputs + out_col] = sum * ws;
                        }
                    }
                }
            });
    });
}

} // namespace

sycl::event multiply_per_channel_xve_gemv_multi4(
    sycl::queue& queue, Bits bits, std::size_t rows, std::size_t inputs,
    const Activation* a, const PcXveProj& p0, const PcXveProj& p1,
    const PcXveProj& p2, const PcXveProj& p3,
    const std::vector<sycl::event>& deps) {
    if (!rows || rows > 4 || !inputs || !a || !p0.weights || !p1.weights || !p2.weights || !p3.weights ||
        !p0.out || !p1.out || !p2.out || !p3.out || !p0.outputs || !p1.outputs || !p2.outputs || !p3.outputs) {
        throw std::invalid_argument("invalid multiply_per_channel_xve_gemv_multi4 arguments");
    }
    auto dispatch = [&]<unsigned B>() {
        if (rows == 1) return submit_pc_xve_gemv_multi4<B, 1, 4>(queue, inputs, a, p0, p1, p2, p3, deps);
        if (rows == 2) return submit_pc_xve_gemv_multi4<B, 2, 4>(queue, inputs, a, p0, p1, p2, p3, deps);
        if (rows == 3) return submit_pc_xve_gemv_multi4<B, 3, 4>(queue, inputs, a, p0, p1, p2, p3, deps);
        return submit_pc_xve_gemv_multi4<B, 4, 4>(queue, inputs, a, p0, p1, p2, p3, deps);
    };
    if (bits == Bits::i4) return dispatch.template operator()<4>();
    if (bits == Bits::i8) return dispatch.template operator()<8>();
    throw std::invalid_argument("multiply_per_channel_xve_gemv_multi4 supports i4 and i8 only");
}

namespace {

SYCL_ESIMD_FUNCTION inline void pack_i4_act_pair(
    std::uint32_t a_lo, std::uint32_t a_hi,
    std::int32_t& a_even, std::int32_t& a_odd, std::int32_t& sum_a) {
    const std::uint32_t ae =
        (a_lo & 0x000000FFu) |
        ((a_lo >> 8) & 0x0000FF00u) |
        ((a_hi << 16) & 0x00FF0000u) |
        ((a_hi << 8) & 0xFF000000u);
    const std::uint32_t ao =
        ((a_lo >> 8) & 0x000000FFu) |
        ((a_lo >> 16) & 0x0000FF00u) |
        ((a_hi << 8) & 0x00FF0000u) |
        (a_hi & 0xFF000000u);
    a_even = static_cast<std::int32_t>(ae);
    a_odd = static_cast<std::int32_t>(ao);
    sum_a += static_cast<std::int8_t>(a_lo & 0xFFu) +
             static_cast<std::int8_t>((a_lo >> 8) & 0xFFu) +
             static_cast<std::int8_t>((a_lo >> 16) & 0xFFu) +
             static_cast<std::int8_t>((a_lo >> 24) & 0xFFu) +
             static_cast<std::int8_t>(a_hi & 0xFFu) +
             static_cast<std::int8_t>((a_hi >> 8) & 0xFFu) +
             static_cast<std::int8_t>((a_hi >> 16) & 0xFFu) +
             static_cast<std::int8_t>((a_hi >> 24) & 0xFFu);
}

SYCL_ESIMD_FUNCTION inline void pack_i2_act_quad(
    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
    std::int32_t& ap0, std::int32_t& ap1, std::int32_t& ap2, std::int32_t& ap3,
    std::int32_t& sum_a) {
    ap0 = static_cast<std::int32_t>(
        (a0 & 0x000000FFu) |
        ((a1 & 0x000000FFu) << 8) |
        ((a2 & 0x000000FFu) << 16) |
        ((a3 & 0x000000FFu) << 24));
    ap1 = static_cast<std::int32_t>(
        ((a0 >> 8) & 0x000000FFu) |
        (a1 & 0x0000FF00u) |
        ((a2 & 0x0000FF00u) << 8) |
        ((a3 & 0x0000FF00u) << 16));
    ap2 = static_cast<std::int32_t>(
        ((a0 >> 16) & 0x000000FFu) |
        ((a1 >> 8) & 0x0000FF00u) |
        (a2 & 0x00FF0000u) |
        ((a3 & 0x00FF0000u) << 8));
    ap3 = static_cast<std::int32_t>(
        ((a0 >> 24) & 0x000000FFu) |
        ((a1 >> 16) & 0x0000FF00u) |
        ((a2 >> 8) & 0x00FF0000u) |
        (a3 & 0xFF000000u));
    auto sum4 = [](std::uint32_t v) -> std::int32_t {
        return static_cast<std::int8_t>(v & 0xFFu) +
               static_cast<std::int8_t>((v >> 8) & 0xFFu) +
               static_cast<std::int8_t>((v >> 16) & 0xFFu) +
               static_cast<std::int8_t>((v >> 24) & 0xFFu);
    };
    sum_a += sum4(a0) + sum4(a1) + sum4(a2) + sum4(a3);
}

template <unsigned B, std::size_t R, std::size_t KS>
sycl::event submit_pc_esimd_dp4a(
    sycl::queue& queue, std::size_t outputs, std::size_t inputs,
    const std::int8_t* a_q, const float* a_scale,
    const std::uint32_t* weights, float* c,
    const std::vector<sycl::event>& deps) {
    static_assert(B == 4 || B == 8);
    static_assert(R >= 1 && R <= 6);
    constexpr std::size_t per_word = 32u / B;
    const std::size_t tiles = blocks(outputs, tile_n);
    const std::size_t k_pad = blocks(inputs, 32) * 32;
    const std::size_t k_words = k_pad / per_word;
    const std::size_t tile_words = (1u + k_words) * tile_n;
    const std::size_t k_chunks = k_words / 4u; // 32 K (i4) or 16 K (i8) per 256B load

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<2>({tiles, KS}, {1, KS}),
            [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                constexpr std::uint32_t slm_bytes = static_cast<std::uint32_t>(KS * R * tile_n * sizeof(std::int32_t));
                if constexpr (KS > 1) es::slm_init<slm_bytes>();

                const std::size_t nt = item.get_group(0);
                const std::size_t ks = item.get_local_id(1);
                const std::uint32_t* w_tile = weights + nt * tile_words;
                const std::uint32_t* w_data_u = w_tile + tile_n;

                es::simd<std::int32_t, 16> acc[R];
                std::int32_t sum_a[R];
                #pragma unroll
                for (std::size_t r = 0; r < R; ++r) {
                    acc[r] = 0;
                    sum_a[r] = 0;
                }

                if constexpr (B == 4) {
                    for (std::size_t ch = ks; ch < k_chunks; ch += KS) {
                        auto w64 = es::block_load<std::uint32_t, 64>(w_data_u + ch * 64u);
                        std::int32_t ae[R][4];
                        std::int32_t ao[R][4];
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) {
                            auto a8 = es::block_load<std::uint32_t, 8>(
                                reinterpret_cast<const std::uint32_t*>(a_q + r * inputs + ch * 32u));
                            #pragma unroll
                            for (std::size_t w = 0; w < 4; ++w) {
                                pack_i4_act_pair(a8[w * 2u], a8[w * 2u + 1u], ae[r][w], ao[r][w], sum_a[r]);
                            }
                        }
                        #pragma unroll
                        for (std::size_t w = 0; w < 4; ++w) {
                            es::simd<std::uint32_t, 16> wx = w64.template select<16, 1>(w * 16u).read() ^ 0x88888888u;
                            es::simd<std::int32_t, 16> we = es::simd<std::int32_t, 16>(wx & 0x0F0F0F0Fu);
                            es::simd<std::int32_t, 16> wo = es::simd<std::int32_t, 16>((wx >> 4) & 0x0F0F0F0Fu);
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                    acc[r], we, es::simd<std::int32_t, 16>(ae[r][w]));
                                acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                    acc[r], wo, es::simd<std::int32_t, 16>(ao[r][w]));
                            }
                        }
                    }
                    #pragma unroll
                    for (std::size_t r = 0; r < R; ++r) acc[r] -= 8 * sum_a[r];
                } else {
                    const std::int32_t* w_data = reinterpret_cast<const std::int32_t*>(w_data_u);
                    for (std::size_t ch = ks; ch < k_chunks; ch += KS) {
                        auto w64 = es::block_load<std::int32_t, 64>(w_data + ch * 64u);
                        auto w0 = w64.template select<16, 1>(0).read();
                        auto w1 = w64.template select<16, 1>(16).read();
                        auto w2 = w64.template select<16, 1>(32).read();
                        auto w3 = w64.template select<16, 1>(48).read();
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) {
                            auto a4 = es::block_load<std::int32_t, 4>(
                                reinterpret_cast<const std::int32_t*>(a_q + r * inputs + ch * 16u));
                            acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                acc[r], w0, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[0])));
                            acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                acc[r], w1, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[1])));
                            acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                acc[r], w2, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[2])));
                            acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                acc[r], w3, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[3])));
                        }
                    }
                }

                if constexpr (KS > 1) {
                    #pragma unroll
                    for (std::size_t r = 0; r < R; ++r) {
                        es::slm_block_store<std::int32_t, 16>(
                            static_cast<std::uint32_t>((ks * R + r) * 16u * sizeof(std::int32_t)), acc[r]);
                    }
                    es::barrier();
                }

                if (ks == 0) {
                    auto ws = es::block_load<float, 16>(reinterpret_cast<const float*>(w_tile));
                    const std::size_t out_col = nt * tile_n;
                    #pragma unroll
                    for (std::size_t r = 0; r < R; ++r) {
                        es::simd<std::int32_t, 16> sum = acc[r];
                        if constexpr (KS > 1) {
                            #pragma unroll
                            for (std::size_t s = 1; s < KS; ++s) {
                                sum += es::slm_block_load<std::int32_t, 16>(
                                    static_cast<std::uint32_t>((s * R + r) * 16u * sizeof(std::int32_t)));
                            }
                        }
                        es::simd<float, 16> vf = es::simd<float, 16>(sum) * (ws * a_scale[r]);
                        if (out_col + 16u <= outputs) {
                            es::block_store<float, 16>(c + r * outputs + out_col, vf);
                        } else {
                            for (std::size_t i = 0; i < 16u && out_col + i < outputs; ++i) {
                                c[r * outputs + out_col + i] = static_cast<float>(vf[i]);
                            }
                        }
                    }
                }
            });
    });
}

template <std::size_t R>
sycl::event submit_pc_esimd_dp4a_multi4(
    sycl::queue& queue, std::size_t inputs,
    const std::int8_t* a_q, const float* a_scale,
    const PcXveProj& p0, const PcXveProj& p1, const PcXveProj& p2, const PcXveProj& p3,
    const std::vector<sycl::event>& deps) {
    static_assert(R >= 1 && R <= 6);
    const std::size_t t0 = blocks(p0.outputs, tile_n);
    const std::size_t t1 = blocks(p1.outputs, tile_n);
    const std::size_t t2 = blocks(p2.outputs, tile_n);
    const std::size_t t3 = blocks(p3.outputs, tile_n);
    const std::size_t total_tiles = t0 + t1 + t2 + t3;
    const std::size_t k_pad = blocks(inputs, 32) * 32;
    const std::size_t k_words8 = k_pad / 4u;
    const std::size_t tile_words8 = (1u + k_words8) * tile_n;
    const std::size_t k_chunks8 = k_words8 / 4u;
    const std::size_t k_words4 = k_pad / 8u;
    const std::size_t tile_words4 = (1u + k_words4) * tile_n;
    const std::size_t k_chunks4 = k_words4 / 4u;
    constexpr std::size_t tiles_per_wg = 8u;
    const std::size_t wgs = blocks(total_tiles, tiles_per_wg);

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<1>({wgs * tiles_per_wg}, {tiles_per_wg}),
            [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                const std::size_t gnt = item.get_global_id(0);
                if (gnt >= total_tiles) return;
                const std::uint32_t* weights = nullptr;
                float* out = nullptr;
                std::size_t outputs = 0;
                std::size_t nt = 0;
                Bits pbits = Bits::i8;
                if (gnt < t0) {
                    weights = p0.weights; out = p0.out; outputs = p0.outputs; nt = gnt; pbits = p0.bits;
                } else if (gnt < t0 + t1) {
                    weights = p1.weights; out = p1.out; outputs = p1.outputs; nt = gnt - t0; pbits = p1.bits;
                } else if (gnt < t0 + t1 + t2) {
                    weights = p2.weights; out = p2.out; outputs = p2.outputs; nt = gnt - t0 - t1; pbits = p2.bits;
                } else {
                    weights = p3.weights; out = p3.out; outputs = p3.outputs; nt = gnt - t0 - t1 - t2; pbits = p3.bits;
                }

                const std::uint32_t* w_tile = weights + nt * (pbits == Bits::i4 ? tile_words4 : tile_words8);
                const std::uint32_t* w_data_u = w_tile + tile_n;

                es::simd<std::int32_t, 16> acc[R];
                #pragma unroll
                for (std::size_t r = 0; r < R; ++r) acc[r] = 0;

                if (pbits == Bits::i4) {
                    std::int32_t sum_a[R];
                    #pragma unroll
                    for (std::size_t r = 0; r < R; ++r) sum_a[r] = 0;
                    for (std::size_t ch = 0; ch < k_chunks4; ++ch) {
                        auto w64 = es::block_load<std::uint32_t, 64>(w_data_u + ch * 64u);
                        std::int32_t ae[R][4];
                        std::int32_t ao[R][4];
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) {
                            auto a8 = es::block_load<std::uint32_t, 8>(
                                reinterpret_cast<const std::uint32_t*>(a_q + r * inputs + ch * 32u));
                            #pragma unroll
                            for (std::size_t w = 0; w < 4; ++w) {
                                pack_i4_act_pair(a8[w * 2u], a8[w * 2u + 1u], ae[r][w], ao[r][w], sum_a[r]);
                            }
                        }
                        #pragma unroll
                        for (std::size_t w = 0; w < 4; ++w) {
                            es::simd<std::uint32_t, 16> wx = w64.template select<16, 1>(w * 16u).read() ^ 0x88888888u;
                            es::simd<std::int32_t, 16> we = es::simd<std::int32_t, 16>(wx & 0x0F0F0F0Fu);
                            es::simd<std::int32_t, 16> wo = es::simd<std::int32_t, 16>((wx >> 4) & 0x0F0F0F0Fu);
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                    acc[r], we, es::simd<std::int32_t, 16>(ae[r][w]));
                                acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                    acc[r], wo, es::simd<std::int32_t, 16>(ao[r][w]));
                            }
                        }
                    }
                    #pragma unroll
                    for (std::size_t r = 0; r < R; ++r) acc[r] -= 8 * sum_a[r];
                } else {
                    const std::int32_t* w_data = reinterpret_cast<const std::int32_t*>(w_data_u);
                    for (std::size_t ch = 0; ch < k_chunks8; ++ch) {
                        auto w64 = es::block_load<std::int32_t, 64>(w_data + ch * 64u);
                        auto w0 = w64.template select<16, 1>(0).read();
                        auto w1 = w64.template select<16, 1>(16).read();
                        auto w2 = w64.template select<16, 1>(32).read();
                        auto w3 = w64.template select<16, 1>(48).read();
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) {
                            auto a4 = es::block_load<std::int32_t, 4>(
                                reinterpret_cast<const std::int32_t*>(a_q + r * inputs + ch * 16u));
                            acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                acc[r], w0, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[0])));
                            acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                acc[r], w1, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[1])));
                            acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                acc[r], w2, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[2])));
                            acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                acc[r], w3, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[3])));
                        }
                    }
                }

                auto ws = es::block_load<float, 16>(reinterpret_cast<const float*>(w_tile));
                const std::size_t out_col = nt * tile_n;
                #pragma unroll
                for (std::size_t r = 0; r < R; ++r) {
                    es::simd<float, 16> vf = es::simd<float, 16>(acc[r]) * (ws * a_scale[r]);
                    if (out_col + 16u <= outputs) {
                        es::block_store<float, 16>(out + r * outputs + out_col, vf);
                    } else {
                        for (std::size_t i = 0; i < 16u && out_col + i < outputs; ++i) {
                            out[r * outputs + out_col + i] = static_cast<float>(vf[i]);
                        }
                    }
                }
            });
    });
}

template <unsigned B, std::size_t KS = 8, int I2Mode = 0>
sycl::event submit_fused_swiglu_pc_dp4a_multi_dev(
    sycl::queue& queue, std::size_t intermediate, std::size_t inputs,
    const XveMultiSwigluJob* jobs_dev, std::size_t job_count,
    const std::int8_t* a_q_slots, const float* a_scale_slots,
    Activation* mid_bf_slots,
    const std::vector<sycl::event>& deps) {
    static_assert(B == 2 || B == 4 || B == 8);
    constexpr std::size_t per_word = 32u / B;
    constexpr bool is_vq4d = (B == 2 && I2Mode == 2);
    const std::size_t tiles = blocks(intermediate, tile_n);
    const std::size_t k_pad = blocks(inputs, 32) * 32;
    const std::size_t k_words = k_pad / per_word;
    const std::size_t tile_words = (1u + k_words) * tile_n;
    const std::size_t k_chunks = k_words / 4u; // 64 K (i2), 32 K (i4), or 16 K (i8) per 256B load

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<3>({job_count, tiles, KS}, {1, 1, KS}),
            [=](sycl::nd_item<3> item) SYCL_ESIMD_KERNEL {
                constexpr std::uint32_t slm_bytes = static_cast<std::uint32_t>(KS * 8u * tile_n * sizeof(std::int32_t));
                constexpr std::uint32_t lut_slm_off = slm_bytes;
                constexpr std::uint32_t total_slm = slm_bytes + (is_vq4d ? 1024u : 0u);
                es::slm_init<total_slm>();

                const std::size_t j = item.get_group(0);
                const std::size_t nt = item.get_group(1);
                const std::size_t ks = item.get_local_id(2);
                const XveMultiSwigluJob job = jobs_dev[j];
                const std::size_t cnt = job.count;
                if (!job.gate_weights || !job.up_weights || !cnt) return;

                if constexpr (is_vq4d) {
                    constexpr std::uint32_t per_t = static_cast<std::uint32_t>(256u / KS);
                    es::simd<std::uint32_t, per_t> chunk;
                    #pragma unroll
                    for (std::uint32_t i = 0; i < per_t; ++i) {
                        chunk[i] = k_vq4d_lut[static_cast<std::uint32_t>(ks) * per_t + i];
                    }
                    es::slm_block_store<std::uint32_t, per_t>(
                        lut_slm_off + static_cast<std::uint32_t>(ks) * per_t * 4u, chunk);
                    es::barrier();
                }

                const std::uint32_t* g_tile = job.gate_weights + nt * tile_words;
                const std::uint32_t* u_tile = job.up_weights + nt * tile_words;
                const std::uint32_t* g_data = g_tile + tile_n;
                const std::uint32_t* u_data = u_tile + tile_n;

                auto run_cnt = [&]<std::size_t R>() SYCL_ESIMD_FUNCTION {
                    es::simd<std::int32_t, 16> g_acc[R];
                    es::simd<std::int32_t, 16> u_acc[R];
                    std::int32_t sum_a[R];
                    #pragma unroll
                    for (std::size_t r = 0; r < R; ++r) {
                        g_acc[r] = 0;
                        u_acc[r] = 0;
                        sum_a[r] = 0;
                    }

                    if constexpr (is_vq4d) {
                        for (std::size_t ch = ks; ch < k_chunks; ch += KS) {
                            auto gw64 = es::block_load<std::uint32_t, 64>(g_data + ch * 64u);
                            auto uw64 = es::block_load<std::uint32_t, 64>(u_data + ch * 64u);
                            es::simd<std::int32_t, 16> a16[R];
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                const std::size_t in_r = job.in_slot[r];
                                a16[r] = es::block_load<std::int32_t, 16>(
                                    reinterpret_cast<const std::int32_t*>(a_q_slots + in_r * inputs + ch * 64u));
                            }
                            #pragma unroll
                            for (std::size_t w = 0; w < 4; ++w) {
                                es::simd<std::uint32_t, 16> gw = gw64.template select<16, 1>(w * 16u).read();
                                es::simd<std::uint32_t, 16> uw = uw64.template select<16, 1>(w * 16u).read();
                                #pragma unroll
                                for (std::size_t p = 0; p < 4; ++p) {
                                    es::simd<std::uint32_t, 16> g_off = ((gw >> (p * 8u)) & 0xFFu) * 4u + lut_slm_off;
                                    es::simd<std::uint32_t, 16> u_off = ((uw >> (p * 8u)) & 0xFFu) * 4u + lut_slm_off;
                                    es::simd<std::int32_t, 16> gp = es::slm_gather<std::int32_t, 16>(g_off);
                                    es::simd<std::int32_t, 16> up = es::slm_gather<std::int32_t, 16>(u_off);
                                    #pragma unroll
                                    for (std::size_t r = 0; r < R; ++r) {
                                        auto av = es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a16[r][w * 4u + p]));
                                        g_acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(g_acc[r], gp, av);
                                        u_acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(u_acc[r], up, av);
                                    }
                                }
                            }
                        }
                    } else if constexpr (B == 2) {
                        for (std::size_t ch = ks; ch < k_chunks; ch += KS) {
                            auto gw64 = es::block_load<std::uint32_t, 64>(g_data + ch * 64u);
                            auto uw64 = es::block_load<std::uint32_t, 64>(u_data + ch * 64u);
                            std::int32_t ap[R][4][4];
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                const std::size_t in_r = job.in_slot[r];
                                auto a16 = es::block_load<std::uint32_t, 16>(
                                    reinterpret_cast<const std::uint32_t*>(a_q_slots + in_r * inputs + ch * 64u));
                                #pragma unroll
                                for (std::size_t w = 0; w < 4; ++w) {
                                    pack_i2_act_quad(a16[w * 4u], a16[w * 4u + 1u], a16[w * 4u + 2u], a16[w * 4u + 3u],
                                                     ap[r][w][0], ap[r][w][1], ap[r][w][2], ap[r][w][3], sum_a[r]);
                                }
                            }
                            #pragma unroll
                            for (std::size_t w = 0; w < 4; ++w) {
                                es::simd<std::uint32_t, 16> gx = gw64.template select<16, 1>(w * 16u).read() ^ 0xAAAAAAAAu;
                                es::simd<std::uint32_t, 16> ux = uw64.template select<16, 1>(w * 16u).read() ^ 0xAAAAAAAAu;
                                #pragma unroll
                                for (std::size_t p = 0; p < 4; ++p) {
                                    es::simd<std::int32_t, 16> gp = es::simd<std::int32_t, 16>((gx >> (p * 2u)) & 0x03030303u);
                                    es::simd<std::int32_t, 16> up = es::simd<std::int32_t, 16>((ux >> (p * 2u)) & 0x03030303u);
                                    #pragma unroll
                                    for (std::size_t r = 0; r < R; ++r) {
                                        auto av = es::simd<std::int32_t, 16>(ap[r][w][p]);
                                        g_acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(g_acc[r], gp, av);
                                        u_acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(u_acc[r], up, av);
                                    }
                                }
                            }
                        }
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) {
                            if constexpr (I2Mode == 1) {
                                const std::int32_t corr = 3 * sum_a[r];
                                g_acc[r] = g_acc[r] * 2 - corr;
                                u_acc[r] = u_acc[r] * 2 - corr;
                            } else {
                                const std::int32_t corr = 2 * sum_a[r];
                                g_acc[r] -= corr;
                                u_acc[r] -= corr;
                            }
                        }
                    } else if constexpr (B == 4) {
                        for (std::size_t ch = ks; ch < k_chunks; ch += KS) {
                            auto gw64 = es::block_load<std::uint32_t, 64>(g_data + ch * 64u);
                            auto uw64 = es::block_load<std::uint32_t, 64>(u_data + ch * 64u);
                            std::int32_t ae[R][4];
                            std::int32_t ao[R][4];
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                const std::size_t in_r = job.in_slot[r];
                                auto a8 = es::block_load<std::uint32_t, 8>(
                                    reinterpret_cast<const std::uint32_t*>(a_q_slots + in_r * inputs + ch * 32u));
                                #pragma unroll
                                for (std::size_t w = 0; w < 4; ++w) {
                                    pack_i4_act_pair(a8[w * 2u], a8[w * 2u + 1u], ae[r][w], ao[r][w], sum_a[r]);
                                }
                            }
                            #pragma unroll
                            for (std::size_t w = 0; w < 4; ++w) {
                                es::simd<std::uint32_t, 16> gx = gw64.template select<16, 1>(w * 16u).read() ^ 0x88888888u;
                                es::simd<std::int32_t, 16> ge = es::simd<std::int32_t, 16>(gx & 0x0F0F0F0Fu);
                                es::simd<std::int32_t, 16> go = es::simd<std::int32_t, 16>((gx >> 4) & 0x0F0F0F0Fu);
                                es::simd<std::uint32_t, 16> ux = uw64.template select<16, 1>(w * 16u).read() ^ 0x88888888u;
                                es::simd<std::int32_t, 16> ue = es::simd<std::int32_t, 16>(ux & 0x0F0F0F0Fu);
                                es::simd<std::int32_t, 16> uo = es::simd<std::int32_t, 16>((ux >> 4) & 0x0F0F0F0Fu);
                                #pragma unroll
                                for (std::size_t r = 0; r < R; ++r) {
                                    auto ave = es::simd<std::int32_t, 16>(ae[r][w]);
                                    auto avo = es::simd<std::int32_t, 16>(ao[r][w]);
                                    g_acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(g_acc[r], ge, ave);
                                    g_acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(g_acc[r], go, avo);
                                    u_acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(u_acc[r], ue, ave);
                                    u_acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(u_acc[r], uo, avo);
                                }
                            }
                        }
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) {
                            const std::int32_t corr = 8 * sum_a[r];
                            g_acc[r] -= corr;
                            u_acc[r] -= corr;
                        }
                    } else {
                        for (std::size_t ch = ks; ch < k_chunks; ch += KS) {
                            auto gw64 = es::block_load<std::int32_t, 64>(reinterpret_cast<const std::int32_t*>(g_data) + ch * 64u);
                            auto uw64 = es::block_load<std::int32_t, 64>(reinterpret_cast<const std::int32_t*>(u_data) + ch * 64u);
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                const std::size_t in_r = job.in_slot[r];
                                auto a4 = es::block_load<std::int32_t, 4>(
                                    reinterpret_cast<const std::int32_t*>(a_q_slots + in_r * inputs + ch * 16u));
                                #pragma unroll
                                for (std::size_t w = 0; w < 4; ++w) {
                                    auto av = es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[w]));
                                    g_acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                        g_acc[r], gw64.template select<16, 1>(w * 16u).read(), av);
                                    u_acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                        u_acc[r], uw64.template select<16, 1>(w * 16u).read(), av);
                                }
                            }
                        }
                    }

                    #pragma unroll
                    for (std::size_t r = 0; r < R; ++r) {
                        es::slm_block_store<std::int32_t, 16>(
                            static_cast<std::uint32_t>((ks * (2u * R) + r) * 16u * sizeof(std::int32_t)), g_acc[r]);
                        es::slm_block_store<std::int32_t, 16>(
                            static_cast<std::uint32_t>((ks * (2u * R) + R + r) * 16u * sizeof(std::int32_t)), u_acc[r]);
                    }
                    es::barrier();

                    if (ks == 0) {
                        auto gs = es::block_load<float, 16>(reinterpret_cast<const float*>(g_tile));
                        auto us = es::block_load<float, 16>(reinterpret_cast<const float*>(u_tile));
                        const std::size_t out_col = nt * tile_n;
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) {
                            es::simd<std::int32_t, 16> gsum = g_acc[r];
                            es::simd<std::int32_t, 16> usum = u_acc[r];
                            #pragma unroll
                            for (std::size_t s = 1; s < KS; ++s) {
                                gsum += es::slm_block_load<std::int32_t, 16>(
                                    static_cast<std::uint32_t>((s * (2u * R) + r) * 16u * sizeof(std::int32_t)));
                                usum += es::slm_block_load<std::int32_t, 16>(
                                    static_cast<std::uint32_t>((s * (2u * R) + R + r) * 16u * sizeof(std::int32_t)));
                            }
                            const float as = a_scale_slots[job.in_slot[r]];
                            es::simd<float, 16> gv = es::simd<float, 16>(gsum) * (gs * as);
                            es::simd<float, 16> uv = es::simd<float, 16>(usum) * (us * as);
                            es::simd<float, 16> sv = eval_sigmoid(gv) * gv * uv;
                            es::simd<Activation, 16> out_bf = sv;
                            const std::size_t out_slot = job.out_slot[r];
                            if (out_col + 16u <= intermediate) {
                                es::block_store<Activation, 16>(mid_bf_slots + out_slot * intermediate + out_col, out_bf);
                            } else {
                                for (std::size_t i = 0; i < 16u && out_col + i < intermediate; ++i) {
                                    mid_bf_slots[out_slot * intermediate + out_col + i] = out_bf[i];
                                }
                            }
                        }
                    }
                };

                if (cnt == 1)      run_cnt.template operator()<1>();
                else if (cnt == 2) run_cnt.template operator()<2>();
                else if (cnt == 3) run_cnt.template operator()<3>();
                else               run_cnt.template operator()<4>();
            });
    });
}

template <unsigned B, int I2Mode = 0>
sycl::event submit_multiply_indirect_pc_dp4a_multi_dev(
    sycl::queue& queue, std::size_t outputs, std::size_t inputs,
    const XveMultiDownJob* jobs_dev, std::size_t job_count,
    const std::int8_t* mid_q_slots, const float* mid_scale_slots,
    float* exp_out_base,
    const std::vector<sycl::event>& deps) {
    static_assert(B == 2 || B == 4 || B == 8);
    constexpr std::size_t per_word = 32u / B;
    constexpr bool is_vq4d = (B == 2 && I2Mode == 2);
    const std::size_t tiles = blocks(outputs, tile_n);
    const std::size_t k_pad = blocks(inputs, 32) * 32;
    const std::size_t k_words = k_pad / per_word;
    const std::size_t tile_words = (1u + k_words) * tile_n;
    const std::size_t k_chunks = k_words / 4u;
    constexpr std::size_t tiles_per_wg = 8u;
    const std::size_t tile_wgs = blocks(tiles, tiles_per_wg);

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<2>({job_count, tile_wgs * tiles_per_wg}, {1, tiles_per_wg}),
            [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                if constexpr (is_vq4d) {
                    es::slm_init<1024u>();
                    const std::uint32_t lid = static_cast<std::uint32_t>(item.get_local_id(1));
                    constexpr std::uint32_t per_t = static_cast<std::uint32_t>(256u / tiles_per_wg);
                    es::simd<std::uint32_t, per_t> chunk;
                    #pragma unroll
                    for (std::uint32_t i = 0; i < per_t; ++i) {
                        chunk[i] = k_vq4d_lut[lid * per_t + i];
                    }
                    es::slm_block_store<std::uint32_t, per_t>(lid * per_t * 4u, chunk);
                    es::barrier();
                }
                const std::size_t j = item.get_group(0);
                const std::size_t nt = item.get_global_id(1);
                if (nt >= tiles) return;
                const XveMultiDownJob job = jobs_dev[j];
                const std::size_t cnt = job.count;
                if (!job.down_weights || !cnt) return;

                const std::uint32_t* w_tile = job.down_weights + nt * tile_words;
                const std::uint32_t* w_data = w_tile + tile_n;

                auto run_cnt = [&]<std::size_t R>() SYCL_ESIMD_FUNCTION {
                    es::simd<std::int32_t, 16> acc[R];
                    std::int32_t sum_a[R];
                    #pragma unroll
                    for (std::size_t r = 0; r < R; ++r) {
                        acc[r] = 0;
                        sum_a[r] = 0;
                    }

                    if constexpr (is_vq4d) {
                        for (std::size_t ch = 0; ch < k_chunks; ++ch) {
                            auto w64 = es::block_load<std::uint32_t, 64>(w_data + ch * 64u);
                            es::simd<std::int32_t, 16> a16[R];
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                const std::size_t in_r = job.in_slot[r];
                                a16[r] = es::block_load<std::int32_t, 16>(
                                    reinterpret_cast<const std::int32_t*>(mid_q_slots + in_r * inputs + ch * 64u));
                            }
                            #pragma unroll
                            for (std::size_t w = 0; w < 4; ++w) {
                                es::simd<std::uint32_t, 16> ww = w64.template select<16, 1>(w * 16u).read();
                                #pragma unroll
                                for (std::size_t p = 0; p < 4; ++p) {
                                    es::simd<std::uint32_t, 16> w_off = ((ww >> (p * 8u)) & 0xFFu) * 4u;
                                    es::simd<std::int32_t, 16> wp = es::slm_gather<std::int32_t, 16>(w_off);
                                    #pragma unroll
                                    for (std::size_t r = 0; r < R; ++r) {
                                        acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                            acc[r], wp, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a16[r][w * 4u + p])));
                                    }
                                }
                            }
                        }
                    } else if constexpr (B == 2) {
                        for (std::size_t ch = 0; ch < k_chunks; ++ch) {
                            auto w64 = es::block_load<std::uint32_t, 64>(w_data + ch * 64u);
                            std::int32_t ap[R][4][4];
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                const std::size_t in_r = job.in_slot[r];
                                auto a16 = es::block_load<std::uint32_t, 16>(
                                    reinterpret_cast<const std::uint32_t*>(mid_q_slots + in_r * inputs + ch * 64u));
                                #pragma unroll
                                for (std::size_t w = 0; w < 4; ++w) {
                                    pack_i2_act_quad(a16[w * 4u], a16[w * 4u + 1u], a16[w * 4u + 2u], a16[w * 4u + 3u],
                                                     ap[r][w][0], ap[r][w][1], ap[r][w][2], ap[r][w][3], sum_a[r]);
                                }
                            }
                            #pragma unroll
                            for (std::size_t w = 0; w < 4; ++w) {
                                es::simd<std::uint32_t, 16> wx = w64.template select<16, 1>(w * 16u).read() ^ 0xAAAAAAAAu;
                                #pragma unroll
                                for (std::size_t p = 0; p < 4; ++p) {
                                    es::simd<std::int32_t, 16> wp = es::simd<std::int32_t, 16>((wx >> (p * 2u)) & 0x03030303u);
                                    #pragma unroll
                                    for (std::size_t r = 0; r < R; ++r) {
                                        acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                            acc[r], wp, es::simd<std::int32_t, 16>(ap[r][w][p]));
                                    }
                                }
                            }
                        }
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) {
                            if constexpr (I2Mode == 1) {
                                acc[r] = acc[r] * 2 - 3 * sum_a[r];
                            } else {
                                acc[r] -= 2 * sum_a[r];
                            }
                        }
                    } else if constexpr (B == 4) {
                        for (std::size_t ch = 0; ch < k_chunks; ++ch) {
                            auto w64 = es::block_load<std::uint32_t, 64>(w_data + ch * 64u);
                            std::int32_t ae[R][4];
                            std::int32_t ao[R][4];
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                const std::size_t in_r = job.in_slot[r];
                                auto a8 = es::block_load<std::uint32_t, 8>(
                                    reinterpret_cast<const std::uint32_t*>(mid_q_slots + in_r * inputs + ch * 32u));
                                #pragma unroll
                                for (std::size_t w = 0; w < 4; ++w) {
                                    pack_i4_act_pair(a8[w * 2u], a8[w * 2u + 1u], ae[r][w], ao[r][w], sum_a[r]);
                                }
                            }
                            #pragma unroll
                            for (std::size_t w = 0; w < 4; ++w) {
                                es::simd<std::uint32_t, 16> wx = w64.template select<16, 1>(w * 16u).read() ^ 0x88888888u;
                                es::simd<std::int32_t, 16> we = es::simd<std::int32_t, 16>(wx & 0x0F0F0F0Fu);
                                es::simd<std::int32_t, 16> wo = es::simd<std::int32_t, 16>((wx >> 4) & 0x0F0F0F0Fu);
                                #pragma unroll
                                for (std::size_t r = 0; r < R; ++r) {
                                    acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                        acc[r], we, es::simd<std::int32_t, 16>(ae[r][w]));
                                    acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                        acc[r], wo, es::simd<std::int32_t, 16>(ao[r][w]));
                                }
                            }
                        }
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) acc[r] -= 8 * sum_a[r];
                    } else {
                        for (std::size_t ch = 0; ch < k_chunks; ++ch) {
                            auto w64 = es::block_load<std::int32_t, 64>(reinterpret_cast<const std::int32_t*>(w_data) + ch * 64u);
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                const std::size_t in_r = job.in_slot[r];
                                auto a4 = es::block_load<std::int32_t, 4>(
                                    reinterpret_cast<const std::int32_t*>(mid_q_slots + in_r * inputs + ch * 16u));
                                #pragma unroll
                                for (std::size_t w = 0; w < 4; ++w) {
                                    acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                        acc[r], w64.template select<16, 1>(w * 16u).read(),
                                        es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[w])));
                                }
                            }
                        }
                    }

                    auto ws = es::block_load<float, 16>(reinterpret_cast<const float*>(w_tile));
                    const std::size_t out_col = nt * tile_n;
                    #pragma unroll
                    for (std::size_t r = 0; r < R; ++r) {
                        const float as = mid_scale_slots[job.in_slot[r]];
                        es::simd<float, 16> vf = es::simd<float, 16>(acc[r]) * (ws * as);
                        float* dst = exp_out_base + static_cast<std::size_t>(job.out_slot[r]) * outputs;
                        if (out_col + 16u <= outputs) {
                            es::block_store<float, 16>(dst + out_col, vf);
                        } else {
                            for (std::size_t i = 0; i < 16u && out_col + i < outputs; ++i) {
                                dst[out_col + i] = static_cast<float>(vf[i]);
                            }
                        }
                    }
                };

                if (cnt == 1)      run_cnt.template operator()<1>();
                else if (cnt == 2) run_cnt.template operator()<2>();
                else if (cnt == 3) run_cnt.template operator()<3>();
                else               run_cnt.template operator()<4>();
            });
    });
}

template <unsigned B, std::size_t R, std::size_t KS = 8>
sycl::event submit_fused_swiglu_pc_dp4a_gemv(
    sycl::queue& queue, std::size_t intermediate, std::size_t inputs,
    const std::int8_t* a_q, const float* a_scale,
    const std::uint32_t* gate_weights, const std::uint32_t* up_weights,
    Activation* mid_bf, const std::vector<sycl::event>& deps) {
    static_assert(B == 4 || B == 8);
    static_assert(R >= 1 && R <= 6);
    constexpr std::size_t per_word = 32u / B;
    const std::size_t tiles = blocks(intermediate, tile_n);
    const std::size_t k_pad = blocks(inputs, 32) * 32;
    const std::size_t k_words = k_pad / per_word;
    const std::size_t tile_words = (1u + k_words) * tile_n;
    const std::size_t k_chunks = k_words / 4u;

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<2>({tiles, KS}, {1, KS}),
            [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                constexpr std::uint32_t slm_bytes = static_cast<std::uint32_t>(KS * 2u * R * tile_n * sizeof(std::int32_t));
                es::slm_init<slm_bytes>();

                const std::size_t nt = item.get_group(0);
                const std::size_t ks = item.get_local_id(1);
                const std::uint32_t* g_tile = gate_weights + nt * tile_words;
                const std::uint32_t* u_tile = up_weights + nt * tile_words;
                const std::uint32_t* g_data = g_tile + tile_n;
                const std::uint32_t* u_data = u_tile + tile_n;

                es::simd<std::int32_t, 16> g_acc[R], u_acc[R];
                std::int32_t sum_a[R];
                #pragma unroll
                for (std::size_t r = 0; r < R; ++r) { g_acc[r] = 0; u_acc[r] = 0; sum_a[r] = 0; }

                if constexpr (B == 4) {
                    for (std::size_t ch = ks; ch < k_chunks; ch += KS) {
                        auto wg64 = es::block_load<std::uint32_t, 64>(g_data + ch * 64u);
                        auto wu64 = es::block_load<std::uint32_t, 64>(u_data + ch * 64u);
                        std::int32_t ae[R][4], ao[R][4];
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) {
                            auto a8 = es::block_load<std::uint32_t, 8>(
                                reinterpret_cast<const std::uint32_t*>(a_q + r * inputs + ch * 32u));
                            #pragma unroll
                            for (std::size_t w = 0; w < 4; ++w) {
                                pack_i4_act_pair(a8[w * 2u], a8[w * 2u + 1u], ae[r][w], ao[r][w], sum_a[r]);
                            }
                        }
                        #pragma unroll
                        for (std::size_t w = 0; w < 4; ++w) {
                            es::simd<std::uint32_t, 16> gx = wg64.template select<16, 1>(w * 16u).read() ^ 0x88888888u;
                            es::simd<std::uint32_t, 16> ux = wu64.template select<16, 1>(w * 16u).read() ^ 0x88888888u;
                            es::simd<std::int32_t, 16> ge = es::simd<std::int32_t, 16>(gx & 0x0F0F0F0Fu);
                            es::simd<std::int32_t, 16> go = es::simd<std::int32_t, 16>((gx >> 4) & 0x0F0F0F0Fu);
                            es::simd<std::int32_t, 16> ue = es::simd<std::int32_t, 16>(ux & 0x0F0F0F0Fu);
                            es::simd<std::int32_t, 16> uo = es::simd<std::int32_t, 16>((ux >> 4) & 0x0F0F0F0Fu);
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                es::simd<std::int32_t, 16> aev(ae[r][w]);
                                es::simd<std::int32_t, 16> aov(ao[r][w]);
                                g_acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(g_acc[r], ge, aev);
                                g_acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(g_acc[r], go, aov);
                                u_acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(u_acc[r], ue, aev);
                                u_acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(u_acc[r], uo, aov);
                            }
                        }
                    }
                    #pragma unroll
                    for (std::size_t r = 0; r < R; ++r) {
                        g_acc[r] -= 8 * sum_a[r];
                        u_acc[r] -= 8 * sum_a[r];
                    }
                } else {
                    const std::int32_t* gd = reinterpret_cast<const std::int32_t*>(g_data);
                    const std::int32_t* ud = reinterpret_cast<const std::int32_t*>(u_data);
                    for (std::size_t ch = ks; ch < k_chunks; ch += KS) {
                        auto wg64 = es::block_load<std::int32_t, 64>(gd + ch * 64u);
                        auto wu64 = es::block_load<std::int32_t, 64>(ud + ch * 64u);
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) {
                            auto a4 = es::block_load<std::int32_t, 4>(
                                reinterpret_cast<const std::int32_t*>(a_q + r * inputs + ch * 16u));
                            #pragma unroll
                            for (std::size_t w = 0; w < 4; ++w) {
                                es::simd<std::int32_t, 16> av(static_cast<std::int32_t>(a4[w]));
                                g_acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                    g_acc[r], wg64.template select<16, 1>(w * 16u).read(), av);
                                u_acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                    u_acc[r], wu64.template select<16, 1>(w * 16u).read(), av);
                            }
                        }
                    }
                }

                #pragma unroll
                for (std::size_t r = 0; r < R; ++r) {
                    es::slm_block_store<std::int32_t, 16>(
                        static_cast<std::uint32_t>((ks * (2u * R) + r) * 16u * sizeof(std::int32_t)), g_acc[r]);
                    es::slm_block_store<std::int32_t, 16>(
                        static_cast<std::uint32_t>((ks * (2u * R) + R + r) * 16u * sizeof(std::int32_t)), u_acc[r]);
                }
                es::barrier();

                if (ks == 0) {
                    auto gs = es::block_load<float, 16>(reinterpret_cast<const float*>(g_tile));
                    auto us = es::block_load<float, 16>(reinterpret_cast<const float*>(u_tile));
                    const std::size_t out_col = nt * tile_n;
                    #pragma unroll
                    for (std::size_t r = 0; r < R; ++r) {
                        es::simd<std::int32_t, 16> gsum = g_acc[r];
                        es::simd<std::int32_t, 16> usum = u_acc[r];
                        #pragma unroll
                        for (std::size_t s = 1; s < KS; ++s) {
                            gsum += es::slm_block_load<std::int32_t, 16>(
                                static_cast<std::uint32_t>((s * (2u * R) + r) * 16u * sizeof(std::int32_t)));
                            usum += es::slm_block_load<std::int32_t, 16>(
                                static_cast<std::uint32_t>((s * (2u * R) + R + r) * 16u * sizeof(std::int32_t)));
                        }
                        const float as = a_scale[r];
                        es::simd<float, 16> gv = es::simd<float, 16>(gsum) * (gs * as);
                        es::simd<float, 16> uv = es::simd<float, 16>(usum) * (us * as);
                        es::simd<float, 16> sv = eval_sigmoid(gv) * gv * uv;
                        es::simd<Activation, 16> out_bf = sv;
                        if (out_col + 16u <= intermediate) {
                            es::block_store<Activation, 16>(mid_bf + r * intermediate + out_col, out_bf);
                        } else {
                            for (std::size_t i = 0; i < 16u && out_col + i < intermediate; ++i) {
                                mid_bf[r * intermediate + out_col + i] = out_bf[i];
                            }
                        }
                    }
                }
            });
    });
}

} // namespace

sycl::event fused_swiglu_pc_dp4a_gemv(
    sycl::queue& queue, Bits bits, std::size_t rows,
    std::size_t intermediate, std::size_t inputs,
    const std::int8_t* a_q, const float* a_scale,
    const std::uint32_t* gate_weights, const std::uint32_t* up_weights,
    Activation* mid_bf, const std::vector<sycl::event>& deps) {
    if (!rows || rows > 6 || !intermediate || !inputs || (inputs % 32) != 0 ||
        !a_q || !a_scale || !gate_weights || !up_weights || !mid_bf ||
        (bits != Bits::i4 && bits != Bits::i8)) {
        throw std::invalid_argument("invalid fused_swiglu_pc_dp4a_gemv arguments");
    }
    auto dispatch_b = [&]<unsigned B>() {
        if (rows == 1) return submit_fused_swiglu_pc_dp4a_gemv<B, 1>(queue, intermediate, inputs, a_q, a_scale, gate_weights, up_weights, mid_bf, deps);
        if (rows == 2) return submit_fused_swiglu_pc_dp4a_gemv<B, 2>(queue, intermediate, inputs, a_q, a_scale, gate_weights, up_weights, mid_bf, deps);
        if (rows == 3) return submit_fused_swiglu_pc_dp4a_gemv<B, 3>(queue, intermediate, inputs, a_q, a_scale, gate_weights, up_weights, mid_bf, deps);
        if (rows == 4) return submit_fused_swiglu_pc_dp4a_gemv<B, 4>(queue, intermediate, inputs, a_q, a_scale, gate_weights, up_weights, mid_bf, deps);
        if (rows == 5) return submit_fused_swiglu_pc_dp4a_gemv<B, 5>(queue, intermediate, inputs, a_q, a_scale, gate_weights, up_weights, mid_bf, deps);
        return submit_fused_swiglu_pc_dp4a_gemv<B, 6>(queue, intermediate, inputs, a_q, a_scale, gate_weights, up_weights, mid_bf, deps);
    };
    if (bits == Bits::i4) return dispatch_b.template operator()<4>();
    return dispatch_b.template operator()<8>();
}

sycl::event multiply_per_channel_dp4a_gemv(
    sycl::queue& queue, std::size_t rows, std::size_t outputs, std::size_t inputs,
    const std::int8_t* a_q, const float* a_scale,
    const std::uint32_t* weights, float* c,
    const std::vector<sycl::event>& deps, Bits bits) {
    if (!rows || rows > 6 || !outputs || !inputs || (inputs % 32) != 0 || !a_q || !a_scale || !weights || !c ||
        (bits != Bits::i4 && bits != Bits::i8)) {
        throw std::invalid_argument("invalid multiply_per_channel_dp4a_gemv arguments");
    }
    const std::size_t tiles = blocks(outputs, tile_n);
    auto dispatch_b = [&]<unsigned B>() {
        auto dispatch = [&]<std::size_t R>() {
            if (tiles >= 256) return submit_pc_esimd_dp4a<B, R, 4>(queue, outputs, inputs, a_q, a_scale, weights, c, deps);
            if (tiles >= 64)  return submit_pc_esimd_dp4a<B, R, 8>(queue, outputs, inputs, a_q, a_scale, weights, c, deps);
            return submit_pc_esimd_dp4a<B, R, 16>(queue, outputs, inputs, a_q, a_scale, weights, c, deps);
        };
        if (rows == 1) return dispatch.template operator()<1>();
        if (rows == 2) return dispatch.template operator()<2>();
        if (rows == 3) return dispatch.template operator()<3>();
        if (rows == 4) return dispatch.template operator()<4>();
        if (rows == 5) return dispatch.template operator()<5>();
        return dispatch.template operator()<6>();
    };
    if (bits == Bits::i4) return dispatch_b.template operator()<4>();
    return dispatch_b.template operator()<8>();
}

sycl::event multiply_per_channel_dp4a_gemv_multi4(
    sycl::queue& queue, std::size_t rows, std::size_t inputs,
    const std::int8_t* a_q, const float* a_scale,
    const PcXveProj& p0, const PcXveProj& p1,
    const PcXveProj& p2, const PcXveProj& p3,
    const std::vector<sycl::event>& deps) {
    if (!rows || rows > 6 || !inputs || (inputs % 32) != 0 || !a_q || !a_scale ||
        !p0.weights || !p1.weights || !p2.weights || !p3.weights ||
        !p0.out || !p1.out || !p2.out || !p3.out ||
        !p0.outputs || !p1.outputs || !p2.outputs || !p3.outputs) {
        throw std::invalid_argument("invalid multiply_per_channel_dp4a_gemv_multi4 arguments");
    }
    if (rows == 1) return submit_pc_esimd_dp4a_multi4<1>(queue, inputs, a_q, a_scale, p0, p1, p2, p3, deps);
    if (rows == 2) return submit_pc_esimd_dp4a_multi4<2>(queue, inputs, a_q, a_scale, p0, p1, p2, p3, deps);
    if (rows == 3) return submit_pc_esimd_dp4a_multi4<3>(queue, inputs, a_q, a_scale, p0, p1, p2, p3, deps);
    if (rows == 4) return submit_pc_esimd_dp4a_multi4<4>(queue, inputs, a_q, a_scale, p0, p1, p2, p3, deps);
    if (rows == 5) return submit_pc_esimd_dp4a_multi4<5>(queue, inputs, a_q, a_scale, p0, p1, p2, p3, deps);
    return submit_pc_esimd_dp4a_multi4<6>(queue, inputs, a_q, a_scale, p0, p1, p2, p3, deps);
}

sycl::event fused_swiglu_pc_dp4a_multi_dev(
    sycl::queue& queue, Bits bits, std::size_t intermediate, std::size_t inputs,
    const XveMultiSwigluJob* jobs_dev, std::size_t job_count,
    const std::int8_t* a_q_slots, const float* a_scale_slots,
    Activation* mid_bf_slots,
    const std::vector<sycl::event>& deps, int i2_mode) {
    if (!job_count || !intermediate || !inputs || (inputs % 32) != 0 || !jobs_dev || !a_q_slots || !a_scale_slots || !mid_bf_slots) {
        throw std::invalid_argument("invalid fused_swiglu_pc_dp4a_multi_dev arguments");
    }
    if (bits == Bits::i2) {
        if (i2_mode == 2) return submit_fused_swiglu_pc_dp4a_multi_dev<2, 8, 2>(queue, intermediate, inputs, jobs_dev, job_count, a_q_slots, a_scale_slots, mid_bf_slots, deps);
        if (i2_mode == 1) return submit_fused_swiglu_pc_dp4a_multi_dev<2, 8, 1>(queue, intermediate, inputs, jobs_dev, job_count, a_q_slots, a_scale_slots, mid_bf_slots, deps);
        return submit_fused_swiglu_pc_dp4a_multi_dev<2, 8, 0>(queue, intermediate, inputs, jobs_dev, job_count, a_q_slots, a_scale_slots, mid_bf_slots, deps);
    }
    if (bits == Bits::i4) return submit_fused_swiglu_pc_dp4a_multi_dev<4>(queue, intermediate, inputs, jobs_dev, job_count, a_q_slots, a_scale_slots, mid_bf_slots, deps);
    if (bits == Bits::i8) return submit_fused_swiglu_pc_dp4a_multi_dev<8>(queue, intermediate, inputs, jobs_dev, job_count, a_q_slots, a_scale_slots, mid_bf_slots, deps);
    throw std::invalid_argument("fused_swiglu_pc_dp4a_multi_dev supports i2, i4, and i8 only");
}

sycl::event multiply_indirect_pc_dp4a_multi_dev(
    sycl::queue& queue, Bits bits, std::size_t outputs, std::size_t inputs,
    const XveMultiDownJob* jobs_dev, std::size_t job_count,
    const std::int8_t* mid_q_slots, const float* mid_scale_slots,
    float* exp_out_base,
    const std::vector<sycl::event>& deps, int i2_mode) {
    if (!job_count || !outputs || !inputs || (inputs % 32) != 0 || !jobs_dev || !mid_q_slots || !mid_scale_slots || !exp_out_base) {
        throw std::invalid_argument("invalid multiply_indirect_pc_dp4a_multi_dev arguments");
    }
    if (bits == Bits::i2) {
        if (i2_mode == 2) return submit_multiply_indirect_pc_dp4a_multi_dev<2, 2>(queue, outputs, inputs, jobs_dev, job_count, mid_q_slots, mid_scale_slots, exp_out_base, deps);
        if (i2_mode == 1) return submit_multiply_indirect_pc_dp4a_multi_dev<2, 1>(queue, outputs, inputs, jobs_dev, job_count, mid_q_slots, mid_scale_slots, exp_out_base, deps);
        return submit_multiply_indirect_pc_dp4a_multi_dev<2, 0>(queue, outputs, inputs, jobs_dev, job_count, mid_q_slots, mid_scale_slots, exp_out_base, deps);
    }
    if (bits == Bits::i4) return submit_multiply_indirect_pc_dp4a_multi_dev<4>(queue, outputs, inputs, jobs_dev, job_count, mid_q_slots, mid_scale_slots, exp_out_base, deps);
    if (bits == Bits::i8) return submit_multiply_indirect_pc_dp4a_multi_dev<8>(queue, outputs, inputs, jobs_dev, job_count, mid_q_slots, mid_scale_slots, exp_out_base, deps);
    throw std::invalid_argument("multiply_indirect_pc_dp4a_multi_dev supports i2, i4, and i8 only");
}

namespace {

template <unsigned B, std::size_t M>
sycl::event submit_esimd_dp4a_gemv(
    sycl::queue& queue, std::size_t outputs, std::size_t inputs,
    const Activation* a, const std::uint32_t* b, float* c,
    const std::vector<sycl::event>& deps) {
    static_assert(B == 4 || B == 8);
    static_assert(M >= 1 && M <= 6);
    constexpr std::size_t per_word = 32u / B;
    constexpr std::size_t k_words = group_k / per_word;
    constexpr std::size_t block_words = (1u + k_words) * tile_n;
    constexpr std::size_t k_chunks = k_words / 4u;
    constexpr std::size_t tiles_per_wg = 8u;
    constexpr std::size_t groups = 2048u / group_k;

    const std::size_t tiles = blocks(outputs, tile_n);
    const std::size_t tile_wgs = blocks(tiles, tiles_per_wg);

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<1>({tile_wgs * tiles_per_wg}, {tiles_per_wg}),
            [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                constexpr std::uint32_t OFF_AQ = 0u;
                constexpr std::uint32_t OFF_AS = static_cast<std::uint32_t>(M * 2048u);
                constexpr std::uint32_t TOTAL_SLM = OFF_AS + static_cast<std::uint32_t>(M * groups * 4u);
                es::slm_init<TOTAL_SLM>();

                const std::size_t wg_id = item.get_group(0);
                const std::size_t tid = item.get_local_id(0);
                const std::size_t nt = wg_id * tiles_per_wg + tid;

                if (tid < 4u) {
                    #pragma unroll
                    for (std::size_t m = 0; m < M; ++m) {
                        es::simd<float, 4> sc4(0.0f);
                        #pragma unroll
                        for (std::size_t lg = 0; lg < 4u; ++lg) {
                            const std::size_t g = tid * 4u + lg;
                            const Activation* ap = a + m * inputs + g * group_k;
                            es::simd<float, 64> f0 = es::block_load<Activation, 64>(ap);
                            es::simd<float, 64> f1 = es::block_load<Activation, 64>(ap + 64);
                            const float p0 = es::hmax<float>(es::abs(f0));
                            const float p1 = es::hmax<float>(es::abs(f1));
                            const float peak = p0 > p1 ? p0 : p1;
                            const bool valid_p = (peak > 0.0f) && (peak < 1e30f);
                            const float inv = valid_p ? (127.0f / peak) : 0.0f;
                            es::simd<std::int8_t, 64> q0(0), q1(0);
                            if (valid_p) {
                                q0 = es::rnde<float>(es::min(es::max(f0 * inv, -127.0f), 127.0f));
                                q1 = es::rnde<float>(es::min(es::max(f1 * inv, -127.0f), 127.0f));
                            }
                            const std::uint32_t q_off = OFF_AQ + static_cast<std::uint32_t>(m * 2048u + g * group_k);
                            es::slm_block_store<std::uint32_t, 16>(q_off, q0.template bit_cast_view<std::uint32_t>().read());
                            es::slm_block_store<std::uint32_t, 16>(q_off + 64u, q1.template bit_cast_view<std::uint32_t>().read());
                            sc4[lg] = valid_p ? (peak / 127.0f) : 0.0f;
                        }
                        es::slm_block_store<float, 4>(
                            OFF_AS + static_cast<std::uint32_t>((m * groups + tid * 4u) * 4u), sc4);
                    }
                }
                es::barrier();

                if (nt >= tiles) return;

                es::simd<float, 16> acc[M];
                es::simd<float, 16> a_sc[M];
                #pragma unroll
                for (std::size_t m = 0; m < M; ++m) {
                    acc[m] = 0.0f;
                    a_sc[m] = es::slm_block_load<float, 16>(OFF_AS + static_cast<std::uint32_t>(m * groups * 4u));
                }
                const std::uint32_t* tile_base = b + (nt * groups) * block_words;

                for (std::size_t g = 0; g < groups; ++g) {
                    const std::uint32_t* blk = tile_base + g * block_words;
                    auto ws = es::block_load<float, 16>(reinterpret_cast<const float*>(blk));
                    const std::uint32_t* w_data = blk + tile_n;

                    es::simd<std::int32_t, 16> g_acc[M];
                    std::int32_t sum_a[M];
                    #pragma unroll
                    for (std::size_t m = 0; m < M; ++m) {
                        g_acc[m] = 0;
                        sum_a[m] = 0;
                    }

                    if constexpr (B == 8) {
                        const std::int32_t* w_i32 = reinterpret_cast<const std::int32_t*>(w_data);
                        #pragma unroll
                        for (std::size_t ch = 0; ch < k_chunks; ++ch) {
                            auto w64 = es::block_load<std::int32_t, 64>(w_i32 + ch * 64u);
                            auto w0 = w64.template select<16, 1>(0).read();
                            auto w1 = w64.template select<16, 1>(16).read();
                            auto w2 = w64.template select<16, 1>(32).read();
                            auto w3 = w64.template select<16, 1>(48).read();
                            #pragma unroll
                            for (std::size_t m = 0; m < M; ++m) {
                                auto a4 = es::slm_block_load<std::int32_t, 4>(
                                    OFF_AQ + static_cast<std::uint32_t>(m * 2048u + g * group_k + ch * 16u));
                                g_acc[m] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                    g_acc[m], w0, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[0])));
                                g_acc[m] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                    g_acc[m], w1, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[1])));
                                g_acc[m] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                    g_acc[m], w2, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[2])));
                                g_acc[m] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                    g_acc[m], w3, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[3])));
                            }
                        }
                        #pragma unroll
                        for (std::size_t m = 0; m < M; ++m) {
                            acc[m] += es::simd<float, 16>(g_acc[m]) * (ws * static_cast<float>(a_sc[m][g]));
                        }
                    } else {
                        #pragma unroll
                        for (std::size_t ch = 0; ch < k_chunks; ++ch) {
                            auto w64 = es::block_load<std::uint32_t, 64>(w_data + ch * 64u);
                            std::int32_t ae[M][4], ao[M][4];
                            #pragma unroll
                            for (std::size_t m = 0; m < M; ++m) {
                                auto a8 = es::slm_block_load<std::uint32_t, 8>(
                                    OFF_AQ + static_cast<std::uint32_t>(m * 2048u + g * group_k + ch * 32u));
                                #pragma unroll
                                for (std::size_t w = 0; w < 4u; ++w) {
                                    pack_i4_act_pair(a8[w * 2u], a8[w * 2u + 1u], ae[m][w], ao[m][w], sum_a[m]);
                                }
                            }
                            #pragma unroll
                            for (std::size_t w = 0; w < 4u; ++w) {
                                es::simd<std::uint32_t, 16> wx = w64.template select<16, 1>(w * 16u).read() ^ 0x88888888u;
                                es::simd<std::int32_t, 16> we = es::simd<std::int32_t, 16>(wx & 0x0F0F0F0Fu);
                                es::simd<std::int32_t, 16> wo = es::simd<std::int32_t, 16>((wx >> 4) & 0x0F0F0F0Fu);
                                #pragma unroll
                                for (std::size_t m = 0; m < M; ++m) {
                                    g_acc[m] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                        g_acc[m], we, es::simd<std::int32_t, 16>(ae[m][w]));
                                    g_acc[m] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                        g_acc[m], wo, es::simd<std::int32_t, 16>(ao[m][w]));
                                }
                            }
                        }
                        #pragma unroll
                        for (std::size_t m = 0; m < M; ++m) {
                            es::simd<std::int32_t, 16> corr = g_acc[m] - 8 * sum_a[m];
                            acc[m] += es::simd<float, 16>(corr) * (ws * static_cast<float>(a_sc[m][g]));
                        }
                    }
                }

                const std::size_t base_col = nt * tile_n;
                if (base_col + tile_n <= outputs) {
                    #pragma unroll
                    for (std::size_t m = 0; m < M; ++m) {
                        es::block_store<float, 16>(c + m * outputs + base_col, acc[m]);
                    }
                } else {
                    #pragma unroll
                    for (std::size_t m = 0; m < M; ++m) {
                        for (std::size_t i = 0; i < tile_n && base_col + i < outputs; ++i) {
                            c[m * outputs + base_col + i] = static_cast<float>(acc[m][i]);
                        }
                    }
                }
            });
    });
}

template <unsigned B, std::size_t M>
sycl::event submit_esimd_dp4a_gemv_argmax(
    sycl::queue& queue, std::size_t outputs, std::size_t inputs,
    const Activation* a, const std::uint32_t* b,
    std::uint32_t* out_ids, float* scratch_vals, std::uint32_t* scratch_ids,
    const std::vector<sycl::event>& deps,
    float* out_top1_prob,
    float* scratch_sums) {
    static_assert(B == 4 || B == 8);
    static_assert(M >= 1 && M <= 6);
    constexpr std::size_t per_word = 32u / B;
    constexpr std::size_t k_words = group_k / per_word;        // i4: 16, i8: 32
    constexpr std::size_t block_words = (1u + k_words) * tile_n;
    constexpr std::size_t k_chunks = k_words / 4u;             // i4: 4, i8: 8 (64 u32 = 256B per load)
    constexpr std::size_t tiles_per_wg = 8u;
    constexpr std::size_t groups = 2048u / group_k;            // 16
    constexpr std::size_t rv_pad = (M <= 4u) ? 4u : 8u;

    const std::size_t tiles = blocks(outputs, tile_n);
    const std::size_t tile_wgs = blocks(tiles, tiles_per_wg);

    auto stage1 = queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<1>({tile_wgs * tiles_per_wg}, {tiles_per_wg}),
            [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                // SLM layout (all 16B aligned, only slm_block_load/store):
                // [0 .. M*2048): int8 quantized activations [M][16][128]
                // [OFF_AS .. OFF_AS + M*64): float scales [M][16]
                // [OFF_RV .. OFF_RV + 8*rv_pad*4): float per-thread max [8][rv_pad]
                // [OFF_RI .. OFF_RI + 8*rv_pad*4): uint32 per-thread argmax [8][rv_pad]
                // [OFF_RS .. OFF_RS + 8*rv_pad*4): float per-thread exp-sum [8][rv_pad]
                constexpr std::uint32_t OFF_AQ = 0u;
                constexpr std::uint32_t OFF_AS = static_cast<std::uint32_t>(M * 2048u);
                constexpr std::uint32_t OFF_RV = OFF_AS + static_cast<std::uint32_t>(M * groups * 4u);
                constexpr std::uint32_t OFF_RI = OFF_RV + static_cast<std::uint32_t>(tiles_per_wg * rv_pad * 4u);
                constexpr std::uint32_t OFF_RS = OFF_RI + static_cast<std::uint32_t>(tiles_per_wg * rv_pad * 4u);
                constexpr std::uint32_t TOTAL_SLM = OFF_RS + static_cast<std::uint32_t>(tiles_per_wg * rv_pad * 4u);
                es::slm_init<TOTAL_SLM>();

                const std::size_t wg_id = item.get_group(0);
                const std::size_t tid = item.get_local_id(0); // 0..7
                const std::size_t nt = wg_id * tiles_per_wg + tid;

                // Cooperatively quantize [M, 2048] BF16 -> Group-128 INT8 into SLM (tid 0..3 handle 4 groups each).
                if (tid < 4u) {
                    #pragma unroll
                    for (std::size_t m = 0; m < M; ++m) {
                        es::simd<float, 4> sc4(0.0f);
                        #pragma unroll
                        for (std::size_t lg = 0; lg < 4u; ++lg) {
                            const std::size_t g = tid * 4u + lg;
                            const Activation* ap = a + m * inputs + g * group_k;
                            es::simd<float, 64> f0 = es::block_load<Activation, 64>(ap);
                            es::simd<float, 64> f1 = es::block_load<Activation, 64>(ap + 64);
                            const float p0 = es::hmax<float>(es::abs(f0));
                            const float p1 = es::hmax<float>(es::abs(f1));
                            const float peak = p0 > p1 ? p0 : p1;
                            const bool valid_p = (peak > 0.0f) && (peak < 1e30f);
                            const float inv = valid_p ? (127.0f / peak) : 0.0f;
                            es::simd<std::int8_t, 64> q0(0), q1(0);
                            if (valid_p) {
                                q0 = es::rnde<float>(es::min(es::max(f0 * inv, -127.0f), 127.0f));
                                q1 = es::rnde<float>(es::min(es::max(f1 * inv, -127.0f), 127.0f));
                            }
                            const std::uint32_t q_off = OFF_AQ + static_cast<std::uint32_t>(m * 2048u + g * group_k);
                            es::slm_block_store<std::uint32_t, 16>(q_off, q0.template bit_cast_view<std::uint32_t>().read());
                            es::slm_block_store<std::uint32_t, 16>(q_off + 64u, q1.template bit_cast_view<std::uint32_t>().read());
                            sc4[lg] = valid_p ? (peak / 127.0f) : 0.0f;
                        }
                        es::slm_block_store<float, 4>(
                            OFF_AS + static_cast<std::uint32_t>((m * groups + tid * 4u) * 4u), sc4);
                    }
                }
                es::barrier();

                es::simd<float, 16> acc[M];
                #pragma unroll
                for (std::size_t m = 0; m < M; ++m) acc[m] = 0.0f;

                if (nt < tiles) {
                    es::simd<float, 16> a_sc[M];
                    #pragma unroll
                    for (std::size_t m = 0; m < M; ++m) {
                        a_sc[m] = es::slm_block_load<float, 16>(OFF_AS + static_cast<std::uint32_t>(m * groups * 4u));
                    }
                    const std::uint32_t* tile_base = b + (nt * groups) * block_words;

                    for (std::size_t g = 0; g < groups; ++g) {
                        const std::uint32_t* blk = tile_base + g * block_words;
                        auto ws = es::block_load<float, 16>(reinterpret_cast<const float*>(blk));
                        const std::uint32_t* w_data = blk + tile_n;

                        es::simd<std::int32_t, 16> g_acc[M];
                        std::int32_t sum_a[M];
                        #pragma unroll
                        for (std::size_t m = 0; m < M; ++m) {
                            g_acc[m] = 0;
                            sum_a[m] = 0;
                        }

                        if constexpr (B == 8) {
                            const std::int32_t* w_i32 = reinterpret_cast<const std::int32_t*>(w_data);
                            #pragma unroll
                            for (std::size_t ch = 0; ch < k_chunks; ++ch) {
                                auto w64 = es::block_load<std::int32_t, 64>(w_i32 + ch * 64u);
                                auto w0 = w64.template select<16, 1>(0).read();
                                auto w1 = w64.template select<16, 1>(16).read();
                                auto w2 = w64.template select<16, 1>(32).read();
                                auto w3 = w64.template select<16, 1>(48).read();
                                #pragma unroll
                                for (std::size_t m = 0; m < M; ++m) {
                                    auto a4 = es::slm_block_load<std::int32_t, 4>(
                                        OFF_AQ + static_cast<std::uint32_t>(m * 2048u + g * group_k + ch * 16u));
                                    g_acc[m] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                        g_acc[m], w0, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[0])));
                                    g_acc[m] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                        g_acc[m], w1, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[1])));
                                    g_acc[m] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                        g_acc[m], w2, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[2])));
                                    g_acc[m] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                        g_acc[m], w3, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[3])));
                                }
                            }
                            #pragma unroll
                            for (std::size_t m = 0; m < M; ++m) {
                                acc[m] += es::simd<float, 16>(g_acc[m]) * (ws * static_cast<float>(a_sc[m][g]));
                            }
                        } else {
                            #pragma unroll
                            for (std::size_t ch = 0; ch < k_chunks; ++ch) {
                                auto w64 = es::block_load<std::uint32_t, 64>(w_data + ch * 64u);
                                std::int32_t ae[M][4], ao[M][4];
                                #pragma unroll
                                for (std::size_t m = 0; m < M; ++m) {
                                    auto a8 = es::slm_block_load<std::uint32_t, 8>(
                                        OFF_AQ + static_cast<std::uint32_t>(m * 2048u + g * group_k + ch * 32u));
                                    #pragma unroll
                                    for (std::size_t w = 0; w < 4u; ++w) {
                                        pack_i4_act_pair(a8[w * 2u], a8[w * 2u + 1u], ae[m][w], ao[m][w], sum_a[m]);
                                    }
                                }
                                #pragma unroll
                                for (std::size_t w = 0; w < 4u; ++w) {
                                    es::simd<std::uint32_t, 16> wx = w64.template select<16, 1>(w * 16u).read() ^ 0x88888888u;
                                    es::simd<std::int32_t, 16> we = es::simd<std::int32_t, 16>(wx & 0x0F0F0F0Fu);
                                    es::simd<std::int32_t, 16> wo = es::simd<std::int32_t, 16>((wx >> 4) & 0x0F0F0F0Fu);
                                    #pragma unroll
                                    for (std::size_t m = 0; m < M; ++m) {
                                        g_acc[m] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                            g_acc[m], we, es::simd<std::int32_t, 16>(ae[m][w]));
                                        g_acc[m] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                            g_acc[m], wo, es::simd<std::int32_t, 16>(ao[m][w]));
                                    }
                                }
                            }
                            #pragma unroll
                            for (std::size_t m = 0; m < M; ++m) {
                                es::simd<std::int32_t, 16> corr = g_acc[m] - 8 * sum_a[m];
                                acc[m] += es::simd<float, 16>(corr) * (ws * static_cast<float>(a_sc[m][g]));
                            }
                        }
                    }
                }

                // Local 16-lane argmax per thread -> SLM (16B aligned) -> WG argmax.
                const std::size_t base_row = nt * tile_n;
                es::simd<float, rv_pad> tv(-1e38f);
                es::simd<std::uint32_t, rv_pad> ti(static_cast<std::uint32_t>(outputs));
                es::simd<float, rv_pad> ts(0.0f);
                #pragma unroll
                for (std::size_t m = 0; m < M; ++m) {
                    float best_v = -1e38f;
                    std::uint32_t best_i = static_cast<std::uint32_t>(outputs);
                    if (nt < tiles) {
                        #pragma unroll
                        for (std::size_t i = 0; i < tile_n; ++i) {
                            const std::size_t r_id = base_row + i;
                            if (r_id < outputs) {
                                const float v = static_cast<float>(acc[m][i]);
                                if (v > best_v) {
                                    best_v = v;
                                    best_i = static_cast<std::uint32_t>(r_id);
                                }
                            }
                        }
                    }
                    tv[m] = best_v;
                    ti[m] = best_i;
                    if (scratch_sums && nt < tiles && best_v > -1e30f) {
                        es::simd<float, tile_n> ex = es::exp(acc[m] - best_v);
                        float lsum = 0.0f;
                        #pragma unroll
                        for (std::size_t i = 0; i < tile_n; ++i) {
                            if (base_row + i < outputs) lsum += static_cast<float>(ex[i]);
                        }
                        ts[m] = lsum;
                    }
                }
                es::slm_block_store<float, rv_pad>(OFF_RV + static_cast<std::uint32_t>(tid * rv_pad * 4u), tv);
                es::slm_block_store<std::uint32_t, rv_pad>(OFF_RI + static_cast<std::uint32_t>(tid * rv_pad * 4u), ti);
                if (scratch_sums) {
                    es::slm_block_store<float, rv_pad>(OFF_RS + static_cast<std::uint32_t>(tid * rv_pad * 4u), ts);
                }
                es::barrier();

                if (tid == 0) {
                    es::simd<float, rv_pad> bv = es::slm_block_load<float, rv_pad>(OFF_RV);
                    es::simd<std::uint32_t, rv_pad> bi = es::slm_block_load<std::uint32_t, rv_pad>(OFF_RI);
                    #pragma unroll
                    for (std::size_t s = 1; s < tiles_per_wg; ++s) {
                        auto sv = es::slm_block_load<float, rv_pad>(OFF_RV + static_cast<std::uint32_t>(s * rv_pad * 4u));
                        auto si = es::slm_block_load<std::uint32_t, rv_pad>(OFF_RI + static_cast<std::uint32_t>(s * rv_pad * 4u));
                        #pragma unroll
                        for (std::size_t m = 0; m < M; ++m) {
                            const float v = static_cast<float>(sv[m]);
                            const std::uint32_t idx = static_cast<std::uint32_t>(si[m]);
                            const float cur_v = static_cast<float>(bv[m]);
                            const std::uint32_t cur_i = static_cast<std::uint32_t>(bi[m]);
                            if (v > cur_v || (v == cur_v && idx < cur_i)) {
                                bv[m] = v;
                                bi[m] = idx;
                            }
                        }
                    }
                    #pragma unroll
                    for (std::size_t m = 0; m < M; ++m) {
                        scratch_vals[m * tile_wgs + wg_id] = static_cast<float>(bv[m]);
                        scratch_ids[m * tile_wgs + wg_id] = static_cast<std::uint32_t>(bi[m]);
                    }
                    if (scratch_sums) {
                        es::simd<float, rv_pad> bs(0.0f);
                        #pragma unroll
                        for (std::size_t s = 0; s < tiles_per_wg; ++s) {
                            auto sv = es::slm_block_load<float, rv_pad>(OFF_RV + static_cast<std::uint32_t>(s * rv_pad * 4u));
                            auto ss = es::slm_block_load<float, rv_pad>(OFF_RS + static_cast<std::uint32_t>(s * rv_pad * 4u));
                            es::simd<float, rv_pad> scale = es::exp(sv - bv);
                            #pragma unroll
                            for (std::size_t m = 0; m < M; ++m) {
                                if (static_cast<float>(sv[m]) > -1e30f && static_cast<float>(bv[m]) > -1e30f) {
                                    bs[m] = static_cast<float>(bs[m]) + static_cast<float>(ss[m]) * static_cast<float>(scale[m]);
                                }
                            }
                        }
                        #pragma unroll
                        for (std::size_t m = 0; m < M; ++m) {
                            scratch_sums[m * tile_wgs + wg_id] = static_cast<float>(bs[m]);
                        }
                    }
                }
            });
    });

    constexpr std::size_t threads = 256u;
    constexpr std::size_t num_sg = threads / tile_n;
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(stage1);
        sycl::local_accessor<float, 1> sg_val(num_sg, handler);
        sycl::local_accessor<std::uint32_t, 1> sg_idx(num_sg, handler);
        handler.parallel_for(
            sycl::nd_range<1>({M * threads}, {threads}),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t row = item.get_group_linear_id();
                const std::size_t lane = item.get_local_linear_id();
                auto sg = item.get_sub_group();
                const std::size_t sg_id = sg.get_group_linear_id();
                const float* vals_ptr = scratch_vals + row * tile_wgs;
                const std::uint32_t* ids_ptr = scratch_ids + row * tile_wgs;

                float best_v = -1e38f;
                std::uint32_t best_i = static_cast<std::uint32_t>(outputs);
                for (std::size_t j = lane; j < tile_wgs; j += threads) {
                    const float v = vals_ptr[j];
                    const std::uint32_t idx = ids_ptr[j];
                    if (v > best_v || (v == best_v && idx < best_i)) {
                        best_v = v;
                        best_i = idx;
                    }
                }
                const float sg_max = sycl::reduce_over_group(sg, best_v, sycl::maximum<float>());
                const std::uint32_t cand = (best_v == sg_max) ? best_i : static_cast<std::uint32_t>(outputs);
                const std::uint32_t sg_pick = sycl::reduce_over_group(sg, cand, sycl::minimum<std::uint32_t>());
                if (sg.leader()) {
                    sg_val[sg_id] = sg_max;
                    sg_idx[sg_id] = sg_pick;
                }
                sycl::group_barrier(item.get_group());
                if (lane == 0) {
                    float top_v = sg_val[0];
                    std::uint32_t top_i = sg_idx[0];
                    for (std::size_t s = 1; s < num_sg; ++s) {
                        if (sg_val[s] > top_v || (sg_val[s] == top_v && sg_idx[s] < top_i)) {
                            top_v = sg_val[s];
                            top_i = sg_idx[s];
                        }
                    }
                    out_ids[row] = (top_i < outputs) ? top_i : 0u;
                    sg_val[0] = top_v;
                }
                if (out_top1_prob && scratch_sums) {
                    sycl::group_barrier(item.get_group());
                    const float row_max = sg_val[0];
                    const float* sums_ptr = scratch_sums + row * tile_wgs;
                    float local_sum = 0.0f;
                    for (std::size_t j = lane; j < tile_wgs; j += threads) {
                        const float vj = vals_ptr[j];
                        if (vj > -1e30f) {
                            local_sum += sums_ptr[j] * sycl::exp(vj - row_max);
                        }
                    }
                    const float sg_sum = sycl::reduce_over_group(sg, local_sum, sycl::plus<float>());
                    if (sg.leader()) sg_val[sg_id] = sg_sum;
                    sycl::group_barrier(item.get_group());
                    if (lane == 0) {
                        float total = 0.0f;
                        for (std::size_t s = 0; s < num_sg; ++s) total += sg_val[s];
                        out_top1_prob[row] = (total > 0.0f) ? (1.0f / total) : 0.0f;
                    }
                }
            });
    });
}

template <std::size_t R, std::size_t KS>
sycl::event submit_g128_dp4a_gemv(
    sycl::queue& queue, std::size_t outputs, std::size_t inputs,
    const std::uint32_t* weights, float* c,
    const IntegerScratch& scratch,
    const std::vector<sycl::event>& deps) {
    static_assert(R >= 1 && R <= 6);
    const std::size_t tiles = blocks(outputs, tile_n);
    const std::size_t groups = blocks(inputs, group_k);
    constexpr std::size_t k_words = group_k / 4u; // 32
    constexpr std::size_t block_words = (1u + k_words) * tile_n;
    constexpr std::size_t k_chunks = k_words / 4u; // 8

    const std::int8_t* a_q = scratch.values;
    const float* a_sc = scratch.scales;
    std::vector<sycl::event> wait = deps;
    if (scratch.prepared) wait.push_back(*scratch.prepared);

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(wait);
        handler.parallel_for(
            sycl::nd_range<2>({tiles, KS}, {1, KS}),
            [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                constexpr std::uint32_t slm_bytes = static_cast<std::uint32_t>(KS * R * tile_n * sizeof(float));
                if constexpr (KS > 1) es::slm_init<slm_bytes>();

                const std::size_t nt = item.get_group(0);
                const std::size_t ks = item.get_local_id(1);
                const std::uint32_t* tile_base = weights + (nt * groups) * block_words;

                es::simd<float, 16> acc[R];
                #pragma unroll
                for (std::size_t r = 0; r < R; ++r) acc[r] = 0.0f;

                for (std::size_t g = ks; g < groups; g += KS) {
                    const std::uint32_t* blk = tile_base + g * block_words;
                    auto ws = es::block_load<float, 16>(reinterpret_cast<const float*>(blk));
                    const std::int32_t* w_i32 = reinterpret_cast<const std::int32_t*>(blk + tile_n);

                    es::simd<std::int32_t, 16> g_acc[R];
                    #pragma unroll
                    for (std::size_t r = 0; r < R; ++r) g_acc[r] = 0;

                    #pragma unroll
                    for (std::size_t ch = 0; ch < k_chunks; ++ch) {
                        auto w64 = es::block_load<std::int32_t, 64>(w_i32 + ch * 64u);
                        auto w0 = w64.template select<16, 1>(0).read();
                        auto w1 = w64.template select<16, 1>(16).read();
                        auto w2 = w64.template select<16, 1>(32).read();
                        auto w3 = w64.template select<16, 1>(48).read();
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) {
                            const std::size_t grp_idx = r * groups + g;
                            auto a4 = es::block_load<std::int32_t, 4>(
                                reinterpret_cast<const std::int32_t*>(a_q + grp_idx * group_k + ch * 16u));
                            g_acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                g_acc[r], w0, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[0])));
                            g_acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                g_acc[r], w1, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[1])));
                            g_acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                g_acc[r], w2, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[2])));
                            g_acc[r] = es::dp4a<std::int32_t, std::int32_t, std::int32_t, std::int32_t, 16>(
                                g_acc[r], w3, es::simd<std::int32_t, 16>(static_cast<std::int32_t>(a4[3])));
                        }
                    }
                    #pragma unroll
                    for (std::size_t r = 0; r < R; ++r) {
                        acc[r] += es::simd<float, 16>(g_acc[r]) * (ws * a_sc[r * groups + g]);
                    }
                }

                if constexpr (KS > 1) {
                    #pragma unroll
                    for (std::size_t r = 0; r < R; ++r) {
                        es::slm_block_store<float, 16>(
                            static_cast<std::uint32_t>((ks * R + r) * 16u * sizeof(float)), acc[r]);
                    }
                    es::barrier();
                }

                if (ks == 0) {
                    const std::size_t out_col = nt * tile_n;
                    #pragma unroll
                    for (std::size_t r = 0; r < R; ++r) {
                        es::simd<float, 16> sum = acc[r];
                        if constexpr (KS > 1) {
                            #pragma unroll
                            for (std::size_t s = 1; s < KS; ++s) {
                                sum += es::slm_block_load<float, 16>(
                                    static_cast<std::uint32_t>((s * R + r) * 16u * sizeof(float)));
                            }
                        }
                        if (out_col + 16u <= outputs) {
                            es::block_store<float, 16>(c + r * outputs + out_col, sum);
                        } else {
                            for (std::size_t i = 0; i < 16u && out_col + i < outputs; ++i) {
                                c[r * outputs + out_col + i] = static_cast<float>(sum[i]);
                            }
                        }
                    }
                }
            });
    });
}

} // namespace

sycl::event multiply_g128_dp4a_gemv(sycl::queue& queue, std::size_t rows,
                                    std::size_t outputs, std::size_t inputs,
                                    const std::uint32_t* weights, float* c,
                                    const IntegerScratch& scratch,
                                    const std::vector<sycl::event>& deps) {
    if (!rows || rows > 6 || !outputs || !inputs || !weights || !c || !scratch.values || !scratch.scales) {
        throw std::invalid_argument("invalid multiply_g128_dp4a_gemv arguments");
    }
    const std::size_t tiles = blocks(outputs, tile_n);
    const std::size_t groups = blocks(inputs, group_k);
    auto dispatch = [&]<std::size_t KS>() {
        if (rows == 1) return submit_g128_dp4a_gemv<1, KS>(queue, outputs, inputs, weights, c, scratch, deps);
        if (rows == 2) return submit_g128_dp4a_gemv<2, KS>(queue, outputs, inputs, weights, c, scratch, deps);
        if (rows == 3) return submit_g128_dp4a_gemv<3, KS>(queue, outputs, inputs, weights, c, scratch, deps);
        if (rows == 4) return submit_g128_dp4a_gemv<4, KS>(queue, outputs, inputs, weights, c, scratch, deps);
        if (rows == 5) return submit_g128_dp4a_gemv<5, KS>(queue, outputs, inputs, weights, c, scratch, deps);
        return submit_g128_dp4a_gemv<6, KS>(queue, outputs, inputs, weights, c, scratch, deps);
    };
    if (tiles <= 32u && groups >= 16u) return dispatch.template operator()<16>();
    if (tiles <= 128u && groups >= 8u) return dispatch.template operator()<8>();
    if (groups >= 4u) return dispatch.template operator()<4>();
    return dispatch.template operator()<1>();
}

} // namespace maya::xmx
