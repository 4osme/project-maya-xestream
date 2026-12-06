#include "ling_engine.hpp"
#include "ling_pack.hpp"
#include "ling_route_map.hpp"
#include "ling_cpu_expert.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>

namespace maya::ling {
namespace {
constexpr std::size_t mib = 1 << 20;
constexpr std::size_t width_align = 64;
constexpr std::size_t q_mla = heads * (mla_nope + mla_rope);
constexpr std::size_t latent_heads = heads * mla_latent;
constexpr std::size_t kda_history = 3 * (conv_taps - 1) * kda_width;
constexpr std::size_t kda_state = heads * kda_dim * kda_dim;
constexpr std::size_t max_batch = max_prefill_batch;
static_assert(max_batch >= max_sequences && max_batch >= max_speculative_tokens);
constexpr unsigned f32 = 0, int8 = 8, quantized = 100;
constexpr std::size_t nextn_layer = layers;

using Ref = const Tensor*;
using Refs = std::array<Ref, 3>;

bool must_pin(const Refs& ref) {
    return std::any_of(ref.begin(), ref.end(), [](Ref t) { return t->bits == int8; });
}

struct Schema {
    std::vector<Ref> fixed;
    std::vector<Refs> experts;
    Ref att_norm{}, ff_norm{}, q{}, k{}, v{}, f{}, b{}, g{}, o{}, a_log{}, dt_bias{}, conv{}, o_norm{},
        kv{}, wk{}, wv{}, kv_norm{}, router{}, bias{};
    Refs dense_shared{};
};

std::size_t bytes(std::span<const Ref> refs) {
    std::size_t out = 0;
    for (auto t : refs) {
        out += t->bytes;
    }
    return out;
}

std::array<void*, 3> expert_views(void* base, const Refs& refs) {
    auto* p = static_cast<std::byte*>(base);
    return {p, p + refs[0]->bytes, p + refs[0]->bytes + refs[1]->bytes};
}

Ref need(const Pack& pack, std::string_view name, std::size_t rows, std::size_t cols,
         unsigned bits, std::size_t batches = 1) {
    const auto& t = pack.tensor(name, rows, cols, batches);
    if (bits == quantized ? (t.bits != 2 && t.bits != 4 && t.bits != 8) : t.bits != bits) {
        throw std::runtime_error("wrong precision in Ling pack: " + std::string(name));
    }
    return &t;
}

Schema describe(const Pack& pack, std::size_t layer, bool mixed) {
    Schema l;
    const bool nextn = layer == nextn_layer;
    const std::string prefix = nextn ? "" : "l." + std::to_string(layer) + ".";
    auto add = [&](std::string_view name, std::size_t rows, std::size_t cols, unsigned bits,
                   std::size_t count = 1) {
        auto result = need(pack, prefix + std::string(name), rows, cols, bits, count);
        l.fixed.push_back(result);
        return result;
    };
    const auto bits = nextn ? Pack::bf16_bits : mixed ? quantized : int8;
    l.att_norm = add("attn_norm", 1, hidden, f32);
    l.ff_norm = add("ffn_norm", 1, hidden, f32);
    l.g = add("attn.g", nextn ? heads : attention_gate_rows(layer), hidden, bits);
    l.o = add("attn.o", hidden, kda_width, bits);
    if (nextn || mla_layer(layer)) {
        l.q = add("attn.q", q_mla, hidden, bits);
        l.kv = add("attn.kv", mla_cache_width, hidden, bits);
        l.wk = add("attn.wk", mla_latent, mla_nope, bits, heads);
        l.wv = add("attn.wv", mla_value, mla_latent, bits, heads);
        l.kv_norm = add("attn.kv_norm", 1, mla_latent, f32);
    } else {
        l.q = add("attn.q", kda_width, hidden, bits);
        l.k = add("attn.k", kda_width, hidden, bits);
        l.v = add("attn.v", kda_width, hidden, bits);
        l.f = add("attn.f", kda_width, hidden, bits);
        l.b = add("attn.b", heads, hidden, bits);
        l.a_log = add("attn.a_log", 1, heads, f32);
        l.dt_bias = add("attn.dt_bias", 1, kda_width, f32);
        l.conv = add("attn.conv", 3 * kda_width, conv_taps, f32);
        l.o_norm = add("attn.o_norm", 1, kda_dim, f32);
    }
    const auto inter = layer < 2 ? dense_intermediate : expert_intermediate;
    l.dense_shared = {add("ff.g", inter, hidden, bits), add("ff.u", inter, hidden, bits),
                      add("ff.d", hidden, inter, bits)};
    if (layer >= 2) {
        l.router = add("router", expert_count, hidden, f32);
        l.bias = add("router_bias", 1, expert_count, f32);
        for (std::size_t e = 0; e < expert_count; ++e) {
            const std::string base = prefix + "e." + std::to_string(e) + ".";
            l.experts.push_back({
                need(pack, base + "g", inter, hidden, nextn ? bits : quantized),
                need(pack, base + "u", inter, hidden, nextn ? bits : quantized),
                need(pack, base + "d", hidden, inter, nextn ? bits : quantized),
            });
        }
    }
    return l;
}

using Heat = std::array<std::array<std::uint64_t, expert_count>, layers>;
Heat profile(const std::filesystem::path& file) {
    Heat heat{};
    if (file.empty()) {
        return heat;
    }
    std::ifstream in(file);
    std::string line;
    while (std::getline(in, line)) {
        std::size_t l, e;
        std::uint64_t count;
        std::istringstream row(line);
        if (!(row >> l >> e >> count) || l < 2 || l >= layers || e >= expert_count ||
            (row >> std::ws).peek() != std::char_traits<char>::eof()) {
            throw std::runtime_error("invalid Ling hot profile row");
        }
        heat[l][e] = count;
    }
    if (!in.eof() || !in.is_open()) {
        throw std::runtime_error("invalid Ling hot profile file");
    }
    return heat;
}

class Arena {
public:
    Arena(sycl::queue& queue, bool host, std::size_t budget = std::numeric_limits<std::size_t>::max())
        : q_(queue), host_(host), budget_(budget) {}
    ~Arena() {
        q_.wait();
        for (auto* p : owning_) {
            sycl::free(p, q_);
        }
    }
    void* allocate(std::size_t count) {
        if (count > budget_ - used_) throw std::runtime_error("Ling USM pool exceeds its memory budget");
        void* ptr = host_ ? sycl::aligned_alloc_host(width_align, count, q_) :
                           sycl::aligned_alloc_device(width_align, count, q_);
        if (!ptr) {
            throw std::runtime_error(std::string("Ling USM ") + (host_ ? "pinned RAM" : "VRAM") +
                                     " allocation failed for " + std::to_string(count) + " bytes");
        }
        owning_.push_back(ptr);
        used_ += count;
        return ptr;
    }
    template <typename T>
    T* alloc(std::size_t count) {
        return static_cast<T*>(allocate(count * sizeof(T)));
    }
    void stage_upload(void* ptr, std::size_t bytes) {
        upload_ = static_cast<std::byte*>(ptr);
        upload_size_ = bytes;
    }
    std::size_t allocated() const { return used_; }
    // Suballocate immutable weights to avoid tens of thousands of USM handles.
    void* weight(const Pack& pack, Ref t) {
        auto& resident = resident_[&pack];
        const auto key = std::pair{t->offset, t->bytes};
        if (const auto iter = resident.find(key); iter != resident.end()) {
            return iter->second;
        }
        auto* p = suballocate(t->bytes);
        if (host_) {
            std::memcpy(p, pack.data(*t), t->bytes);
        } else {
            const auto* src = static_cast<const std::byte*>(pack.data(*t));
            for (std::size_t i = 0; i < t->bytes; i += upload_size_) {
                const auto size = std::min(upload_size_, t->bytes - i);
                std::memcpy(upload_, src + i, size);
                q_.memcpy(p + i, upload_, size).wait_and_throw();
            }
        }
        resident.emplace(key, p);
        return p;
    }
    std::array<void*, 3> cold_expert(const Pack& pack, const Refs& refs) {
        if (!host_) throw std::logic_error("coalesced cold tensors must be host-resident");
        ExpertKey key{};
        for (std::size_t i = 0; i < refs.size(); ++i) {
            if (refs[i]->bytes % width_align) throw std::logic_error("unaligned Ling cold tensor size");
            key[i] = {refs[i]->offset, refs[i]->bytes};
        }
        auto& blobs = cold_blobs_[&pack];
        if (const auto found = blobs.find(key); found != blobs.end()) return expert_views(found->second, refs);
        auto* blob = suballocate(bytes(refs));
        auto views = expert_views(blob, refs);
        for (std::size_t i = 0; i < refs.size(); ++i) std::memcpy(views[i], pack.data(*refs[i]), refs[i]->bytes);
        blobs.emplace(key, blob);
        return views;
    }
private:
    std::byte* suballocate(std::size_t bytes) {
        const auto required = (bytes + width_align - 1) & ~(width_align - 1);
        if (remaining_ < required) {
            const auto chunk = std::min(std::max<std::size_t>(required, 64 * mib), budget_ - used_);
            if (chunk < required) throw std::runtime_error("Ling weight pool exceeds its memory budget");
            next_ = static_cast<std::byte*>(allocate(chunk));
            remaining_ = chunk;
        }
        auto* p = next_;
        next_ += required;
        remaining_ -= required;
        return p;
    }
    using ExpertKey = std::array<std::pair<std::size_t, std::size_t>, 3>;
    sycl::queue& q_;
    bool host_;
    std::size_t budget_, used_ = 0;
    std::vector<void*> owning_;
    std::map<const Pack*, std::map<std::pair<std::size_t, std::size_t>, void*>> resident_;
    std::map<const Pack*, std::map<ExpertKey, void*>> cold_blobs_;
    std::byte* next_ = nullptr;
    std::size_t remaining_ = 0;
    std::byte* upload_ = nullptr;
    std::size_t upload_size_ = 0;
};

struct Layer {
    std::unordered_map<Ref, void*> fixed;
    std::vector<std::array<void*, 3>> experts;
    std::vector<bool> hot;
    struct Sequence {
        float* history{}, *state{}, *cache{};
        std::int8_t* cache_i8{};
        std::uint32_t* cache_i4{};
    };
    std::array<Sequence, max_sequences> sequence{};
    float* checkpoint{}; // KDA history and state, contiguous
};

struct Row {
    DecodeItem input;
    std::size_t position;
};

using RoutedTask = PackedRouteMap<max_batch>;
static_assert(routes <= 16);
constexpr std::size_t expert_row_tile(std::size_t rows) {
    return rows == 1 ? 0 : rows <= 4 ? 1 : 2;
}
// Route maps live in a device ring, so only their pointer crosses the
// kernel argument block; the maps themselves are bounded by width only.
static_assert(sizeof(RoutedTask) <= (1u << 20));
// Row IDs and route slots, sorted by token. With at most 2048 rows and
// eight slots the packed address fits in 16 bits.
struct DeviceRoute {
    std::uint16_t count{};
    std::array<std::uint16_t, max_batch> entries{};
};
static_assert(routes == 8 && max_batch * routes <= 65536);

void handle_async(sycl::exception_list errors) {
    for (const auto& e : errors) {
        std::rethrow_exception(e);
    }
}

constexpr std::size_t max_expert_words =
    (expert_intermediate * hidden + expert_intermediate * hidden / xmx::group_k * 4) / 4;
constexpr std::size_t nextn_expert_words = expert_intermediate * hidden / 2;
constexpr auto staging_bytes(std::size_t words) { return 16 * 3 * words * sizeof(std::uint32_t); }

std::size_t mla_query_batch(std::size_t context, std::size_t rows, std::size_t limit) {
    const auto scratch_bytes = mla_scratch_floats(context) * sizeof(float);
    // Bound per-query reduction workspace on long contexts.
    return std::max<std::size_t>(1, std::min({rows, limit, 64 * mib / scratch_bytes}));
}

struct PrefillEvents {
    sycl::event start, ffn_norm, end;
    std::optional<std::pair<sycl::event, sycl::event>> router;
    bool mla = false;
};

struct Lane {
    Lane(const sycl::context& cards, const sycl::device& device, std::size_t context, bool has_mla,
         std::size_t budget, std::size_t rows, xmx::Dot math, bool profile_cold_dma, bool profile_prefill,
         bool nextn, bool pipeline, bool batch_mla, bool batch_mla_rot, std::size_t mla_queries, std::size_t cpu_limit) :
        compute(cards, device, handle_async, profile_prefill
            ? sycl::property_list{sycl::property::queue::enable_profiling{}} : sycl::property_list{}),
        copy(cards, device, handle_async,
            profile_cold_dma
                ? sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}
                : sycl::property_list{sycl::property::queue::in_order{}}),
        vram(compute, false, budget), pinned(compute, true), dot(math),
         staging_words(nextn ? nextn_expert_words : max_expert_words), mla_query_rows(mla_queries),
         cpu_cold_rows(cpu_limit) {
        if (dot != xmx::Dot::bf16) {
            constexpr auto pitch = (dense_intermediate + xmx::group_k - 1) / xmx::group_k;
            const auto padded = (rows + 7) / 8 * 8;
            // Eight is the largest XMX M tile, including a partial last tile.
            const auto groups = xmx::max_jobs * padded * pitch;
            integer.values = vram.alloc<std::int8_t>(groups * xmx::group_k);
            integer.scales = vram.alloc<float>(groups);
            integer.groups = groups;
            integer.split_k_floats = 4 * std::min<std::size_t>(4, rows) * dense_intermediate;
            integer.split_k = vram.alloc<float>(integer.split_k_floats);

            const auto down_groups = std::max<std::size_t>(xmx::max_jobs * 6, pitch) * padded;
            down_integer.values = vram.alloc<std::int8_t>(down_groups * xmx::group_k);
            down_integer.scales = vram.alloc<float>(down_groups);
            down_integer.groups = down_groups;
        }
        vram.stage_upload(pinned.allocate(16 * mib), 16 * mib);
        x = vram.alloc<float>(rows * hidden);
        fp_norm = vram.alloc<float>(rows * hidden);
        norm = vram.alloc<xmx::Activation>(rows * hidden);
        bf_tmp = vram.alloc<xmx::Activation>(std::max(latent_heads, rows * kda_width));
        residual = vram.alloc<float>(rows * hidden);
        ff = vram.alloc<float>(rows * hidden);
        q = vram.alloc<float>(rows * q_mla);
        k = vram.alloc<float>(rows * kda_width);
        v = vram.alloc<float>(rows * kda_width);
        f = vram.alloc<float>(rows * kda_width);
        g = vram.alloc<float>(rows * kda_width);
        b = vram.alloc<float>(rows * heads);
        attention = vram.alloc<float>(rows * kda_width);
        if (has_mla) {
            mla_tmp = vram.alloc<float>(mla_query_rows * mla_scratch_floats(context));
            q_abs = vram.alloc<float>(latent_heads);
            q_rot = vram.alloc<float>(heads * mla_rope);
            ctx = vram.alloc<float>(latent_heads);
            row_scratch = vram.alloc<float>(mla_cache_width);
            if (batch_mla) {
                mla_batch_q = vram.alloc<float>(rows * latent_heads);
                mla_batch_ctx = vram.alloc<float>(rows * latent_heads);
                mla_batch_bf = vram.alloc<xmx::Activation>(rows * latent_heads);
            }
            if (mla_query_rows > 1 || batch_mla_rot) mla_batch_rot = vram.alloc<float>(rows * heads * mla_rope);
        }
        // Full-vocab outputs never cover the entire prefill chunk. The
        // largest other use is the router, whose width is only 512.
        constexpr auto output_rows = std::max(max_sequences, max_speculative_tokens);
        logits = vram.alloc<float>(std::max(output_rows * vocab, rows * expert_count));
        selection = vram.alloc<Selection>(rows);
        host_pick = pinned.alloc<Selection>(rows);
        route_maps = vram.alloc<DeviceRoute>(route_slots * hot_wave_cap);
        route_staging = pinned.alloc<DeviceRoute>(route_slots * hot_wave_cap);
        expert_out = vram.alloc<float>(rows * (routes + 1) * hidden);
        if (cpu_cold_rows) {
            cpu_copy = std::make_unique<sycl::queue>(cards, device, handle_async,
                sycl::property_list{sycl::property::queue::in_order{}});
            cpu_in = pinned.alloc<xmx::Activation>(rows * hidden);
            cpu_out = pinned.alloc<float>(rows * hidden);
            cpu_roundtrip.resize(cpu_cold_rows * hidden);
            cpu_values = pinned.alloc<float>(rows * hidden);
            cpu_expert = std::make_unique<CpuExpert>();
        }
        for (std::size_t i = 0; i <= hot_wave_cap; ++i) {
            const auto inter = i == hot_wave_cap ? dense_intermediate : expert_intermediate;
            if (i == hot_wave_cap || dot != xmx::Dot::subbyte || nextn) {
                scratch[i] = {vram.alloc<float>(rows * inter), vram.alloc<float>(rows * inter),
                              vram.alloc<xmx::Activation>(rows * inter)};
            }
            if (i < hot_wave_cap) {
                expert_in[i] = vram.alloc<xmx::Activation>(rows * hidden);
                expert_partial[i] = vram.alloc<float>(rows * hidden);
                const auto banks = pipeline ? staging.size() : 1;
                for (std::size_t b = 0; b < banks; ++b) {
                    auto& slot = staging[b][i];
                    auto* blob = vram.alloc<std::uint32_t>(slot.size() * staging_words);
                    for (std::size_t j = 0; j < slot.size(); ++j) slot[j] = blob + j * staging_words;
                }
            }
        }
    }
    ~Lane() {
        if (cpu_copy) cpu_copy->wait();
        copy.wait();
        compute.wait();
    }
    sycl::queue compute, copy;
    std::unique_ptr<sycl::queue> cpu_copy;
    Arena vram, pinned;
    xmx::Dot dot;
    std::size_t staging_words;
    std::size_t mla_query_rows;
    std::size_t cpu_cold_rows;
    static constexpr std::size_t hot_wave_cap = 16;
    static constexpr std::size_t route_slots = 64;
    DeviceRoute* route_maps{};
    DeviceRoute* route_staging{};
    std::array<sycl::event, route_slots> route_ready{};
    std::size_t route_next{};
    ColdDmaCounters cold;
    Events cold_profile;
    PrefillCounters prefill;
    std::vector<PrefillEvents> prefill_profile;
    xmx::IntegerScratch integer, down_integer;
    std::array<RoutedTask, expert_count> route_groups{};
    std::vector<std::uint32_t> active_experts;
    std::vector<const RoutedTask*> route_ring;
    std::optional<sycl::event> pending_end;
    float *x{}, *fp_norm{}, *residual{}, *ff{}, *q{}, *k{}, *v{}, *f{}, *g{}, *b{}, *attention{},
          *mla_tmp{}, *q_abs{}, *q_rot{}, *ctx{}, *row_scratch{}, *logits{}, *expert_out{};
    xmx::Activation *norm{}, *bf_tmp{};
    float *mla_batch_q{}, *mla_batch_ctx{}, *mla_batch_rot{};
    xmx::Activation* mla_batch_bf{};
    xmx::Activation* cpu_in{};
    float* cpu_out{};
    std::vector<xmx::Activation> cpu_roundtrip;
    float* cpu_values{};
    std::unique_ptr<CpuExpert> cpu_expert;
    Selection *selection{}, *host_pick{};
    std::array<ExpertScratch, hot_wave_cap + 1> scratch{};
    std::array<xmx::Activation*, hot_wave_cap> expert_in{};
    std::array<float*, hot_wave_cap> expert_partial{};
    std::array<std::array<std::array<void*, 3>, hot_wave_cap>, 2> staging{};
};

const float* fp(const Layer& layer, Ref t) { return static_cast<const float*>(layer.fixed.at(t)); }

Projection proj(Ref t, const void* data) {
    return {static_cast<xmx::Bits>(t->bits), static_cast<const std::uint32_t*>(data)};
}
Expert expert(const Refs& refs, const std::array<void*, 3>& ptr) {
    return {proj(refs[0], ptr[0]), proj(refs[1], ptr[1]), proj(refs[2], ptr[2])};
}

sycl::event project(Lane& lane, const Layer& layer, Ref t, const xmx::Activation* input, float* output,
                    const Events& deps, std::size_t rows = 1, std::size_t input_stride = 0) {
    const auto p = proj(t, layer.fixed.at(t));
    return xmx::multiply_grouped(lane.compute, p.bits, t->batches, rows, t->outputs, t->inputs,
                                input, input_stride, p.packed, output, rows * t->outputs, deps, lane.dot, &lane.integer);
}

sycl::event cast(sycl::queue& queue, const float* src, xmx::Activation* dst, std::size_t n, const Events& deps) {
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { dst[i] = xmx::Activation(src[i]); });
    });
}

sycl::event norm(sycl::queue& queue, const float* x, const float* weights, float* out,
                 xmx::Activation* bf, std::size_t rows, const Events& deps) {
    constexpr std::size_t threads = 128;
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::nd_range<1>(rows * threads, threads), [=](sycl::nd_item<1> item) {
            const auto i = item.get_local_linear_id();
            const auto base = item.get_group_linear_id() * hidden;
            float sum = 0.0f;
            for (std::size_t j = i; j < hidden; j += threads) {
                sum = sycl::fma(x[base + j], x[base + j], sum);
            }
            const auto norm2 = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>());
            const float scale = sycl::rsqrt(norm2 / hidden + rms_eps);
            for (std::size_t j = i; j < hidden; j += threads) {
                const float z = x[base + j] * scale * weights[j];
                out[base + j] = z;
                bf[base + j] = xmx::Activation(z);
            }
        });
    });
}

sycl::event add_to(sycl::queue& queue, float* x, const float* delta, std::size_t rows, const Events& deps) {
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::range<1>(rows * hidden), [=](sycl::id<1> i) { x[i] += delta[i]; });
    });
}

std::size_t workspace_budget(std::size_t context, bool has_mla) {
    // Includes transfer buffers and headroom for partially occupied 64 MiB
    // arena chunks. The full checkpoint can lose hundreds of MiB to tails
    // when mandatory projections and roughly 1 MiB expert tensors interleave.
    const auto device_buffers = std::size_t(640) * mib;
    return device_buffers + (has_mla ? mla_scratch_floats(context) * sizeof(float) : 0);
}
} // namespace

std::vector<std::pair<std::size_t, std::size_t>> split_layers(
    std::span<const std::size_t> layer_bytes, std::span<const std::size_t> budgets,
    std::span<const std::size_t> per_device, std::size_t embedding_bytes, std::size_t head_bytes) {
    const auto n = layer_bytes.size(), gpus = budgets.size();
    if (!gpus || gpus > n || per_device.size() != gpus) {
        throw std::invalid_argument("invalid Ling layer split inputs");
    }
    std::vector<std::size_t> cumulative(n + 1);
    for (std::size_t i = 0; i < n; ++i) {
        if (layer_bytes[i] > std::numeric_limits<std::size_t>::max() - cumulative[i]) {
            throw std::overflow_error("Ling layer split size overflow");
        }
        cumulative[i + 1] = cumulative[i] + layer_bytes[i];
    }
    double total_vram = 0;
    for (auto v : budgets) {
        total_vram += static_cast<double>(v);
    }
    constexpr auto inf = std::numeric_limits<double>::infinity();
    std::vector cost(gpus + 1, std::vector<double>(n + 1, inf));
    std::vector prev(gpus + 1, std::vector<std::size_t>(n + 1));
    cost[0][0] = 0;
    for (std::size_t d = 0; d < gpus; ++d) {
        auto available = budgets[d];
        const std::size_t required[] = {per_device[d], d == 0 ? embedding_bytes : 0,
                                        d == gpus - 1 ? head_bytes : 0};
        for (const auto item : required) {
            if (available < item) {
                throw std::runtime_error("Ling device budget is below the fixed residency floor");
            }
            available -= item;
        }
        const double target_layers = n * static_cast<double>(budgets[d]) / total_vram;
        for (std::size_t start = d; start < n; ++start) {
            if (cost[d][start] == inf) continue;
            for (std::size_t end = start + 1; end <= n - (gpus - d - 1); ++end) {
                if (cumulative[end] - cumulative[start] > available) break;
                const double delta = static_cast<double>(end - start) - target_layers;
                const double score = cost[d][start] + delta * delta;
                if (score < cost[d + 1][end]) {
                    cost[d + 1][end] = score;
                    prev[d + 1][end] = start;
                }
            }
        }
    }
    if (cost[gpus][n] == inf) {
        throw std::runtime_error("Ling weights/state do not fit the requested contiguous VRAM split");
    }
    std::vector<std::pair<std::size_t, std::size_t>> out(gpus);
    std::size_t end = n;
    for (std::size_t i = gpus; i > 0; --i) {
        out[i - 1] = {prev[i][end], end};
        end = prev[i][end];
    }
    return out;
}

struct Engine::Impl {
    Impl(const std::filesystem::path& root, std::vector<sycl::device> devices, const Settings& s) :
        pack(root), settings(s) {
        if (s.context == 0 || s.context > context_limit || devices.empty() || devices.size() > layers ||
            !s.prefill_batch || s.prefill_batch > max_batch || !s.sequences || s.sequences > max_sequences ||
            s.hot_per_layer > expert_count || (!s.vram_bytes.empty() && s.vram_bytes.size() != devices.size())) {
            throw std::invalid_argument("invalid Ling context, device or memory settings");
        }
        if (!s.calibration_layers.empty() && s.calibration_dir.empty()) {
            throw std::invalid_argument("calibration layer list requires a capture directory");
        }
        if (s.speculative && !s.calibration_dir.empty()) {
            throw std::invalid_argument("speculation cannot record calibration activations from rejected branches");
        }
        if (!s.nextn_pack.empty() && (s.sequences != 1 || s.speculative || !s.calibration_dir.empty())) {
            throw std::invalid_argument("NextN requires one sequence and no calibration or external draft");
        }
        if (s.nextn_speculate && s.nextn_pack.empty()) throw std::invalid_argument("NextN speculation requires a sidecar");
        if (s.cpu_cold_gpu != static_cast<std::size_t>(-1) &&
            (!s.cpu_cold_rows || s.cpu_cold_gpu >= devices.size()))
            throw std::invalid_argument("CPU cold GPU index requires --cpu-cold-rows and a selected GPU");
        if (s.cpu_overlap && !s.cpu_cold_rows)
            throw std::invalid_argument("CPU overlap requires CPU cold Experts");
        if (s.cpu_cold_max && (!s.cpu_cold_rows || s.cpu_cold_max > expert_count))
            throw std::invalid_argument("CPU cold Expert cap requires CPU cold Experts and must be at most 512");
        if (s.mla_batch_context && (!s.mla_batch_projections || s.kv_int4)) {
            throw std::invalid_argument("batched MLA context requires batched projections and an FP32 KV cache");
        }
        if (!s.calibration_dir.empty()) {
            for (const auto l : s.calibration_layers) {
                if (l < 2 || l >= layers) throw std::invalid_argument("calibration uses MoE layers 2..41");
            }
            std::filesystem::create_directories(s.calibration_dir);
            if (!std::filesystem::is_empty(s.calibration_dir)) {
                throw std::invalid_argument("calibration capture directory must be empty");
            }
            for (std::size_t l = 2; l < layers; ++l) {
                capture_layer[l] = s.calibration_layers.empty() ||
                    std::find(s.calibration_layers.begin(), s.calibration_layers.end(), l) != s.calibration_layers.end();
            }
        }
        std::vector<std::size_t> limits;
        for (std::size_t i = 0; i < devices.size(); ++i) {
            const auto& dev = devices[i];
            if (dev.get_backend() != sycl::backend::ext_oneapi_level_zero || !dev.is_gpu() ||
                std::find(devices.begin(), devices.begin() + i, dev) != devices.begin() + i) {
                throw std::invalid_argument("Ling needs distinct Level Zero GPUs");
            }
            const auto global = dev.get_info<sycl::info::device::global_mem_size>();
            const auto budget = s.vram_bytes.empty() ? global - std::min<std::size_t>(global, 512 * mib) : s.vram_bytes[i];
            if (budget > global) throw std::invalid_argument("VRAM budget exceeds device capacity");
            limits.push_back(budget);
        }
        const auto embed = need(pack, "emb", vocab, hidden, int8);
        const auto out = need(pack, "head", vocab, hidden, int8);
        const auto final_norm = need(pack, "norm", 1, hidden, f32);
        std::array<std::size_t, layers> layer_bytes{}, layer_floor{};
        for (std::size_t l = 0; l < layers; ++l) {
            meta[l] = describe(pack, l, s.mixed_projections);
            const auto state = mla_layer(l) ?
                s.context * (s.kv_int4 ? mla_i4_words * sizeof(std::uint32_t) :
                             s.kv_int8 ? mla_i8_row_bytes : mla_cache_width * sizeof(float)) :
                (kda_history + kda_state) * sizeof(float);
            layer_bytes[l] = bytes(meta[l].fixed) +
                (s.sequences + ((s.speculative || s.nextn_speculate) && !mla_layer(l) ? 1 : 0)) * state;
            layer_floor[l] = layer_bytes[l];
            std::size_t required = 0;
            for (const auto& ex : meta[l].experts) {
                if (must_pin(ex)) {
                    if (std::any_of(ex.begin(), ex.end(), [](Ref t) { return t->bits == 2; })) {
                        throw std::runtime_error("Ling pinned int8 expert cannot have an int2 projection");
                    }
                    layer_floor[l] += bytes(ex);
                    ++required;
                }
            }
            if (required > s.hot_per_layer) {
                throw std::runtime_error("Ling int8 experts exceed the per-layer hot cap; repack cold experts at int4/int2");
            }
        }
        // Preserve the established reserve through width 16. Above it,
        // conservatively charge 1 MiB per additional activation row.
        constexpr std::size_t established_rows = 16;
        if (s.workspace_row_kib < 768 || s.workspace_row_kib > 1024)
            throw std::invalid_argument("workspace row reserve must be 768..1024 KiB");
        const auto row_capacity = std::max(established_rows, s.prefill_batch);
        if (!s.mla_query_batch || s.mla_query_batch > 32)
            throw std::invalid_argument("MLA query batch must be 1..32");
        const auto mla_queries = s.mla_batch_context ? mla_query_batch(s.context, s.prefill_batch, s.mla_query_batch) : 1;
        const bool need_mla_batch = s.mla_batch_projections || s.mla_xmx;
        const bool need_mla_rot = mla_queries > 1 || s.mla_xmx;
        const auto mla_extra =
            (mla_queries > 1 ? (mla_queries - 1) * mla_scratch_floats(s.context) * sizeof(float) : 0) +
            (need_mla_rot ? row_capacity * heads * mla_rope * sizeof(float) : 0);
        const auto reserve = workspace_budget(s.context, true) + (row_capacity - established_rows) * s.workspace_row_kib * 1024;
        std::vector<std::size_t> overhead(devices.size(), reserve +
            (s.dot != xmx::Dot::bf16 ? ((row_capacity + 7) / 8 * 8) * 108 * (xmx::group_k + sizeof(float)) : 0) +
            (s.pipeline_cold_dma ? staging_bytes(max_expert_words) : 0) +
            mla_extra +
            (need_mla_batch ? row_capacity * latent_heads * (2 * sizeof(float) + sizeof(xmx::Activation)) : 0));
        std::size_t nextn_cold = 0;
        if (!s.nextn_pack.empty()) {
            nextn_pack = std::make_unique<Pack>(s.nextn_pack, Pack::Kind::nextn);
            auto& draft = meta[nextn_layer];
            draft = describe(*nextn_pack, nextn_layer, false);
            nextn_eh = need(*nextn_pack, "eh", hidden, 2 * hidden, Pack::bf16_bits);
            nextn_enorm = need(*nextn_pack, "enorm", 1, hidden, f32);
            nextn_hnorm = need(*nextn_pack, "hnorm", 1, hidden, f32);
            nextn_norm = need(*nextn_pack, "final_norm", 1, hidden, f32);
            draft.fixed.insert(draft.fixed.end(), {nextn_eh, nextn_enorm, nextn_hnorm, nextn_norm});
            for (const auto& ex : draft.experts) nextn_cold += bytes(ex);
            overhead.back() += bytes(draft.fixed) + s.context * mla_cache_width * sizeof(float) +
                               staging_bytes(nextn_expert_words - max_expert_words) * (s.pipeline_cold_dma ? 2 : 1) +
                               hidden * (3 * sizeof(float) + 2 * sizeof(xmx::Activation));
        }
        if (s.layers_per_gpu.empty()) {
            ranges = split_layers(layer_floor, limits, overhead, embed->bytes, out->bytes + final_norm->bytes);
        } else {
            if (s.layers_per_gpu.size() != devices.size()) {
                throw std::invalid_argument("Ling layer counts must match the GPU count");
            }
            std::size_t start = 0;
            for (const auto count : s.layers_per_gpu) {
                if (!count || count > layers - start) throw std::invalid_argument("invalid Ling layers-per-GPU split");
                ranges.emplace_back(start, start + count);
                start += count;
            }
            if (start != layers) throw std::invalid_argument("Ling layer counts must sum to 42");
        }

        const auto counts = profile(s.hot_profile);
        std::size_t total_cold = nextn_cold;
        for (std::size_t d = 0; d < ranges.size(); ++d) {
            auto [begin, end] = ranges[d];
            const auto fixed = bytes_for_segment(layer_bytes, begin, end) + overhead[d] +
                (d == 0 ? embed->bytes : 0) + (d + 1 == ranges.size() ? out->bytes + final_norm->bytes : 0);
            const auto mandatory = bytes_for_segment(layer_floor, begin, end) -
                                   bytes_for_segment(layer_bytes, begin, end);
            if (fixed > limits[d] || mandatory > limits[d] - fixed) {
                throw std::invalid_argument("Ling layer split exceeds a GPU's mandatory VRAM budget");
            }
            auto left = limits[d] - fixed;
            std::vector<std::tuple<std::uint64_t, std::size_t, std::size_t>> ranked, ranked_i2;
            std::array<std::size_t, layers> admitted{};
            for (std::size_t l = begin; l < end; ++l) {
                layer[l].hot.resize(meta[l].experts.size());
                for (std::size_t e = 0; e < meta[l].experts.size(); ++e) {
                    const auto& ex = meta[l].experts[e];
                    if (must_pin(ex)) {
                        layer[l].hot[e] = true;
                        left -= bytes(ex); // included in the split's mandatory floor
                        ++admitted[l];
                    } else if (std::all_of(ex.begin(), ex.end(), [](Ref t) { return t->bits == 4; })) {
                        ranked.emplace_back(counts[l][e], l, e);
                    } else if (std::all_of(ex.begin(), ex.end(), [](Ref t) { return t->bits == 2; })) {
                        ranked_i2.emplace_back(counts[l][e], l, e);
                    }
                }
            }
            std::stable_sort(ranked.begin(), ranked.end(),
                [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
            for (const auto& [hits, l, e] : ranked) {
                const auto cost = bytes(meta[l].experts[e]);
                if (hits && admitted[l] < s.hot_per_layer && cost <= left) {
                    layer[l].hot[e] = true;
                    left -= cost;
                    ++admitted[l];
                }
            }
            if (!s.hot_profile.empty() && !ranked_i2.empty()) {
                std::stable_sort(ranked_i2.begin(), ranked_i2.end(),
                    [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
                for (const auto& [hits, l, e] : ranked_i2) {
                    const auto cost = bytes(meta[l].experts[e]);
                    if (admitted[l] < s.hot_per_layer && cost <= left) {
                        layer[l].hot[e] = true;
                        left -= cost;
                        ++admitted[l];
                    }
                }
            }
            std::size_t cold = 0, hot = 0;
            for (std::size_t l = begin; l < end; ++l) {
                for (std::size_t e = 0; e < meta[l].experts.size(); ++e) {
                    (layer[l].hot[e] ? hot : cold) += bytes(meta[l].experts[e]);
                }
            }
            total_cold += cold;
            std::cerr << "GPU " << d << " " << devices[d].get_info<sycl::info::device::name>()
                      << " layers [" << begin << ',' << end << ") fixed+reserve=" << fixed / mib
                      << " MiB, hot=" << hot / mib << " MiB, cold=" << cold / mib << " MiB\n";
        }
        if (total_cold > s.host_bytes) {
            throw std::runtime_error("Ling cold experts exceed pinned RAM budget");
        }
        std::optional<sycl::context> shared_context;
        bool use_peer = s.peer_access && devices.size() > 1;
        for (std::size_t d = 0; use_peer && d + 1 < devices.size(); ++d) {
            try {
                use_peer = devices[d + 1].ext_oneapi_can_access_peer(devices[d]);
            } catch (const sycl::exception&) {
                use_peer = false;
            }
        }
        if (use_peer) {
            try {
                shared_context.emplace(devices, handle_async);
                for (std::size_t d = 0; d + 1 < devices.size(); ++d) {
                    devices[d + 1].ext_oneapi_enable_peer_access(devices[d]);
                }
            } catch (const sycl::exception&) {
                shared_context.reset();
                use_peer = false;
            }
        }
        for (std::size_t d = 0; d < devices.size(); ++d) {
            const auto [begin, end] = ranges[d];
            const bool has_nextn = nextn_pack && d + 1 == ranges.size();
            bool has_mla = has_nextn;
            for (auto l = begin; l < end; ++l) has_mla = has_mla || mla_layer(l);
            auto cards = shared_context ? *shared_context : sycl::context(devices[d], handle_async);
            const bool slow_link = s.cpu_cold_rows &&
                (s.cpu_cold_gpu == static_cast<std::size_t>(-1) ?
                 devices[d].get_info<sycl::info::device::name>().find("B580") != std::string::npos :
                 s.cpu_cold_gpu == d);
            lanes.push_back(std::make_unique<Lane>(cards, devices[d], s.context, has_mla, limits[d], row_capacity,
                                                   s.dot, s.profile_cold_dma, s.profile_prefill, has_nextn,
                                                   s.pipeline_cold_dma, need_mla_batch, need_mla_rot, mla_queries,
                                                   slow_link ? s.cpu_cold_rows : 0));
            auto& lane = *lanes.back();
            for (std::size_t l = begin; l < end; ++l) {
                if (s.trace) std::cerr << "load layer " << l << '\n';
                for (const auto t : meta[l].fixed) {
                    if (s.trace && l == begin) std::cerr << "  upload offset " << t->offset << " bytes " << t->bytes << '\n';
                    layer[l].fixed.emplace(t, lane.vram.weight(pack, t));
                }
                for (std::size_t i = 0; i < s.sequences; ++i) {
                    auto& seq = layer[l].sequence[i];
                    if (mla_layer(l)) {
                        if (s.kv_int4) {
                            seq.cache_i4 = lane.vram.alloc<std::uint32_t>(s.context * mla_i4_words);
                        } else if (s.kv_int8) {
                            seq.cache_i8 = lane.vram.alloc<std::int8_t>(s.context * mla_i8_row_bytes);
                        } else {
                            seq.cache = lane.vram.alloc<float>(s.context * mla_cache_width);
                        }
                    } else {
                        seq.history = lane.vram.alloc<float>(kda_history + kda_state);
                        seq.state = seq.history + kda_history;
                        lane.compute.fill(seq.history, 0.0f, kda_history);
                        lane.compute.fill(seq.state, 0.0f, kda_state);
                    }
                }
                if ((s.speculative || s.nextn_speculate) && !mla_layer(l)) {
                    layer[l].checkpoint = lane.vram.alloc<float>(kda_history + kda_state);
                }
                for (std::size_t e = 0; e < meta[l].experts.size(); ++e) {
                    if (s.coalesce_cold_dma && !layer[l].hot[e]) {
                        layer[l].experts.push_back(lane.pinned.cold_expert(pack, meta[l].experts[e]));
                        continue;
                    }
                    std::array<void*, 3> resident{};
                    auto& store = layer[l].hot[e] ? lane.vram : lane.pinned;
                    for (std::size_t j = 0; j < resident.size(); ++j) {
                        resident[j] = store.weight(pack, meta[l].experts[e][j]);
                    }
                    layer[l].experts.push_back(resident);
                }
            }
            lane.compute.wait_and_throw();
        }
        embedding = proj(embed, lanes.front()->vram.weight(pack, embed));
        head = proj(out, lanes.back()->vram.weight(pack, out));
        rms = static_cast<const float*>(lanes.back()->vram.weight(pack, final_norm));
        if (nextn_pack) {
            auto& lane = *lanes.back();
            auto& draft = layer[nextn_layer];
            for (const auto t : meta[nextn_layer].fixed) draft.fixed.emplace(t, lane.vram.weight(*nextn_pack, t));
            draft.hot.resize(expert_count, false);
            for (const auto& refs : meta[nextn_layer].experts) {
                if (s.coalesce_cold_dma) {
                    draft.experts.push_back(lane.pinned.cold_expert(*nextn_pack, refs));
                    continue;
                }
                draft.experts.push_back({lane.pinned.weight(*nextn_pack, refs[0]),
                                         lane.pinned.weight(*nextn_pack, refs[1]),
                                         lane.pinned.weight(*nextn_pack, refs[2])});
            }
            draft.sequence[0].cache = lane.vram.alloc<float>(s.context * mla_cache_width);
            nextn_fp_norm = lane.vram.alloc<float>(2 * hidden);
            nextn_input = lane.vram.alloc<xmx::Activation>(2 * hidden);
            nextn_embed_host = lanes.front()->pinned.alloc<float>(hidden);
            nextn_rows.resize(std::max<std::size_t>(s.prefill_batch, 2) * hidden);
            nextn_pack->release_payload();
            std::cerr << (s.nextn_speculate ? "NextN speculative verification" : "NextN width-one evaluation")
                      << " on GPU " << lanes.size() - 1
                      << ": " << nextn_cold / mib << " MiB of routed weights in pinned host RAM\n";
        }
        pack.release_payload();
        if (s.trace) std::cerr << "weight load completed\n";
        for (std::size_t i = 0; i + 1 < lanes.size(); ++i) {
            if (use_peer) {
                boundary.emplace_back(nullptr, nullptr);
            } else {
                boundary.emplace_back(lanes[i]->pinned.alloc<float>(row_capacity * hidden),
                                       lanes[i + 1]->pinned.alloc<float>(row_capacity * hidden));
            }
            std::cerr << "Layer boundary " << i << " -> " << i + 1 << ": "
                      << (use_peer ? "peer DMA" : "pinned host DMA") << '\n';
        }
        for (std::size_t d = 0; d < lanes.size(); ++d) {
            std::cerr << "GPU " << d << " allocated USM: vram=" << lanes[d]->vram.allocated()
                      << " B, pinned=" << lanes[d]->pinned.allocated() << " B"
                      << " (" << s.sequences << " sequences)\n";
        }
    }

    static std::size_t bytes_for_segment(const std::array<std::size_t, layers>& costs,
                                         std::size_t a, std::size_t b) {
        std::size_t sum = 0;
        for (; a < b; ++a) sum += costs[a];
        return sum;
    }

    void capture(Lane& lane, std::size_t layer, char projection, const xmx::Activation* src,
                 std::size_t count, const Events& deps) const {
        sycl::event::wait_and_throw(deps);
        std::vector<xmx::Activation> packed(count);
        lane.copy.memcpy(packed.data(), src, count * sizeof(xmx::Activation)).wait_and_throw();
        std::vector<float> samples(packed.begin(), packed.end());
        const auto name = "l." + std::to_string(layer) + "." + projection + ".f32";
        std::ofstream stream(settings.calibration_dir / name, std::ios::binary | std::ios::app);
        if (!stream.write(reinterpret_cast<const char*>(samples.data()), count * sizeof(float))) {
            throw std::runtime_error("failed to write GPTQ activations: " + name);
        }
    }

    sycl::event route_wave(std::span<const RoutedTask* const> wave, bool hot, std::size_t l, Lane& lane,
                           std::size_t rows, const sycl::event& normalized, const Events& reused,
                           std::size_t bank, const Events& previous_reader) {
        const auto& schema = meta[l];
        const auto& weights = layer[l];
        const auto count = wave.size();
        // Route maps are staged in a device ring instead of kernel arguments:
        // Xe caps the argument block well below eight 1024-row maps.
        constexpr std::size_t route_slots = Lane::route_slots;
        std::size_t slot = 0;
        DeviceRoute* maps = nullptr;
        Events map_ready;
        std::size_t max_wave_rows = 0;
        if (rows > 1) {
            slot = lane.route_next++ % route_slots;
            maps = lane.route_maps + slot * Lane::hot_wave_cap;
            if (lane.route_next > route_slots) lane.route_ready[slot].wait_and_throw();
            for (std::size_t i = 0; i < count; ++i) {
                auto& task = lane.route_staging[slot * Lane::hot_wave_cap + i];
                task.count = wave[i]->count;
                max_wave_rows = std::max<std::size_t>(max_wave_rows, task.count);
                wave[i]->visit(rows, [&](std::size_t at, std::size_t token, std::size_t route_slot) {
                    task.entries[at] = static_cast<std::uint16_t>(token * routes + route_slot);
                });
            }
            map_ready.push_back(
                lane.compute.memcpy(maps, lane.route_staging + slot * Lane::hot_wave_cap, count * sizeof(DeviceRoute)));
        }
        const auto input = lane.norm;
        const auto in_pack = lane.expert_in;
        const auto temporary = lane.expert_partial;
        const auto routed = lane.expert_out;
        auto staged = lane.staging[bank];
        Events dma;
        if (!hot) {
            auto enqueue = [&](void* dest, const void* source, std::size_t size) {
                dma.push_back(lane.copy.memcpy(dest, source, size, previous_reader));
                if (l == nextn_layer) {
                    stats.nextn_cold_bytes += size;
                    ++stats.nextn_cold_copies;
                } else {
                    stats.cold_bytes += size;
                    lane.cold.bytes += size;
                    ++lane.cold.copies;
                    if (settings.profile_cold_dma) lane.cold_profile.push_back(dma.back());
                }
            };
            for (std::size_t i = 0; i < count; ++i) {
                const auto e = wave[i]->expert;
                const auto& refs = schema.experts[e];
                for (std::size_t j = 0; j < 3; ++j) {
                    if (refs[j]->bytes > lane.staging_words * sizeof(std::uint32_t)) {
                        throw std::runtime_error("Ling expert exceeds compressed DMA slot");
                    }
                }
                if (settings.coalesce_cold_dma) {
                    staged[i] = expert_views(staged[i][0], refs);
                    enqueue(staged[i][0], weights.experts[e][0], bytes(refs));
                } else {
                    for (std::size_t j = 0; j < 3; ++j) {
                        enqueue(staged[i][j], weights.experts[e][j], refs[j]->bytes);
                    }
                }
            }
        }
        auto sources = reused;
        sources.push_back(normalized);
        sources.insert(sources.end(), map_ready.begin(), map_ready.end());
        if (rows > 1) {
            constexpr std::size_t vec_h = 8; // 8 BF16 = 16 bytes
            auto gathered = lane.compute.submit([&](sycl::handler& handler) {
                handler.depends_on(sources);
                handler.parallel_for(
                    sycl::nd_range<3>({count, max_wave_rows, hidden / vec_h}, {1, 1, 64}),
                    [=](sycl::nd_item<3> idx) {
                        const auto j = idx.get_global_id(0);
                        const auto i = idx.get_global_id(1);
                        const auto vec = idx.get_global_id(2);
                        const auto& task = maps[j];
                        if (i >= task.count) return;
                        const auto ch = vec * vec_h;
                        const auto tok = task.entries[i] / routes;
                        *reinterpret_cast<sycl::vec<std::uint32_t, 4>*>(in_pack[j] + i * hidden + ch) =
                            *reinterpret_cast<const sycl::vec<std::uint32_t, 4>*>(input + tok * hidden + ch);
                    });
            });
            sources = {gathered};
        }
        sources.insert(sources.end(), dma.begin(), dma.end());
        struct Bucket {
            std::size_t key{}, rows{};
            std::vector<ExpertJob> jobs;
        };
        std::array<Bucket, Lane::hot_wave_cap> batches;
        std::size_t num_batches = 0;
        const bool ragged = settings.ragged_experts && rows > 1;
        for (std::size_t i = 0; i < count; ++i) {
            const auto& t = *wave[i];
            auto ex = expert(schema.experts[t.expert], hot ? weights.experts[t.expert] : staged[i]);
            const std::size_t live = t.count;
            // Keep precisely the same DPAS M tile as the uniform path.
            const auto group = ragged ? expert_row_tile(live) : live - 1;
            const auto end = batches.begin() + num_batches;
            auto bucket = std::find_if(batches.begin(), end, [&](const Bucket& b) { return b.key == group; });
            if (bucket == end) {
                bucket->key = group;
                ++num_batches;
            }
            bucket->rows = std::max(bucket->rows, live);
            bucket->jobs.push_back({ex, rows == 1 ? input : in_pack[i], lane.scratch[i],
                rows == 1 ? routed + t.slot_at(0) * hidden : temporary[i], l == nextn_layer ? 0.0f : routed_limit(l), live});
        }
        Events done;
        auto submitted = std::span(batches).first(num_batches);
        std::sort(submitted.begin(), submitted.end(), [](const Bucket& a, const Bucket& b) { return a.key < b.key; });
        const bool capturing = l < layers && capture_layer[l];
        const auto use_quant = lane.dot != xmx::Dot::bf16 && l != nextn_layer;
        const bool fast_prepare = (rows == 1) && use_quant && !capturing;
        for (const auto& bucket : submitted) {
            done.push_back(expert_ffn_batch(lane.compute, bucket.jobs, bucket.rows, hidden, expert_intermediate,
                settings.clamp, sources, lane.dot, &lane.integer, l < layers ? &stats.routed_ffn_kernels : nullptr,
                capturing ? nullptr : &lane.down_integer, fast_prepare));
        }
        if (capturing) {
            for (std::size_t i = 0; i < count; ++i) {
                capture(lane, l, 'd', lane.scratch[i].inner, wave[i]->count * expert_intermediate, done);
            }
        }
        if (rows == 1) return done.front(); // no gather, scatter, or route-map upload
        constexpr std::size_t vec_f = 4; // 4 fp32 = 16 bytes
        auto scattered = lane.compute.submit([&](sycl::handler& handler) {
            handler.depends_on(done);
            handler.parallel_for(
                sycl::nd_range<3>({count, max_wave_rows, hidden / vec_f}, {1, 1, 64}),
                [=](sycl::nd_item<3> idx) {
                    const auto j = idx.get_global_id(0);
                    const auto i = idx.get_global_id(1);
                    const auto vec = idx.get_global_id(2);
                    const auto& task = maps[j];
                    if (i >= task.count) return;
                    const auto ch = vec * vec_f;
                    *reinterpret_cast<sycl::float4*>(routed + task.entries[i] * hidden + ch) =
                        *reinterpret_cast<const sycl::float4*>(temporary[j] + i * hidden + ch);
                });
        });
        lane.route_ready[slot] = scattered;
        return scattered;
    }

    sycl::event run_layer(std::size_t l, Lane& lane, std::span<const Row> batch, const Events& deps,
                           bool save_prefix = false, bool prompt = false) {
        const bool profile_prefill = prompt && settings.profile_prefill;
        const auto rows = batch.size();
        const auto& m = meta[l];
        auto& w = layer[l];
        const bool detail = settings.trace_decode_layers && !prompt && (l == 0 || l == 5 || l == 36);
        auto checkpoint_time = detail ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto checkpoint = [&](std::string_view label, const Events& events) {
            if (!detail) return;
            sycl::event::wait_and_throw(events);
            const auto now = std::chrono::steady_clock::now();
            std::cerr << "decode_stage position=" << batch.front().position << " rows=" << rows
                      << " layer=" << l << " stage=" << label << " wall_ms="
                      << std::chrono::duration<double, std::milli>(now - checkpoint_time).count() << '\n';
            checkpoint_time = now;
        };
        const bool use_quant = lane.dot != xmx::Dot::bf16 && l != nextn_layer;
        auto n = use_quant
            ? norm_and_quantize(lane.compute, lane.x, fp(w, m.att_norm), lane.fp_norm, lane.norm, &lane.integer, rows, deps)
            : norm(lane.compute, lane.x, fp(w, m.att_norm), lane.fp_norm, lane.norm, rows, deps);
        checkpoint("att_norm", {n});
        Events attention;
        if (l == nextn_layer || mla_layer(l)) {
            auto project_att = [&](Ref t, float* out) {
                if (use_quant) {
                    const auto p = proj(t, w.fixed.at(t));
                    return xmx::multiply_prepared(lane.compute, p.bits, t->batches, rows, t->outputs, t->inputs,
                                                  p.packed, out, rows * t->outputs, {n}, lane.dot, lane.integer);
                }
                return project(lane, w, t, lane.norm, out, {n}, rows);
            };
            auto q = project_att(m.q, lane.q);
            auto g = project_att(m.g, lane.g);
            auto kv = project_att(m.kv, lane.k);
            if (use_quant) lane.integer.busy = lane.compute.ext_oneapi_submit_barrier({q, g, kv});
            checkpoint("mla_input_projections", {q, g, kv});
            const bool batch_heads = prompt && (settings.mla_batch_projections || settings.mla_xmx) && rows > 1;
            if (l < layers) stats.mla_head_projections += batch_heads ? 2 : 2 * rows;
            if (batch_heads) {
                const auto* queries = lane.q;
                auto* packed = lane.mla_batch_bf;
                auto packed_q = lane.compute.submit([&](sycl::handler& handler) {
                    handler.depends_on(q);
                    handler.parallel_for(sycl::range<1>(heads * rows * mla_nope), [=](sycl::id<1> idx) {
                        const auto i = idx[0], token = i / mla_nope % rows, head = i / (mla_nope * rows);
                        packed[i] = xmx::Activation(queries[token * q_mla + head * (mla_nope + mla_rope) + i % mla_nope]);
                    });
                });
                auto absorbed = project(lane, w, m.wk, packed, lane.mla_batch_q, {packed_q}, rows, rows * mla_nope);
                Events ready{absorbed, kv};
                const auto& first = batch.front();
                const bool contiguous = std::all_of(batch.begin() + 1, batch.end(), [&](const Row& row) {
                    const auto idx = static_cast<std::size_t>(&row - batch.data());
                    return row.input.sequence == first.input.sequence && row.position == first.position + idx;
                });
                if (settings.mla_xmx && contiguous && !w.sequence[first.input.sequence].cache_i4) {
                    const auto& seq = w.sequence[first.input.sequence];
                    if (seq.cache_i8) {
                        auto appended = mla_append_batch_i8(lane.compute, first.position, rows, lane.q, lane.k,
                            fp(w, m.kv_norm), seq.cache_i8, lane.mla_batch_rot, {q, kv});
                        ready = {mla_context_batch_xmx_i8(lane.compute, first.position + 1, rows,
                            lane.mla_batch_q, lane.mla_batch_rot, seq.cache_i8, lane.mla_batch_ctx,
                            {absorbed, appended}, rows * mla_latent)};
                    } else {
                        auto* cache = seq.cache;
                        auto appended = mla_append_batch(lane.compute, first.position, rows, lane.q, lane.k,
                            fp(w, m.kv_norm), cache, lane.mla_batch_rot, {q, kv});
                        ready = {mla_context_batch_xmx(lane.compute, first.position + 1, rows,
                            lane.mla_batch_q, lane.mla_batch_rot, cache, lane.mla_batch_ctx,
                            {absorbed, appended}, rows * mla_latent)};
                    }
                    ++stats.mla_context_submissions;
                } else if (lane.mla_query_rows > 1 && contiguous && !w.sequence[first.input.sequence].cache_i4 &&
                           !w.sequence[first.input.sequence].cache_i8) {
                    auto* cache = w.sequence[first.input.sequence].cache;
                    auto appended = mla_append_batch(lane.compute, first.position, rows, lane.q, lane.k,
                        fp(w, m.kv_norm), cache, lane.mla_batch_rot, {q, kv});
                    ready = {absorbed, appended};
                    for (std::size_t t = 0; t < rows; t += lane.mla_query_rows) {
                        const auto take = std::min(lane.mla_query_rows, rows - t);
                        ready = {mla_context_batch(lane.compute, first.position + t + 1, take,
                            lane.mla_batch_q + t * mla_latent, lane.mla_batch_rot + t * heads * mla_rope,
                            cache, lane.mla_tmp, lane.mla_batch_ctx + t * mla_latent, ready, rows * mla_latent)};
                        ++stats.mla_context_submissions;
                    }
                } else for (std::size_t t = 0; t < rows; ++t) {
                    const auto position = batch[t].position;
                    const auto& seq = w.sequence[batch[t].input.sequence];
                    auto* q_t = lane.q + t * q_mla;
                    auto* kv_t = lane.k + t * mla_cache_width;
                    auto append = seq.cache_i4 ?
                        mla_append_i4(lane.compute, position, q_t, kv_t, fp(w, m.kv_norm),
                                      seq.cache_i4, lane.row_scratch, lane.q_rot, ready) :
                        seq.cache_i8 ?
                        mla_append_i8(lane.compute, position, q_t, kv_t, fp(w, m.kv_norm),
                                      seq.cache_i8, lane.q_rot, ready) :
                        mla_append(lane.compute, position, q_t, kv_t, fp(w, m.kv_norm),
                                   seq.cache, lane.q_rot, ready);
                    auto* query = lane.mla_batch_q + t * mla_latent;
                    auto* context = lane.mla_batch_ctx + t * mla_latent;
                    ready = {seq.cache_i4 ?
                        mla_context_i4(lane.compute, position + 1, query, lane.q_rot, seq.cache_i4,
                                       lane.mla_tmp, context, {append}, rows * mla_latent) :
                        seq.cache_i8 ?
                        mla_context_i8(lane.compute, position + 1, query, lane.q_rot, seq.cache_i8,
                                       lane.mla_tmp, context, {append}, rows * mla_latent) :
                        mla_context(lane.compute, position + 1, query, lane.q_rot, seq.cache,
                                    lane.mla_tmp, context, {append}, rows * mla_latent)};
                    ++stats.mla_context_submissions;
                }
                auto ctx = cast(lane.compute, lane.mla_batch_ctx, packed, rows * latent_heads, ready);
                auto value = project(lane, w, m.wv, packed, lane.mla_batch_q, {ctx}, rows, rows * mla_latent);
                attention = {mla_gate_transpose(lane.compute, rows, lane.g, lane.mla_batch_q, lane.attention, {value, g})};
            } else for (std::size_t t = 0; t < rows; ++t) {
                if (l < layers) ++stats.mla_context_submissions;
                const auto position = batch[t].position;
                const auto& seq = w.sequence[batch[t].input.sequence];
                auto before = attention;
                before.push_back(q);
                before.push_back(kv);
                auto* q_t = lane.q + t * q_mla;
                auto* value_out = lane.attention + t * kda_width;
                auto* kv_t = lane.k + t * mla_cache_width;
                auto append = seq.cache_i4 ?
                    mla_append_i4(lane.compute, position, q_t, kv_t, fp(w, m.kv_norm),
                                  seq.cache_i4, lane.row_scratch, lane.q_rot, before) :
                    seq.cache_i8 ?
                    mla_append_i8(lane.compute, position, q_t, kv_t, fp(w, m.kv_norm),
                                  seq.cache_i8, lane.q_rot, before) :
                    mla_append(lane.compute, position, q_t, kv_t, fp(w, m.kv_norm),
                               seq.cache, lane.q_rot, before);
                auto qbf = cast(lane.compute, q_t, lane.bf_tmp, q_mla, before);
                auto absorbed = project(lane, w, m.wk, lane.bf_tmp, lane.q_abs, {qbf}, 1, mla_nope + mla_rope);
                auto attn = seq.cache_i4 ?
                    mla_context_i4(lane.compute, position + 1, lane.q_abs, lane.q_rot, seq.cache_i4,
                                   lane.mla_tmp, lane.ctx, {append, absorbed}) :
                    seq.cache_i8 ?
                    mla_context_i8(lane.compute, position + 1, lane.q_abs, lane.q_rot, seq.cache_i8,
                                   lane.mla_tmp, lane.ctx, {append, absorbed}) :
                    mla_context(lane.compute, position + 1, lane.q_abs, lane.q_rot, seq.cache,
                                lane.mla_tmp, lane.ctx, {append, absorbed});
                auto ctx = cast(lane.compute, lane.ctx, lane.bf_tmp, latent_heads, {attn});
                auto value = project(lane, w, m.wv, lane.bf_tmp, value_out, {ctx}, 1, mla_latent);
                attention = {mla_gate(lane.compute, lane.g + t * heads, value_out, {value, g})};
            }
        } else {
            const std::array projections{std::pair{m.q, lane.q}, std::pair{m.k, lane.k},
                std::pair{m.v, lane.v}, std::pair{m.f, lane.f}, std::pair{m.g, lane.g}};
            Events projected;
            for (auto bits : {xmx::Bits::i2, xmx::Bits::i4, xmx::Bits::i8}) {
                if (use_quant && (lane.dot == xmx::Dot::subbyte || bits == xmx::Bits::i8)) {
                    std::array<xmx::PreparedJob, projections.size()> pjobs{};
                    std::size_t count = 0;
                    for (const auto& [tensor, out] : projections) {
                        const auto p = proj(tensor, w.fixed.at(tensor));
                        if (p.bits == bits) pjobs[count++] = {p.packed, out, 0, rows};
                    }
                    if (count) {
                        projected.push_back(xmx::multiply_indirect_prepared(
                            lane.compute, bits, rows, kda_width, hidden,
                            std::span(pjobs).first(count), lane.integer, {n}, lane.dot));
                    }
                } else {
                    std::array<xmx::Job, projections.size()> jobs{};
                    std::size_t count = 0;
                    for (const auto& [tensor, out] : projections) {
                        const auto p = proj(tensor, w.fixed.at(tensor));
                        if (p.bits == bits) jobs[count++] = {lane.norm, p.packed, out};
                    }
                    if (count) {
                        projected.push_back(xmx::multiply_indirect(lane.compute, bits, rows, kda_width, hidden,
                                                                    std::span(jobs).first(count), {n}, lane.dot, &lane.integer));
                    }
                }
            }
            if (use_quant && (lane.dot == xmx::Dot::subbyte || proj(m.b, w.fixed.at(m.b)).bits == xmx::Bits::i8)) {
                const auto pb = proj(m.b, w.fixed.at(m.b));
                projected.push_back(xmx::multiply_prepared(
                    lane.compute, pb.bits, m.b->batches, rows, m.b->outputs, m.b->inputs,
                    pb.packed, lane.b, rows * m.b->outputs, {n}, lane.dot, lane.integer));
            } else {
                projected.push_back(project(lane, w, m.b, lane.norm, lane.b, {n}, rows));
            }
            if (use_quant && projected.size() > 1) {
                lane.integer.busy = lane.compute.ext_oneapi_submit_barrier(projected);
            } else if (use_quant && projected.size() == 1) {
                lane.integer.busy = projected.front();
            }
            checkpoint("kda_input_projections", projected);
            auto stateful = [&](std::size_t t) {
                const auto off = t * kda_width;
                const auto& state = w.sequence[batch[t].input.sequence];
                return Kda{lane.q + off, lane.k + off, lane.v + off, lane.f + off,
                    lane.b + t * heads, lane.g + off, fp(w, m.a_log), fp(w, m.dt_bias), fp(w, m.conv), fp(w, m.o_norm),
                    state.history, state.state, lane.attention + off, lane.bf_tmp + off};
            };
            const bool chunk = !save_prefix && settings.kda_chunked && rows > 1 && std::all_of(batch.begin(), batch.end(),
                [&](const Row& row) { return row.input.sequence == batch.front().input.sequence; });
            if (chunk) {
                attention = {kda_chunk(lane.compute, stateful(0), rows, projected)};
            } else {
                std::array<Events, max_sequences> tails;
                for (std::size_t t = 0; t < rows; ++t) {
                    auto& tail = tails[batch[t].input.sequence];
                    const auto args = stateful(t);
                    tail = {kda_step(lane.compute, args, tail.empty() ? projected : tail)};
                    if (save_prefix && t == 0) {
                        tail = {lane.compute.memcpy(w.checkpoint, args.history,
                                                     (kda_history + kda_state) * sizeof(float), tail)};
                    }
                }
                for (const auto& tail : tails) {
                    if (!tail.empty()) attention.push_back(tail.front());
                }
            }
        }
        checkpoint("attention", attention);
        auto abf = (l == nextn_layer || mla_layer(l))
            ? Events{cast(lane.compute, lane.attention, lane.bf_tmp, rows * kda_width, attention)}
            : attention;
        auto projected = project(lane, w, m.o, lane.bf_tmp, lane.residual, abf, rows);
        auto fn = use_quant
            ? norm_and_quantize(lane.compute, lane.x, fp(w, m.ff_norm), lane.fp_norm, lane.norm, &lane.integer, rows, {projected}, lane.residual)
            : norm(lane.compute, lane.x, fp(w, m.ff_norm), lane.fp_norm, lane.norm, rows, {add_to(lane.compute, lane.x, lane.residual, rows, {projected})});
        checkpoint("att_out_ff_norm", {fn});
        const auto& r = m.dense_shared;
        const auto shared = expert(r, {w.fixed.at(r[0]), w.fixed.at(r[1]), w.fixed.at(r[2])});
        if (l < 2) {
            auto y = expert_ffn(lane.compute, shared, rows, hidden, dense_intermediate, lane.norm,
                                lane.scratch[Lane::hot_wave_cap], lane.ff, 0.0f, settings.clamp, {fn}, lane.dot,
                                &lane.integer, &lane.down_integer, use_quant);
            auto end = add_to(lane.compute, lane.x, lane.ff, rows, {y});
            checkpoint("dense_ffn", {end});
            if (profile_prefill) lane.prefill_profile.push_back({n, fn, end, {}, mla_layer(l)});
            return end;
        }
        auto gate = router_logits(lane.compute, rows, hidden, lane.fp_norm, fp(w, m.router), lane.logits, {fn});
        auto selected = select_experts(lane.compute, rows, lane.logits, fp(w, m.bias), lane.selection, {gate});
        auto host = (rows == 1 ? lane.compute : lane.copy)
                        .memcpy(lane.host_pick, lane.selection, rows * sizeof(Selection), selected);
        stats.router_bytes += rows * sizeof(Selection);
        auto* shared_out = lane.expert_out + rows * routes * hidden;
        Events done{expert_ffn(lane.compute, shared, rows, hidden, expert_intermediate, lane.norm,
            lane.scratch[Lane::hot_wave_cap], shared_out, l == nextn_layer ? 0.0f : shared_limit(l, settings.clamp), settings.clamp, {fn},
            lane.dot, &lane.integer, &lane.down_integer, use_quant)};
        using Clock = std::chrono::steady_clock;
        const auto wait_start = profile_prefill ? Clock::now() : Clock::time_point{};
        host.wait_and_throw();
        const auto wait_end = profile_prefill ? Clock::now() : Clock::time_point{};
        if (l < layers && capture_layer[l]) capture(lane, l, 'g', lane.norm, rows * hidden, {fn});
        auto& groups = lane.route_groups;
        auto& active = lane.active_experts;
        active.clear();
        for (std::size_t t = 0; t < rows; ++t) {
            for (std::size_t j = 0; j < routes; ++j) {
                const auto e = lane.host_pick[t].id[j];
                if (e >= expert_count || !std::isfinite(lane.host_pick[t].weight[j])) {
                    std::array<float, expert_count> raw{};
                    lane.copy.memcpy(raw.data(), lane.logits + t * expert_count, sizeof(raw)).wait_and_throw();
                    const auto invalid = std::count_if(raw.begin(), raw.end(),
                        [](float x) { return !std::isfinite(x); });
                    throw std::runtime_error("Ling router produced an invalid selection at layer " +
                        std::to_string(l) + ", sequence " + std::to_string(batch[t].input.sequence) +
                        ", position " + std::to_string(batch[t].position) + ", slot " +
                        std::to_string(j) + " (id=" + std::to_string(e) + ", non-finite logits=" +
                        std::to_string(invalid) + "/" + std::to_string(expert_count) + ")");
                }
                auto& task = groups[e];
                if (!task.count) active.push_back(e);
                if (!task.add(t, j)) throw std::runtime_error("duplicate or out-of-bounds Ling expert route");
                task.expert = e;
                if (l < layers) {
                    ++observed[l][e];
                    ++stats.routed_experts;
                    if (w.hot[e]) ++stats.hot_hits;
                }
            }
        }
        // Hot work starts first. Cold DMA can run concurrently with shared
        // and hot GEMMs. Each cold expert crosses PCIe once per batch.
        Events reused;
        std::array<Events, 2> staging_readers;
        std::size_t cold_wave = 0;
        std::vector<const RoutedTask*> cpu_tasks;
        const auto is_i4 = [](const auto* t) { return t->bits == 4; };
        auto cpu_eligible = [&](std::size_t e) {
            const auto& task = groups[e];
            const auto& ex = m.experts[e];
            return !w.hot[e] && lane.cpu_cold_rows && task.count && task.count <= lane.cpu_cold_rows &&
                is_i4(ex[0]) && is_i4(ex[1]) && is_i4(ex[2]);
        };
        std::array<bool, expert_count> cpu_selected{};
        for (auto e : active) {
            if (cpu_eligible(e) && (!settings.cpu_cold_max || cpu_tasks.size() < settings.cpu_cold_max)) {
                cpu_selected[e] = true;
                cpu_tasks.push_back(&groups[e]);
            }
        }
        Events cpu_input;
        if (!cpu_tasks.empty() && settings.cpu_overlap) {
            cpu_input.push_back(lane.cpu_copy->memcpy(
                lane.cpu_in, lane.norm, rows * hidden * sizeof(xmx::Activation), Events{fn}));
        }
        auto& ring = lane.route_ring;
        for (const bool hot : {true, false}) {
            ring.clear();
            for (auto e : active) {
                if (w.hot[e] != hot) continue;
                auto* task = &groups[e];
                if (cpu_selected[e]) continue;
                ring.push_back(task);
            }
            if (prompt && settings.ragged_experts && rows > 1) {
                std::stable_sort(ring.begin(), ring.end(), [&](const auto* a, const auto* b) {
                    const auto ba = m.experts[a->expert][0]->bits;
                    const auto bb = m.experts[b->expert][0]->bits;
                    if (ba != bb) return ba < bb;
                    const auto da = m.experts[a->expert][2]->bits;
                    const auto db = m.experts[b->expert][2]->bits;
                    if (da != db) return da < db;
                    return expert_row_tile(a->count) < expert_row_tile(b->count);
                });
            }
            const std::size_t wave_cap = !(l < layers && capture_layer[l]) ? Lane::hot_wave_cap : routes;
            for (std::size_t i = 0; i < ring.size(); i += wave_cap) {
                auto wave = std::span(ring).subspan(i, std::min(wave_cap, ring.size() - i));
                const auto bank = !hot && settings.pipeline_cold_dma ? cold_wave % staging_readers.size() : 0;
                auto ready = route_wave(wave, hot, l, lane, rows, fn, reused, bank, staging_readers[bank]);
                reused = {ready};
                if (!hot) {
                    staging_readers[bank] = {ready};
                    ++cold_wave;
                }
            }
        }
        // Reset only the active entries in `route_groups` to avoid zeroing 670 KB per chunk.
        for (auto e : active) {
            groups[e].count = 0;
            groups[e].present.fill(0);
            groups[e].slots.fill(0);
        }
        done.insert(done.end(), reused.begin(), reused.end());
        if (!cpu_tasks.empty()) {
            // The normalized rows are on the GPU. Fetch them once, then let
            // the already-submitted XMX waves run while the CPU handles these
            // Experts, so the round trip hides under other Experts' work.
            const auto cpu_start = Clock::now();
            if (settings.cpu_overlap) {
                sycl::event::wait_and_throw(cpu_input);
            } else {
                lane.copy.memcpy(lane.cpu_in, lane.norm, rows * hidden * sizeof(xmx::Activation), Events{fn})
                    .wait_and_throw();
            }
            for (const auto* task : cpu_tasks) {
                const auto count = task->count;
                task->visit(rows, [&](std::size_t i, std::size_t token, std::size_t) {
                    std::copy_n(lane.cpu_in + token * hidden, hidden, lane.cpu_roundtrip.data() + i * hidden);
                });
                lane.cpu_expert->run(expert(m.experts[task->expert], w.experts[task->expert]),
                    count, lane.cpu_roundtrip.data(), lane.cpu_values,
                    l == nextn_layer ? 0.0f : routed_limit(l), settings.clamp);
                task->visit(rows, [&](std::size_t i, std::size_t token, std::size_t slot) {
                    auto& output_queue = settings.cpu_overlap ? *lane.cpu_copy : lane.copy;
                    done.push_back(output_queue.memcpy(lane.expert_out + (token * routes + slot) * hidden,
                        lane.cpu_values + i * hidden, hidden * sizeof(float)));
                });
                // The next Expert overwrites cpu_values. The copy queue is
                // in order, so waiting for its final row protects all rows.
                done.back().wait_and_throw();
                ++stats.cpu_cold_experts;
                stats.cpu_cold_rows += count;
            }
            stats.cpu_cold_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - cpu_start).count();
        }
        auto end = combine_experts(lane.compute, rows, hidden, lane.selection, lane.expert_out,
                                   shared_out, lane.x, done, true);
        checkpoint("moe_ffn", {end});
        if (profile_prefill) {
            lane.prefill_profile.push_back({n, fn, end, std::pair{gate, selected}, mla_layer(l)});
            lane.prefill.router_wait_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(wait_end - wait_start).count();
            lane.prefill.route_submit_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - wait_end).count();
        }
        return end;
    }

    static void collect_prefill(Lane& lane) {
        auto start = [](const sycl::event& e) {
            return e.get_profiling_info<sycl::info::event_profiling::command_start>();
        };
        auto end = [](const sycl::event& e) {
            return e.get_profiling_info<sycl::info::event_profiling::command_end>();
        };
        for (const auto& sample : lane.prefill_profile) {
            const auto from = start(sample.start), pivot = end(sample.ffn_norm), until = end(sample.end);
            if (pivot < from || until < pivot) throw std::runtime_error("non-monotonic prefill profiling timestamps");
            ++lane.prefill.layer_chunks;
            (sample.mla ? lane.prefill.mla_ns : lane.prefill.kda_ns) += pivot - from;
            (sample.router ? lane.prefill.moe_ns : lane.prefill.dense_ns) += until - pivot;
            if (sample.router) {
                const auto r0 = start(sample.router->first), r1 = end(sample.router->second);
                if (r1 < r0) throw std::runtime_error("non-monotonic router profiling timestamps");
                lane.prefill.router_gpu_ns += r1 - r0;
            }
        }
        lane.prefill_profile.clear();
    }

    std::vector<float> forward(std::span<const Row> batch, std::size_t logits_rows, bool save_prefix = false,
                               bool prompt = false, bool allow_pipeline_async = false) {
        const auto rows = batch.size();
        auto& first = *lanes.front();
        Events deps;
        Events gather_deps;
        if (first.pending_end) {
            gather_deps.push_back(*first.pending_end);
            first.pending_end.reset();
        }
        for (std::size_t i = 0; i < rows; ++i) {
            deps.push_back(xmx::gather_int8(first.compute, vocab, hidden, batch[i].input.token, embedding.packed,
                                           first.x + i * hidden, gather_deps));
        }
        for (std::size_t d = 0; d < lanes.size(); ++d) {
            auto& lane = *lanes[d];
            const auto [begin, end] = ranges[d];
            for (auto l = begin; l < end; ++l) {
                if (settings.trace) std::cerr << "position " << batch.front().position << " layer " << l << '\n';
                const auto layer_start = settings.trace_decode_layers && !prompt ?
                    std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                deps = {run_layer(l, lane, batch, deps, save_prefix, prompt)};
                if (settings.trace_decode_layers && !prompt) {
                    deps.front().wait_and_throw();
                    const auto ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - layer_start).count();
                    std::cerr << "decode_layer position=" << batch.front().position << " rows=" << rows
                              << " gpu=" << d << " layer=" << l << " wall_ms=" << ms << '\n';
                }
            }
            if (d + 1 < lanes.size()) {
                auto& next = *lanes[d + 1];
                const auto activation_bytes = rows * hidden * sizeof(float);
                const auto [out, in] = boundary[d];
                if (!out) {
                    deps.front().wait_and_throw();
                    if (next.pending_end) {
                        next.pending_end->wait_and_throw();
                        next.pending_end.reset();
                    }
                    deps = {next.copy.memcpy(next.x, lane.x, activation_bytes)};
                    stats.boundary_bytes += activation_bytes;
                } else {
                    lane.copy.memcpy(out, lane.x, activation_bytes, deps).wait_and_throw();
                    if (next.pending_end) {
                        next.pending_end->wait_and_throw();
                        next.pending_end.reset();
                    }
                    std::memcpy(in, out, activation_bytes);
                    deps = {next.copy.memcpy(next.x, in, activation_bytes)};
                    stats.boundary_bytes += 2 * activation_bytes;
                }
            }
        }
        std::vector<float> result;
        if (nextn_pack) {
            auto& last = *lanes.back();
            auto captured = last.copy.memcpy(nextn_rows.data(), last.x, rows * hidden * sizeof(float), deps);
            if (!logits_rows) captured.wait_and_throw();
        }
        if (logits_rows) {
            auto& last = *lanes.back();
            auto n = norm(last.compute, last.x + (rows - logits_rows) * hidden, rms,
                          last.fp_norm, last.norm, logits_rows, deps);
            auto h = xmx::multiply(last.compute, head.bits, logits_rows, vocab, hidden, last.norm,
                                   head.packed, last.logits, {n}, last.dot, &last.integer);
            result.resize(logits_rows * vocab);
            last.copy.memcpy(result.data(), last.logits, result.size() * sizeof(float), h).wait_and_throw();
            stats.logits_bytes += result.size() * sizeof(float);
        } else if (allow_pipeline_async && lanes.size() > 1 && !nextn_pack &&
                   !settings.profile_prefill && !settings.profile_cold_dma) {
            // Overlap B580's tail layers with the next prompt chunk on B70.
            lanes.back()->pending_end = deps.front();
            for (const auto& row : batch) ++positions[row.input.sequence];
            return result;
        } else {
            deps.front().wait_and_throw();
        }
        if (prompt && settings.profile_prefill) {
            for (auto& device : lanes) collect_prefill(*device);
        }
        // The final layer depends on all these copies. Collect timestamps
        // after the existing sync, not in the routing loop.
        if (settings.profile_cold_dma) {
            for (auto& device : lanes) {
                for (const auto& e : device->cold_profile) {
                    const auto begin = e.get_profiling_info<sycl::info::event_profiling::command_start>();
                    const auto end = e.get_profiling_info<sycl::info::event_profiling::command_end>();
                    device->cold.active_ns += end - begin;
                }
                device->cold_profile.clear();
            }
        }
        for (const auto& row : batch) ++positions[row.input.sequence];
        return result;
    }

    // Evaluate the official draft teacher-forced on the target token. The
    // diagnostic never commits a proposal: it isolates alignment and acceptance
    // before using NextN in an accelerated target verification window.
    std::optional<std::uint32_t> nextn_step(std::uint32_t token, bool predict) {
        auto& first = *lanes.front();
        auto& lane = *lanes.back();
        auto& weights = layer[nextn_layer];
        sycl::event embedding_ready;
        if (&first == &lane) {
            embedding_ready = xmx::gather_int8(lane.compute, vocab, hidden, token, embedding.packed, lane.residual);
        } else {
            const auto gathered = xmx::gather_int8(first.compute, vocab, hidden, token, embedding.packed, first.x);
            first.copy.memcpy(nextn_embed_host, first.x, hidden * sizeof(float), gathered).wait_and_throw();
            embedding_ready = lane.copy.memcpy(lane.residual, nextn_embed_host, hidden * sizeof(float));
        }
        const auto previous = lane.copy.memcpy(lane.x, nextn_previous.data(), hidden * sizeof(float));
        const auto e = norm(lane.compute, lane.residual, fp(weights, nextn_enorm), nextn_fp_norm,
                            nextn_input, 1, {embedding_ready});
        const auto h = norm(lane.compute, lane.x, fp(weights, nextn_hnorm), nextn_fp_norm + hidden,
                            nextn_input + hidden, 1, {previous});
        const auto mixed = project(lane, weights, nextn_eh, nextn_input, lane.x, {e, h});
        const std::array batch{Row{{0, token}, nextn_position}};
        auto done = run_layer(nextn_layer, lane, batch, {mixed});
        ++nextn_position;
        if (!predict) {
            done.wait_and_throw();
            return {};
        }
        const auto normalized = norm(lane.compute, lane.x, fp(weights, nextn_norm), lane.fp_norm,
                                     lane.norm, 1, {done});
        const auto output = xmx::multiply(lane.compute, head.bits, 1, vocab, hidden, lane.norm,
                                          head.packed, lane.logits, {normalized}, lane.dot, &lane.integer);
        nextn_logits.resize(vocab);
        lane.copy.memcpy(nextn_logits.data(), lane.logits, vocab * sizeof(float), output).wait_and_throw();
        return greedy_token(nextn_logits);
    }

    void nextn_replay(std::span<const Row> batch) {
        for (std::size_t row = 0; row < batch.size(); ++row) {
            nextn_step(batch[row].input.token, false);
            std::copy_n(nextn_rows.data() + row * hidden, hidden, nextn_previous.data());
        }
    }

    std::vector<float> prefill(std::size_t sequence, std::span<const std::uint32_t> tokens, bool want_logits) {
        if (sequence >= settings.sequences || tokens.empty() ||
            tokens.size() > settings.context - positions[sequence] ||
            std::any_of(tokens.begin(), tokens.end(), [](auto token) { return token >= vocab; })) {
            throw std::invalid_argument("Ling token or context limit");
        }
        while (true) {
            const auto count = std::min(tokens.size(), settings.prefill_batch);
            std::array<Row, max_batch> rows{};
            for (std::size_t i = 0; i < count; ++i) {
                rows[i] = {{sequence, tokens[i]}, positions[sequence] + i};
            }
            const auto batch = std::span(rows).first(count);
            const bool final = count == tokens.size();
            auto result = forward(batch, final && want_logits ? 1 : 0, false, true, !final);
            if (nextn_pack) nextn_replay(batch);
            if (final) return result;
            tokens = tokens.subspan(count);
        }
    }

    std::vector<float> decode(std::span<const DecodeItem> items) {
        if (settings.nextn_speculate) throw std::logic_error("use nextn_window for NextN speculative decode");
        if (items.empty() || items.size() > settings.sequences) {
            throw std::invalid_argument("invalid Ling decode batch size");
        }
        std::array<bool, max_sequences> seen{};
        std::array<Row, max_sequences> rows{};
        for (std::size_t i = 0; i < items.size(); ++i) {
            const auto item = items[i];
            const auto s = item.sequence;
            if (s >= settings.sequences || seen[s] || item.token >= vocab || positions[s] >= settings.context) {
                throw std::invalid_argument("invalid or duplicate Ling sequence, token or position in decode batch");
            }
            seen[s] = true;
            rows[i] = {item, positions[s]};
        }
        if (!nextn_pack) return forward(std::span(rows).first(items.size()), items.size());
        const auto proposal = nextn_step(items.front().token, true);
        auto result = forward(std::span(rows).first(1), 1);
        std::copy_n(nextn_rows.data(), hidden, nextn_previous.data());
        ++stats.nextn_predictions;
        if (*proposal == greedy_token(result)) ++stats.nextn_matches;
        return result;
    }

    NextnWindow nextn_window(std::uint32_t expected, bool allow_proposal) {
        if (!settings.nextn_speculate) throw std::logic_error("NextN speculative verification is not enabled");
        const auto start = position(0);
        if (!start || start != nextn_position || expected >= vocab || !remaining(0)) {
            throw std::invalid_argument("invalid NextN target cursor or token");
        }
        const auto proposal = nextn_step(expected, allow_proposal && remaining(0) >= 2);
        const std::array batch{Row{{0, expected}, start}, Row{{0, proposal.value_or(0)}, start + 1}};
        const auto count = proposal ? 2u : 1u;
        auto logits = forward(std::span(batch).first(count), count, proposal.has_value());
        std::copy_n(nextn_rows.data(), hidden, nextn_previous.data());
        if (!proposal) return {{expected}, std::move(logits)};

        ++stats.nextn_predictions;
        const auto first = std::span<const float>(logits).first(vocab);
        if (*proposal == greedy_token(first)) {
            nextn_step(*proposal, false);
            std::copy_n(nextn_rows.data() + hidden, hidden, nextn_previous.data());
            ++stats.nextn_matches;
            return {{expected, *proposal}, std::move(logits)};
        }
        checkpoint(0, true); // KDA after row 0; MLA hides row 1 via the position.
        positions[0] = start + 1;
        logits.resize(vocab);
        ++stats.nextn_rewinds;
        return {{expected}, std::move(logits)};
    }

    std::size_t position(std::size_t sequence) const {
        if (sequence >= settings.sequences) throw std::invalid_argument("invalid Ling sequence");
        return positions[sequence];
    }

    std::size_t remaining(std::size_t sequence) const {
        return settings.context - position(sequence);
    }

    void reset_sequence(std::size_t sequence) {
        position(sequence); // validate before queuing work
        Events resets;
        for (std::size_t d = 0; d < lanes.size(); ++d) {
            const auto [begin, end] = ranges[d];
            for (auto l = begin; l < end; ++l) {
                if (!mla_layer(l)) {
                    resets.push_back(lanes[d]->compute.fill(layer[l].sequence[sequence].history,
                                                            0.0f, kda_history + kda_state));
                }
            }
        }
        sycl::event::wait_and_throw(resets);
        // MLA appends before reading a row, so a zero cursor hides every
        // prior row without paying to clear the allocated context.
        positions[sequence] = 0;
        if (nextn_pack) {
            nextn_position = 0;
            nextn_previous.fill(0.0f);
        }
    }

    KdaSnapshot save_kda_snapshot(std::size_t sequence) const {
        const auto pos = position(sequence);
        constexpr std::size_t per_layer = kda_history + kda_state;
        std::size_t kda_count = 0;
        for (std::size_t l = 0; l < layers; ++l) {
            if (!mla_layer(l)) ++kda_count;
        }
        KdaSnapshot snap;
        snap.position = pos;
        snap.data.resize(kda_count * per_layer);
        Events copies;
        std::size_t offset = 0;
        for (std::size_t d = 0; d < lanes.size(); ++d) {
            const auto [begin, end] = ranges[d];
            for (auto l = begin; l < end; ++l) {
                if (!mla_layer(l)) {
                    copies.push_back(lanes[d]->copy.memcpy(
                        snap.data.data() + offset, layer[l].sequence[sequence].history,
                        per_layer * sizeof(float)));
                    offset += per_layer;
                }
            }
        }
        sycl::event::wait_and_throw(copies);
        return snap;
    }

    void restore_kda_snapshot(std::size_t sequence, const KdaSnapshot& snap) {
        position(sequence);
        constexpr std::size_t per_layer = kda_history + kda_state;
        Events copies;
        std::size_t offset = 0;
        for (std::size_t d = 0; d < lanes.size(); ++d) {
            const auto [begin, end] = ranges[d];
            for (auto l = begin; l < end; ++l) {
                if (!mla_layer(l)) {
                    copies.push_back(lanes[d]->copy.memcpy(
                        layer[l].sequence[sequence].history, snap.data.data() + offset,
                        per_layer * sizeof(float)));
                    offset += per_layer;
                }
            }
        }
        sycl::event::wait_and_throw(copies);
        positions[sequence] = snap.position;
        if (nextn_pack) {
            nextn_position = 0;
            nextn_previous.fill(0.0f);
        }
    }

    void warmup_attention(std::size_t sequences) {
        if (!sequences || sequences > settings.sequences || nextn_pack ||
            std::any_of(positions.begin(), positions.end(), [](auto p) { return p != 0; }))
            throw std::invalid_argument("attention warmup requires fresh target-only sequence slots");
        std::array<Row, max_sequences> batch{};
        for (std::size_t i = 0; i < sequences; ++i) batch[i] = {{i, 0}, 0};
        for (std::size_t d = 0; d < lanes.size(); ++d) {
            auto& lane = *lanes[d];
            const auto [begin, end] = ranges[d];
            bool seen_kda = false, seen_mla = false;
            for (std::size_t l = begin; l < end; ++l) {
                const bool mla = mla_layer(l);
                if (mla ? seen_mla : seen_kda) continue;
                (mla ? seen_mla : seen_kda) = true;
                auto zero = lane.compute.fill(lane.x, 0.0f, sequences * hidden);
                auto done = run_layer(l, lane, std::span(batch).first(sequences), {zero});
                done.wait_and_throw();
                if (!mla) {
                    Events resets;
                    for (std::size_t i = 0; i < sequences; ++i)
                        resets.push_back(lane.compute.fill(layer[l].sequence[i].history, 0.0f, kda_history + kda_state));
                    sycl::event::wait_and_throw(resets);
                }
            }
        }
    }

    void checkpoint(std::size_t sequence, bool restore) {
        Events transfers;
        for (std::size_t d = 0; d < lanes.size(); ++d) {
            const auto [begin, end] = ranges[d];
            auto& copy = lanes[d]->copy;
            for (auto l = begin; l < end; ++l) {
                if (!layer[l].checkpoint) continue;
                auto* live = layer[l].sequence[sequence].history;
                auto* saved = layer[l].checkpoint;
                transfers.push_back(copy.memcpy(restore ? live : saved, restore ? saved : live,
                                                (kda_history + kda_state) * sizeof(float)));
            }
        }
        sycl::event::wait_and_throw(transfers);
    }

    GreedyVerification verify_greedy(std::size_t sequence, std::span<const std::uint32_t> proposals,
                                     std::uint32_t expected) {
        if (!settings.speculative) throw std::logic_error("Ling speculative checkpoints were not enabled");
        if (proposals.empty() || proposals.size() > max_speculative_tokens || proposals.size() > remaining(sequence) ||
            expected >= vocab || std::any_of(proposals.begin(), proposals.end(), [](auto t) { return t >= vocab; })) {
            throw std::invalid_argument("invalid Ling speculative proposal block");
        }
        if (proposals.front() != expected || proposals.size() == 1) {
            return {{expected}, prefill(sequence, {&expected, 1}, true), proposals.front() == expected ? 1u : 0u, false};
        }

        const auto start = positions[sequence];
        std::array<Row, max_batch> rows{};
        for (std::size_t i = 0; i < proposals.size(); ++i) rows[i] = {{sequence, proposals[i]}, start + i};
        const auto batch = std::span(rows).first(proposals.size());
        checkpoint(sequence, false);
        auto restore = [&] {
            checkpoint(sequence, true);
            // Only positions below this cursor are visible to MLA. Replayed
            // and future tokens overwrite rejected cache rows before use.
            positions[sequence] = start;
        };
        try {
            auto logits = forward(batch, batch.size());
            auto view = std::span<const float>(logits);
            for (std::size_t i = 1; i < proposals.size(); ++i) {
                const auto correct = greedy_token(view.subspan((i - 1) * vocab, vocab));
                if (correct != proposals[i]) {
                    restore();
                    std::vector<std::uint32_t> committed(proposals.begin(), proposals.begin() + i);
                    committed.push_back(correct);
                    auto cursor = prefill(sequence, committed, true);
                    return {std::move(committed), std::move(cursor), i, true};
                }
            }
            std::vector<float> cursor(logits.end() - vocab, logits.end());
            return {{proposals.begin(), proposals.end()}, std::move(cursor), proposals.size(), false};
        } catch (...) {
            // forward() can fail before it reaches its usual blocking read.
            // Finish in-flight writes before restoring the checkpoint.
            for (auto& lane : lanes) {
                lane->compute.wait();
                lane->copy.wait();
            }
            restore();
            throw;
        }
    }

    Pack pack;
    Settings settings;
    std::array<Schema, layers + 1> meta;
    std::array<Layer, layers + 1> layer;
    std::vector<std::unique_ptr<Lane>> lanes;
    std::vector<std::pair<std::size_t, std::size_t>> ranges;
    std::vector<std::pair<float*, float*>> boundary;
    Projection embedding{}, head{};
    const float* rms = nullptr;
    std::unique_ptr<Pack> nextn_pack;
    Ref nextn_eh{}, nextn_enorm{}, nextn_hnorm{}, nextn_norm{};
    float *nextn_fp_norm{}, *nextn_embed_host{};
    xmx::Activation* nextn_input{};
    std::vector<float> nextn_rows, nextn_logits;
    std::array<float, hidden> nextn_previous{};
    std::size_t nextn_position = 0;
    std::array<std::size_t, max_sequences> positions{};
    Counters stats;
    Heat observed{};
    std::array<bool, layers> capture_layer{};
};

Engine::Engine(const std::filesystem::path& pack, std::vector<sycl::device> devices, const Settings& settings)
    : impl_(std::make_unique<Impl>(pack, std::move(devices), settings)) {}
Engine::~Engine() = default;
std::vector<float> Engine::step(std::uint32_t token, bool logits) { return impl_->prefill(0, {&token, 1}, logits); }
std::vector<float> Engine::prefill(std::span<const std::uint32_t> tokens, bool logits) {
    return impl_->prefill(0, tokens, logits);
}
std::vector<float> Engine::prefill(std::size_t sequence, std::span<const std::uint32_t> tokens, bool logits) {
    return impl_->prefill(sequence, tokens, logits);
}
std::vector<float> Engine::decode(std::span<const DecodeItem> items) { return impl_->decode(items); }
void Engine::warmup_attention(std::size_t sequences) { impl_->warmup_attention(sequences); }
NextnWindow Engine::nextn_window(std::uint32_t expected, bool allow_proposal) {
    return impl_->nextn_window(expected, allow_proposal);
}
GreedyVerification Engine::verify_greedy(std::size_t sequence, std::span<const std::uint32_t> proposals,
                                          std::uint32_t expected) {
    return impl_->verify_greedy(sequence, proposals, expected);
}
bool Engine::speculative_enabled() const { return impl_->settings.speculative; }
void Engine::reset_sequence(std::size_t sequence) { impl_->reset_sequence(sequence); }
KdaSnapshot Engine::save_kda_snapshot(std::size_t sequence) const { return impl_->save_kda_snapshot(sequence); }
void Engine::restore_kda_snapshot(std::size_t sequence, const KdaSnapshot& snap) {
    impl_->restore_kda_snapshot(sequence, snap);
}
std::size_t Engine::position(std::size_t sequence) const { return impl_->position(sequence); }
std::size_t Engine::remaining(std::size_t sequence) const { return impl_->remaining(sequence); }
std::uint32_t greedy_token(std::span<const float> logits) {
    if (logits.size() != vocab ||
        !std::all_of(logits.begin(), logits.end(), [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("invalid Ling logits for greedy decoding");
    }
    return static_cast<std::uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}
Counters Engine::counters() const {
    auto snapshot = impl_->stats;
    snapshot.cold_by_gpu.reserve(impl_->lanes.size());
    for (const auto& lane : impl_->lanes) {
        snapshot.cold_by_gpu.push_back(lane->cold);
        if (impl_->settings.profile_prefill) snapshot.prefill_by_gpu.push_back(lane->prefill);
    }
    return snapshot;
}
void Engine::write_profile(const std::filesystem::path& path) const {
    std::ofstream out(path);
    for (std::size_t l = 2; l < layers; ++l) {
        for (std::size_t e = 0; e < expert_count; ++e) {
            if (const auto count = impl_->observed[l][e]) out << l << ' ' << e << ' ' << count << '\n';
        }
    }
    if (!out) throw std::runtime_error("failed to save Ling hot profile");
}

std::vector<sycl::device> arc_devices() {
    std::vector<sycl::device> result;
    for (const auto& p : sycl::platform::get_platforms()) {
        if (p.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        for (const auto& gpu : p.get_devices(sycl::info::device_type::gpu)) {
            if (gpu.get_info<sycl::info::device::vendor_id>() == 0x8086 &&
                gpu.get_info<sycl::info::device::name>().find("Arc") != std::string::npos) {
                result.push_back(gpu);
            }
        }
    }
    return result;
}

} // namespace maya::ling
