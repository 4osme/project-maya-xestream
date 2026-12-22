#include "muse_engine.hpp"
#include "ling_pack.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace maya::muse {

namespace {

template <typename T>
struct DevBuf {
    sycl::queue* q = nullptr;
    T* ptr = nullptr;
    std::size_t count = 0;

    DevBuf() = default;
    DevBuf(sycl::queue& queue, std::size_t n) : q(&queue), count(n) {
        if (n > 0) {
            ptr = sycl::malloc_device<T>(n, queue);
            if (!ptr) throw std::bad_alloc();
        }
    }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : q(o.q), ptr(o.ptr), count(o.count) {
        o.q = nullptr; o.ptr = nullptr; o.count = 0;
    }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            reset();
            q = o.q; ptr = o.ptr; count = o.count;
            o.q = nullptr; o.ptr = nullptr; o.count = 0;
        }
        return *this;
    }
    void reset() noexcept {
        if (ptr && q) sycl::free(ptr, *q);
        ptr = nullptr; q = nullptr; count = 0;
    }
};

xmx::Bits to_bits(unsigned b) {
    if (b == 4) return xmx::Bits::i4;
    if (b == 8) return xmx::Bits::i8;
    if (b == 2) return xmx::Bits::i2;
    throw std::runtime_error("unsupported quantized bit width: " + std::to_string(b));
}

template <typename T>
DevBuf<T> upload_tensor(sycl::queue& q, const ling::Pack& pack, const ling::Tensor& t) {
    const std::size_t elems = t.bytes / sizeof(T);
    DevBuf<T> buf(q, elems);
    q.memcpy(buf.ptr, pack.data(t), t.bytes).wait();
    return buf;
}

} // namespace

std::vector<sycl::device> arc_devices() {
    std::vector<sycl::device> out;
    for (const auto& p : sycl::platform::get_platforms()) {
        if (p.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        for (const auto& dev : p.get_devices(sycl::info::device_type::gpu)) {
            if (dev.get_info<sycl::info::device::vendor_id>() == 0x8086 &&
                dev.get_info<sycl::info::device::name>().find("Arc") != std::string::npos) {
                out.push_back(dev);
            }
        }
    }
    // Sort largest VRAM first (e.g. Arc Pro B70 32GB before B580 12GB)
    std::stable_sort(out.begin(), out.end(), [](const sycl::device& a, const sycl::device& b) {
        return a.get_info<sycl::info::device::global_mem_size>() >
               b.get_info<sycl::info::device::global_mem_size>();
    });
    return out;
}

struct LayerWeights {
    std::size_t gpu = 0;
    bool global = false;
    bool moe4 = false;

    DevBuf<float> in_norm;
    DevBuf<float> post_attn_norm;
    DevBuf<float> pre_ffn_norm;
    DevBuf<float> post_ffn_norm;

    DevBuf<std::uint32_t> q, g, k, v, o;
    xmx::Bits q_bits = xmx::Bits::i8;
    xmx::Bits g_bits = xmx::Bits::i8;
    xmx::Bits k_bits = xmx::Bits::i8;
    xmx::Bits v_bits = xmx::Bits::i8;
    xmx::Bits o_bits = xmx::Bits::i8;

    // Dense FFN (if !moe4)
    DevBuf<std::uint32_t> ff_g, ff_u, ff_d;
    xmx::Bits ff_bits = xmx::Bits::i4;

    // MoE4 FFN (if moe4)
    DevBuf<std::uint32_t> e_g[moe4_experts];
    DevBuf<std::uint32_t> e_u[moe4_experts];
    DevBuf<std::uint32_t> e_d[moe4_experts];
    xmx::Bits e_bits[moe4_experts]{xmx::Bits::i4, xmx::Bits::i4, xmx::Bits::i4, xmx::Bits::i4};
    DevBuf<xmx::XveMultiSwigluJob> m1_swiglu_jobs; // pre-uploaded M=1 decode jobs (zero H2D memcpy!)
    DevBuf<xmx::XveMultiDownJob> m1_down_jobs;

    // KV cache (BF16)
    std::size_t cache_slots = 0;
    DevBuf<xmx::Activation> k_cache;
    DevBuf<xmx::Activation> v_cache;
};

struct GpuScratch {
    sycl::queue queue;
    std::size_t max_rows = 0;

    DevBuf<float> x;          // [max_rows, hidden_size]
    DevBuf<xmx::Activation> h_bf;    // [max_rows, hidden_size]
    DevBuf<xmx::Activation> h_rot;   // [max_rows, hidden_size]
    DevBuf<std::int8_t> a_q;         // [max_rows, intermediate_size] (covers 6656, 4096, 4992, 19968)
    DevBuf<float> a_scale;           // [max_rows]

    DevBuf<float> q_f32;      // [max_rows, q_width]
    DevBuf<float> g_f32;      // [max_rows, q_width]
    DevBuf<float> k_f32;      // [max_rows, kv_width]
    DevBuf<float> v_f32;      // [max_rows, kv_width]
    DevBuf<xmx::Activation> q_bf;    // [max_rows, q_width]
    DevBuf<xmx::Activation> attn_bf; // [max_rows, q_width]
    DevBuf<xmx::Activation> attn_rot;// [max_rows, q_width]
    DevBuf<float> o_f32;      // [max_rows, hidden_size]

    // FFN scratch (multi-expert batched for single-dispatch MoE-4)
    DevBuf<float> ffn_gate;   // [max_rows, dense_inter] (unused for moe4)
    DevBuf<float> ffn_up;     // [max_rows, dense_inter] (unused for moe4)
    DevBuf<float> mid_f32;    // [moe4_experts * max_rows * moe4_inter] (prefill fused SwiGLU DPAS out)
    DevBuf<xmx::Activation> mid_bf;  // [moe4_experts * max_rows * moe4_inter] (decode fused SwiGLU dp4a out)
    DevBuf<xmx::Activation> mid_rot; // [max_rows * dense_inter] (dense fallback)
    DevBuf<std::int8_t> mid_q;       // [moe4_experts * max_rows * moe4_inter]
    DevBuf<float> mid_scale;         // [moe4_experts * max_rows]
    DevBuf<float> exp_out;    // [moe4_experts * max_rows * hidden_size]
    DevBuf<float> ffn_out;    // [max_rows, hidden_size]

    // Tiny device job arrays for single-dispatch MoE-4 (4 experts)
    DevBuf<xmx::XveMultiSwigluJob> dp4a_swiglu_jobs;
    DevBuf<xmx::XveMultiDownJob> dp4a_down_jobs;
    DevBuf<xmx::PcSwigluDpasJob> dpas_swiglu_jobs;
    DevBuf<xmx::PcDpasJob> dpas_down_jobs;

    explicit GpuScratch(const sycl::device& dev, std::size_t rows, bool moe4)
        : queue(dev, sycl::property::queue::in_order{}),
          max_rows(rows),
          x(queue, rows * hidden_size),
          h_bf(queue, rows * hidden_size),
          h_rot(queue, rows * hidden_size),
          a_q(queue, rows * hidden_size),
          a_scale(queue, rows),
          q_f32(queue, rows * q_width),
          g_f32(queue, rows * q_width),
          k_f32(queue, rows * kv_width),
          v_f32(queue, rows * kv_width),
          q_bf(queue, rows * q_width),
          attn_bf(queue, rows * q_width),
          attn_rot(queue, rows * q_width),
          o_f32(queue, rows * hidden_size),
          ffn_gate(queue, moe4 ? 1 : rows * intermediate_size),
          ffn_up(queue, moe4 ? 1 : rows * intermediate_size),
          mid_f32(queue, moe4 ? (moe4_experts * rows * moe4_inter) : 1),
          mid_bf(queue, moe4 ? (moe4_experts * rows * moe4_inter) : (rows * intermediate_size)),
          mid_rot(queue, moe4 ? 1 : rows * intermediate_size),
          mid_q(queue, moe4 ? (moe4_experts * rows * moe4_inter) : (rows * intermediate_size)),
          mid_scale(queue, moe4 ? (moe4_experts * rows) : rows),
          exp_out(queue, (moe4 ? moe4_experts : 1) * rows * hidden_size),
          ffn_out(queue, moe4 ? 1 : rows * hidden_size),
          dp4a_swiglu_jobs(queue, moe4_experts),
          dp4a_down_jobs(queue, moe4_experts),
          dpas_swiglu_jobs(queue, moe4_experts),
          dpas_down_jobs(queue, moe4_experts) {}
};

struct Engine::Impl {
    Settings settings;
    bool moe4 = false;
    bool hadamard = false;
    std::size_t pos = 0;

    std::vector<std::unique_ptr<GpuScratch>> gpus;
    std::vector<LayerWeights> layers;

    // GPU 0: embedding
    DevBuf<std::uint32_t> emb_w;
    DevBuf<std::uint32_t> token_ids_dev;

    // Last GPU: final norm + lm_head
    std::size_t tail_gpu = 0;
    DevBuf<float> final_norm_w;
    DevBuf<std::uint32_t> lm_head_w;
    DevBuf<float> logits_dev;

    // Optional Layer-1 NemoSand Engram graft
    std::unique_ptr<EngramGraft> engram;

    // Timing stats (ms)
    double t_attn_ms = 0.0;
    double t_ffn_ms = 0.0;
    double t_head_ms = 0.0;
    double t_engram_ms = 0.0;
    std::size_t decode_steps = 0;

    Impl(const std::filesystem::path& pack_dir, std::vector<sycl::device> devices, const Settings& cfg)
        : settings(cfg) {
        if (devices.empty()) throw std::runtime_error("no SYCL GPU devices available");
        ling::Pack pack(pack_dir);
        hadamard = (pack.hadamard_non_routed() == hadamard_block);

        // Detect MoE4 vs Dense from layer 0 index
        try {
            (void)pack.tensor("l.0.e.0.g", moe4_inter, hidden_size);
            moe4 = true;
        } catch (...) {
            moe4 = false;
        }

        // Determine GPU layer split
        std::vector<std::size_t> split = cfg.layers_per_gpu;
        if (split.empty()) {
            const auto vram0 = devices[0].get_info<sycl::info::device::global_mem_size>();
            if (devices.size() == 1 || vram0 >= (24ull << 30)) {
                // Entire ~19.1 GB XeStream-M pack fits on GPU 0 (e.g. Arc Pro B70 32GB)
                split = {num_layers};
            } else {
                // Split proportionally by VRAM
                double total_vram = 0.0;
                for (const auto& d : devices) total_vram += static_cast<double>(d.get_info<sycl::info::device::global_mem_size>());
                split.resize(devices.size(), 0);
                std::size_t assigned = 0;
                for (std::size_t i = 0; i + 1 < devices.size(); ++i) {
                    const double frac = static_cast<double>(devices[i].get_info<sycl::info::device::global_mem_size>()) / total_vram;
                    split[i] = static_cast<std::size_t>(std::round(frac * static_cast<double>(num_layers)));
                    assigned += split[i];
                }
                split.back() = num_layers - assigned;
            }
        }
        std::size_t sum_layers = 0;
        for (auto n : split) sum_layers += n;
        if (sum_layers != num_layers) {
            throw std::runtime_error("layers_per_gpu must sum to 52");
        }
        if (split.size() > devices.size()) {
            throw std::runtime_error("layers_per_gpu has more entries than available GPUs");
        }

        const std::size_t active_gpus = split.size();
        for (std::size_t g = 0; g < active_gpus; ++g) {
            gpus.push_back(std::make_unique<GpuScratch>(devices[g], cfg.prefill_batch, moe4));
            std::cerr << "[muse] GPU " << g << ": "
                      << devices[g].get_info<sycl::info::device::name>()
                      << " (" << (devices[g].get_info<sycl::info::device::global_mem_size>() >> 20)
                      << " MiB), layers=" << split[g] << "\n";
        }
        tail_gpu = active_gpus - 1;

        // Load embeddings on GPU 0
        {
            if (!cfg.engram.graft_path.empty()) {
                engram = std::make_unique<EngramGraft>(gpus[0]->queue, cfg.engram);
            }
            auto& q0 = gpus[0]->queue;
            const auto& t_emb = pack.tensor("emb", vocab_size, hidden_size);
            emb_w = upload_tensor<std::uint32_t>(q0, pack, t_emb);
            token_ids_dev = DevBuf<std::uint32_t>(q0, cfg.prefill_batch);
        }

        // Load all 52 layers
        layers.resize(num_layers);
        std::size_t cur_gpu = 0;
        std::size_t gpu_rem = split[0];
        for (std::size_t l = 0; l < num_layers; ++l) {
            while (gpu_rem == 0) {
                ++cur_gpu;
                gpu_rem = split[cur_gpu];
            }
            --gpu_rem;

            auto& q = gpus[cur_gpu]->queue;
            auto& lw = layers[l];
            lw.gpu = cur_gpu;
            lw.global = is_global_layer(l);
            lw.moe4 = moe4;
            const std::string p = "l." + std::to_string(l) + ".";

            lw.in_norm = upload_tensor<float>(q, pack, pack.tensor(p + "in_norm", 1, hidden_size));
            lw.post_attn_norm = upload_tensor<float>(q, pack, pack.tensor(p + "post_attn_norm", 1, hidden_size));
            lw.pre_ffn_norm = upload_tensor<float>(q, pack, pack.tensor(p + "pre_ffn_norm", 1, hidden_size));
            lw.post_ffn_norm = upload_tensor<float>(q, pack, pack.tensor(p + "post_ffn_norm", 1, hidden_size));

            const auto& tq = pack.tensor(p + "attn.q", q_width, hidden_size);
            const auto& tg = pack.tensor(p + "attn.g", q_width, hidden_size);
            const auto& tk = pack.tensor(p + "attn.k", kv_width, hidden_size);
            const auto& tv = pack.tensor(p + "attn.v", kv_width, hidden_size);
            const auto& to = pack.tensor(p + "attn.o", hidden_size, q_width);
            lw.q_bits = to_bits(tq.bits); lw.q = upload_tensor<std::uint32_t>(q, pack, tq);
            lw.g_bits = to_bits(tg.bits); lw.g = upload_tensor<std::uint32_t>(q, pack, tg);
            lw.k_bits = to_bits(tk.bits); lw.k = upload_tensor<std::uint32_t>(q, pack, tk);
            lw.v_bits = to_bits(tv.bits); lw.v = upload_tensor<std::uint32_t>(q, pack, tv);
            lw.o_bits = to_bits(to.bits); lw.o = upload_tensor<std::uint32_t>(q, pack, to);

            if (moe4) {
                for (std::size_t e = 0; e < moe4_experts; ++e) {
                    const std::string ep = p + "e." + std::to_string(e) + ".";
                    const auto& eg = pack.tensor(ep + "g", moe4_inter, hidden_size);
                    const auto& eu = pack.tensor(ep + "u", moe4_inter, hidden_size);
                    const auto& ed = pack.tensor(ep + "d", hidden_size, moe4_inter);
                    lw.e_bits[e] = to_bits(eg.bits);
                    lw.e_g[e] = upload_tensor<std::uint32_t>(q, pack, eg);
                    lw.e_u[e] = upload_tensor<std::uint32_t>(q, pack, eu);
                    lw.e_d[e] = upload_tensor<std::uint32_t>(q, pack, ed);
                }
                // Pre-upload M=1 decode multi-expert jobs (zero H2D memcpy on hot decode path)
                xmx::XveMultiSwigluJob sjobs[moe4_experts]{};
                xmx::XveMultiDownJob djobs[moe4_experts]{};
                for (std::size_t e = 0; e < moe4_experts; ++e) {
                    sjobs[e].gate_weights = lw.e_g[e].ptr;
                    sjobs[e].up_weights = lw.e_u[e].ptr;
                    sjobs[e].count = 1;
                    sjobs[e].in_slot[0] = 0;
                    sjobs[e].out_slot[0] = static_cast<std::uint8_t>(e);
                    djobs[e].down_weights = lw.e_d[e].ptr;
                    djobs[e].count = 1;
                    djobs[e].in_slot[0] = static_cast<std::uint8_t>(e);
                    djobs[e].out_slot[0] = static_cast<std::uint8_t>(e);
                }
                lw.m1_swiglu_jobs = DevBuf<xmx::XveMultiSwigluJob>(q, moe4_experts);
                lw.m1_down_jobs = DevBuf<xmx::XveMultiDownJob>(q, moe4_experts);
                q.memcpy(lw.m1_swiglu_jobs.ptr, sjobs, sizeof(sjobs));
                q.memcpy(lw.m1_down_jobs.ptr, djobs, sizeof(djobs)).wait();
            } else {
                const auto& fg = pack.tensor(p + "ff.g", intermediate_size, hidden_size);
                const auto& fu = pack.tensor(p + "ff.u", intermediate_size, hidden_size);
                const auto& fd = pack.tensor(p + "ff.d", hidden_size, intermediate_size);
                lw.ff_bits = to_bits(fg.bits);
                lw.ff_g = upload_tensor<std::uint32_t>(q, pack, fg);
                lw.ff_u = upload_tensor<std::uint32_t>(q, pack, fu);
                lw.ff_d = upload_tensor<std::uint32_t>(q, pack, fd);
            }

            lw.cache_slots = lw.global ? cfg.context : std::min(cfg.context, sliding_window);
            lw.k_cache = DevBuf<xmx::Activation>(q, lw.cache_slots * kv_width);
            lw.v_cache = DevBuf<xmx::Activation>(q, lw.cache_slots * kv_width);
        }

        // Load final norm & lm_head on tail GPU
        {
            auto& qt = gpus[tail_gpu]->queue;
            final_norm_w = upload_tensor<float>(qt, pack, pack.tensor("norm", 1, hidden_size));
            lm_head_w = upload_tensor<std::uint32_t>(qt, pack, pack.tensor("head", vocab_size, hidden_size));
            logits_dev = DevBuf<float>(qt, vocab_size);
        }

        pack.release_payload();
        std::cerr << "[muse] Loaded Muse-Glimmer-1.5-30B (" << (moe4 ? "MoE-4" : "Dense")
                  << ", hadamard=" << (hadamard ? "128" : "off")
                  << ", context=" << cfg.context << ")\n";
    }

    void run_chunk(std::span<const std::uint32_t> tokens, bool want_logits, std::vector<float>& out_logits,
                   std::vector<std::vector<float>>* all_logits_out = nullptr) {
        const std::size_t rows = tokens.size();
        if (rows == 0) return;
        if (pos + rows > settings.context) {
            throw std::runtime_error("sequence length exceeds configured context (" +
                                     std::to_string(settings.context) + ")");
        }

        auto& g0 = *gpus[0];
        const bool dbg = (std::getenv("MUSE_DEBUG") != nullptr);
        const std::size_t dbg_l = std::getenv("MUSE_DEBUG_LAYER") ? static_cast<std::size_t>(std::stoul(std::getenv("MUSE_DEBUG_LAYER"))) : 30;
        auto dbg_stats = [&](sycl::queue& q, const char* tag, const float* ptr, std::size_t n) {
            if (!dbg) return;
            std::vector<float> h(n);
            q.memcpy(h.data(), ptr, n * sizeof(float)).wait();
            float mn = 1e30f, mx = -1e30f;
            std::size_t nans = 0;
            for (float v : h) {
                if (!std::isfinite(v)) ++nans;
                else { mn = std::min(mn, v); mx = std::max(mx, v); }
            }
            std::cerr << "[dbg] " << tag << " min=" << mn << " max=" << mx << " nonfinite=" << nans << "\n";
        };
        auto dbg_bf = [&](sycl::queue& q, const char* tag, const xmx::Activation* ptr, std::size_t n) {
            if (!dbg) return;
            std::vector<xmx::Activation> h(n);
            q.memcpy(h.data(), ptr, n * sizeof(xmx::Activation)).wait();
            float mn = 1e30f, mx = -1e30f;
            std::size_t nans = 0;
            for (auto v : h) {
                float f = static_cast<float>(v);
                if (!std::isfinite(f)) ++nans;
                else { mn = std::min(mn, f); mx = std::max(mx, f); }
            }
            std::cerr << "[dbg] " << tag << " min=" << mn << " max=" << mx << " nonfinite=" << nans << "\n";
        };
        g0.queue.memcpy(token_ids_dev.ptr, tokens.data(), rows * sizeof(std::uint32_t));
        xmx::gather_int8_batch(g0.queue, vocab_size, hidden_size, rows, token_ids_dev.ptr, emb_w.ptr, g0.x.ptr);
        dbg_stats(g0.queue, "emb_raw", g0.x.ptr, rows * hidden_size);
        rmsnorm_noweight_inplace(g0.queue, rows, hidden_size, g0.x.ptr, rms_norm_eps);
        dbg_stats(g0.queue, "emb_norm", g0.x.ptr, rows * hidden_size);

        std::size_t cur_gpu = 0;
        const bool use_gemv = (rows <= 4);

        for (std::size_t l = 0; l < num_layers; ++l) {
            auto& lw = layers[l];
            if (lw.gpu != cur_gpu) {
                // Cross-GPU boundary transfer via host buffer
                std::vector<float> host_x(rows * hidden_size);
                gpus[cur_gpu]->queue.memcpy(host_x.data(), gpus[cur_gpu]->x.ptr, host_x.size() * sizeof(float)).wait();
                gpus[lw.gpu]->queue.memcpy(gpus[lw.gpu]->x.ptr, host_x.data(), host_x.size() * sizeof(float));
                cur_gpu = lw.gpu;
            }
            auto& gs = *gpus[cur_gpu];
            auto& q = gs.queue;

            // Optional: dump Layer-1 input hidden states [rows, 6656] for NemoSand Engram calibration
            if (l == 1 && !settings.dump_l1_path.empty()) {
                std::vector<float> h_l1(rows * hidden_size);
                q.memcpy(h_l1.data(), gs.x.ptr, h_l1.size() * sizeof(float)).wait();
                std::ofstream out(settings.dump_l1_path, std::ios::binary | std::ios::app);
                out.write(reinterpret_cast<const char*>(h_l1.data()), h_l1.size() * sizeof(float));
            }

            // Optional NemoSand Layer-1 Engram graft (applied right before Layer 1)
            if (l == 1 && engram) {
                const auto te0 = settings.profile ? (q.wait(), std::chrono::steady_clock::now()) : std::chrono::steady_clock::time_point{};
                engram->apply_layer1(q, tokens, gs.x.ptr);
                if (settings.profile) {
                    const auto te1 = std::chrono::steady_clock::now();
                    t_engram_ms += std::chrono::duration<double, std::milli>(te1 - te0).count();
                }
            }

            const auto t0 = settings.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

            // 1. Fused Input RMSNorm + block-128 Hadamard + per-token INT8 quant (1 kernel)
            rmsnorm_fwht128_quant_i8(q, rows, hidden_size, gs.x.ptr, lw.in_norm.ptr,
                                     gs.a_q.ptr, gs.a_scale.ptr, rms_norm_eps, true, hadamard);

            // 2. Q, G, K, V projections
            if (use_gemv) {
                xmx::PcXveProj p0{lw.q.ptr, gs.q_f32.ptr, q_width, lw.q_bits};
                xmx::PcXveProj p1{lw.g.ptr, gs.g_f32.ptr, q_width, lw.g_bits};
                xmx::PcXveProj p2{lw.k.ptr, gs.k_f32.ptr, kv_width, lw.k_bits};
                xmx::PcXveProj p3{lw.v.ptr, gs.v_f32.ptr, kv_width, lw.v_bits};
                xmx::multiply_per_channel_dp4a_gemv_multi4(q, rows, hidden_size, gs.a_q.ptr, gs.a_scale.ptr, p0, p1, p2, p3);
            } else {
                xmx::multiply_per_channel_dpas(q, lw.q_bits, rows, q_width, hidden_size, gs.a_q.ptr, gs.a_scale.ptr, lw.q.ptr, gs.q_f32.ptr);
                xmx::multiply_per_channel_dpas(q, lw.g_bits, rows, q_width, hidden_size, gs.a_q.ptr, gs.a_scale.ptr, lw.g.ptr, gs.g_f32.ptr);
                xmx::multiply_per_channel_dpas(q, lw.k_bits, rows, kv_width, hidden_size, gs.a_q.ptr, gs.a_scale.ptr, lw.k.ptr, gs.k_f32.ptr);
                xmx::multiply_per_channel_dpas(q, lw.v_bits, rows, kv_width, hidden_size, gs.a_q.ptr, gs.a_scale.ptr, lw.v.ptr, gs.v_f32.ptr);
            }

            // 3. QK-Norm + NEOX RoPE (sliding only) + KV cache write
            if (l == dbg_l) {
                dbg_bf(q, "L.h_bf", gs.h_bf.ptr, rows * hidden_size);
                dbg_stats(q, "L.a_scale", gs.a_scale.ptr, rows);
                dbg_stats(q, "L.q_f32", gs.q_f32.ptr, rows * q_width);
                dbg_stats(q, "L.g_f32", gs.g_f32.ptr, rows * q_width);
                dbg_stats(q, "L.k_f32", gs.k_f32.ptr, rows * kv_width);
                dbg_stats(q, "L.v_f32", gs.v_f32.ptr, rows * kv_width);
            }
            qk_norm_rope_kv_write(q, rows, pos, lw.cache_slots, !lw.global,
                                  gs.q_f32.ptr, gs.k_f32.ptr, gs.v_f32.ptr,
                                  gs.q_bf.ptr, lw.k_cache.ptr, lw.v_cache.ptr);
            if (l == dbg_l) dbg_bf(q, "L.q_bf", gs.q_bf.ptr, rows * q_width);

            // 4. GQA Attention + sigmoid(g) output gate
            gqa_attention_gated(q, rows, pos, lw.cache_slots, !lw.global,
                                gs.q_bf.ptr, gs.g_f32.ptr,
                                lw.k_cache.ptr, lw.v_cache.ptr, gs.attn_bf.ptr);
            if (l == dbg_l) dbg_bf(q, "L.attn_bf", gs.attn_bf.ptr, rows * q_width);

            // 5. Output projection + post-attention norm residual (fused FWHT-128 + INT8 quant)
            fwht128_quant_i8_bf16(q, rows, q_width, gs.attn_bf.ptr, gs.a_q.ptr, gs.a_scale.ptr, hadamard);
            if (use_gemv) {
                xmx::multiply_per_channel_dp4a_gemv(q, rows, hidden_size, q_width, gs.a_q.ptr, gs.a_scale.ptr, lw.o.ptr, gs.o_f32.ptr, {}, lw.o_bits);
            } else {
                xmx::multiply_per_channel_dpas(q, lw.o_bits, rows, hidden_size, q_width, gs.a_q.ptr, gs.a_scale.ptr, lw.o.ptr, gs.o_f32.ptr);
            }
            if (l == dbg_l) dbg_stats(q, "L.o_f32", gs.o_f32.ptr, rows * hidden_size);
            rmsnorm_residual_add(q, rows, hidden_size, gs.x.ptr, gs.o_f32.ptr, lw.post_attn_norm.ptr, post_norm_eps);
            if (l == dbg_l) dbg_stats(q, "L.x_post_attn", gs.x.ptr, rows * hidden_size);

            const auto t1 = settings.profile ? (q.wait(), std::chrono::steady_clock::now()) : std::chrono::steady_clock::time_point{};

            // 6. Fused Pre-FFN RMSNorm + block-128 Hadamard + per-token INT8 quant (1 kernel)
            rmsnorm_fwht128_quant_i8(q, rows, hidden_size, gs.x.ptr, lw.pre_ffn_norm.ptr,
                                     gs.a_q.ptr, gs.a_scale.ptr, rms_norm_eps, true, hadamard);
            if (l == dbg_l) {
                dbg_stats(q, "L.ffn_a_scale", gs.a_scale.ptr, rows);
            }

            // 7. FFN (Single-dispatch batched MoE-4 or Dense) + fused Post-FFN RMSNorm residual
            if (lw.moe4) {
                const bool prune_moe = (settings.moe_top_k < moe4_experts && l >= 4 && l < 48);
                const std::size_t active_e = prune_moe ? std::clamp<std::size_t>(settings.moe_top_k, 1, moe4_experts) : moe4_experts;
                const xmx::Bits e_bits = lw.e_bits[0];
                if (use_gemv) {
                    const xmx::XveMultiSwigluJob* sj_ptr = lw.m1_swiglu_jobs.ptr;
                    const xmx::XveMultiDownJob* dj_ptr = lw.m1_down_jobs.ptr;
                    if (rows > 1) {
                        xmx::XveMultiSwigluJob sjobs[moe4_experts]{};
                        xmx::XveMultiDownJob djobs[moe4_experts]{};
                        for (std::size_t e = 0; e < active_e; ++e) {
                            sjobs[e].gate_weights = lw.e_g[e].ptr;
                            sjobs[e].up_weights = lw.e_u[e].ptr;
                            sjobs[e].count = static_cast<std::uint8_t>(rows);
                            djobs[e].down_weights = lw.e_d[e].ptr;
                            djobs[e].count = static_cast<std::uint8_t>(rows);
                            for (std::size_t r = 0; r < rows; ++r) {
                                sjobs[e].in_slot[r] = static_cast<std::uint8_t>(r);
                                sjobs[e].out_slot[r] = static_cast<std::uint8_t>(e * rows + r);
                                djobs[e].in_slot[r] = static_cast<std::uint8_t>(e * rows + r);
                                djobs[e].out_slot[r] = static_cast<std::uint8_t>(e * rows + r);
                            }
                        }
                        q.memcpy(gs.dp4a_swiglu_jobs.ptr, sjobs, active_e * sizeof(xmx::XveMultiSwigluJob));
                        q.memcpy(gs.dp4a_down_jobs.ptr, djobs, active_e * sizeof(xmx::XveMultiDownJob)).wait();
                        sj_ptr = gs.dp4a_swiglu_jobs.ptr;
                        dj_ptr = gs.dp4a_down_jobs.ptr;
                    }
                    xmx::fused_swiglu_pc_dp4a_multi_dev(q, e_bits, moe4_inter, hidden_size,
                                                        sj_ptr, active_e,
                                                        gs.a_q.ptr, gs.a_scale.ptr, gs.mid_bf.ptr);
                    fwht128_quant_i8_bf16(q, active_e * rows, moe4_inter, gs.mid_bf.ptr,
                                          gs.mid_q.ptr, gs.mid_scale.ptr, hadamard);
                    xmx::multiply_indirect_pc_dp4a_multi_dev(q, e_bits, hidden_size, moe4_inter,
                                                             dj_ptr, active_e,
                                                             gs.mid_q.ptr, gs.mid_scale.ptr, gs.exp_out.ptr);
                } else {
                    xmx::PcSwigluDpasJob sjobs[moe4_experts]{};
                    xmx::PcDpasJob djobs[moe4_experts]{};
                    for (std::size_t e = 0; e < active_e; ++e) {
                        sjobs[e].gate_weights = lw.e_g[e].ptr;
                        sjobs[e].up_weights = lw.e_u[e].ptr;
                        sjobs[e].output = gs.mid_f32.ptr + e * rows * moe4_inter;
                        sjobs[e].row_offset = 0;
                        sjobs[e].rows = rows;

                        djobs[e].weights = lw.e_d[e].ptr;
                        djobs[e].output = gs.exp_out.ptr + e * rows * hidden_size;
                        djobs[e].row_offset = e * rows;
                        djobs[e].rows = rows;
                    }
                    q.memcpy(gs.dpas_swiglu_jobs.ptr, sjobs, active_e * sizeof(xmx::PcSwigluDpasJob));
                    q.memcpy(gs.dpas_down_jobs.ptr, djobs, active_e * sizeof(xmx::PcDpasJob)).wait();
                    xmx::fused_swiglu_indirect_pc_dpas_dev(q, e_bits, rows, moe4_inter, hidden_size,
                                                           gs.dpas_swiglu_jobs.ptr, active_e,
                                                           gs.a_q.ptr, gs.a_scale.ptr, {}, false);
                    fwht128_quant_i8_f32(q, active_e * rows, moe4_inter, gs.mid_f32.ptr,
                                         gs.mid_q.ptr, gs.mid_scale.ptr, hadamard);
                    xmx::multiply_indirect_per_channel_dpas_dev(q, e_bits, rows, hidden_size, moe4_inter,
                                                                gs.dpas_down_jobs.ptr, active_e,
                                                                gs.mid_q.ptr, gs.mid_scale.ptr);
                }
                sum_experts_rmsnorm_residual_add(q, active_e, rows, hidden_size,
                                                 gs.x.ptr, gs.exp_out.ptr, lw.post_ffn_norm.ptr, post_norm_eps);
            } else {
                if (use_gemv) {
                    xmx::fused_swiglu_pc_dp4a_gemv(q, lw.ff_bits, rows, intermediate_size, hidden_size,
                                                   gs.a_q.ptr, gs.a_scale.ptr, lw.ff_g.ptr, lw.ff_u.ptr, gs.mid_bf.ptr);
                } else {
                    xmx::multiply_per_channel_dpas(q, lw.ff_bits, rows, intermediate_size, hidden_size, gs.a_q.ptr, gs.a_scale.ptr, lw.ff_g.ptr, gs.ffn_gate.ptr);
                    xmx::multiply_per_channel_dpas(q, lw.ff_bits, rows, intermediate_size, hidden_size, gs.a_q.ptr, gs.a_scale.ptr, lw.ff_u.ptr, gs.ffn_up.ptr);
                    swiglu_f32_to_bf16(q, rows, intermediate_size, gs.ffn_gate.ptr, gs.ffn_up.ptr, gs.mid_bf.ptr);
                }
                const xmx::Activation* down_in_bf = gs.mid_bf.ptr;
                if (hadamard) {
                    xmx::fwht_bf16(q, rows * (intermediate_size / hadamard_block), hadamard_block, gs.mid_bf.ptr, gs.mid_rot.ptr);
                    down_in_bf = gs.mid_rot.ptr;
                }
                quantize_per_token_bf16(q, rows, intermediate_size, down_in_bf, gs.mid_q.ptr, gs.mid_scale.ptr);
                if (use_gemv) {
                    xmx::multiply_per_channel_dp4a_gemv(q, rows, hidden_size, intermediate_size, gs.mid_q.ptr, gs.mid_scale.ptr, lw.ff_d.ptr, gs.ffn_out.ptr, {}, lw.ff_bits);
                } else {
                    xmx::multiply_per_channel_dpas(q, lw.ff_bits, rows, hidden_size, intermediate_size, gs.mid_q.ptr, gs.mid_scale.ptr, lw.ff_d.ptr, gs.ffn_out.ptr);
                }
                rmsnorm_residual_add(q, rows, hidden_size, gs.x.ptr, gs.ffn_out.ptr, lw.post_ffn_norm.ptr, post_norm_eps);
            }
            if (dbg) {
                std::vector<float> hx(rows * hidden_size);
                q.memcpy(hx.data(), gs.x.ptr, hx.size() * sizeof(float)).wait();
                std::size_t nans = 0; float mx = 0.0f;
                for (float v : hx) { if (!std::isfinite(v)) ++nans; else mx = std::max(mx, std::fabs(v)); }
                if (nans > 0 || l == 0 || l == 3 || l == 4 || l == 51) {
                    std::cerr << "[dbg] L" << l << " x_post_ffn maxabs=" << mx << " nonfinite=" << nans << "\n";
                    if (nans > 0) break;
                }
            }

            if (settings.profile) {
                q.wait();
                const auto t2 = std::chrono::steady_clock::now();
                t_attn_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                t_ffn_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
            }
        }

        pos += rows;

        if (all_logits_out) {
            auto& gt = *gpus[tail_gpu];
            auto& qt = gt.queue;
            const auto t0 = settings.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            all_logits_out->resize(rows);
            for (std::size_t r = 0; r < rows; ++r) {
                const float* row_x = gt.x.ptr + r * hidden_size;
                rmsnorm_to_bf16(qt, 1, hidden_size, row_x, final_norm_w.ptr, gt.h_bf.ptr, rms_norm_eps, false);
                xmx::multiply_xve_gemv(qt, xmx::Bits::i8, 1, vocab_size, hidden_size, gt.h_bf.ptr, lm_head_w.ptr, logits_dev.ptr);
                apply_logit_softcap(qt, vocab_size, logits_dev.ptr);
                (*all_logits_out)[r].resize(vocab_size);
                qt.memcpy((*all_logits_out)[r].data(), logits_dev.ptr, vocab_size * sizeof(float)).wait();
            }
            if (settings.profile) {
                const auto t1 = std::chrono::steady_clock::now();
                t_head_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
        } else if (want_logits) {
            auto& gt = *gpus[tail_gpu];
            auto& qt = gt.queue;
            const auto t0 = settings.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            // Final norm on the LAST row only (NO unit offset!)
            const float* last_x = gt.x.ptr + (rows - 1) * hidden_size;
            rmsnorm_to_bf16(qt, 1, hidden_size, last_x, final_norm_w.ptr, gt.h_bf.ptr, rms_norm_eps, false);
            // LM head (Group-128 INT8)
            xmx::multiply_xve_gemv(qt, xmx::Bits::i8, 1, vocab_size, hidden_size, gt.h_bf.ptr, lm_head_w.ptr, logits_dev.ptr);
            dbg_stats(qt, "logits_raw", logits_dev.ptr, vocab_size);
            apply_logit_softcap(qt, vocab_size, logits_dev.ptr);
            dbg_stats(qt, "logits_cap", logits_dev.ptr, vocab_size);
            out_logits.resize(vocab_size);
            qt.memcpy(out_logits.data(), logits_dev.ptr, vocab_size * sizeof(float)).wait();
            if (settings.profile) {
                const auto t1 = std::chrono::steady_clock::now();
                t_head_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
        } else {
            gpus[tail_gpu]->queue.wait();
        }
    }
};

Engine::Engine(const std::filesystem::path& pack_dir, std::vector<sycl::device> devices, const Settings& settings)
    : impl_(std::make_unique<Impl>(pack_dir, std::move(devices), settings)) {}

Engine::~Engine() = default;

std::vector<float> Engine::prefill(std::span<const std::uint32_t> tokens, bool want_logits) {
    std::vector<float> logits;
    const std::size_t chunk = impl_->settings.prefill_batch;
    for (std::size_t off = 0; off < tokens.size(); off += chunk) {
        const std::size_t n = std::min(chunk, tokens.size() - off);
        const bool last = (off + n == tokens.size());
        impl_->run_chunk(tokens.subspan(off, n), want_logits && last, logits);
    }
    return logits;
}

std::vector<float> Engine::decode(std::uint32_t token) {
    std::vector<float> logits;
    const std::uint32_t arr[1] = {token};
    impl_->run_chunk(arr, true, logits);
    ++impl_->decode_steps;
    return logits;
}

std::vector<std::vector<float>> Engine::forward_all_logits(std::span<const std::uint32_t> tokens) {
    std::vector<std::vector<float>> all_logits;
    std::vector<float> dummy;
    impl_->run_chunk(tokens, false, dummy, &all_logits);
    impl_->decode_steps += tokens.size();
    return all_logits;
}

void Engine::reset() {
    impl_->pos = 0;
    if (impl_->engram) impl_->engram->reset();
    impl_->t_attn_ms = 0.0;
    impl_->t_ffn_ms = 0.0;
    impl_->t_head_ms = 0.0;
    impl_->t_engram_ms = 0.0;
    impl_->decode_steps = 0;
}

void Engine::rollback(std::size_t new_pos) {
    if (new_pos < impl_->pos) {
        impl_->pos = new_pos;
        if (impl_->engram) impl_->engram->rollback(new_pos);
    }
}

std::size_t Engine::position() const noexcept { return impl_->pos; }
bool Engine::is_moe4() const noexcept { return impl_->moe4; }

void Engine::print_profile() const {
    const double total = impl_->t_attn_ms + impl_->t_ffn_ms + impl_->t_head_ms + impl_->t_engram_ms;
    std::cerr << std::fixed << std::setprecision(2)
              << "[muse profile] steps=" << impl_->decode_steps
              << " attn=" << impl_->t_attn_ms << "ms"
              << " ffn=" << impl_->t_ffn_ms << "ms"
              << " head=" << impl_->t_head_ms << "ms"
              << (impl_->engram ? (" engram=" + std::to_string(impl_->t_engram_ms) + "ms") : "")
              << " total=" << total << "ms\n";
    if (impl_->engram) impl_->engram->print_stats();
}

} // namespace maya::muse
