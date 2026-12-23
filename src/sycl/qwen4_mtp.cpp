#include "qwen4_mtp.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

namespace maya::qwen4 {
namespace {
constexpr std::size_t width_align = 64;

template <typename T>
T* alloc_dev(sycl::queue& q, std::vector<void*>& owned, std::size_t count, std::size_t* bytes_out = nullptr) {
    const std::size_t nbytes = count * sizeof(T);
    void* p = sycl::aligned_alloc_device(width_align, nbytes, q);
    if (!p) throw std::bad_alloc();
    owned.push_back(p);
    if (bytes_out) *bytes_out += nbytes;
    return static_cast<T*>(p);
}

template <typename T>
T* alloc_host(sycl::queue& q, std::vector<void*>& owned, std::size_t count) {
    void* p = sycl::aligned_alloc_host(width_align, count * sizeof(T), q);
    if (!p) throw std::bad_alloc();
    owned.push_back(p);
    return static_cast<T*>(p);
}

float* upload_f32(sycl::queue& q, std::vector<void*>& owned, const std::vector<float>& src, std::size_t* bytes_out = nullptr) {
    auto* dst = alloc_dev<float>(q, owned, src.size(), bytes_out);
    q.memcpy(dst, src.data(), src.size() * sizeof(float)).wait_and_throw();
    return dst;
}

std::uint32_t* upload_vnni(sycl::queue& q, std::vector<void*>& owned, const std::vector<std::uint32_t>& src, std::size_t* bytes_out = nullptr) {
    auto* dst = alloc_dev<std::uint32_t>(q, owned, src.size(), bytes_out);
    q.memcpy(dst, src.data(), src.size() * sizeof(std::uint32_t)).wait_and_throw();
    return dst;
}

std::uint32_t* upload_g128_i8(sycl::queue& q, std::vector<void*>& owned,
                              const std::vector<float>& src, std::size_t outputs, std::size_t inputs,
                              std::size_t* bytes_out = nullptr) {
    auto packed = xmx::pack_weights(src, outputs, inputs, xmx::Bits::i8);
    return upload_vnni(q, owned, packed.words, bytes_out);
}

struct HcWeights {
    float* norm{};
    std::uint32_t* down{};
    std::uint32_t* up{};
    float* inject{};
};

struct MtpGpuExpert {
    const std::uint32_t* gate{};
    const std::uint32_t* up{};
    const std::uint32_t* down{};
};

std::uint32_t* upload_raw_words(sycl::queue& q, std::vector<void*>& owned,
                                const std::byte* src, std::size_t nbytes,
                                std::size_t* bytes_out = nullptr) {
    const std::size_t words = (nbytes + sizeof(std::uint32_t) - 1) / sizeof(std::uint32_t);
    auto* dst = alloc_dev<std::uint32_t>(q, owned, words, bytes_out);
    q.memcpy(dst, src, nbytes).wait_and_throw();
    return dst;
}

} // namespace

struct MtpModule::Impl {
    sycl::queue& compute;
    sycl::queue& copy;
    std::size_t context;
    std::size_t sequences;
    std::size_t max_batch;
    bool enabled = false;
    std::vector<void*> owned;
    MtpModule::MemoryStats mem{};

    // Top-level MTP weights
    float* pre_fc_norm_emb{};
    float* pre_fc_norm_hid{};
    std::uint32_t* fc_emb{};
    std::uint32_t* fc_hid{};
    HcWeights hc_final{};

    // MTP Layer 0 weights
    HcWeights hc_attn{}, hc_mlp{};
    std::uint32_t *q_proj{}, *k_proj{}, *v_proj{}, *o_proj{}, *idx_qk{};
    float *q_norm{}, *k_norm{}, *idx_q_norm{}, *idx_k_norm{};
    float *router{}, *shared_gate{};
    std::array<std::uint32_t*, 3> shared{};
    std::vector<std::array<std::uint32_t*, 3>> experts;
    bool quant_experts = false;
    xmx::Bits expert_quant_bits = xmx::Bits::bf16;
    MtpGpuExpert* gpu_experts_dev{};
    xmx::IntegerScratch in_int_scratch{};
    xmx::IntegerScratch down_int_scratch{};
    xmx::IntegerScratch nr_int_a{};
    xmx::IntegerScratch nr_int_b{};
    xmx::FusedSwigluJob* fused_jobs_dev{};
    xmx::PreparedJob* down_jobs_dev{};

    // Per-sequence QSA Q8_0 cache
    std::vector<QsaCache> caches;

    // Scratch buffers (single-token decode / step)
    float *emb_norm_fp{}, *hid_norm_fp{}, *emb_fc_out{}, *hid_fc_out{};
    xmx::Activation *emb_norm_bf{}, *hid_norm_bf{};
    float *streams{}, *hc_fp{}, *hc_mid{}, *hc_delta{}, *branch_scale{}, *hc_branch_partial{}, *x{}, *branch_out{};
    xmx::Activation *hc_bf{}, *hc_mid_bf{}, *x_bf{};
    float *q_gate{}, *k{}, *v{}, *idx_qk_out{}, *att_out{};
    xmx::Activation* att_bf{};
    float *block_scores{}, *qsa_split_out{}, *qsa_split_ms{};
    std::uint32_t* selected_blocks{};
    QsaTopkScratch topk_scratch{};
    float *logits{}, *expert_out{}, *shared_gate_out{};
    Selection *selection{}, *host_pick{};
    std::array<ExpertScratch, routes + 1> exp_scratch{};

    Impl(sycl::queue& comp, sycl::queue& cp, const std::filesystem::path& pack_dir,
         std::size_t ctx, std::size_t seqs, std::size_t batch, const std::string& quant_mode,
         std::uint8_t kv_bits = 8)
        : compute(comp), copy(cp), context(ctx), sequences(seqs), max_batch(std::max<std::size_t>(1, batch)) {
        Bf16Sidecar sc;
        std::string loaded_stem;
        auto try_open = [&](const std::string& stem) {
            if (sc.open(pack_dir, stem) || sc.open(pack_dir.parent_path(), stem)) {
                loaded_stem = stem;
                return true;
            }
            return false;
        };
        if (quant_mode == "auto") {
            if (!try_open("mtp_w4") && !try_open("mtp_w8") && !try_open("mtp_bf16")) return;
        } else if (quant_mode == "w4") {
            if (!try_open("mtp_w4")) {
                throw std::runtime_error("requested --mtp-quant w4 but mtp_w4.{bin,json} not found in " + pack_dir.string());
            }
        } else if (quant_mode == "w8") {
            if (!try_open("mtp_w8")) {
                throw std::runtime_error("requested --mtp-quant w8 but mtp_w8.{bin,json} not found in " + pack_dir.string());
            }
        } else if (quant_mode == "bf16" || quant_mode.empty()) {
            if (!try_open("mtp_bf16")) return;
        } else {
            throw std::invalid_argument("unknown --mtp-quant mode: " + quant_mode + " (expected bf16, w8, w4, or auto)");
        }
        auto load_hc = [&](const std::string& pfx, bool has_inject) {
            HcWeights w;
            w.norm = upload_f32(compute, owned, sc.decode_f32(pfx + ".hc_norm.weight", hc_width), &mem.weights);
            w.down = upload_g128_i8(compute, owned, sc.decode_f32(pfx + ".input_mix_weight_down.weight", hc_lowrank * hc_width), hc_lowrank, hc_width, &mem.weights);
            w.up = upload_g128_i8(compute, owned, sc.decode_f32(pfx + ".input_mix_weight_up.weight", hc_width * hc_lowrank), hc_width, hc_lowrank, &mem.weights);
            if (has_inject) {
                const std::string inj = sc.has(pfx + ".block_inject_weight.weight")
                    ? (pfx + ".block_inject_weight.weight") : (pfx + ".block_inject_weight");
                w.inject = upload_f32(compute, owned, sc.decode_f32(inj, hc_streams * hc_width), &mem.weights);
            }
            return w;
        };

        pre_fc_norm_emb = upload_f32(compute, owned, sc.decode_f32("mtp.pre_fc_norm_embedding.weight", hidden), &mem.weights);
        pre_fc_norm_hid = upload_f32(compute, owned, sc.decode_f32("mtp.pre_fc_norm_hidden.weight", hc_width), &mem.weights);
        fc_emb = upload_g128_i8(compute, owned, sc.decode_f32("mtp.fc_embedding.weight", hidden * hidden), hidden, hidden, &mem.weights);
        fc_hid = upload_g128_i8(compute, owned, sc.decode_f32("mtp.fc_hidden.weight", hidden * hidden), hidden, hidden, &mem.weights);
        hc_final = load_hc("mtp.hyper_connection_mixer", false);

        const std::string l0 = "mtp.layers.0.";
        hc_attn = load_hc(l0 + "attn_hyper_connection", true);
        hc_mlp = load_hc(l0 + "mlp_hyper_connection", true);

        q_proj = upload_g128_i8(compute, owned, sc.decode_f32(l0 + "self_attn.q_proj.weight", qsa_q_gate_width * hidden), qsa_q_gate_width, hidden, &mem.weights);
        k_proj = upload_g128_i8(compute, owned, sc.decode_f32(l0 + "self_attn.k_proj.weight", qsa_kv_width * hidden), qsa_kv_width, hidden, &mem.weights);
        v_proj = upload_g128_i8(compute, owned, sc.decode_f32(l0 + "self_attn.v_proj.weight", qsa_kv_width * hidden), qsa_kv_width, hidden, &mem.weights);
        o_proj = upload_g128_i8(compute, owned, sc.decode_f32(l0 + "self_attn.o_proj.weight", hidden * qsa_q_width), hidden, qsa_q_width, &mem.weights);
        q_norm = upload_f32(compute, owned, sc.decode_f32(l0 + "self_attn.q_norm.weight", qsa_head_dim), &mem.weights);
        k_norm = upload_f32(compute, owned, sc.decode_f32(l0 + "self_attn.k_norm.weight", qsa_head_dim), &mem.weights);
        idx_qk = upload_g128_i8(compute, owned, sc.decode_f32(l0 + "self_attn.indexer.index_qk_proj.weight", qsa_idx_qk_width * hidden), qsa_idx_qk_width, hidden, &mem.weights);
        idx_q_norm = upload_f32(compute, owned, sc.decode_f32(l0 + "self_attn.indexer.q_layernorm.weight", qsa_idx_dim), &mem.weights);
        idx_k_norm = upload_f32(compute, owned, sc.decode_f32(l0 + "self_attn.indexer.k_layernorm.weight", qsa_idx_dim), &mem.weights);

        router = upload_f32(compute, owned, sc.decode_f32(l0 + "mlp.gate.weight", expert_count * hidden), &mem.weights);
        shared_gate = upload_f32(compute, owned, sc.decode_f32(l0 + "mlp.shared_expert_gate.weight", hidden), &mem.weights);
        shared[0] = upload_g128_i8(compute, owned, sc.decode_f32(l0 + "mlp.shared_expert.gate_proj.weight", shared_intermediate * hidden), shared_intermediate, hidden, &mem.weights);
        shared[1] = upload_g128_i8(compute, owned, sc.decode_f32(l0 + "mlp.shared_expert.up_proj.weight", shared_intermediate * hidden), shared_intermediate, hidden, &mem.weights);
        shared[2] = upload_g128_i8(compute, owned, sc.decode_f32(l0 + "mlp.shared_expert.down_proj.weight", hidden * shared_intermediate), hidden, shared_intermediate, &mem.weights);

        const int qbits = sc.expert_bits();
        if (qbits == 4 || qbits == 8) {
            quant_experts = true;
            expert_quant_bits = (qbits == 4) ? xmx::Bits::i4 : xmx::Bits::i8;
            std::vector<MtpGpuExpert> host_tbl(expert_count);
            for (std::size_t e = 0; e < expert_count; ++e) {
                const auto& tg = sc.tensor("mtp.e." + std::to_string(e) + ".g");
                const auto& tu = sc.tensor("mtp.e." + std::to_string(e) + ".u");
                const auto& td = sc.tensor("mtp.e." + std::to_string(e) + ".d");
                host_tbl[e] = {
                    upload_raw_words(compute, owned, sc.raw_bytes(tg), tg.nbytes, &mem.weights),
                    upload_raw_words(compute, owned, sc.raw_bytes(tu), tu.nbytes, &mem.weights),
                    upload_raw_words(compute, owned, sc.raw_bytes(td), td.nbytes, &mem.weights),
                };
            }
            gpu_experts_dev = alloc_dev<MtpGpuExpert>(compute, owned, expert_count, &mem.weights);
            compute.memcpy(gpu_experts_dev, host_tbl.data(), expert_count * sizeof(MtpGpuExpert)).wait_and_throw();
        } else {
            experts.resize(expert_count);
            const std::string gu_name = l0 + "mlp.experts.gate_up_proj";
            const std::string dn_name = l0 + "mlp.experts.down_proj";
            for (std::size_t e = 0; e < expert_count; ++e) {
                experts[e][0] = upload_vnni(compute, owned,
                    sc.pack_vnni_3d_slice(gu_name, e, 0, 2 * expert_intermediate, expert_intermediate, hidden), &mem.weights);
                experts[e][1] = upload_vnni(compute, owned,
                    sc.pack_vnni_3d_slice(gu_name, e, expert_intermediate, 2 * expert_intermediate, expert_intermediate, hidden), &mem.weights);
                experts[e][2] = upload_vnni(compute, owned,
                    sc.pack_vnni_3d_slice(dn_name, e, 0, hidden, hidden, expert_intermediate), &mem.weights);
            }
        }
        sc.release();

        caches.resize(sequences);
        const std::size_t blocks = context / qsa_block_tokens + 1;
        const std::size_t kv_stride = (kv_bits == 4) ? (qsa_kv_width / 2) : qsa_kv_width;
        for (std::size_t s = 0; s < sequences; ++s) {
            caches[s].kv_bits = kv_bits;
            caches[s].k_i8 = alloc_dev<std::int8_t>(compute, owned, context * kv_stride, &mem.kv);
            caches[s].k_scale = alloc_dev<sycl::half>(compute, owned, context * qsa_kv_heads, &mem.kv);
            caches[s].v_i8 = alloc_dev<std::int8_t>(compute, owned, context * kv_stride, &mem.kv);
            caches[s].v_scale = alloc_dev<sycl::half>(compute, owned, context * qsa_kv_heads, &mem.kv);
            caches[s].idx_k_i8 = alloc_dev<std::int8_t>(compute, owned, blocks * qsa_idx_dim, &mem.kv);
            caches[s].idx_k_scale = alloc_dev<float>(compute, owned, blocks, &mem.kv);
            caches[s].idx_k_accum = alloc_dev<float>(compute, owned, qsa_block_tokens * qsa_idx_dim, &mem.kv);
        }

        emb_norm_fp = alloc_dev<float>(compute, owned, max_batch * hidden, &mem.scratch);
        hid_norm_fp = alloc_dev<float>(compute, owned, max_batch * hc_width, &mem.scratch);
        emb_fc_out = alloc_dev<float>(compute, owned, max_batch * hidden, &mem.scratch);
        hid_fc_out = alloc_dev<float>(compute, owned, max_batch * hc_width, &mem.scratch);
        emb_norm_bf = alloc_dev<xmx::Activation>(compute, owned, max_batch * hidden, &mem.scratch);
        hid_norm_bf = alloc_dev<xmx::Activation>(compute, owned, max_batch * hc_width, &mem.scratch);

        streams = alloc_dev<float>(compute, owned, max_batch * hc_width, &mem.scratch);
        hc_fp = alloc_dev<float>(compute, owned, max_batch * hc_width, &mem.scratch);
        hc_bf = alloc_dev<xmx::Activation>(compute, owned, max_batch * hc_width, &mem.scratch);
        hc_mid = alloc_dev<float>(compute, owned, max_batch * hc_lowrank, &mem.scratch);
        hc_mid_bf = alloc_dev<xmx::Activation>(compute, owned, max_batch * hc_lowrank, &mem.scratch);
        hc_delta = alloc_dev<float>(compute, owned, max_batch * hc_width, &mem.scratch);
        branch_scale = alloc_dev<float>(compute, owned, max_batch * hc_streams, &mem.scratch);
        hc_branch_partial = alloc_dev<float>(compute, owned, max_batch * hc_streams * hc_streams, &mem.scratch);
        x = alloc_dev<float>(compute, owned, max_batch * hidden, &mem.scratch);
        x_bf = alloc_dev<xmx::Activation>(compute, owned, max_batch * hidden, &mem.scratch);
        branch_out = alloc_dev<float>(compute, owned, hidden, &mem.scratch);

        q_gate = alloc_dev<float>(compute, owned, max_batch * qsa_q_gate_width, &mem.scratch);
        k = alloc_dev<float>(compute, owned, max_batch * qsa_kv_width, &mem.scratch);
        v = alloc_dev<float>(compute, owned, max_batch * qsa_kv_width, &mem.scratch);
        idx_qk_out = alloc_dev<float>(compute, owned, max_batch * qsa_idx_qk_width, &mem.scratch);
        att_out = alloc_dev<float>(compute, owned, qsa_q_width, &mem.scratch);
        att_bf = alloc_dev<xmx::Activation>(compute, owned, qsa_q_width, &mem.scratch);
        block_scores = alloc_dev<float>(compute, owned, blocks, &mem.scratch);
        selected_blocks = alloc_dev<std::uint32_t>(compute, owned, qsa_max_blocks, &mem.scratch);
        qsa_split_out = alloc_dev<float>(compute, owned, qsa_q_heads * qsa_decode_splits * qsa_head_dim, &mem.scratch);
        qsa_split_ms = alloc_dev<float>(compute, owned, qsa_q_heads * qsa_decode_splits * 2, &mem.scratch);
        topk_scratch = QsaTopkScratch::from_buffer(
            alloc_dev<std::uint32_t>(compute, owned, QsaTopkScratch::total_u32(), &mem.scratch));

        logits = alloc_dev<float>(compute, owned, expert_count, &mem.scratch);
        selection = alloc_dev<Selection>(compute, owned, 1, &mem.scratch);
        host_pick = alloc_host<Selection>(compute, owned, 1);
        expert_out = alloc_dev<float>(compute, owned, (routes + 1) * hidden, &mem.scratch);
        shared_gate_out = alloc_dev<float>(compute, owned, 1, &mem.scratch);
        for (std::size_t i = 0; i <= routes; ++i) {
            exp_scratch[i] = {
                alloc_dev<float>(compute, owned, expert_intermediate, &mem.scratch),
                alloc_dev<float>(compute, owned, expert_intermediate, &mem.scratch),
                alloc_dev<xmx::Activation>(compute, owned, expert_intermediate, &mem.scratch),
            };
        }
        if (quant_experts) {
            const std::size_t in_groups = hidden / xmx::group_k;
            in_int_scratch.values = alloc_dev<std::int8_t>(compute, owned, in_groups * xmx::group_k, &mem.scratch);
            in_int_scratch.scales = alloc_dev<float>(compute, owned, in_groups, &mem.scratch);
            in_int_scratch.groups = in_groups;

            const std::size_t down_groups = routes * (expert_intermediate / xmx::group_k);
            down_int_scratch.values = alloc_dev<std::int8_t>(compute, owned, down_groups * xmx::group_k, &mem.scratch);
            down_int_scratch.scales = alloc_dev<float>(compute, owned, down_groups, &mem.scratch);
            down_int_scratch.groups = down_groups;
            down_int_scratch.split_k_floats = routes * hidden * 8;
            down_int_scratch.split_k = alloc_dev<float>(compute, owned, down_int_scratch.split_k_floats, &mem.scratch);

            fused_jobs_dev = alloc_dev<xmx::FusedSwigluJob>(compute, owned, routes, &mem.scratch);
            down_jobs_dev = alloc_dev<xmx::PreparedJob>(compute, owned, routes, &mem.scratch);
        }
        auto alloc_nr_scratch = [&](xmx::IntegerScratch& sc_int) {
            const std::size_t padded_rows = ((std::max<std::size_t>(6u, max_batch) + 7u) / 8u) * 8u;
            const std::size_t nr_groups = padded_rows * (hc_width / xmx::group_k);
            sc_int.values = alloc_dev<std::int8_t>(compute, owned, nr_groups * xmx::group_k, &mem.scratch);
            sc_int.scales = alloc_dev<float>(compute, owned, nr_groups, &mem.scratch);
            sc_int.groups = nr_groups;
        };
        alloc_nr_scratch(nr_int_a);
        alloc_nr_scratch(nr_int_b);
        enabled = true;
        if (quant_experts) {
            std::cerr << "Qwen4 MTP XMX W" << qbits << " sidecar loaded (" << loaded_stem
                      << ", 1 layer, 256 int" << qbits << " experts, zero-D2H)\n";
        } else {
            std::cerr << "Qwen4 MTP BF16 sidecar loaded (1 layer, 256 BF16 experts)\n";
        }
    }

    ~Impl() {
        copy.wait();
        compute.wait();
        for (void* p : owned) sycl::free(p, compute);
    }

    sycl::event matmul_i8(std::size_t rows, std::size_t outputs, std::size_t inputs,
                          const xmx::Activation* a_bf, const std::uint32_t* w_i8, float* out,
                          const Events& deps, xmx::IntegerScratch& sc_int, bool prequantized = false) {
        if ((inputs % xmx::group_k) == 0) {
            if (rows <= 6) {
                if (!prequantized) {
                    auto prep = xmx::prepare_integer(compute, rows, inputs, a_bf, sc_int, deps);
                    return xmx::multiply_g128_dp4a_gemv(compute, rows, outputs, inputs,
                                                        w_i8, out, sc_int, {prep});
                }
                return xmx::multiply_g128_dp4a_gemv(compute, rows, outputs, inputs,
                                                    w_i8, out, sc_int, deps);
            }
            if (prequantized) {
                return xmx::multiply_prepared(compute, xmx::Bits::i8, 1, rows, outputs, inputs,
                                              w_i8, out, rows * outputs, deps, xmx::Dot::subbyte, sc_int);
            }
            return xmx::multiply(compute, xmx::Bits::i8, rows, outputs, inputs, a_bf, w_i8, out, deps, xmx::Dot::subbyte, &sc_int);
        }
        return xmx::multiply(compute, xmx::Bits::i8, rows, outputs, inputs, a_bf, w_i8, out, deps, xmx::Dot::bf16, nullptr);
    }

    sycl::event run_hc_fused(const HcWeights& hc, std::size_t rows, const Events& deps,
                             bool fuse_post, float* layer_in_out, xmx::Activation* bf_out) {
        auto n = rmsnorm_and_quantize(compute, hc_width, streams, hc.norm, hc_fp,
                                      nullptr, &nr_int_a, rows, deps, true, hidden,
                                      fuse_post ? streams : nullptr,
                                      fuse_post ? branch_out : nullptr,
                                      fuse_post ? branch_scale : nullptr,
                                      hc.inject, hc.inject ? hc_branch_partial : nullptr);
        auto d = xmx::multiply_g128_dp4a_gemv(compute, rows, hc_lowrank, hc_width,
                                              hc.down, hc_mid, nr_int_a, {n});
        auto a = hc_silu_div_quant(compute, rows, hc_mid, nullptr, nr_int_b,
                                   {d}, hc.inject ? hc_branch_partial : nullptr,
                                   hc.inject ? branch_scale : nullptr);
        return xmx::hc_up_pre_mix_quant(compute, xmx::Bits::i8, rows, hidden, hc_streams, hc_lowrank,
                                        hc.up, hc_fp, layer_in_out, bf_out,
                                        nr_int_b, nr_int_a, {a}, /*skip_quant=*/true);
    }

    sycl::event run_hc(const HcWeights& hc, std::size_t rows, const Events& deps, bool fuse_post = false) {
        const bool use_dp4a = (rows <= 6);
        auto n = rmsnorm_and_quantize(compute, hc_width, streams, hc.norm, hc_fp,
                                      use_dp4a ? nullptr : hc_bf,
                                      use_dp4a ? &nr_int_a : nullptr, rows, deps,
                                      true, hidden,
                                      fuse_post ? streams : nullptr,
                                      fuse_post ? branch_out : nullptr,
                                      fuse_post ? branch_scale : nullptr);
        auto d = matmul_i8(rows, hc_lowrank, hc_width, hc_bf, hc.down, hc_mid, {n}, nr_int_a, use_dp4a);
        auto c = hc_silu_div_bf16(compute, hc_mid, hc_mid_bf, rows * hc_lowrank, {d});
        return matmul_i8(rows, hc_width, hc_lowrank, hc_mid_bf, hc.up, hc_delta, {c}, nr_int_a, false);
    }

    sycl::event append_qsa_batch(std::size_t sequence, std::size_t position, std::size_t rows,
                                 const float* token_embs_dev, const float* target_streams_dev,
                                 const Events& deps, bool need_q) {
        if (!rows || rows > max_batch) {
            throw std::invalid_argument("MTP batch size exceeds allocated max_batch");
        }
        const bool dp4a_emb = (rows <= 6);
        const bool dp4a_hid = (rows * hc_streams <= 6);
        auto ne = rmsnorm_and_quantize(compute, hidden, token_embs_dev, pre_fc_norm_emb,
                                       emb_norm_fp, dp4a_emb ? nullptr : emb_norm_bf,
                                       dp4a_emb ? &nr_int_a : nullptr, rows, deps);
        // Qwen4ExpMTP: normalize 4-stream hidden [rows, hc_width] (per-stream group_size=hidden),
        // then project each of the 4 streams independently through fc_hidden [hidden, hidden].
        auto nh = rmsnorm_and_quantize(compute, hc_width, target_streams_dev, pre_fc_norm_hid,
                                       hid_norm_fp, dp4a_hid ? nullptr : hid_norm_bf,
                                       dp4a_hid ? &nr_int_b : nullptr, rows, deps, true, hidden);
        auto fe = matmul_i8(rows, hidden, hidden, emb_norm_bf, fc_emb, emb_fc_out, {ne}, nr_int_a, dp4a_emb);
        auto fh = matmul_i8(rows * hc_streams, hidden, hidden, hid_norm_bf, fc_hid, hid_fc_out, {nh}, nr_int_b, dp4a_hid);

        // Fuse projected token embedding [rows, hidden] + per-stream projected hidden [rows, 4, hidden] -> streams
        const float* ep = emb_fc_out;
        const float* hp = hid_fc_out;
        float* st = streams;
        auto init_streams = compute.submit([&](sycl::handler& h) {
            h.depends_on({fe, fh});
            h.parallel_for(sycl::range<1>(rows * hc_width), [=](sycl::id<1> i) {
                const auto idx = i[0];
                const auto row = idx / hc_width;
                const auto col = idx % hidden;
                st[idx] = ep[row * hidden + col] + hp[idx];
            });
        });

        // MTP Layer 0 Attention Q/K/V + QSA KV cache append
        const bool dp4a_att = (rows <= 6);
        sycl::event pre_a;
        if (dp4a_att) {
            pre_a = run_hc_fused(hc_attn, rows, {init_streams}, false, nullptr, x_bf);
        } else {
            auto hc_a = run_hc(hc_attn, rows, {init_streams});
            pre_a = hc_pre_mix(compute, rows, hc_fp, hc_delta, hc_attn.inject, x, branch_scale, {hc_a}, x_bf);
        }
        auto att_in = xmx::prepare_integer(compute, rows, hidden, x_bf, nr_int_a, {pre_a});
        auto pk = matmul_i8(rows, qsa_kv_width, hidden, x_bf, k_proj, k, {att_in}, nr_int_a, true);
        auto pv = matmul_i8(rows, qsa_kv_width, hidden, x_bf, v_proj, v, {att_in}, nr_int_a, true);
        auto pi = matmul_i8(rows, qsa_idx_qk_width, hidden, x_bf, idx_qk, idx_qk_out, {att_in}, nr_int_a, true);
        Events app_deps{pk, pv, pi};
        if (need_q) {
            app_deps.push_back(matmul_i8(rows, qsa_q_gate_width, hidden, x_bf, q_proj, q_gate, {att_in}, nr_int_a, true));
        }
        return qsa_append_q8(compute, position, rows, need_q ? q_gate : nullptr, k, v, idx_qk_out,
                             q_norm, k_norm, idx_q_norm, idx_k_norm, caches[sequence], app_deps);
    }

    sycl::event prime_chunk(std::size_t sequence, std::size_t position, std::size_t rows,
                            const float* token_embs_dev, const float* target_streams_dev,
                            const Events& deps) {
        return append_qsa_batch(sequence, position, rows, token_embs_dev, target_streams_dev, deps, false);
    }

    sycl::event step(std::size_t sequence, std::size_t position,
                     const float* token_emb_dev, const float* target_streams_dev,
                     float* output_hidden_out, const Events& deps) {
        auto app = append_qsa_batch(sequence, position, 1, token_emb_dev, target_streams_dev, deps,
                                    output_hidden_out != nullptr);
        // When only advancing MTP cache (accepted draft / priming), caches[sequence] is already updated.
        if (!output_hidden_out) return app;

        std::size_t sel_cnt = 0;
        auto sel_b = qsa_select_blocks_q8(compute, position + 1, 1, idx_qk_out, caches[sequence],
                                          block_scores, selected_blocks, &sel_cnt, {app}, topk_scratch);
        auto ctx = qsa_context_q8(compute, position + 1, 1, q_gate, caches[sequence],
                                  selected_blocks, sel_cnt, nullptr, att_bf, {sel_b},
                                  qsa_split_out, qsa_split_ms);
        auto po = matmul_i8(1, hidden, qsa_q_width, att_bf, o_proj, branch_out, {ctx}, nr_int_a, false);

        // MTP Layer 0 MoE with fused hc_post_mix -> hc_mlp and hc_pre_mix -> x, x_bf
        auto pre_m = run_hc_fused(hc_mlp, 1, {po}, true, x, x_bf);
        auto rlog = router_logits(compute, 1, hidden, x, router, logits, {pre_m}, shared_gate, shared_gate_out);
        auto rsel = select_experts(compute, 1, logits, selection, {rlog});
        auto sg = rlog;

        auto bf16_exp = [](const std::array<std::uint32_t*, 3>& w) -> Expert {
            return {{xmx::Bits::bf16, w[0]}, {xmx::Bits::bf16, w[1]}, {xmx::Bits::bf16, w[2]}};
        };
        float* shared_out = expert_out + routes * hidden;
        auto sh_in = xmx::prepare_integer(compute, 1, hidden, x_bf, nr_int_a, {pre_m});
        auto sh_g = matmul_i8(1, shared_intermediate, hidden, x_bf, shared[0], exp_scratch[routes].gate, {sh_in}, nr_int_a, true);
        auto sh_u = matmul_i8(1, shared_intermediate, hidden, x_bf, shared[1], exp_scratch[routes].up, {sh_in}, nr_int_a, true);
        const float* g_ptr = exp_scratch[routes].gate;
        const float* u_ptr = exp_scratch[routes].up;
        xmx::Activation* m_bf = exp_scratch[routes].inner;
        auto sh_act = compute.submit([&](sycl::handler& h) {
            h.depends_on({sh_g, sh_u});
            h.parallel_for(sycl::range<1>(shared_intermediate), [=](sycl::id<1> idx) {
                const auto i = idx[0];
                const float gv = g_ptr[i];
                m_bf[i] = xmx::Activation((gv / (1.0f + sycl::exp(-gv))) * u_ptr[i]);
            });
        });
        Events ffn_done{matmul_i8(1, hidden, shared_intermediate, m_bf, shared[2], shared_out, {sh_act}, nr_int_b, false)};

        if (quant_experts) {
            const Selection* sel_ptr = selection;
            const MtpGpuExpert* tbl = gpu_experts_dev;
            auto* xjobs = reinterpret_cast<xmx::XveSwigluJob*>(fused_jobs_dev);
            auto* xdjobs = reinterpret_cast<xmx::XveDownJob*>(down_jobs_dev);
            float* exp_out_ptr = expert_out;
            auto build_ev = compute.submit([&](sycl::handler& h) {
                h.depends_on(rsel);
                h.parallel_for(sycl::range<1>(routes), [=](sycl::id<1> idx_id) {
                    const std::size_t s = idx_id[0];
                    const std::uint32_t e = sel_ptr[0].id[s];
                    const auto& ent = tbl[e];
                    xjobs[s] = {ent.gate, ent.up, 0, s};
                    xdjobs[s] = {ent.down, exp_out_ptr + s * hidden, s};
                });
            });
            auto* mid_bf = reinterpret_cast<xmx::Activation*>(down_int_scratch.split_k);
            auto fe = xmx::fused_swiglu_xve_gemv_dev(
                compute, expert_quant_bits, 1, expert_intermediate, hidden,
                xjobs, routes, x_bf, mid_bf, {pre_m, build_ev});
            auto de = xmx::multiply_indirect_xve_gemv_dev(
                compute, expert_quant_bits, 1, hidden, expert_intermediate,
                xdjobs, routes, mid_bf, {fe});
            ffn_done.push_back(de);
        } else {
            auto pick_ev = copy.memcpy(host_pick, selection, sizeof(Selection), rsel);
            pick_ev.wait_and_throw();
            std::array<ExpertJob, routes> jobs{};
            for (std::size_t slot = 0; slot < routes; ++slot) {
                const auto e = host_pick[0].id[slot];
                jobs[slot] = {bf16_exp(experts[e]), x_bf, exp_scratch[slot], expert_out + slot * hidden, 1};
            }
            ffn_done.push_back(expert_ffn_batch(compute, jobs, 1, hidden, expert_intermediate, {pre_m}, xmx::Dot::bf16));
        }
        ffn_done.push_back(sg);
        auto comb = combine_experts(compute, 1, hidden, selection, expert_out,
                                    shared_out, shared_gate_out, branch_out, ffn_done);
        return run_hc_fused(hc_final, 1, {comb}, true, output_hidden_out, nullptr);
    }
};

MtpModule::MtpModule(sycl::queue& compute_q, sycl::queue& copy_q,
                     const std::filesystem::path& pack_dir, std::size_t context,
                     std::size_t sequences, std::size_t max_batch,
                     const std::string& quant_mode, std::uint8_t kv_bits)
    : impl_(std::make_unique<Impl>(compute_q, copy_q, pack_dir, context, sequences, max_batch, quant_mode, kv_bits)) {}

MtpModule::~MtpModule() = default;
bool MtpModule::active() const noexcept { return impl_ && impl_->enabled; }
MtpModule::MemoryStats MtpModule::memory_stats() const noexcept { return impl_ ? impl_->mem : MemoryStats{}; }

sycl::event MtpModule::prime_chunk(std::size_t sequence, std::size_t position, std::size_t rows,
                                   const float* token_embs_dev, const float* target_streams_dev,
                                   const Events& deps) {
    return impl_->prime_chunk(sequence, position, rows, token_embs_dev, target_streams_dev, deps);
}

sycl::event MtpModule::step(std::size_t sequence, std::size_t position,
                            const float* token_emb_dev, const float* target_streams_dev,
                            float* output_hidden_out, const Events& deps) {
    return impl_->step(sequence, position, token_emb_dev, target_streams_dev, output_hidden_out, deps);
}

const float* MtpModule::streams_dev() const noexcept { return impl_ ? impl_->streams : nullptr; }

void MtpModule::save_sequence_cache(std::size_t sequence, std::size_t pos, CacheSnapshot& out) const {
    out = CacheSnapshot{};
    if (!impl_ || !impl_->enabled || sequence >= impl_->caches.size() || pos == 0) return;
    const auto& c = impl_->caches[sequence];
    const std::size_t kv_stride = (c.kv_bits == 4) ? (qsa_kv_width / 2) : qsa_kv_width;
    const std::size_t blocks = pos / qsa_block_tokens + 1;
    out.pos = pos;
    out.kv_bits = c.kv_bits;
    out.k_i8.resize(pos * kv_stride);
    out.k_scale.resize(pos * qsa_kv_heads);
    out.v_i8.resize(pos * kv_stride);
    out.v_scale.resize(pos * qsa_kv_heads);
    out.idx_k_i8.resize(blocks * qsa_idx_dim);
    out.idx_k_scale.resize(blocks);
    out.idx_k_accum.resize(qsa_block_tokens * qsa_idx_dim);
    auto& q = impl_->copy;
    q.memcpy(out.k_i8.data(), c.k_i8, out.k_i8.size());
    q.memcpy(out.k_scale.data(), c.k_scale, out.k_scale.size() * sizeof(sycl::half));
    q.memcpy(out.v_i8.data(), c.v_i8, out.v_i8.size());
    q.memcpy(out.v_scale.data(), c.v_scale, out.v_scale.size() * sizeof(sycl::half));
    q.memcpy(out.idx_k_i8.data(), c.idx_k_i8, out.idx_k_i8.size());
    q.memcpy(out.idx_k_scale.data(), c.idx_k_scale, out.idx_k_scale.size() * sizeof(float));
    q.memcpy(out.idx_k_accum.data(), c.idx_k_accum, out.idx_k_accum.size() * sizeof(float)).wait_and_throw();
}

void MtpModule::restore_sequence_cache(std::size_t sequence, const CacheSnapshot& in) {
    if (!impl_ || !impl_->enabled || sequence >= impl_->caches.size() || in.pos == 0) return;
    const auto& c = impl_->caches[sequence];
    auto& q = impl_->copy;
    q.memcpy(c.k_i8, in.k_i8.data(), in.k_i8.size());
    q.memcpy(c.k_scale, in.k_scale.data(), in.k_scale.size() * sizeof(sycl::half));
    q.memcpy(c.v_i8, in.v_i8.data(), in.v_i8.size());
    q.memcpy(c.v_scale, in.v_scale.data(), in.v_scale.size() * sizeof(sycl::half));
    q.memcpy(c.idx_k_i8, in.idx_k_i8.data(), in.idx_k_i8.size());
    q.memcpy(c.idx_k_scale, in.idx_k_scale.data(), in.idx_k_scale.size() * sizeof(float));
    q.memcpy(c.idx_k_accum, in.idx_k_accum.data(), in.idx_k_accum.size() * sizeof(float)).wait_and_throw();
}

void MtpModule::reset_sequence(std::size_t) {}

} // namespace maya::qwen4
