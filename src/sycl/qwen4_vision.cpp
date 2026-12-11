#include "qwen4_vision.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace maya::qwen4 {
namespace {
constexpr std::size_t width_align = 64;
constexpr std::size_t wg_width = 128;
constexpr float ln_eps = 1e-6f;
constexpr float neg_inf = -std::numeric_limits<float>::infinity();

template <typename T>
T* alloc_dev(sycl::queue& q, std::vector<void*>& owned, std::size_t count, std::size_t* bytes_out = nullptr) {
    const std::size_t nbytes = count * sizeof(T);
    void* p = sycl::aligned_alloc_device(width_align, nbytes, q);
    if (!p) throw std::bad_alloc();
    owned.push_back(p);
    if (bytes_out) *bytes_out += nbytes;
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

sycl::event layernorm_bf16(sycl::queue& q, std::size_t rows, std::size_t dim,
                           const float* x, const float* w, const float* b,
                           xmx::Activation* out_bf, float* out_fp, const Events& deps) {
    return q.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::nd_range<1>(rows * wg_width, wg_width), [=](sycl::nd_item<1> item) {
            const auto r = item.get_group_linear_id();
            const auto lane = item.get_local_linear_id();
            const auto group = item.get_group();
            const float* row = x + r * dim;
            float sum = 0.0f;
            for (std::size_t j = lane; j < dim; j += wg_width) sum += row[j];
            const float mean = sycl::reduce_over_group(group, sum, sycl::plus<float>()) / static_cast<float>(dim);
            float var = 0.0f;
            for (std::size_t j = lane; j < dim; j += wg_width) {
                const float d = row[j] - mean;
                var = sycl::fma(d, d, var);
            }
            const float inv = sycl::rsqrt(sycl::reduce_over_group(group, var, sycl::plus<float>()) /
                                          static_cast<float>(dim) + ln_eps);
            for (std::size_t j = lane; j < dim; j += wg_width) {
                const float val = (row[j] - mean) * inv * w[j] + b[j];
                if (out_fp) out_fp[r * dim + j] = val;
                if (out_bf) out_bf[r * dim + j] = xmx::Activation(val);
            }
        });
    });
}

sycl::event add_bias(sycl::queue& q, std::size_t rows, std::size_t dim,
                     float* data, const float* bias, const Events& deps) {
    return q.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::range<1>(rows * dim), [=](sycl::id<1> i) {
            data[i[0]] += bias[i[0] % dim];
        });
    });
}

sycl::event add_bias_residual(sycl::queue& q, std::size_t rows, std::size_t dim,
                              float* residual, const float* branch, const float* bias, const Events& deps) {
    return q.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::range<1>(rows * dim), [=](sycl::id<1> i) {
            residual[i[0]] += branch[i[0]] + bias[i[0] % dim];
        });
    });
}

sycl::event bias_gelu_tanh_bf16(sycl::queue& q, std::size_t rows, std::size_t dim,
                                const float* src, const float* bias, xmx::Activation* dst, const Events& deps) {
    constexpr float c = 0.7978845608f; // sqrt(2 / pi)
    return q.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::range<1>(rows * dim), [=](sycl::id<1> i) {
            const float x = src[i[0]] + bias[i[0] % dim];
            const float inner = c * (x + 0.044715f * x * x * x);
            const float y = 0.5f * x * (1.0f + sycl::tanh(inner));
            dst[i[0]] = xmx::Activation(y);
        });
    });
}

struct BlockWeights {
    float *norm1_w{}, *norm1_b{}, *norm2_w{}, *norm2_b{};
    std::uint32_t *qkv_w{}, *proj_w{}, *fc1_w{}, *fc2_w{};
    float *qkv_b{}, *proj_b{}, *fc1_b{}, *fc2_b{};
};

} // namespace

struct VisionEncoder::Impl {
    sycl::queue& compute;
    sycl::queue& copy;
    bool enabled = false;
    std::vector<void*> owned;
    std::size_t allocated_bytes = 0;

    std::uint32_t* patch_w{};
    float *patch_b{}, *pos_embed{};
    std::array<BlockWeights, vision_depth> blocks{};
    float *merger_norm_w{}, *merger_norm_b{}, *merger_fc1_b{}, *merger_fc2_b{};
    std::uint32_t *merger_fc1_w{}, *merger_fc2_w{};

    Impl(sycl::queue& comp, sycl::queue& cp, const std::filesystem::path& pack_dir)
        : compute(comp), copy(cp) {
        Bf16Sidecar sc;
        if (!sc.open(pack_dir, "vision_bf16") && !sc.open(pack_dir.parent_path(), "vision_bf16")) {
            return;
        }
        const std::string p = "model.visual.";
        patch_w = upload_vnni(compute, owned, sc.pack_vnni_2d(p + "patch_embed.proj.weight", vision_hidden, vision_patch_dim), &allocated_bytes);
        patch_b = upload_f32(compute, owned, sc.decode_f32(p + "patch_embed.proj.bias", vision_hidden), &allocated_bytes);
        pos_embed = upload_f32(compute, owned, sc.decode_f32(p + "pos_embed.weight", vision_num_pos_embed * vision_hidden), &allocated_bytes);

        for (std::size_t i = 0; i < vision_depth; ++i) {
            const std::string bp = p + "blocks." + std::to_string(i) + ".";
            auto& b = blocks[i];
            b.norm1_w = upload_f32(compute, owned, sc.decode_f32(bp + "norm1.weight", vision_hidden), &allocated_bytes);
            b.norm1_b = upload_f32(compute, owned, sc.decode_f32(bp + "norm1.bias", vision_hidden), &allocated_bytes);
            b.norm2_w = upload_f32(compute, owned, sc.decode_f32(bp + "norm2.weight", vision_hidden), &allocated_bytes);
            b.norm2_b = upload_f32(compute, owned, sc.decode_f32(bp + "norm2.bias", vision_hidden), &allocated_bytes);
            b.qkv_w = upload_vnni(compute, owned, sc.pack_vnni_2d(bp + "attn.qkv.weight", 3 * vision_hidden, vision_hidden), &allocated_bytes);
            b.qkv_b = upload_f32(compute, owned, sc.decode_f32(bp + "attn.qkv.bias", 3 * vision_hidden), &allocated_bytes);
            b.proj_w = upload_vnni(compute, owned, sc.pack_vnni_2d(bp + "attn.proj.weight", vision_hidden, vision_hidden), &allocated_bytes);
            b.proj_b = upload_f32(compute, owned, sc.decode_f32(bp + "attn.proj.bias", vision_hidden), &allocated_bytes);
            b.fc1_w = upload_vnni(compute, owned, sc.pack_vnni_2d(bp + "mlp.linear_fc1.weight", vision_intermediate, vision_hidden), &allocated_bytes);
            b.fc1_b = upload_f32(compute, owned, sc.decode_f32(bp + "mlp.linear_fc1.bias", vision_intermediate), &allocated_bytes);
            b.fc2_w = upload_vnni(compute, owned, sc.pack_vnni_2d(bp + "mlp.linear_fc2.weight", vision_hidden, vision_intermediate), &allocated_bytes);
            b.fc2_b = upload_f32(compute, owned, sc.decode_f32(bp + "mlp.linear_fc2.bias", vision_hidden), &allocated_bytes);
        }

        merger_norm_w = upload_f32(compute, owned, sc.decode_f32(p + "merger.norm.weight", vision_hidden), &allocated_bytes);
        merger_norm_b = upload_f32(compute, owned, sc.decode_f32(p + "merger.norm.bias", vision_hidden), &allocated_bytes);
        merger_fc1_w = upload_vnni(compute, owned, sc.pack_vnni_2d(p + "merger.linear_fc1.weight", vision_merged_dim, vision_merged_dim), &allocated_bytes);
        merger_fc1_b = upload_f32(compute, owned, sc.decode_f32(p + "merger.linear_fc1.bias", vision_merged_dim), &allocated_bytes);
        merger_fc2_w = upload_vnni(compute, owned, sc.pack_vnni_2d(p + "merger.linear_fc2.weight", hidden, vision_merged_dim), &allocated_bytes);
        merger_fc2_b = upload_f32(compute, owned, sc.decode_f32(p + "merger.linear_fc2.bias", hidden), &allocated_bytes);
        sc.release();

        enabled = true;
        std::cerr << "Qwen4 Vision Encoder BF16 sidecar loaded (27 layers, hidden=1152 -> 2048)\n";
    }

    ~Impl() {
        copy.wait();
        compute.wait();
        for (void* p : owned) sycl::free(p, compute);
    }

    std::vector<float> encode(std::span<const float> patches,
                              std::size_t grid_t, std::size_t grid_h, std::size_t grid_w) {
        if (!enabled) throw std::runtime_error("VisionEncoder sidecar is not loaded");
        if (!grid_t || !grid_h || !grid_w || (grid_h % vision_spatial_merge) != 0 || (grid_w % vision_spatial_merge) != 0) {
            throw std::invalid_argument("Vision grid_h and grid_w must be positive multiples of spatial_merge_size (2)");
        }
        const std::size_t n_patches = grid_t * grid_h * grid_w;
        if (patches.size() != n_patches * vision_patch_dim) {
            throw std::invalid_argument("Vision patches size does not match grid_t * grid_h * grid_w * 1536");
        }
        const std::size_t n_merged = grid_t * (grid_h / vision_spatial_merge) * (grid_w / vision_spatial_merge);

        std::vector<void*> temp;
        auto cleanup = [&]() {
            compute.wait();
            for (void* p : temp) sycl::free(p, compute);
        };
        try {
            auto* in_fp = alloc_dev<float>(compute, temp, patches.size());
            auto* in_bf = alloc_dev<xmx::Activation>(compute, temp, patches.size());
            auto* h_state = alloc_dev<float>(compute, temp, n_patches * vision_hidden);
            auto* norm_bf = alloc_dev<xmx::Activation>(compute, temp, n_patches * vision_hidden);
            auto* norm_fp = alloc_dev<float>(compute, temp, n_patches * vision_hidden);
            auto* qkv = alloc_dev<float>(compute, temp, n_patches * 3 * vision_hidden);
            auto* attn_out = alloc_dev<xmx::Activation>(compute, temp, n_patches * vision_hidden);
            auto* branch = alloc_dev<float>(compute, temp, n_patches * vision_hidden);
            auto* mlp_mid = alloc_dev<float>(compute, temp, n_patches * vision_intermediate);
            auto* mlp_bf = alloc_dev<xmx::Activation>(compute, temp, n_patches * vision_intermediate);
            auto* merged_bf = alloc_dev<xmx::Activation>(compute, temp, n_merged * vision_merged_dim);
            auto* merged_fc1 = alloc_dev<float>(compute, temp, n_merged * vision_merged_dim);
            auto* merged_act = alloc_dev<xmx::Activation>(compute, temp, n_merged * vision_merged_dim);
            auto* out_dev = alloc_dev<float>(compute, temp, n_merged * hidden);

            auto up = copy.memcpy(in_fp, patches.data(), patches.size() * sizeof(float));
            auto c0 = cast_fp32_to_bf16(compute, in_fp, in_bf, patches.size(), {up});
            auto pe = xmx::multiply_bf16(compute, n_patches, vision_hidden, vision_patch_dim,
                                         in_bf, patch_w, h_state, {c0});

            // Add patch bias + bilinear-interpolated 2D pos_embed (48x48)
            const float* pb = patch_b;
            const float* pos_e = pos_embed;
            auto ev = compute.submit([&](sycl::handler& handler) {
                handler.depends_on(pe);
                handler.parallel_for(sycl::range<1>(n_patches * vision_hidden), [=](sycl::id<1> idx) {
                    const auto i = idx[0];
                    const auto p_idx = i / vision_hidden;
                    const auto ch = i % vision_hidden;
                    const auto hw = p_idx % (grid_h * grid_w);
                    const auto ph = hw / grid_w;
                    const auto pw = hw % grid_w;
                    constexpr std::size_t base_grid = 48;
                    const float fh = (grid_h > 1) ? static_cast<float>(ph) * static_cast<float>(base_grid - 1) / static_cast<float>(grid_h - 1) : 0.0f;
                    const float fw = (grid_w > 1) ? static_cast<float>(pw) * static_cast<float>(base_grid - 1) / static_cast<float>(grid_w - 1) : 0.0f;
                    const std::size_t h0 = static_cast<std::size_t>(fh);
                    const std::size_t w0 = static_cast<std::size_t>(fw);
                    const std::size_t h1 = sycl::min(h0 + 1, base_grid - 1);
                    const std::size_t w1 = sycl::min(w0 + 1, base_grid - 1);
                    const float dh = fh - static_cast<float>(h0);
                    const float dw = fw - static_cast<float>(w0);
                    const float p00 = pos_e[(h0 * base_grid + w0) * vision_hidden + ch];
                    const float p01 = pos_e[(h0 * base_grid + w1) * vision_hidden + ch];
                    const float p10 = pos_e[(h1 * base_grid + w0) * vision_hidden + ch];
                    const float p11 = pos_e[(h1 * base_grid + w1) * vision_hidden + ch];
                    const float pos_val = (1.0f - dh) * ((1.0f - dw) * p00 + dw * p01) +
                                          dh * ((1.0f - dw) * p10 + dw * p11);
                    h_state[i] += pb[ch] + pos_val;
                });
            });

            // 27 ViT blocks with 2D RoPE + Full Attention + GELU-tanh MLP
            const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(vision_head_dim));
            for (std::size_t blk = 0; blk < vision_depth; ++blk) {
                const auto& b = blocks[blk];
                auto ln1 = layernorm_bf16(compute, n_patches, vision_hidden, h_state, b.norm1_w, b.norm1_b,
                                          norm_bf, nullptr, {ev});
                auto qkv_mm = xmx::multiply_bf16(compute, n_patches, 3 * vision_hidden, vision_hidden,
                                                 norm_bf, b.qkv_w, qkv, {ln1});
                auto qkv_b = add_bias(compute, n_patches, 3 * vision_hidden, qkv, b.qkv_b, {qkv_mm});

                // Apply 2D RoPE (h on first 36 dims, w on second 36 dims) to Q and K in-place
                auto rope = compute.submit([&](sycl::handler& handler) {
                    handler.depends_on(qkv_b);
                    handler.parallel_for(sycl::range<1>(n_patches * vision_heads * (vision_head_dim / 2)),
                        [=](sycl::id<1> idx) {
                            const auto i = idx[0];
                            constexpr std::size_t half_d = vision_head_dim / 2; // 36
                            constexpr std::size_t q_pairs = half_d / 2;         // 18 (h pairs + w pairs)
                            const auto pair = i % half_d;
                            const auto head = (i / half_d) % vision_heads;
                            const auto p_idx = i / (vision_heads * half_d);
                            const auto hw = p_idx % (grid_h * grid_w);
                            const bool is_w = pair >= q_pairs;
                            const auto axis_pair = is_w ? (pair - q_pairs) : pair;
                            const float coord = static_cast<float>(is_w ? (hw % grid_w) : (hw / grid_w));
                            const float theta = coord * sycl::exp2(-2.0f * static_cast<float>(axis_pair) /
                                                static_cast<float>(half_d) * 13.287712f); // log2(10000)
                            const float s = sycl::sin(theta), c = sycl::cos(theta);
                            for (std::size_t qk = 0; qk < 2; ++qk) {
                                float* ptr = qkv + p_idx * 3 * vision_hidden + qk * vision_hidden +
                                             head * vision_head_dim + 2 * pair;
                                const float x0 = ptr[0], x1 = ptr[1];
                                ptr[0] = x0 * c - x1 * s;
                                ptr[1] = x1 * c + x0 * s;
                            }
                        });
                });

                // Full Multi-Head Self-Attention (16 heads x 72 dim)
                auto att = compute.submit([&](sycl::handler& handler) {
                    handler.depends_on(rope);
                    handler.parallel_for(sycl::nd_range<1>(n_patches * vision_heads * vision_head_dim, vision_head_dim),
                        [=](sycl::nd_item<1> item) {
                            const auto gid = item.get_group_linear_id();
                            const auto p_q = gid / vision_heads;
                            const auto head = gid % vision_heads;
                            const auto d = item.get_local_linear_id();
                            const auto group = item.get_group();
                            const float q_val = qkv[p_q * 3 * vision_hidden + head * vision_head_dim + d];
                            float row_max = neg_inf, row_sum = 0.0f, acc = 0.0f;
                            for (std::size_t p_k = 0; p_k < n_patches; ++p_k) {
                                const float k_val = qkv[p_k * 3 * vision_hidden + vision_hidden + head * vision_head_dim + d];
                                const float score = sycl::reduce_over_group(group, q_val * k_val, sycl::plus<float>()) * inv_sqrt_hd;
                                const float new_max = sycl::fmax(row_max, score);
                                const float alpha = (row_max == neg_inf) ? 0.0f : sycl::exp(row_max - new_max);
                                const float w_p = sycl::exp(score - new_max);
                                row_sum = row_sum * alpha + w_p;
                                row_max = new_max;
                                const float v_val = qkv[p_k * 3 * vision_hidden + 2 * vision_hidden + head * vision_head_dim + d];
                                acc = sycl::fma(w_p, v_val, acc * alpha);
                            }
                            attn_out[p_q * vision_hidden + head * vision_head_dim + d] =
                                xmx::Activation(row_sum > 0.0f ? (acc / row_sum) : 0.0f);
                        });
                });

                auto proj_mm = xmx::multiply_bf16(compute, n_patches, vision_hidden, vision_hidden,
                                                  attn_out, b.proj_w, branch, {att});
                auto res1 = add_bias_residual(compute, n_patches, vision_hidden, h_state, branch, b.proj_b, {proj_mm});

                auto ln2 = layernorm_bf16(compute, n_patches, vision_hidden, h_state, b.norm2_w, b.norm2_b,
                                          norm_bf, nullptr, {res1});
                auto fc1 = xmx::multiply_bf16(compute, n_patches, vision_intermediate, vision_hidden,
                                              norm_bf, b.fc1_w, mlp_mid, {ln2});
                auto act = bias_gelu_tanh_bf16(compute, n_patches, vision_intermediate, mlp_mid, b.fc1_b, mlp_bf, {fc1});
                auto fc2 = xmx::multiply_bf16(compute, n_patches, vision_hidden, vision_intermediate,
                                              mlp_bf, b.fc2_w, branch, {act});
                ev = add_bias_residual(compute, n_patches, vision_hidden, h_state, branch, b.fc2_b, {fc2});
            }

            // Merger: LayerNorm -> 2x2 spatial merge (4608) -> fc1 -> GELU -> fc2 (2048)
            auto mln = layernorm_bf16(compute, n_patches, vision_hidden, h_state,
                                      merger_norm_w, merger_norm_b, nullptr, norm_fp, {ev});
            const std::size_t mh = grid_h / vision_spatial_merge;
            const std::size_t mw = grid_w / vision_spatial_merge;
            auto merge = compute.submit([&](sycl::handler& handler) {
                handler.depends_on(mln);
                handler.parallel_for(sycl::range<1>(n_merged * vision_merged_dim), [=](sycl::id<1> idx) {
                    const auto i = idx[0];
                    const auto m_idx = i / vision_merged_dim;
                    const auto rem = i % vision_merged_dim;
                    const auto sub = rem / vision_hidden; // 0..3 (2x2)
                    const auto ch = rem % vision_hidden;
                    const auto t = m_idx / (mh * mw);
                    const auto rem_hw = m_idx % (mh * mw);
                    const auto r_m = rem_hw / mw;
                    const auto c_m = rem_hw % mw;
                    const auto ph = r_m * vision_spatial_merge + (sub / vision_spatial_merge);
                    const auto pw = c_m * vision_spatial_merge + (sub % vision_spatial_merge);
                    const auto src_p = (t * grid_h + ph) * grid_w + pw;
                    merged_bf[i] = xmx::Activation(norm_fp[src_p * vision_hidden + ch]);
                });
            });
            auto mfc1 = xmx::multiply_bf16(compute, n_merged, vision_merged_dim, vision_merged_dim,
                                           merged_bf, merger_fc1_w, merged_fc1, {merge});
            auto mact = bias_gelu_tanh_bf16(compute, n_merged, vision_merged_dim,
                                            merged_fc1, merger_fc1_b, merged_act, {mfc1});
            auto mfc2 = xmx::multiply_bf16(compute, n_merged, hidden, vision_merged_dim,
                                           merged_act, merger_fc2_w, out_dev, {mact});
            auto mb2 = add_bias(compute, n_merged, hidden, out_dev, merger_fc2_b, {mfc2});

            std::vector<float> result(n_merged * hidden);
            copy.memcpy(result.data(), out_dev, result.size() * sizeof(float), mb2).wait_and_throw();
            cleanup();
            return result;
        } catch (...) {
            cleanup();
            throw;
        }
    }
};

VisionEncoder::VisionEncoder(sycl::queue& compute_q, sycl::queue& copy_q,
                             const std::filesystem::path& pack_dir)
    : impl_(std::make_unique<Impl>(compute_q, copy_q, pack_dir)) {}

VisionEncoder::~VisionEncoder() = default;
bool VisionEncoder::active() const noexcept { return impl_ && impl_->enabled; }
std::size_t VisionEncoder::vram_bytes() const noexcept { return impl_ ? impl_->allocated_bytes : 0; }

std::vector<float> VisionEncoder::encode(std::span<const float> patches,
                                         std::size_t grid_t, std::size_t grid_h, std::size_t grid_w) {
    return impl_->encode(patches, grid_t, grid_h, grid_w);
}

} // namespace maya::qwen4
