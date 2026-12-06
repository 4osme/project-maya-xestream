#include "ling_ops.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace ling = maya::ling;
namespace xmx = maya::xmx;

namespace {
static_assert(ling::shared_limit(34, ling::SwiGluLimit::checkpoint) == 5);
static_assert(ling::shared_limit(34, ling::SwiGluLimit::product) == 0);

class Fixture {
public:
    explicit Fixture(const char* path) : f_(path, std::ios::binary) {
        static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
        char tag[8]{};
        if (!f_.read(tag, sizeof(tag)) || std::string_view(tag, sizeof(tag)) != "LINGREF1") {
            throw std::runtime_error("invalid Ling PyTorch fixture");
        }
    }
    std::vector<float> read(std::size_t count) {
        std::vector<float> out(count);
        if (!f_.read(reinterpret_cast<char*>(out.data()), count * sizeof(float))) {
            throw std::runtime_error("short Ling PyTorch fixture");
        }
        return out;
    }
    void expect_eof() {
        if (f_.peek() != std::char_traits<char>::eof()) {
            throw std::runtime_error("trailing data in Ling PyTorch fixture");
        }
    }
private:
    std::ifstream f_;
};

template <typename T = float>
class Device {
public:
    Device(sycl::queue& queue, std::size_t n) : queue_(queue), n_(n), p_(sycl::malloc_device<T>(n, queue)) {
        if (!p_) {
            throw std::bad_alloc();
        }
    }
    Device(sycl::queue& queue, const std::vector<T>& src) : Device(queue, src.size()) {
        queue_.memcpy(p_, src.data(), src.size() * sizeof(T)).wait_and_throw();
    }
    Device(Fixture& ref, sycl::queue& queue, std::size_t n) : Device(queue, ref.read(n)) {}
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() {
        queue_.wait();
        sycl::free(p_, queue_);
    }
    T* get() const { return p_; }
    std::vector<T> read() {
        std::vector<T> result(n_);
        queue_.memcpy(result.data(), p_, n_ * sizeof(T)).wait_and_throw();
        return result;
    }
    sycl::event zero() { return queue_.fill(p_, T{}, n_); }
private:
    sycl::queue& queue_;
    std::size_t n_;
    T* p_;
};

void compare(std::string_view label, std::span<const float> got, std::span<const float> want, double atol) {
    if (got.size() != want.size()) {
        throw std::runtime_error("parity length mismatch");
    }
    double sum = 0.0, norm_got = 0.0, norm_want = 0.0, err = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(want[i])) {
            throw std::runtime_error("non-finite value in parity check");
        }
        const double a = got[i], b = want[i];
        sum += a * b;
        norm_got += a * a;
        norm_want += b * b;
        err = std::max(err, std::abs(a - b));
    }
    const double cosine = norm_got == 0.0 && norm_want == 0.0 ? 1.0 : sum / std::sqrt(norm_got * norm_want);
    std::cout << label << ": cosine=" << std::setprecision(10) << cosine << " max_abs=" << err << '\n';
    if (!(cosine > 0.999 && err <= atol)) {
        throw std::runtime_error("Ling PyTorch parity failed: " + std::string(label));
    }
}

std::vector<std::uint32_t> pack_cache(std::span<const float> input, std::span<float> decoded) {
    constexpr auto group = ling::mla_i4_group;
    std::vector<std::uint32_t> out(input.size() / group * (1 + group / 8));
    for (std::size_t g = 0; g < input.size() / group; ++g) {
        const auto x = input.subspan(g * group, group);
        const auto [lo, hi] = std::minmax_element(x.begin(), x.end());
        const float scale = std::max(std::max(*hi, 0.0f) / 7, std::min(*lo, 0.0f) / -8);
        auto* group_out = out.data() + g * (1 + group / 8);
        group_out[0] = std::bit_cast<std::uint32_t>(scale);
        for (std::size_t j = 0; j < group; ++j) {
            const int q = scale ? std::clamp(static_cast<int>(std::round(x[j] / scale)), -8, 7) : 0;
            group_out[1 + j / 8] |= (static_cast<std::uint32_t>(q) & 15) << (j % 8 * 4);
            decoded[g * group + j] = q * scale;
        }
    }
    return out;
}

void kda(Fixture& ref, sycl::queue& queue) {
    constexpr auto steps = 5;
    constexpr auto h = ling::heads, d = ling::kda_dim, w = ling::kda_width;
    Device q(ref, queue, steps * w), k(ref, queue, steps * w), v(ref, queue, steps * w);
    Device f(ref, queue, steps * w), beta(ref, queue, steps * h), gate(ref, queue, steps * w);
    Device a_log(ref, queue, h), dt(ref, queue, w), conv(ref, queue, 3 * w * ling::conv_taps);
    Device norm(ref, queue, d);
    Device<float> history(queue, 3 * (ling::conv_taps - 1) * w), state(queue, h * d * d), out(queue, steps * w);
    ling::Events pending{history.zero(), state.zero()};
    for (std::size_t t = 0; t < steps; ++t) {
        const auto base = t * w;
        pending = {ling::kda_step(queue, {q.get() + base, k.get() + base, v.get() + base,
            f.get() + base, beta.get() + t * h, gate.get() + base, a_log.get(), dt.get(),
            conv.get(), norm.get(), history.get(), state.get(), out.get() + base}, pending)};
    }
    pending.back().wait_and_throw();
    compare("KDA 5-token output", out.read(), ref.read(steps * w), 1e-5);
    compare("KDA final recurrent state", state.read(), ref.read(h * d * d), 1e-5);
}

void mla(Fixture& ref, sycl::queue& queue) {
    constexpr auto h = ling::heads, d = ling::mla_latent, v = ling::mla_value, rope = ling::mla_rope;
    constexpr auto w = ling::mla_cache_width, tokens = std::size_t(259);
    Device q(ref, queue, h * (ling::mla_nope + rope)), kv(ref, queue, w), norm(ref, queue, d);
    Device q_abs(ref, queue, h * d);
    const auto q_abs_cpu = q_abs.read();
    auto wv = ref.read(h * v * d);
    Device gate(ref, queue, h);
    auto want_cache = ref.read(tokens * w);
    Device<float> cache(queue, want_cache), scratch(queue, ling::mla_scratch_floats(tokens)), q_rot(queue, h * rope);
    Device<float> ctx(queue, h * d);
    auto append = ling::mla_append(queue, tokens - 1, q.get(), kv.get(), norm.get(), cache.get(), q_rot.get());
    auto attend = ling::mla_context(queue, tokens, q_abs.get(), q_rot.get(), cache.get(), scratch.get(),
                                   ctx.get(), {append});
    attend.wait_and_throw();
    auto got_cache = cache.read();
    compare("MLA appended cache row", std::span(got_cache).last(w), std::span(want_cache).last(w), 5e-5);
    const auto q_rot_cpu = q_rot.read();
    compare("MLA rotary query", q_rot_cpu, ref.read(h * rope), 5e-5);
    auto context = ctx.read();
    compare("MLA absorbed context", context, ref.read(h * d), 1e-5);
    std::vector<float> values(h * v);
    // Project the tested latent into V space, then test the device gate.
    for (std::size_t i = 0; i < h * v; ++i) {
        for (std::size_t j = 0; j < d; ++j) {
            values[i] = std::fma(wv[i * d + j], context[i / v * d + j], values[i]);
        }
    }
    Device<float> gated(queue, values);
    ling::mla_gate(queue, gate.get(), gated.get()).wait_and_throw();
    compare("MLA gated values", gated.read(), ref.read(h * v), 1e-5);

    std::vector<float> decoded(got_cache.size());
    auto words = pack_cache(got_cache, decoded);
    const auto last = std::span(words).last(ling::mla_i4_words);
    const std::vector<std::uint32_t> expected_row(last.begin(), last.end());
    std::fill(last.begin(), last.end(), 0);
    Device<std::uint32_t> i4(queue, words);
    Device<float> row(queue, w);
    auto append_i4 = ling::mla_append_i4(queue, tokens - 1, q.get(), kv.get(), norm.get(), i4.get(), row.get(),
                                          q_rot.get());
    ling::mla_context_i4(queue, tokens, q_abs.get(), q_rot.get(), i4.get(), scratch.get(), ctx.get(), {append_i4})
        .wait_and_throw();
    auto packed_read = i4.read();
    const auto actual_row = std::span(packed_read).last(ling::mla_i4_words);
    if (!std::equal(actual_row.begin(), actual_row.end(), expected_row.begin())) {
        throw std::runtime_error("MLA int4 cached row differs from CPU encoder");
    }
    std::vector<float> expect_ctx(h * d);
    for (std::size_t head = 0; head < h; ++head) {
        std::vector<double> score(tokens);
        for (std::size_t t = 0; t < tokens; ++t) {
            double dot = 0;
            for (std::size_t j = 0; j < w; ++j) {
                const float x = j < d ? q_abs_cpu[head * d + j] : q_rot_cpu[head * rope + j - d];
                dot += static_cast<double>(x) * decoded[t * w + j];
            }
            score[t] = dot / std::sqrt(static_cast<double>(ling::mla_nope + rope));
        }
        const auto max = *std::max_element(score.begin(), score.end());
        double sum = 0;
        for (auto& x : score) {
            x = std::exp(x - max);
            sum += x;
        }
        for (std::size_t j = 0; j < d; ++j) {
            double x = 0;
            for (std::size_t t = 0; t < tokens; ++t) x += score[t] * decoded[t * w + j];
            expect_ctx[head * d + j] = static_cast<float>(x / sum);
        }
    }
    compare("MLA optional int4 storage vs CPU on decoded cache", ctx.read(), expect_ctx, 1e-5);
}

void mla_long_context(sycl::queue& queue) {
    constexpr auto tokens = ling::context_limit, w = ling::mla_cache_width, words = ling::mla_i4_words;
    constexpr auto qsize = ling::heads * (ling::mla_nope + ling::mla_rope);
    std::vector<float> row(w, 0.0f), decoded(w);
    std::fill_n(row.begin(), ling::mla_latent, 0.25f);
    auto host = pack_cache(row, decoded);
    Device<std::uint32_t> init(queue, host), cache(queue, tokens * words);
    const auto* src = init.get();
    auto* dst = cache.get();
    auto fill = queue.parallel_for(sycl::range<1>(tokens * words), [=](sycl::id<1> i) {
        dst[i] = src[i[0] % words];
    });
    Device<float> q(queue, qsize), q_abs(queue, ling::heads * ling::mla_latent),
        q_rot(queue, ling::heads * ling::mla_rope), input(queue, row), ready(queue, w),
        norm(queue, std::vector<float>(ling::mla_latent, std::sqrt(0.25f * 0.25f + ling::rms_eps))),
        scratch(queue, ling::mla_scratch_floats(tokens)), result(queue, ling::heads * ling::mla_latent);
    auto final = ling::mla_append_i4(queue, tokens - 1, q.get(), input.get(), norm.get(), cache.get(),
                                      ready.get(), q_rot.get(), {fill, q.zero()});
    ling::mla_context_i4(queue, tokens, q_abs.get(), q_rot.get(), cache.get(), scratch.get(), result.get(),
                         {final, q_abs.zero()}).wait_and_throw();
    compare("MLA int4 cache at 524288 tokens", result.read(),
            std::vector<float>(ling::heads * ling::mla_latent, 0.25f), 1e-5);
    constexpr auto total = 7 * tokens * words * sizeof(std::uint32_t);
    static_assert(total < 1200000000);
    std::cout << "Seven-layer int4 cache payload: " << total << " bytes\n";
}

void moe(Fixture& ref, sycl::queue& queue) {
    constexpr std::size_t w = 96, inter = 65;
    const auto x = ref.read(w);
    const std::vector<xmx::Activation> act(x.begin(), x.end());
    Device<float> in(queue, x);
    Device<xmx::Activation> in_bf(queue, act);
    Device router(ref, queue, ling::expert_count * w), bias(ref, queue, ling::expert_count);
    Device<float> logits(queue, ling::expert_count);
    Device<ling::Selection> picks(queue, 1);
    auto project = ling::router_logits(queue, 1, w, in.get(), router.get(), logits.get());
    ling::select_experts(queue, 1, logits.get(), bias.get(), picks.get(), {project}).wait_and_throw();
    compare("Layer 38 fp32 router logits", logits.read(), ref.read(ling::expert_count), 1e-6);
    const auto actual = picks.read().front();
    const auto expected = ref.read(ling::routes);
    for (std::size_t i = 0; i < ling::routes; ++i) {
        if (actual.id[i] != expected[i]) {
            throw std::runtime_error("Layer 38 selected a different routed expert");
        }
    }
    compare("Layer 38 routed weights (Top-8 IDs matched)", actual.weight, ref.read(ling::routes), 1e-6);

    struct Resident {
        xmx::Bits bits;
        Device<std::uint32_t> gate, up, down;
        Resident(Fixture& f, sycl::queue& q, xmx::Bits b) : bits(b),
            gate(q, xmx::pack_weights(f.read(w * inter), inter, w, b).words),
            up(q, xmx::pack_weights(f.read(w * inter), inter, w, b).words),
            down(q, xmx::pack_weights(f.read(w * inter), w, inter, b).words) {}
        ling::Expert view() const { return {{bits, gate.get()}, {bits, up.get()}, {bits, down.get()}}; }
    };
    std::vector<std::unique_ptr<Resident>> experts;
    for (std::size_t j = 0; j <= ling::routes; ++j) {
        experts.push_back(std::make_unique<Resident>(ref, queue, j < ling::routes ? xmx::Bits::i4 : xmx::Bits::i8));
    }
    constexpr std::size_t slots = ling::routes + 1;
    Device<float> g(queue, slots * inter), u(queue, slots * inter), y(queue, slots * w), out(queue, w);
    Device<xmx::Activation> inner(queue, slots * inter);
    for (const auto mode : {ling::SwiGluLimit::checkpoint, ling::SwiGluLimit::product}) {
        std::array<ling::ExpertJob, slots> jobs{};
        for (std::size_t j = 0; j < jobs.size(); ++j) {
            const auto limit = j < ling::routes ? ling::routed_limit(38) : ling::shared_limit(38, mode);
            jobs[j] = {experts[j]->view(), in_bf.get(),
                {g.get() + j * inter, u.get() + j * inter, inner.get() + j * inter}, y.get() + j * w, limit};
        }
        auto ready = ling::expert_ffn_batch(queue, jobs, 1, w, inter, mode);
        ling::combine_experts(queue, 1, w, picks.get(), y.get(), y.get() + ling::routes * w, out.get(), {ready})
            .wait_and_throw();
        compare(mode == ling::SwiGluLimit::checkpoint ? "Layer 38 MoE (checkpoint clamp)" :
            "Layer 38 MoE (product clamp)", out.read(), ref.read(w), 2e-5);
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: maya-ling-parity-test FIXTURE | --long-context\n";
        return 2;
    }
    try {
        sycl::queue queue(sycl::gpu_selector_v, [](sycl::exception_list errors) {
            for (const auto& error : errors) {
                std::rethrow_exception(error);
            }
        });
        if (queue.get_backend() != sycl::backend::ext_oneapi_level_zero) {
            throw std::runtime_error("Ling parity requires a Level Zero GPU");
        }
        std::cout << queue.get_device().get_info<sycl::info::device::name>() << std::endl;
        if (std::string_view(argv[1]) == "--long-context") {
            mla_long_context(queue);
            return 0;
        }
        Fixture ref(argv[1]);
        kda(ref, queue);
        mla(ref, queue);
        moe(ref, queue);
        ref.expect_eof();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
