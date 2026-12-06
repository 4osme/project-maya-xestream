#include "ling_engine.hpp"
#include "ling_pack.hpp"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace ling = maya::ling;
namespace xmx = maya::xmx;

namespace {
constexpr std::size_t rows = 4;

template <class T>
auto allocate(sycl::queue& queue, std::size_t count) {
    const auto free = [&queue](T* ptr) {
        queue.wait();
        sycl::free(ptr, queue);
    };
    auto ptr = std::unique_ptr<T, decltype(free)>(sycl::malloc_device<T>(count, queue), free);
    if (!ptr) throw std::bad_alloc();
    return ptr;
}

std::size_t number(std::string_view text) {
    std::size_t value{};
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size()) {
        throw std::invalid_argument("expected expert selector LAYER:EXPERT");
    }
    return value;
}

void check(sycl::queue& queue, const ling::Pack& pack, const std::string& name,
           std::size_t n, std::size_t k) {
    const auto& t = pack.tensor(name, n, k);
    if (t.bits != 2 || n % xmx::tile_n || k % xmx::group_k) {
        throw std::runtime_error("expected a native Ling int2 expert projection: " + name);
    }
    const auto* words = static_cast<const std::uint32_t*>(pack.data(t));
    constexpr auto per_word = 16;
    constexpr auto block_words = xmx::tile_n * (1 + xmx::group_k / per_word);
    const auto groups = k / xmx::group_k;
    for (std::size_t base = 0; base < t.bytes / sizeof(*words); base += block_words) {
        for (std::size_t col = 0; col < xmx::tile_n; ++col) {
            const float scale = std::bit_cast<float>(words[base + col]);
            if (!std::isfinite(scale) || scale < 0) throw std::runtime_error("invalid packed scale: " + name);
        }
    }

    std::vector<xmx::Activation> input(rows * k);
    for (std::size_t j = 0; j < input.size(); ++j) {
        const auto v = j % xmx::group_k == 0 ? 127 :
            static_cast<int>((j * 71 + j / 127 * 81 + j / 17 * 13) % 255) - 127;
        const auto magnitude = 1u << ((j / k + j % k / xmx::group_k) % 5);
        input[j] = xmx::Activation(static_cast<float>(v) / 128 * static_cast<float>(magnitude));
    }
    auto a = allocate<xmx::Activation>(queue, input.size());
    auto w = allocate<std::uint32_t>(queue, t.bytes / sizeof(*words));
    auto c = allocate<float>(queue, rows * n);
    auto qa = allocate<std::int8_t>(queue, rows * groups * xmx::group_k);
    auto scales = allocate<float>(queue, rows * groups);
    xmx::IntegerScratch scratch{qa.get(), scales.get(), rows * groups};
    const auto aw = queue.memcpy(a.get(), input.data(), input.size() * sizeof(input[0]));
    const auto ww = queue.memcpy(w.get(), words, t.bytes);
    auto evaluate = [&](xmx::Dot mode) {
        auto done = xmx::multiply(queue, xmx::Bits::i2, rows, n, k, a.get(), w.get(), c.get(), {aw, ww},
                                  mode, &scratch);
        std::vector<float> out(rows * n);
        queue.memcpy(out.data(), c.get(), out.size() * sizeof(float), done).wait_and_throw();
        return out;
    };
    const auto widened = evaluate(xmx::Dot::integer);
    const auto native = evaluate(xmx::Dot::subbyte);
    double gpu_error = 0, cpu_error = 0;
    for (std::size_t r = 0; r < rows; ++r) {
        std::vector<float> as(groups);
        std::vector<int> quant(k);
        for (std::size_t g = 0; g < groups; ++g) {
            const auto* src = input.data() + r * k + g * xmx::group_k;
            float peak = 0;
            for (std::size_t h = 0; h < xmx::group_k; ++h) peak = std::max(peak, std::abs(float(src[h])));
            as[g] = peak / 127.0f;
            for (std::size_t h = 0; h < xmx::group_k; ++h) {
                quant[g * xmx::group_k + h] = peak > 0
                    ? static_cast<int>(std::nearbyint(float(src[h]) / peak * 127.0f)) : 0;
            }
        }
        for (std::size_t j = 0; j < n; ++j) {
            double expected = 0, magnitude = 0;
            for (std::size_t g = 0; g < groups; ++g) {
                const auto* block = words + (j / xmx::tile_n * groups + g) * block_words;
                const auto col = j % xmx::tile_n;
                const auto scale = std::bit_cast<float>(block[col]);
                std::int32_t dot = 0;
                for (std::size_t h = 0; h < xmx::group_k; ++h) {
                    const auto word = block[xmx::tile_n + h / per_word * xmx::tile_n + col];
                    const auto code = static_cast<int>((word >> ((h % per_word) * 2)) & 3);
                    dot += quant[g * xmx::group_k + h] * ((code ^ 2) - 2);
                }
                const double value = dot * static_cast<double>(as[g]) * scale;
                expected += value;
                magnitude += std::abs(value);
            }
            const auto v = native[r * n + j], ref = widened[r * n + j];
            const auto tolerance = 1e-5 + 2e-6 * magnitude;
            if (!std::isfinite(v) || !std::isfinite(ref) || std::abs(v - expected) > tolerance ||
                std::abs(ref - expected) > tolerance) {
                throw std::runtime_error("native or widened s2 dot differs from CPU reference: " + name);
            }
            gpu_error = std::max(gpu_error, std::abs(static_cast<double>(v) - ref));
            cpu_error = std::max(cpu_error, std::abs(v - expected));
        }
    }
    std::cout << "PASS " << name << " (" << rows << 'x' << n << 'x' << k
              << ") native vs widened max_abs=" << gpu_error << ", CPU max_abs=" << cpu_error << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3) throw std::invalid_argument("Usage: maya-ling-packed-probe PACK LAYER:EXPERT [...]");
        const ling::Pack pack(argv[1]);
        const auto devices = ling::arc_devices();
        if (devices.empty()) throw std::runtime_error("no Intel Arc GPU visible");
        sycl::queue queue(devices.front());
        std::cout << queue.get_device().get_info<sycl::info::device::name>() << std::endl;
        for (int i = 2; i < argc; ++i) {
            const std::string_view id(argv[i]);
            const auto colon = id.find(':');
            if (colon == std::string_view::npos) throw std::invalid_argument("expected LAYER:EXPERT");
            const auto l = number(id.substr(0, colon)), e = number(id.substr(colon + 1));
            if (l < 2 || l >= ling::layers || e >= ling::expert_count) throw std::invalid_argument("expert out of range");
            const auto prefix = "l." + std::to_string(l) + ".e." + std::to_string(e) + ".";
            check(queue, pack, prefix + "g", ling::expert_intermediate, ling::hidden);
            check(queue, pack, prefix + "u", ling::expert_intermediate, ling::hidden);
            check(queue, pack, prefix + "d", ling::hidden, ling::expert_intermediate);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
