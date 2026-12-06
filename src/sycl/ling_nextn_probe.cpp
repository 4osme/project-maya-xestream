#include "ling_engine.hpp"
#include "ling_pack.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace ling = maya::ling;
namespace xmx = maya::xmx;

namespace {
template <class T>
auto allocate(sycl::queue& queue, std::size_t count) {
    const auto release = [&queue](T* ptr) {
        queue.wait();
        sycl::free(ptr, queue);
    };
    auto buffer = std::unique_ptr<T, decltype(release)>(sycl::malloc_device<T>(count, queue), release);
    if (!buffer) throw std::bad_alloc();
    return buffer;
}

void check(sycl::queue& queue, const ling::Pack& pack, std::string_view name,
           std::size_t n, std::size_t k, std::size_t batches = 1, std::size_t batch = 0) {
    constexpr std::size_t rows = 3;
    const auto& tensor = pack.tensor(name, n, k, batches);
    const auto words = xmx::bf16_word_count(n, k);
    const auto* packed = static_cast<const std::uint32_t*>(pack.data(tensor)) + batch * words;
    std::vector<xmx::Activation> input(rows * k);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = xmx::Activation(float(int((i * 31 + i / 67 * 11) % 127) - 63) / 64);
    }
    auto a = allocate<xmx::Activation>(queue, input.size());
    auto w = allocate<std::uint32_t>(queue, words);
    auto c = allocate<float>(queue, rows * n);
    const auto uploaded_a = queue.memcpy(a.get(), input.data(), input.size() * sizeof(input[0]));
    const auto uploaded_w = queue.memcpy(w.get(), packed, words * sizeof(*packed));
    const auto done = xmx::multiply_bf16(queue, rows, n, k, a.get(), w.get(), c.get(), {uploaded_a, uploaded_w});
    std::vector<float> result(rows * n);
    queue.memcpy(result.data(), c.get(), result.size() * sizeof(result[0]), done).wait_and_throw();

    const auto groups = (k + xmx::group_k - 1) / xmx::group_k;
    double error = 0;
    for (std::size_t j = 0; j < n; ++j) {
        std::array<double, rows> expected{}, magnitude{};
        for (std::size_t h = 0; h < k; ++h) {
            const auto tile = j / xmx::tile_n * groups + h / xmx::group_k;
            const auto word = (tile * (xmx::group_k / 2) + h % xmx::group_k / 2) * xmx::tile_n + j % xmx::tile_n;
            const auto bits = (packed[word] >> ((h % 2) * 16)) & 0xffffu;
            const auto weight = std::bit_cast<float>(bits << 16);
            if (!std::isfinite(weight)) throw std::runtime_error("non-finite BF16 in " + std::string(name));
            for (std::size_t r = 0; r < rows; ++r) {
                const double product = double(weight) * float(input[r * k + h]);
                expected[r] += product;
                magnitude[r] += std::abs(product);
            }
        }
        for (std::size_t r = 0; r < rows; ++r) {
            const auto value = result[r * n + j];
            const auto delta = std::abs(double(value) - expected[r]);
            if (!std::isfinite(value) || delta > 1e-5 + 2e-6 * magnitude[r]) {
                throw std::runtime_error("BF16 XMX/CPU mismatch for " + std::string(name));
            }
            error = std::max(error, delta);
        }
    }
    std::cout << "PASS " << name << " batch " << batch << " BF16 XMX vs CPU max_abs=" << error << '\n';
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::invalid_argument("Usage: maya-ling-nextn-probe SIDECAR");
        const ling::Pack pack(argv[1], ling::Pack::Kind::nextn);
        std::cout << "PASS NextN schema\n";
        const auto devices = ling::arc_devices();
        if (devices.empty()) throw std::runtime_error("no Intel Arc GPU visible");
        sycl::queue queue(devices.front());
        std::cout << devices.front().get_info<sycl::info::device::name>() << '\n';
        check(queue, pack, "eh", ling::hidden, 2 * ling::hidden);
        check(queue, pack, "attn.wk", ling::mla_latent, ling::mla_nope, ling::heads, ling::heads - 1);
        check(queue, pack, "attn.wv", ling::mla_value, ling::mla_latent, ling::heads, ling::heads - 1);
        check(queue, pack, "e.0.g", ling::expert_intermediate, ling::hidden);
        check(queue, pack, "e.511.d", ling::hidden, ling::expert_intermediate);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
