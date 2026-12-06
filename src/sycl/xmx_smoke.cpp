#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/sycl.hpp>

#include <array>
#include <cstdint>
#include <iostream>

namespace mx = sycl::ext::oneapi::experimental::matrix;

namespace {
constexpr int m = 8;
constexpr int n = 16;
constexpr int k = 32;
constexpr int subgroup_width = 16;
constexpr int vnni = 4; // Interleave four K rows per column in packed B.

int smoke(sycl::queue& queue) {
    std::array<std::int8_t, m * k> a{};
    std::array<std::int8_t, k * n> b{};
    std::array<std::int8_t, k * n> b_packed{};
    std::array<std::int32_t, m * n> result{};
    for (int i = 0; i < m * k; ++i) {
        a[i] = static_cast<std::int8_t>((i * 7) % 23 - 11);
    }
    for (int p = 0; p < k; ++p) {
        for (int j = 0; j < n; ++j) {
            const auto value = static_cast<std::int8_t>((p * 5 + j * 3 + p * j) % 29 - 14);
            b[p * n + j] = value;
            b_packed[(p / vnni) * n * vnni + j * vnni + p % vnni] = value;
        }
    }

    {
        sycl::buffer a_buffer(a.data(), sycl::range<1>(a.size()));
        sycl::buffer b_buffer(b_packed.data(), sycl::range<1>(b_packed.size()));
        sycl::buffer result_buffer(result.data(), sycl::range<1>(result.size()));
        queue.submit([&](sycl::handler& handler) {
            sycl::accessor lhs(a_buffer, handler, sycl::read_only);
            sycl::accessor rhs(b_buffer, handler, sycl::read_only);
            sycl::accessor out(result_buffer, handler, sycl::write_only, sycl::no_init);
            handler.parallel_for(sycl::nd_range<1>(subgroup_width, subgroup_width),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(subgroup_width)]] {
                    const sycl::sub_group sg = item.get_sub_group();
                    using group = sycl::sub_group;
                    mx::joint_matrix<group, std::int8_t, mx::use::a, m, k, mx::layout::row_major> x;
                    mx::joint_matrix<group, std::int8_t, mx::use::b, k, n, mx::layout::ext_intel_packed> y;
                    mx::joint_matrix<group, std::int32_t, mx::use::accumulator, m, n> acc;
                    mx::joint_matrix_load(sg, x, lhs.get_multi_ptr<sycl::access::decorated::no>(), k);
                    mx::joint_matrix_load(sg, y, rhs.get_multi_ptr<sycl::access::decorated::no>(), n * vnni);
                    mx::joint_matrix_fill(sg, acc, 0);
                    mx::joint_matrix_mad(sg, acc, x, y, acc);
                    mx::joint_matrix_store(sg, acc, out.get_multi_ptr<sycl::access::decorated::no>(),
                                           n, mx::layout::row_major);
                });
        }).wait_and_throw();
    }

    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            std::int32_t expected = 0;
            for (int p = 0; p < k; ++p) {
                expected += a[i * k + p] * b[p * n + j];
            }
            if (result[i * n + j] != expected) {
                std::cerr << "XMX mismatch at (" << i << ", " << j << "): got "
                          << result[i * n + j] << ", expected " << expected << '\n';
                return 1;
            }
        }
    }
    std::cout << "PASS: Level Zero joint_matrix int8 x int8 -> int32, "
              << m << "x" << n << "x" << k << " (" << m * n << " exact matches)\n";
    return 0;
}
} // namespace

int main() {
    try {
        sycl::queue queue(sycl::gpu_selector_v);
        if (queue.get_backend() != sycl::backend::ext_oneapi_level_zero) {
            std::cerr << "A Level Zero GPU is required (set ONEAPI_DEVICE_SELECTOR=level_zero:gpu)\n";
            return 1;
        }
        std::cout << "GPU: " << queue.get_device().get_info<sycl::info::device::name>() << std::endl;
        return smoke(queue);
    } catch (const sycl::exception& error) {
        std::cerr << "SYCL/XMX smoke test failed: " << error.what() << '\n';
        return 1;
    }
}
