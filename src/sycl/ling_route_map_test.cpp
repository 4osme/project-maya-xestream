#include "ling_route_map.hpp"

#include <iostream>

int main() {
    maya::ling::PackedRouteMap<256> map;
    static_assert(sizeof(map) * 8 <= 1536);
    for (std::size_t row = 256; row--;) {
        if (!map.add(row, row % 8)) return 1;
    }
    if (map.count != 256 || map.add(255, 1) || map.add(256, 0) || map.add(0, 16)) return 1;
    std::size_t seen = 0;
    bool ok = true;
    map.visit(256, [&](std::size_t index, std::size_t row, std::size_t slot) {
        ok &= index == seen && row == seen && slot == seen % 8;
        ++seen;
    });
    if (!ok || seen != 256) return 1;
    maya::ling::PackedRouteMap<256> sparse;
    for (auto row : {255u, 3u, 129u, 64u, 63u, 32u, 31u}) {
        if (!sparse.add(row, row % 8)) return 1;
    }
    constexpr std::array<std::size_t, 5> expected{3, 31, 32, 63, 64};
    seen = 0;
    sparse.visit(65, [&](std::size_t index, std::size_t row, std::size_t slot) {
        if (seen >= expected.size() || index != seen || row != expected[seen++] || slot != row % 8) ok = false;
    });
    if (!ok || seen != expected.size()) return 1;
    maya::ling::PackedRouteMap<1024> wide;
    for (std::size_t row = 1024; row--;) {
        if (!wide.add(row, row % 16)) return 1;
    }
    if (wide.count != 1024 || wide.add(1023, 1) || wide.add(1024, 0) || wide.add(0, 16)) return 1;
    seen = 0;
    wide.visit(1024, [&](std::size_t index, std::size_t row, std::size_t slot) {
        ok &= index == seen && row == seen && slot == seen % 16;
        ++seen;
    });
    if (!ok || seen != 1024) return 1;
    seen = 0;
    wide.visit(513, [&](std::size_t index, std::size_t row, std::size_t slot) {
        ok &= index == seen && row == seen && slot == seen % 16;
        ++seen;
    });
    if (!ok || seen != 513) return 1;
    maya::ling::PackedRouteMap<2048> widest;
    for (std::size_t row = 2048; row--;) {
        if (!widest.add(row, row % 16)) return 1;
    }
    if (widest.count != 2048 || widest.add(2047, 1) || widest.add(2048, 0)) return 1;
    seen = 0;
    widest.visit(1025, [&](std::size_t index, std::size_t row, std::size_t slot) {
        ok &= index == seen && row == seen && slot == seen % 16;
        ++seen;
    });
    if (!ok || seen != 1025) return 1;
    std::cout << "PASS 256 routes in ascending row order, sparse tails and duplicates; "
              << sizeof(map) * 8 << " bytes for eight maps\n";
    std::cout << "PASS 1024 routes, full count, 16 slots, boundary and 513-row tail; "
              << sizeof(wide) * 8 << " bytes for eight device maps\n";
    std::cout << "PASS 2048 routes, full count, boundary and 1025-row tail; "
              << sizeof(widest) * 8 << " bytes for eight device maps\n";
}
