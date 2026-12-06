#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace maya::ling {

// Implicit row IDs and four-bit slots keep eight maps below Xe's kernel
// argument budget even for a 256-token chunk.
template<std::size_t Rows>
struct PackedRouteMap {
    static_assert(Rows > 0 && Rows <= 4096);
    std::array<std::uint32_t, (Rows + 31) / 32> present{};
    std::array<std::uint8_t, (Rows + 1) / 2> slots{};
    std::uint32_t expert{};
    std::uint16_t count{};

    bool add(std::size_t row, std::size_t slot) {
        if (row >= Rows || slot >= 16) return false;
        const auto bit = std::uint32_t{1} << (row % 32);
        auto& word = present[row / 32];
        if (word & bit) return false;
        word |= bit;
        slots[row / 2] |= static_cast<std::uint8_t>(slot << ((row % 2) * 4));
        ++count;
        return true;
    }

    std::size_t slot_at(std::size_t row) const {
        return (slots[row / 2] >> ((row % 2) * 4)) & 15;
    }

    template<class Visitor>
    void visit(std::size_t rows, Visitor visitor) const {
        std::size_t index = 0;
        for (std::size_t w = 0; w < (rows + 31) / 32; ++w) {
            auto remaining = present[w];
            while (remaining) {
                const auto row = w * 32 + std::countr_zero(remaining);
                if (row < rows) visitor(index++, row, slot_at(row));
                remaining &= remaining - 1;
            }
        }
    }
};

} // namespace maya::ling
