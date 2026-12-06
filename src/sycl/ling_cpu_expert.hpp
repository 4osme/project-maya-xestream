#pragma once

#include "ling_ops.hpp"
#include <memory>

namespace maya::ling {
class CpuExpert {
public:
    CpuExpert();
    ~CpuExpert();
    void run(Expert weights, std::size_t rows, const xmx::Activation* input,
             float* output, float limit, SwiGluLimit mode);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
