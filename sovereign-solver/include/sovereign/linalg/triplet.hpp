#pragma once

#include <cstddef>

namespace sovereign::linalg {

// A single sparse matrix entry before CSR or CSC assembly.
struct Triplet {
    std::size_t row;
    std::size_t column;
    double value;
};

} // namespace sovereign::linalg
