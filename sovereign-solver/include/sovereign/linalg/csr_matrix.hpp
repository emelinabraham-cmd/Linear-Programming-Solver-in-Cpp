#pragma once

#include <cstddef>
#include <vector>

#include "sovereign/linalg/triplet.hpp"

namespace sovereign::linalg {

// Compressed Sparse Row matrix.
//
// Stores only the non-zero entries of a matrix using the three standard CSR
// arrays:
//   - values_:         non-zero values, ordered by (row, column)
//   - column_indices_: column index of each value
//   - row_offsets_:    size rows + 1; row_offsets_[r] is the index into
//                      values_/column_indices_ where row r begins
//
// Construction accepts a vector of Triplets. Duplicate (row, column) entries
// are accumulated (summed) deterministically. Entries whose final value is
// exactly zero are dropped, so they are not counted as non-zeros.
class CSRMatrix {
public:
    // Constructs an empty 0x0 matrix.
    CSRMatrix();

    // Constructs an rows x cols matrix from the given triplets.
    // Throws std::out_of_range if any triplet references a row or column
    // outside [0, rows) or [0, cols).
    CSRMatrix(std::size_t rows, std::size_t cols, std::vector<Triplet> triplets);

    std::size_t rows() const noexcept;
    std::size_t cols() const noexcept;
    std::size_t nonzeros() const noexcept;

    const std::vector<double>& values() const noexcept;
    const std::vector<std::size_t>& columnIndices() const noexcept;
    const std::vector<std::size_t>& rowOffsets() const noexcept;

    // Returns the coefficient at (row, column), or 0.0 if no entry is stored.
    // Throws std::out_of_range if row >= rows() or column >= cols().
    double coefficient(std::size_t row, std::size_t column) const;

    // Computes y = A * x using the CSR arrays directly. The returned vector has
    // size rows(). Throws std::invalid_argument if x.size() != cols().
    std::vector<double> multiply(const std::vector<double>& x) const;

    // Computes y = A^T * x using the CSR arrays directly. The returned vector
    // has size cols(). Throws std::invalid_argument if x.size() != rows().
    std::vector<double> transposeMultiply(const std::vector<double>& x) const;

private:
    std::size_t rows_;
    std::size_t cols_;
    std::vector<double> values_;
    std::vector<std::size_t> column_indices_;
    std::vector<std::size_t> row_offsets_;
};

} // namespace sovereign::linalg
