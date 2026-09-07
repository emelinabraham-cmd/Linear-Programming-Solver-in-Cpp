#pragma once

#include <cstddef>
#include <vector>

#include "sovereign/linalg/triplet.hpp"

namespace sovereign::linalg {

// Compressed Sparse Column matrix.
//
// Stores only the non-zero entries of a matrix using the three standard CSC
// arrays:
//   - values_:         non-zero values, ordered by (column, row)
//   - row_indices_:    row index of each value
//   - column_offsets_: size cols + 1; column_offsets_[c] is the index into
//                      values_/row_indices_ where column c begins
//
// Construction accepts a vector of Triplets. Duplicate (row, column) entries
// are accumulated (summed) deterministically. Entries whose final value is
// exactly zero are dropped, so they are not counted as non-zeros.
class CSCMatrix {
public:
    // Constructs an empty 0x0 matrix.
    CSCMatrix();

    // Constructs an rows x cols matrix from the given triplets.
    // Throws std::out_of_range if any triplet references a row or column
    // outside [0, rows) or [0, cols).
    CSCMatrix(std::size_t rows, std::size_t cols, std::vector<Triplet> triplets);

    std::size_t rows() const noexcept;
    std::size_t cols() const noexcept;
    std::size_t nonzeros() const noexcept;

    const std::vector<double>& values() const noexcept;
    const std::vector<std::size_t>& rowIndices() const noexcept;
    const std::vector<std::size_t>& columnOffsets() const noexcept;

    // Returns the coefficient at (row, column), or 0.0 if no entry is stored.
    // Throws std::out_of_range if row >= rows() or column >= cols().
    double coefficient(std::size_t row, std::size_t column) const;

    // Computes y = A * x using the CSC arrays directly. The returned vector has
    // size rows(). Throws std::invalid_argument if x.size() != cols().
    std::vector<double> multiply(const std::vector<double>& x) const;

    // Computes y = A^T * x using the CSC arrays directly. The returned vector
    // has size cols(). Throws std::invalid_argument if x.size() != rows().
    std::vector<double> transposeMultiply(const std::vector<double>& x) const;

private:
    std::size_t rows_;
    std::size_t cols_;
    std::vector<double> values_;
    std::vector<std::size_t> row_indices_;
    std::vector<std::size_t> column_offsets_;
};

} // namespace sovereign::linalg
