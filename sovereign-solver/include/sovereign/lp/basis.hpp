#pragma once

#include <cstddef>
#include <vector>

namespace sovereign::lp {

// Structural representation of a linear-programming basis.
//
// For a constraint matrix A with m rows (constraints) and n columns
// (variables), a basis selects m columns whose indices identify the basic
// variables. The remaining columns are non-basic.
//
// This class only tracks *which* columns are basic and exposes the
// corresponding square basis matrix
//
//     B = A[:, basic_indices]
//
// so that a later solver layer can factorize and solve with it. It performs no
// numerical factorization, no singularity test, and no simplex decisions.
class Basis {
public:
    using Matrix = std::vector<std::vector<double>>;

    // Constructs a basis from a dense, row-major constraint matrix A and the
    // indices of the basic columns.
    //
    // Throws std::invalid_argument if:
    //   - A has zero rows or zero columns,
    //   - A is not rectangular,
    //   - basic_indices.size() does not equal the number of rows of A,
    //   - any basic index is >= the number of columns of A,
    //   - a basic index appears more than once.
    //
    // A is copied; the caller's matrix is never modified.
    Basis(const Matrix& A, const std::vector<std::size_t>& basic_indices);

    std::size_t rowCount() const noexcept;
    std::size_t columnCount() const noexcept;
    std::size_t basisSize() const noexcept;

    // Basic column indices in the same deterministic order used to form B.
    const std::vector<std::size_t>& basicIndices() const noexcept;

    // Throws std::out_of_range if column is outside the valid column range.
    bool isBasic(std::size_t column) const;
    bool isNonBasic(std::size_t column) const;

    // Returns the position of a basic column within B (0-based).
    // Throws std::out_of_range if column is outside the valid column range or
    // is not a basic column.
    std::size_t basicPosition(std::size_t column) const;

    // Extracts B = A[:, basic_indices] preserving the order of basicIndices().
    Matrix basisMatrix() const;

    // Replaces the basic variable currently at `position` (0-based) with
    // `entering_column`, leaving the other basic variables untouched.
    //
    // Throws std::out_of_range if position >= basisSize() or
    // entering_column >= columnCount().
    // Throws std::invalid_argument if entering_column is already basic.
    void replaceBasicVariable(std::size_t position, std::size_t entering_column);

private:
    static constexpr std::size_t not_basic_ = static_cast<std::size_t>(-1);

    std::size_t rows_;
    std::size_t cols_;
    Matrix A_;
    std::vector<std::size_t> basic_indices_;
    std::vector<std::size_t> basic_position_;
};

} // namespace sovereign::lp
