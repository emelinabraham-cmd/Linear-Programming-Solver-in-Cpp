#pragma once

#include <cstddef>
#include <vector>

#include "sovereign/linalg/lu_factorization.hpp"
#include "sovereign/lp/basis.hpp"

namespace sovereign::lp {

// Numerically solves systems involving a simplex basis B.
//
// On construction this class snapshots the basis matrix
//
//     B = basis.basisMatrix()
//
// and factorizes it once with sovereign::linalg::LUFactorization. It then
// solves
//
//     B x = b
//
// for any right-hand side b of matching dimension.
//
// The snapshot is taken at construction time. If the underlying Basis is later
// mutated (for example via replaceBasicVariable), this object does NOT update
// its factorization; a new BasisSolver must be constructed for the new basis.
// Basis updates and LU updates are intentionally not implemented here.
class BasisSolver {
public:
    // Snapshots B = basis.basisMatrix() and factorizes it.
    // Throws sovereign::linalg::LUFactorizationError if B is singular (or
    // non-square, though Basis guarantees B is square).
    explicit BasisSolver(const Basis& basis);

    // Dimension of the square basis matrix B.
    std::size_t dimension() const noexcept;

    // Solves B x = b using the stored LU factorization.
    // Throws std::invalid_argument if b.size() != dimension().
    std::vector<double> solve(const std::vector<double>& b) const;

private:
    sovereign::linalg::LUFactorization lu_;
    std::size_t dimension_;
};

} // namespace sovereign::lp
