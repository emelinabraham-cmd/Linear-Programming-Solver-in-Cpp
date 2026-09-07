#include "sovereign/lp/basis_solver.hpp"

#include <stdexcept>
#include <string>

namespace sovereign::lp {

BasisSolver::BasisSolver(const Basis& basis)
    : lu_(basis.basisMatrix()), dimension_(basis.basisSize()) {}

std::size_t BasisSolver::dimension() const noexcept { return dimension_; }

std::vector<double> BasisSolver::solve(const std::vector<double>& b) const {
    if (b.size() != dimension_) {
        throw std::invalid_argument(
            "BasisSolver::solve: right-hand side size " +
            std::to_string(b.size()) + " does not match basis dimension " +
            std::to_string(dimension_) + ".");
    }
    return lu_.solve(b);
}

} // namespace sovereign::lp
