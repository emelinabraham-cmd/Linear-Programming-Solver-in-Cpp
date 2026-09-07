#include "sovereign/linalg/lu_factorization.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>

namespace sovereign::linalg {

LUFactorization::LUFactorization(const Matrix& A, double pivot_tolerance)
    : dimension_(0), L_(), U_(), permutation_(), tolerance_(0.0) {
    if (A.empty() || A[0].empty()) {
        throw LUFactorizationError(
            "LU factorization requires a non-empty matrix.");
    }

    const std::size_t n = A.size();
    for (const auto& row : A) {
        if (row.size() != n) {
            throw LUFactorizationError(
                "LU factorization requires a square matrix (got " +
                std::to_string(A.size()) + " rows with a row of size " +
                std::to_string(row.size()) + ").");
        }
    }

    // Scale-aware pivot tolerance.
    double max_abs = 0.0;
    for (const auto& row : A) {
        for (double v : row) {
            max_abs = std::max(max_abs, std::abs(v));
        }
    }

    const double eps = std::numeric_limits<double>::epsilon();
    tolerance_ = (pivot_tolerance > 0.0)
                     ? pivot_tolerance
                     : eps * static_cast<double>(n) * max_abs;

    // Working matrix: eliminated in place, ends up holding U in its upper
    // triangle and the multiplier structure in its lower triangle.
    Matrix work = A;

    L_ = Matrix(n, std::vector<double>(n, 0.0));
    permutation_.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        permutation_[i] = i;
    }

    for (std::size_t k = 0; k < n; ++k) {
        // Partial pivoting: largest-magnitude entry in column k at or below
        // the diagonal.
        std::size_t pivot = k;
        double pivot_abs = std::abs(work[k][k]);
        for (std::size_t i = k + 1; i < n; ++i) {
            const double candidate = std::abs(work[i][k]);
            if (candidate > pivot_abs) {
                pivot_abs = candidate;
                pivot = i;
            }
        }

        if (pivot_abs <= tolerance_) {
            throw LUFactorizationError(
                "Matrix is singular: pivot at column " + std::to_string(k) +
                " has magnitude " + std::to_string(pivot_abs) +
                " <= tolerance " + std::to_string(tolerance_) + ".");
        }

        if (pivot != k) {
            std::swap(work[k], work[pivot]);
            std::swap(permutation_[k], permutation_[pivot]);
            std::swap(L_[k], L_[pivot]);
        }

        for (std::size_t i = k + 1; i < n; ++i) {
            const double factor = work[i][k] / work[k][k];
            L_[i][k] = factor;
            work[i][k] = 0.0;
            for (std::size_t j = k + 1; j < n; ++j) {
                work[i][j] -= factor * work[k][j];
            }
        }
    }

    // Build U from the upper triangle of the eliminated working matrix.
    U_ = Matrix(n, std::vector<double>(n, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i; j < n; ++j) {
            U_[i][j] = work[i][j];
        }
        L_[i][i] = 1.0;
    }

    dimension_ = n;
}

std::size_t LUFactorization::dimension() const noexcept { return dimension_; }

bool LUFactorization::successful() const noexcept { return dimension_ > 0; }

const LUFactorization::Matrix& LUFactorization::L() const noexcept { return L_; }

const LUFactorization::Matrix& LUFactorization::U() const noexcept { return U_; }

const std::vector<std::size_t>& LUFactorization::permutation() const noexcept {
    return permutation_;
}

double LUFactorization::tolerance() const noexcept { return tolerance_; }

std::vector<double> LUFactorization::solve(const std::vector<double>& b) const {
    if (b.size() != dimension_) {
        throw std::invalid_argument(
            "LU solve: right-hand side size " + std::to_string(b.size()) +
            " does not match matrix dimension " + std::to_string(dimension_) +
            ".");
    }

    // Apply the row permutation: Pb[i] = b[permutation_[i]].
    std::vector<double> pb(dimension_);
    for (std::size_t i = 0; i < dimension_; ++i) {
        pb[i] = b[permutation_[i]];
    }

    const std::vector<double> y = forwardSubstitute(pb);
    return backSubstitute(y);
}

std::vector<double> LUFactorization::forwardSubstitute(
    const std::vector<double>& b) const {
    if (b.size() != dimension_) {
        throw std::invalid_argument(
            "LU forward substitution: right-hand side size " +
            std::to_string(b.size()) + " does not match matrix dimension " +
            std::to_string(dimension_) + ".");
    }

    std::vector<double> y(dimension_, 0.0);
    for (std::size_t i = 0; i < dimension_; ++i) {
        double sum = b[i];
        for (std::size_t j = 0; j < i; ++j) {
            sum -= L_[i][j] * y[j];
        }
        // L is unit lower triangular, so L_[i][i] == 1.
        y[i] = sum;
    }
    return y;
}

std::vector<double> LUFactorization::backSubstitute(
    const std::vector<double>& y) const {
    if (y.size() != dimension_) {
        throw std::invalid_argument(
            "LU back substitution: right-hand side size " +
            std::to_string(y.size()) + " does not match matrix dimension " +
            std::to_string(dimension_) + ".");
    }

    std::vector<double> x(dimension_, 0.0);
    for (std::size_t i = dimension_; i-- > 0;) {
        const double diag = U_[i][i];
        if (std::abs(diag) <= tolerance_) {
            throw LUFactorizationError(
                "LU back substitution: zero diagonal in U at row " +
                std::to_string(i) + ".");
        }
        double sum = y[i];
        for (std::size_t j = i + 1; j < dimension_; ++j) {
            sum -= U_[i][j] * x[j];
        }
        x[i] = sum / diag;
    }
    return x;
}

} // namespace sovereign::linalg
