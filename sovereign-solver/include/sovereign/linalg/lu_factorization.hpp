#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace sovereign::linalg {

// Thrown when a matrix cannot be factorized (non-square or singular).
class LUFactorizationError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Dense LU factorization with partial pivoting.
//
// For a square matrix A, computes
//
//     P A = L U
//
// where L is unit lower triangular, U is upper triangular, and P is a
// permutation encoded by a row permutation vector.
//
// This class only factors A into (P, L, U). It does NOT solve linear systems:
// forward and back substitution are left for a later step.
class LUFactorization {
public:
    using Matrix = std::vector<std::vector<double>>;

    // Factors A. Throws LUFactorizationError if A is non-square or singular.
    //
    // pivot_tolerance is the absolute threshold for treating a pivot as zero.
    // When 0.0 (the default), a scale-aware tolerance is used:
    //     epsilon * n * max_abs_entry
    // where epsilon is machine epsilon and max_abs_entry is the largest
    // absolute value in A (0 when A is all zeros).
    LUFactorization(const Matrix& A, double pivot_tolerance = 0.0);

    std::size_t dimension() const noexcept;
    bool successful() const noexcept;

    const Matrix& L() const noexcept;
    const Matrix& U() const noexcept;

    // Row permutation vector. perm[i] is the original row of A that occupies
    // position i in P*A = L*U.
    const std::vector<std::size_t>& permutation() const noexcept;

    // The tolerance actually used for the pivot test.
    double tolerance() const noexcept;

    // Solves Ax = b for x by applying the stored permutation, then forward
    // substitution (Ly = Pb) and back substitution (Ux = y).
    //
    // Throws std::invalid_argument if b.size() != dimension().
    // Throws LUFactorizationError if the factorization failed or an upper
    // diagonal entry is effectively zero.
    std::vector<double> solve(const std::vector<double>& b) const;

    // Solves the unit lower-triangular system Ly = b via forward substitution.
    // Throws std::invalid_argument if b.size() != dimension().
    std::vector<double> forwardSubstitute(const std::vector<double>& b) const;

    // Solves the upper-triangular system Ux = y via back substitution.
    // Throws std::invalid_argument if y.size() != dimension().
    // Throws LUFactorizationError if an upper diagonal entry is effectively
    // zero.
    std::vector<double> backSubstitute(const std::vector<double>& y) const;

private:
    std::size_t dimension_;
    Matrix L_;
    Matrix U_;
    std::vector<std::size_t> permutation_;
    double tolerance_;
};

} // namespace sovereign::linalg
