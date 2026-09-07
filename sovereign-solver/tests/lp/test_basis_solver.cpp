#include <cmath>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "sovereign/linalg/lu_factorization.hpp"
#include "sovereign/lp/basis.hpp"
#include "sovereign/lp/basis_solver.hpp"

namespace {

using Matrix = sovereign::lp::Basis::Matrix;

std::vector<double> matVec(const Matrix& M, const std::vector<double>& x) {
    std::vector<double> y(M.size(), 0.0);
    for (std::size_t r = 0; r < M.size(); ++r) {
        for (std::size_t c = 0; c < x.size(); ++c) {
            y[r] += M[r][c] * x[c];
        }
    }
    return y;
}

void expectNear(const std::vector<double>& actual,
                const std::vector<double>& expected,
                double tol = 1e-9) {
    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], tol);
    }
}

TEST(BasisSolverTest, ConstructFromSimpleNonsingularBasis) {
    const Matrix A = {{1.0, 2.0, 3.0},
                      {4.0, 5.0, 7.0}};
    const sovereign::lp::Basis basis(A, {0, 2});
    EXPECT_NO_THROW(sovereign::lp::BasisSolver solver(basis));
}

TEST(BasisSolverTest, SolveTwoByTwo) {
    const Matrix A = {{1.0, 3.0},
                      {4.0, 7.0}};
    const sovereign::lp::Basis basis(A, {0, 1});
    const sovereign::lp::BasisSolver solver(basis);

    const std::vector<double> x = solver.solve({5.0, 11.0});
    expectNear(x, {-0.4, 1.8});
    expectNear(matVec(A, x), {5.0, 11.0});
}

TEST(BasisSolverTest, SolveThreeByThree) {
    const Matrix A = {{2.0, 1.0, 0.0},
                      {1.0, 3.0, 1.0},
                      {0.0, 1.0, 2.0}};
    const sovereign::lp::Basis basis(A, {0, 1, 2});
    const sovereign::lp::BasisSolver solver(basis);

    const std::vector<double> b = {5.0, 9.0, 8.0};
    const std::vector<double> x = solver.solve(b);
    expectNear(matVec(A, x), b);
}

TEST(BasisSolverTest, RequiresRowPivoting) {
    // First pivot is 0, forcing a row swap.
    const Matrix A = {{0.0, 1.0},
                      {2.0, 3.0}};
    const sovereign::lp::Basis basis(A, {0, 1});
    const sovereign::lp::BasisSolver solver(basis);

    const std::vector<double> b = {1.0, 7.0};
    const std::vector<double> x = solver.solve(b);
    expectNear(x, {2.0, 1.0});
    expectNear(matVec(A, x), b);
}

TEST(BasisSolverTest, NegativeValues) {
    const Matrix A = {{-2.0, 1.0},
                      {1.0, -3.0}};
    const sovereign::lp::Basis basis(A, {0, 1});
    const sovereign::lp::BasisSolver solver(basis);

    const std::vector<double> b = {-1.0, 8.0};
    const std::vector<double> x = solver.solve(b);
    expectNear(matVec(A, x), b);
}

TEST(BasisSolverTest, FractionalValues) {
    const Matrix A = {{0.5, 1.0},
                      {1.5, 2.0}};
    const sovereign::lp::Basis basis(A, {0, 1});
    const sovereign::lp::BasisSolver solver(basis);

    const std::vector<double> b = {1.0, 2.0};
    const std::vector<double> x = solver.solve(b);
    expectNear(matVec(A, x), b);
}

TEST(BasisSolverTest, MultipleRightHandSides) {
    const Matrix A = {{1.0, 3.0},
                      {4.0, 7.0}};
    const sovereign::lp::Basis basis(A, {0, 1});
    const sovereign::lp::BasisSolver solver(basis);

    const std::vector<std::vector<double>> bhs = {
        {5.0, 11.0},
        {1.0, 2.0},
        {-3.0, 4.0},
    };
    for (const auto& b : bhs) {
        expectNear(matVec(A, solver.solve(b)), b);
    }
}

TEST(BasisSolverTest, DimensionMismatchThrows) {
    const Matrix A = {{1.0, 3.0},
                      {4.0, 7.0}};
    const sovereign::lp::Basis basis(A, {0, 1});
    const sovereign::lp::BasisSolver solver(basis);

    EXPECT_EQ(solver.dimension(), 2);
    EXPECT_THROW(solver.solve({1.0}), std::invalid_argument);
    EXPECT_THROW(solver.solve({1.0, 2.0, 3.0}), std::invalid_argument);
}

TEST(BasisSolverTest, SingularBasisRejected) {
    const Matrix A = {{1.0, 2.0},
                      {2.0, 4.0}};
    const sovereign::lp::Basis basis(A, {0, 1});
    EXPECT_THROW(sovereign::lp::BasisSolver solver(basis),
                 sovereign::linalg::LUFactorizationError);
}

TEST(BasisSolverTest, OriginalBasisUnchanged) {
    const Matrix A = {{1.0, 2.0, 3.0},
                      {4.0, 5.0, 7.0}};
    const sovereign::lp::Basis basis(A, {0, 2});
    const auto original_indices = basis.basicIndices();
    const Matrix original_A = A;

    const sovereign::lp::BasisSolver solver(basis);
    solver.solve({5.0, 11.0});

    EXPECT_EQ(basis.basicIndices(), original_indices);
    EXPECT_EQ(A, original_A);
}

TEST(BasisSolverTest, UsesBasicColumnOrdering) {
    const Matrix A = {{1.0, 2.0, 3.0},
                      {4.0, 5.0, 7.0}};
    const sovereign::lp::Basis basis(A, {0, 2});
    const sovereign::lp::BasisSolver solver(basis);

    // B = [1 3; 4 7]. Solve B x = b for a known x.
    const std::vector<double> b = {1.0, 4.0};
    const std::vector<double> x = solver.solve(b);

    // Verify against the actual B, not A.
    const Matrix B = {{1.0, 3.0},
                      {4.0, 7.0}};
    expectNear(matVec(B, x), b);
}

TEST(BasisSolverTest, TwoSolversIndependentBases) {
    const Matrix A = {{1.0, 2.0, 3.0},
                      {4.0, 5.0, 7.0}};

    const sovereign::lp::Basis basisA(A, {0, 2});
    const sovereign::lp::Basis basisB(A, {1, 2});
    const sovereign::lp::BasisSolver solverA(basisA);
    const sovereign::lp::BasisSolver solverB(basisB);

    const Matrix Ba = {{1.0, 3.0},
                       {4.0, 7.0}};
    const Matrix Bb = {{2.0, 3.0},
                       {5.0, 7.0}};

    const std::vector<double> ba = {5.0, 11.0};
    const std::vector<double> bb = {1.0, 2.0};

    expectNear(matVec(Ba, solverA.solve(ba)), ba);
    expectNear(matVec(Bb, solverB.solve(bb)), bb);
}

TEST(BasisSolverTest, SnapshotSemanticsAfterReplacement) {
    const Matrix A = {{1.0, 2.0, 3.0},
                      {4.0, 5.0, 7.0}};
    sovereign::lp::Basis basis(A, {0, 2});
    const sovereign::lp::BasisSolver solver(basis);

    // Mutate the basis after the solver was constructed.
    basis.replaceBasicVariable(1, 1);

    // The stored factorization still solves the original B = [1 3; 4 7].
    const Matrix original_B = {{1.0, 3.0},
                               {4.0, 7.0}};
    const std::vector<double> b = {5.0, 11.0};
    expectNear(matVec(original_B, solver.solve(b)), b);

    // A fresh solver reflects the new basis.
    const sovereign::lp::BasisSolver fresh(basis);
    const Matrix new_B = {{1.0, 2.0},
                          {4.0, 5.0}};
    expectNear(matVec(new_B, fresh.solve(b)), b);
}

} // namespace
