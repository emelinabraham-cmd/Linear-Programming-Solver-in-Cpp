#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <vector>

#include "sovereign/linalg/lu_factorization.hpp"

using namespace sovereign::linalg;

namespace {

using Matrix = std::vector<std::vector<double>>;

// Reconstructs P*A given a permutation vector p (p[i] is the original row that
// moves to position i).
Matrix permuteRows(const Matrix& A, const std::vector<std::size_t>& p) {
    Matrix result(A.size(), std::vector<double>(A.size(), 0.0));
    for (std::size_t i = 0; i < A.size(); ++i) {
        result[i] = A[p[i]];
    }
    return result;
}

Matrix multiply(const Matrix& A, const Matrix& B) {
    const std::size_t n = A.size();
    Matrix result(n, std::vector<double>(n, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t k = 0; k < n; ++k) {
            for (std::size_t j = 0; j < n; ++j) {
                result[i][j] += A[i][k] * B[k][j];
            }
        }
    }
    return result;
}

bool approximatelyEqual(const Matrix& A, const Matrix& B, double tol) {
    if (A.size() != B.size()) {
        return false;
    }
    for (std::size_t i = 0; i < A.size(); ++i) {
        if (A[i].size() != B[i].size()) {
            return false;
        }
        for (std::size_t j = 0; j < A[i].size(); ++j) {
            if (std::abs(A[i][j] - B[i][j]) > tol) {
                return false;
            }
        }
    }
    return true;
}

bool isUnitLowerTriangular(const Matrix& L) {
    const std::size_t n = L.size();
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (j > i) {
                if (L[i][j] != 0.0) {
                    return false;
                }
            } else if (j == i) {
                if (L[i][j] != 1.0) {
                    return false;
                }
            }
        }
    }
    return true;
}

bool isUpperTriangular(const Matrix& U) {
    const std::size_t n = U.size();
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            if (U[i][j] != 0.0) {
                return false;
            }
        }
    }
    return true;
}

bool isValidPermutation(const std::vector<std::size_t>& p) {
    std::vector<bool> seen(p.size(), false);
    for (std::size_t v : p) {
        if (v >= p.size() || seen[v]) {
            return false;
        }
        seen[v] = true;
    }
    return true;
}

} // namespace

TEST(LUFactorizationTest, OneByOneMatrix) {
    LUFactorization lu(Matrix{{5.0}});
    EXPECT_EQ(lu.dimension(), 1u);
    EXPECT_TRUE(lu.successful());
    EXPECT_DOUBLE_EQ(lu.L()[0][0], 1.0);
    EXPECT_DOUBLE_EQ(lu.U()[0][0], 5.0);
    EXPECT_EQ(lu.permutation(), (std::vector<std::size_t>{0}));
    EXPECT_TRUE(isValidPermutation(lu.permutation()));
}

TEST(LUFactorizationTest, IdentityMatrix) {
    Matrix A = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0},
    };
    LUFactorization lu(A);
    EXPECT_TRUE(lu.successful());
    EXPECT_TRUE(isUnitLowerTriangular(lu.L()));
    EXPECT_TRUE(isUpperTriangular(lu.U()));
    EXPECT_TRUE(approximatelyEqual(
        permuteRows(A, lu.permutation()), multiply(lu.L(), lu.U()), 1e-12));
}

TEST(LUFactorizationTest, TwoByTwoKnownFactorization) {
    Matrix A = {
        {2.0, 1.0},
        {1.0, 3.0},
    };
    LUFactorization lu(A);
    EXPECT_TRUE(lu.successful());

    // With no pivoting, L = [[1,0],[0.5,1]], U = [[2,1],[0,2.5]].
    EXPECT_DOUBLE_EQ(lu.L()[0][0], 1.0);
    EXPECT_DOUBLE_EQ(lu.L()[0][1], 0.0);
    EXPECT_DOUBLE_EQ(lu.L()[1][0], 0.5);
    EXPECT_DOUBLE_EQ(lu.L()[1][1], 1.0);
    EXPECT_DOUBLE_EQ(lu.U()[0][0], 2.0);
    EXPECT_DOUBLE_EQ(lu.U()[0][1], 1.0);
    EXPECT_DOUBLE_EQ(lu.U()[1][0], 0.0);
    EXPECT_DOUBLE_EQ(lu.U()[1][1], 2.5);

    EXPECT_TRUE(approximatelyEqual(
        permuteRows(A, lu.permutation()), multiply(lu.L(), lu.U()), 1e-12));
}

TEST(LUFactorizationTest, ThreeByThreeKnownFactorization) {
    Matrix A = {
        {2.0, 1.0, 1.0},
        {4.0, 3.0, 3.0},
        {8.0, 7.0, 9.0},
    };
    LUFactorization lu(A);
    EXPECT_TRUE(lu.successful());
    EXPECT_TRUE(isUnitLowerTriangular(lu.L()));
    EXPECT_TRUE(isUpperTriangular(lu.U()));
    EXPECT_TRUE(isValidPermutation(lu.permutation()));
    EXPECT_TRUE(approximatelyEqual(
        permuteRows(A, lu.permutation()), multiply(lu.L(), lu.U()), 1e-12));
}

TEST(LUFactorizationTest, RequiresRowPivoting) {
    Matrix A = {
        {0.0, 1.0},
        {1.0, 0.0},
    };
    LUFactorization lu(A);
    EXPECT_TRUE(lu.successful());
    EXPECT_TRUE(isValidPermutation(lu.permutation()));
    // Pivoting must swap the rows so the diagonal is non-zero.
    EXPECT_EQ(lu.permutation()[0], 1u);
    EXPECT_EQ(lu.permutation()[1], 0u);
    EXPECT_TRUE(approximatelyEqual(
        permuteRows(A, lu.permutation()), multiply(lu.L(), lu.U()), 1e-12));
}

TEST(LUFactorizationTest, DiagonalMatrix) {
    Matrix A = {
        {4.0, 0.0, 0.0},
        {0.0, -2.0, 0.0},
        {0.0, 0.0, 3.0},
    };
    LUFactorization lu(A);
    EXPECT_TRUE(lu.successful());
    EXPECT_TRUE(isUnitLowerTriangular(lu.L()));
    EXPECT_TRUE(isUpperTriangular(lu.U()));
    EXPECT_TRUE(approximatelyEqual(
        permuteRows(A, lu.permutation()), multiply(lu.L(), lu.U()), 1e-12));
}

TEST(LUFactorizationTest, NegativeFractionalValues) {
    Matrix A = {
        {1.5, -0.5, 2.0},
        {-3.0, 0.75, -1.0},
        {2.5, 1.25, -0.25},
    };
    LUFactorization lu(A);
    EXPECT_TRUE(lu.successful());
    EXPECT_TRUE(isValidPermutation(lu.permutation()));
    EXPECT_TRUE(approximatelyEqual(
        permuteRows(A, lu.permutation()), multiply(lu.L(), lu.U()), 1e-12));
}

TEST(LUFactorizationTest, SingularMatrixThrows) {
    Matrix A = {
        {1.0, 2.0},
        {2.0, 4.0},
    };
    EXPECT_THROW(LUFactorization lu(A), LUFactorizationError);
}

TEST(LUFactorizationTest, NearlySingularMatrixDetected) {
    Matrix A = {
        {1.0, 2.0},
        {1.0, 2.0 + 1e-15},
    };
    EXPECT_THROW(LUFactorization lu(A), LUFactorizationError);
}

TEST(LUFactorizationTest, NonSquareMatrixRejected) {
    Matrix A = {
        {1.0, 2.0, 3.0},
        {4.0, 5.0, 6.0},
    };
    EXPECT_THROW(LUFactorization lu(A), LUFactorizationError);
}

TEST(LUFactorizationTest, EmptyMatrixRejected) {
    EXPECT_THROW(LUFactorization lu({}), LUFactorizationError);
}

TEST(LUFactorizationTest, LIsUnitLowerTriangular) {
    Matrix A = {
        {2.0, 5.0, 1.0},
        {4.0, 1.0, 7.0},
        {3.0, 2.0, 6.0},
    };
    LUFactorization lu(A);
    EXPECT_TRUE(isUnitLowerTriangular(lu.L()));
}

TEST(LUFactorizationTest, UIsUpperTriangular) {
    Matrix A = {
        {2.0, 5.0, 1.0},
        {4.0, 1.0, 7.0},
        {3.0, 2.0, 6.0},
    };
    LUFactorization lu(A);
    EXPECT_TRUE(isUpperTriangular(lu.U()));
}

TEST(LUFactorizationTest, PermutationIsValid) {
    Matrix A = {
        {0.0, 3.0, 1.0},
        {2.0, 0.0, 4.0},
        {1.0, 5.0, 0.0},
    };
    LUFactorization lu(A);
    EXPECT_TRUE(isValidPermutation(lu.permutation()));
}

TEST(LUFactorizationTest, VerificationSeveralMatrices) {
    std::vector<Matrix> matrices = {
        {{4.0, 7.0}, {2.0, 3.0}},
        {{1.0, 2.0, 3.0}, {2.0, 5.0, 2.0}, {1.0, 0.0, 8.0}},
        {{0.0, 1.0, 1.0}, {1.0, 0.0, 1.0}, {1.0, 1.0, 0.0}},
        {{-1.0, 2.0, -3.0}, {4.0, -5.0, 6.0}, {-7.0, 8.0, 9.0}},
    };
    for (const auto& A : matrices) {
        LUFactorization lu(A);
        EXPECT_TRUE(lu.successful());
        EXPECT_TRUE(isValidPermutation(lu.permutation()));
        EXPECT_TRUE(approximatelyEqual(
            permuteRows(A, lu.permutation()), multiply(lu.L(), lu.U()), 1e-10));
    }
}

std::vector<double> matVec(const Matrix& A, const std::vector<double>& x) {
    std::vector<double> result(A.size(), 0.0);
    for (std::size_t i = 0; i < A.size(); ++i) {
        for (std::size_t j = 0; j < A[i].size(); ++j) {
            result[i] += A[i][j] * x[j];
        }
    }
    return result;
}

TEST(LUFactorizationSolveTest, OneByOne) {
    LUFactorization lu(Matrix{{4.0}});
    std::vector<double> x = lu.solve({12.0});
    ASSERT_EQ(x.size(), 1u);
    EXPECT_DOUBLE_EQ(x[0], 3.0);
}

TEST(LUFactorizationSolveTest, TwoByTwoKnown) {
    Matrix A = {
        {2.0, 1.0},
        {1.0, 3.0},
    };
    LUFactorization lu(A);
    std::vector<double> x = lu.solve({5.0, 7.0});
    ASSERT_EQ(x.size(), 2u);
    EXPECT_NEAR(x[0], 1.6, 1e-12);
    EXPECT_NEAR(x[1], 1.8, 1e-12);

    std::vector<double> ax = matVec(A, x);
    EXPECT_NEAR(ax[0], 5.0, 1e-12);
    EXPECT_NEAR(ax[1], 7.0, 1e-12);
}

TEST(LUFactorizationSolveTest, ThreeByThreeKnown) {
    Matrix A = {
        {2.0, 1.0, 1.0},
        {4.0, 3.0, 3.0},
        {8.0, 7.0, 9.0},
    };
    LUFactorization lu(A);
    std::vector<double> x = lu.solve({2.0, 5.0, 15.0});
    ASSERT_EQ(x.size(), 3u);
    std::vector<double> ax = matVec(A, x);
    EXPECT_NEAR(ax[0], 2.0, 1e-10);
    EXPECT_NEAR(ax[1], 5.0, 1e-10);
    EXPECT_NEAR(ax[2], 15.0, 1e-10);
}

TEST(LUFactorizationSolveTest, RequiresRowPivoting) {
    Matrix A = {
        {0.0, 1.0},
        {1.0, 0.0},
    };
    LUFactorization lu(A);
    std::vector<double> x = lu.solve({3.0, 4.0});
    ASSERT_EQ(x.size(), 2u);
    EXPECT_NEAR(x[0], 4.0, 1e-12);
    EXPECT_NEAR(x[1], 3.0, 1e-12);

    std::vector<double> ax = matVec(A, x);
    EXPECT_NEAR(ax[0], 3.0, 1e-12);
    EXPECT_NEAR(ax[1], 4.0, 1e-12);
}

TEST(LUFactorizationSolveTest, NegativeValues) {
    Matrix A = {
        {-2.0, 1.0},
        {1.0, -3.0},
    };
    LUFactorization lu(A);
    std::vector<double> x = lu.solve({1.0, -2.0});
    std::vector<double> ax = matVec(A, x);
    EXPECT_NEAR(ax[0], 1.0, 1e-12);
    EXPECT_NEAR(ax[1], -2.0, 1e-12);
}

TEST(LUFactorizationSolveTest, FractionalValues) {
    Matrix A = {
        {1.5, -0.5},
        {0.25, 0.75},
    };
    LUFactorization lu(A);
    std::vector<double> x = lu.solve({1.25, 0.5});
    std::vector<double> ax = matVec(A, x);
    EXPECT_NEAR(ax[0], 1.25, 1e-12);
    EXPECT_NEAR(ax[1], 0.5, 1e-12);
}

TEST(LUFactorizationSolveTest, MultipleRightHandSides) {
    Matrix A = {
        {3.0, 1.0},
        {1.0, 2.0},
    };
    LUFactorization lu(A);

    std::vector<double> x1 = lu.solve({4.0, 3.0});
    std::vector<double> x2 = lu.solve({-1.0, 5.0});

    std::vector<double> ax1 = matVec(A, x1);
    std::vector<double> ax2 = matVec(A, x2);
    EXPECT_NEAR(ax1[0], 4.0, 1e-12);
    EXPECT_NEAR(ax1[1], 3.0, 1e-12);
    EXPECT_NEAR(ax2[0], -1.0, 1e-12);
    EXPECT_NEAR(ax2[1], 5.0, 1e-12);
}

TEST(LUFactorizationSolveTest, DimensionMismatchThrows) {
    Matrix A = {
        {2.0, 1.0},
        {1.0, 3.0},
    };
    LUFactorization lu(A);
    EXPECT_THROW(lu.solve({1.0}), std::invalid_argument);
    EXPECT_THROW(lu.solve({1.0, 2.0, 3.0}), std::invalid_argument);
}

TEST(LUFactorizationSolveTest, ForwardBackSubstituteDirect) {
    Matrix A = {
        {2.0, 1.0},
        {1.0, 3.0},
    };
    LUFactorization lu(A);

    // With this A and no pivoting, P is identity, so y = L^{-1} b and
    // x = U^{-1} y. Verify each stage independently.
    std::vector<double> pb = {5.0, 7.0};
    std::vector<double> y = lu.forwardSubstitute(pb);
    EXPECT_DOUBLE_EQ(y[0], 5.0);
    EXPECT_DOUBLE_EQ(y[1], 4.5);  // 7 - 0.5*5

    std::vector<double> x = lu.backSubstitute(y);
    EXPECT_NEAR(x[0], 1.6, 1e-12);
    EXPECT_NEAR(x[1], 1.8, 1e-12);
}

TEST(LUFactorizationSolveTest, ZeroDiagonalReached) {
    // A singular matrix cannot be factored, so a zero diagonal in U is never
    // produced by a successful factorization. Verify the singular case is
    // rejected at factorization time instead of producing NaN/Inf later.
    EXPECT_THROW(LUFactorization(Matrix{{2.0, 1.0}, {0.0, 0.0}}, 1.0),
                 LUFactorizationError);
}
