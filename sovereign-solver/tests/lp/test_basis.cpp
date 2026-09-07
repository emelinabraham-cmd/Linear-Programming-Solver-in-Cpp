#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "sovereign/linalg/lu_factorization.hpp"
#include "sovereign/lp/basis.hpp"

namespace {

using Matrix = sovereign::lp::Basis::Matrix;

TEST(BasisTest, ValidConstruction) {
    const Matrix A = {{1.0, 2.0, 3.0, 4.0},
                      {5.0, 6.0, 7.0, 8.0}};
    const sovereign::lp::Basis basis(A, {0, 2});
    EXPECT_EQ(basis.rowCount(), 2);
    EXPECT_EQ(basis.columnCount(), 4);
    EXPECT_EQ(basis.basisSize(), 2);
}

TEST(BasisTest, CorrectDimensions) {
    const Matrix A = {{1.0, 0.0, 0.0, 0.0, 0.0},
                      {0.0, 1.0, 0.0, 0.0, 0.0},
                      {0.0, 0.0, 1.0, 0.0, 0.0}};
    const sovereign::lp::Basis basis(A, {0, 1, 2});
    EXPECT_EQ(basis.rowCount(), 3);
    EXPECT_EQ(basis.columnCount(), 5);
    EXPECT_EQ(basis.basisSize(), 3);
}

TEST(BasisTest, CorrectBasicIndicesPreserveOrder) {
    const Matrix A = {{1.0, 2.0, 3.0, 4.0},
                      {5.0, 6.0, 7.0, 8.0}};
    const sovereign::lp::Basis basis(A, {2, 0});
    const std::vector<std::size_t> expected = {2, 0};
    EXPECT_EQ(basis.basicIndices(), expected);
}

TEST(BasisTest, Membership) {
    const Matrix A = {{1.0, 2.0, 3.0, 4.0},
                      {5.0, 6.0, 7.0, 8.0}};
    const sovereign::lp::Basis basis(A, {0, 2});

    EXPECT_TRUE(basis.isBasic(0));
    EXPECT_FALSE(basis.isBasic(1));
    EXPECT_TRUE(basis.isBasic(2));
    EXPECT_FALSE(basis.isBasic(3));

    EXPECT_FALSE(basis.isNonBasic(0));
    EXPECT_TRUE(basis.isNonBasic(1));
    EXPECT_FALSE(basis.isNonBasic(2));
    EXPECT_TRUE(basis.isNonBasic(3));
}

TEST(BasisTest, BasicPositionLookup) {
    const Matrix A = {{1.0, 2.0, 3.0, 4.0},
                      {5.0, 6.0, 7.0, 8.0}};
    const sovereign::lp::Basis basis(A, {0, 2});
    EXPECT_EQ(basis.basicPosition(0), 0);
    EXPECT_EQ(basis.basicPosition(2), 1);
}

TEST(BasisTest, BasicPositionForNonBasicThrows) {
    const Matrix A = {{1.0, 2.0, 3.0, 4.0},
                      {5.0, 6.0, 7.0, 8.0}};
    const sovereign::lp::Basis basis(A, {0, 2});
    EXPECT_THROW(basis.basicPosition(1), std::out_of_range);
    EXPECT_THROW(basis.basicPosition(3), std::out_of_range);
}

TEST(BasisTest, InvalidBasicIndexRejection) {
    const Matrix A = {{1.0, 2.0, 3.0, 4.0},
                      {5.0, 6.0, 7.0, 8.0}};
    EXPECT_THROW(sovereign::lp::Basis basis(A, {0, 4}), std::out_of_range);
}

TEST(BasisTest, DuplicateBasicIndexRejection) {
    const Matrix A = {{1.0, 2.0, 3.0, 4.0},
                      {5.0, 6.0, 7.0, 8.0}};
    EXPECT_THROW(sovereign::lp::Basis basis(A, {0, 0}), std::invalid_argument);
}

TEST(BasisTest, IncorrectNumberOfBasicVariablesRejection) {
    const Matrix A = {{1.0, 2.0, 3.0, 4.0},
                      {5.0, 6.0, 7.0, 8.0}};
    EXPECT_THROW(sovereign::lp::Basis basis(A, {0}), std::invalid_argument);
    EXPECT_THROW(sovereign::lp::Basis basis(A, {0, 1, 2}),
                 std::invalid_argument);
}

TEST(BasisTest, EmptyMatrixRejection) {
    EXPECT_THROW(sovereign::lp::Basis basis(Matrix{}, {}),
                 std::invalid_argument);
    EXPECT_THROW(sovereign::lp::Basis basis(Matrix{{}}, {}),
                 std::invalid_argument);
}

TEST(BasisTest, NonRectangularMatrixRejection) {
    const Matrix A = {{1.0, 2.0},
                      {3.0}};
    EXPECT_THROW(sovereign::lp::Basis basis(A, {0}), std::invalid_argument);
}

TEST(BasisTest, CorrectBasisMatrixExtraction) {
    const Matrix A = {{1.0, 2.0, 3.0, 4.0},
                      {5.0, 6.0, 7.0, 8.0}};
    const sovereign::lp::Basis basis(A, {0, 2});
    const Matrix B = basis.basisMatrix();

    const Matrix expected = {{1.0, 3.0},
                             {5.0, 7.0}};
    EXPECT_EQ(B, expected);
}

TEST(BasisTest, OriginalMatrixUnchanged) {
    const Matrix A = {{1.0, 2.0, 3.0, 4.0},
                      {5.0, 6.0, 7.0, 8.0}};
    const Matrix copy = A;
    const sovereign::lp::Basis basis(A, {0, 2});
    basis.basisMatrix();
    EXPECT_EQ(A, copy);
}

TEST(BasisTest, ReplaceBasicVariable) {
    const Matrix A = {{1.0, 2.0, 3.0, 4.0},
                      {5.0, 6.0, 7.0, 8.0}};
    sovereign::lp::Basis basis(A, {0, 2});
    basis.replaceBasicVariable(1, 3);

    const std::vector<std::size_t> expected = {0, 3};
    EXPECT_EQ(basis.basicIndices(), expected);
    EXPECT_TRUE(basis.isBasic(0));
    EXPECT_FALSE(basis.isBasic(2));
    EXPECT_TRUE(basis.isBasic(3));
    EXPECT_EQ(basis.basicPosition(3), 1);
}

TEST(BasisTest, ReplaceWithAlreadyBasicColumnRejected) {
    const Matrix A = {{1.0, 2.0, 3.0, 4.0},
                      {5.0, 6.0, 7.0, 8.0}};
    sovereign::lp::Basis basis(A, {0, 2});
    EXPECT_THROW(basis.replaceBasicVariable(1, 0), std::invalid_argument);
}

TEST(BasisTest, ReplaceWithInvalidColumnRejected) {
    const Matrix A = {{1.0, 2.0, 3.0, 4.0},
                      {5.0, 6.0, 7.0, 8.0}};
    sovereign::lp::Basis basis(A, {0, 2});
    EXPECT_THROW(basis.replaceBasicVariable(1, 4), std::out_of_range);
    EXPECT_THROW(basis.replaceBasicVariable(2, 1), std::out_of_range);
}

TEST(BasisTest, SeveralMatrixDimensions) {
    // 1x1
    {
        const Matrix A = {{7.0}};
        const sovereign::lp::Basis basis(A, {0});
        EXPECT_EQ(basis.rowCount(), 1);
        EXPECT_EQ(basis.columnCount(), 1);
        EXPECT_EQ(basis.basisSize(), 1);
        EXPECT_EQ(basis.basisMatrix(), Matrix({{7.0}}));
    }
    // 2x3
    {
        const Matrix A = {{1.0, 2.0, 3.0},
                          {4.0, 5.0, 6.0}};
        const sovereign::lp::Basis basis(A, {1, 2});
        EXPECT_EQ(basis.rowCount(), 2);
        EXPECT_EQ(basis.columnCount(), 3);
        EXPECT_EQ(basis.basisSize(), 2);
        EXPECT_EQ(basis.basisMatrix(), Matrix({{2.0, 3.0},
                                               {5.0, 6.0}}));
    }
    // 4x6
    {
        const Matrix A = {{1.0, 0.0, 0.0, 0.0, 0.0, 0.0},
                          {0.0, 1.0, 0.0, 0.0, 0.0, 0.0},
                          {0.0, 0.0, 1.0, 0.0, 0.0, 0.0},
                          {0.0, 0.0, 0.0, 1.0, 0.0, 0.0}};
        const sovereign::lp::Basis basis(A, {0, 1, 2, 3});
        EXPECT_EQ(basis.rowCount(), 4);
        EXPECT_EQ(basis.columnCount(), 6);
        EXPECT_EQ(basis.basisSize(), 4);
    }
}

TEST(BasisTest, NonsingularBasisMatrixIsFactorizable) {
    const Matrix A = {{2.0, 1.0, 0.0},
                      {1.0, 3.0, 1.0},
                      {0.0, 1.0, 2.0}};
    const sovereign::lp::Basis basis(A, {0, 1, 2});
    const Matrix B = basis.basisMatrix();
    EXPECT_NO_THROW(sovereign::linalg::LUFactorization lu(B));
}

TEST(BasisTest, BasisOrderingPreservedInMatrix) {
    const Matrix A = {{1.0, 2.0, 3.0, 4.0},
                      {5.0, 6.0, 7.0, 8.0}};
    const sovereign::lp::Basis basis(A, {3, 1});
    EXPECT_EQ(basis.basisMatrix(), Matrix({{4.0, 2.0},
                                           {8.0, 6.0}}));
}

TEST(BasisTest, OutOfRangeMembershipQueriesThrow) {
    const Matrix A = {{1.0, 2.0, 3.0, 4.0},
                      {5.0, 6.0, 7.0, 8.0}};
    const sovereign::lp::Basis basis(A, {0, 2});
    EXPECT_THROW(basis.isBasic(4), std::out_of_range);
    EXPECT_THROW(basis.isNonBasic(4), std::out_of_range);
    EXPECT_THROW(basis.basicPosition(4), std::out_of_range);
}

} // namespace
