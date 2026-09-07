#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "sovereign/linalg/csc_matrix.hpp"
#include "sovereign/linalg/csr_matrix.hpp"

using namespace sovereign::linalg;

namespace {

const CSCMatrix& example() {
    static const CSCMatrix m(
        3, 4,
        {
            {0, 0, 2.0},
            {0, 3, 5.0},
            {1, 2, 3.0},
            {2, 0, 1.0},
        });
    return m;
}

} // namespace

TEST(CSCMatrixTest, EmptyMatrix) {
    CSCMatrix m;
    EXPECT_EQ(m.rows(), 0u);
    EXPECT_EQ(m.cols(), 0u);
    EXPECT_EQ(m.nonzeros(), 0u);
    EXPECT_TRUE(m.values().empty());
    EXPECT_TRUE(m.rowIndices().empty());
    ASSERT_EQ(m.columnOffsets().size(), 1u);
    EXPECT_EQ(m.columnOffsets()[0], 0u);
}

TEST(CSCMatrixTest, ZeroMatrix) {
    CSCMatrix m(3, 3, {});
    EXPECT_EQ(m.rows(), 3u);
    EXPECT_EQ(m.cols(), 3u);
    EXPECT_EQ(m.nonzeros(), 0u);
    EXPECT_TRUE(m.values().empty());
    EXPECT_TRUE(m.rowIndices().empty());
    ASSERT_EQ(m.columnOffsets().size(), 4u);
    EXPECT_EQ(m.columnOffsets()[0], 0u);
    EXPECT_EQ(m.columnOffsets()[1], 0u);
    EXPECT_EQ(m.columnOffsets()[2], 0u);
    EXPECT_EQ(m.columnOffsets()[3], 0u);
    EXPECT_DOUBLE_EQ(m.coefficient(0, 0), 0.0);
    EXPECT_DOUBLE_EQ(m.coefficient(2, 2), 0.0);
}

TEST(CSCMatrixTest, SingleNonzero) {
    CSCMatrix m(3, 2, {{1, 1, 4.0}});
    EXPECT_EQ(m.nonzeros(), 1u);
    ASSERT_EQ(m.columnOffsets().size(), 3u);
    EXPECT_EQ(m.columnOffsets(), (std::vector<std::size_t>{0, 0, 1}));
    EXPECT_DOUBLE_EQ(m.values()[0], 4.0);
    EXPECT_EQ(m.rowIndices()[0], 1u);
    EXPECT_DOUBLE_EQ(m.coefficient(1, 1), 4.0);
    EXPECT_DOUBLE_EQ(m.coefficient(0, 0), 0.0);
}

TEST(CSCMatrixTest, MultipleNonzeros) {
    CSCMatrix m(5, 1, {{1, 0, 1.0}, {3, 0, 3.0}, {4, 0, -7.0}});
    EXPECT_EQ(m.nonzeros(), 3u);
    ASSERT_EQ(m.columnOffsets().size(), 2u);
    EXPECT_EQ(m.columnOffsets(), (std::vector<std::size_t>{0, 3}));
    EXPECT_EQ(m.rowIndices(), (std::vector<std::size_t>{1, 3, 4}));
    EXPECT_DOUBLE_EQ(m.coefficient(1, 0), 1.0);
    EXPECT_DOUBLE_EQ(m.coefficient(3, 0), 3.0);
    EXPECT_DOUBLE_EQ(m.coefficient(4, 0), -7.0);
    EXPECT_DOUBLE_EQ(m.coefficient(0, 0), 0.0);
}

TEST(CSCMatrixTest, MultipleColumns) {
    const CSCMatrix& m = example();
    EXPECT_EQ(m.rows(), 3u);
    EXPECT_EQ(m.cols(), 4u);
    EXPECT_EQ(m.nonzeros(), 4u);
    EXPECT_EQ(m.columnOffsets(), (std::vector<std::size_t>{0, 2, 2, 3, 4}));
    EXPECT_EQ(m.rowIndices(), (std::vector<std::size_t>{0, 2, 1, 0}));
    EXPECT_DOUBLE_EQ(m.coefficient(0, 0), 2.0);
    EXPECT_DOUBLE_EQ(m.coefficient(2, 0), 1.0);
    EXPECT_DOUBLE_EQ(m.coefficient(1, 2), 3.0);
    EXPECT_DOUBLE_EQ(m.coefficient(0, 3), 5.0);
}

TEST(CSCMatrixTest, ElementLookup) {
    const CSCMatrix& m = example();
    EXPECT_DOUBLE_EQ(m.coefficient(0, 0), 2.0);
    EXPECT_DOUBLE_EQ(m.coefficient(2, 0), 1.0);
    EXPECT_DOUBLE_EQ(m.coefficient(1, 2), 3.0);
    EXPECT_DOUBLE_EQ(m.coefficient(0, 3), 5.0);
    EXPECT_DOUBLE_EQ(m.coefficient(0, 1), 0.0);
    EXPECT_DOUBLE_EQ(m.coefficient(1, 3), 0.0);
}

TEST(CSCMatrixTest, NegativeValues) {
    CSCMatrix m(2, 2, {{0, 0, -1.0}, {1, 1, -2.5}});
    EXPECT_EQ(m.nonzeros(), 2u);
    EXPECT_DOUBLE_EQ(m.coefficient(0, 0), -1.0);
    EXPECT_DOUBLE_EQ(m.coefficient(1, 1), -2.5);
    EXPECT_DOUBLE_EQ(m.values()[0], -1.0);
    EXPECT_DOUBLE_EQ(m.values()[1], -2.5);
}

TEST(CSCMatrixTest, DuplicateAccumulation) {
    CSCMatrix m(2, 2, {{0, 1, 3.0}, {0, 1, 2.0}, {0, 1, -1.0}});
    EXPECT_EQ(m.nonzeros(), 1u);
    EXPECT_EQ(m.columnOffsets(), (std::vector<std::size_t>{0, 0, 1}));
    EXPECT_EQ(m.rowIndices(), (std::vector<std::size_t>{0}));
    EXPECT_DOUBLE_EQ(m.coefficient(0, 1), 4.0);
}

TEST(CSCMatrixTest, DuplicateCancellationToZero) {
    CSCMatrix m(1, 1, {{0, 0, 2.0}, {0, 0, -2.0}});
    EXPECT_EQ(m.nonzeros(), 0u);
    EXPECT_EQ(m.columnOffsets(), (std::vector<std::size_t>{0, 0}));
    EXPECT_DOUBLE_EQ(m.coefficient(0, 0), 0.0);
}

TEST(CSCMatrixTest, ZeroValueTripletsDropped) {
    CSCMatrix m(2, 2, {{0, 0, 0.0}, {1, 1, 0.0}, {0, 1, 5.0}});
    EXPECT_EQ(m.nonzeros(), 1u);
    EXPECT_EQ(m.rowIndices(), (std::vector<std::size_t>{0}));
    EXPECT_DOUBLE_EQ(m.coefficient(0, 1), 5.0);
    EXPECT_DOUBLE_EQ(m.coefficient(0, 0), 0.0);
}

TEST(CSCMatrixTest, CorrectColumnOffsets) {
    const CSCMatrix& m = example();
    ASSERT_EQ(m.columnOffsets().size(), m.cols() + 1u);
    EXPECT_EQ(m.columnOffsets()[0], 0u);
    EXPECT_EQ(m.columnOffsets().back(), m.nonzeros());
    EXPECT_EQ(m.columnOffsets(), (std::vector<std::size_t>{0, 2, 2, 3, 4}));
}

TEST(CSCMatrixTest, CorrectNonzeroCount) {
    const CSCMatrix& m = example();
    EXPECT_EQ(m.nonzeros(), m.values().size());
    EXPECT_EQ(m.nonzeros(), m.rowIndices().size());
    EXPECT_EQ(m.nonzeros(), m.columnOffsets().back());
}

TEST(CSCMatrixTest, RowIndicesMatchValues) {
    CSCMatrix m(3, 2, {{2, 0, 9.0}, {1, 1, -4.0}});
    EXPECT_DOUBLE_EQ(m.values()[0], 9.0);
    EXPECT_EQ(m.rowIndices()[0], 2u);
    EXPECT_DOUBLE_EQ(m.values()[1], -4.0);
    EXPECT_EQ(m.rowIndices()[1], 1u);
}

TEST(CSCMatrixTest, OutOfRangeTripletThrows) {
    EXPECT_THROW(CSCMatrix(2, 2, {{2, 0, 1.0}}), std::out_of_range);
    EXPECT_THROW(CSCMatrix(2, 2, {{0, 2, 1.0}}), std::out_of_range);
}

TEST(CSCMatrixTest, OutOfRangeLookupThrows) {
    const CSCMatrix& m = example();
    EXPECT_THROW(m.coefficient(3, 0), std::out_of_range);
    EXPECT_THROW(m.coefficient(0, 4), std::out_of_range);
}

TEST(CSCMatrixSpMVTest, BasicMultiply) {
    CSCMatrix m(
        3, 3,
        {
            {0, 0, 2.0},
            {0, 2, 5.0},
            {1, 1, 3.0},
            {2, 0, 1.0},
            {2, 2, 4.0},
        });
    std::vector<double> x = {2.0, 3.0, 1.0};
    std::vector<double> y = m.multiply(x);
    ASSERT_EQ(y.size(), 3u);
    EXPECT_DOUBLE_EQ(y[0], 9.0);
    EXPECT_DOUBLE_EQ(y[1], 9.0);
    EXPECT_DOUBLE_EQ(y[2], 6.0);
}

TEST(CSCMatrixSpMVTest, IdentityMatrix) {
    CSCMatrix m(3, 3, {{0, 0, 1.0}, {1, 1, 1.0}, {2, 2, 1.0}});
    std::vector<double> y = m.multiply({4.0, -2.0, 7.0});
    ASSERT_EQ(y.size(), 3u);
    EXPECT_DOUBLE_EQ(y[0], 4.0);
    EXPECT_DOUBLE_EQ(y[1], -2.0);
    EXPECT_DOUBLE_EQ(y[2], 7.0);
}

TEST(CSCMatrixSpMVTest, ZeroMatrix) {
    CSCMatrix m(3, 3, {});
    std::vector<double> y = m.multiply({1.0, 2.0, 3.0});
    ASSERT_EQ(y.size(), 3u);
    EXPECT_DOUBLE_EQ(y[0], 0.0);
    EXPECT_DOUBLE_EQ(y[1], 0.0);
    EXPECT_DOUBLE_EQ(y[2], 0.0);
}

TEST(CSCMatrixSpMVTest, SingleNonzero) {
    CSCMatrix m(2, 3, {{1, 2, 4.0}});
    std::vector<double> y = m.multiply({1.0, 2.0, 3.0});
    ASSERT_EQ(y.size(), 2u);
    EXPECT_DOUBLE_EQ(y[0], 0.0);
    EXPECT_DOUBLE_EQ(y[1], 12.0);
}

TEST(CSCMatrixSpMVTest, MultipleRowsAndColumns) {
    CSCMatrix m(
        3, 4,
        {
            {0, 0, 1.0},
            {0, 3, 2.0},
            {1, 1, 3.0},
            {1, 2, 4.0},
            {2, 3, 5.0},
        });
    std::vector<double> y = m.multiply({1.0, 2.0, 3.0, 4.0});
    ASSERT_EQ(y.size(), 3u);
    EXPECT_DOUBLE_EQ(y[0], 9.0);   // 1*1 + 2*4
    EXPECT_DOUBLE_EQ(y[1], 18.0);  // 3*2 + 4*3
    EXPECT_DOUBLE_EQ(y[2], 20.0);  // 5*4
}

TEST(CSCMatrixSpMVTest, NonSquareMatrix) {
    CSCMatrix m(2, 4, {{0, 1, 2.0}, {1, 3, 5.0}});
    std::vector<double> y = m.multiply({1.0, 2.0, 3.0, 4.0});
    ASSERT_EQ(y.size(), 2u);
    EXPECT_DOUBLE_EQ(y[0], 4.0);
    EXPECT_DOUBLE_EQ(y[1], 20.0);
}

TEST(CSCMatrixSpMVTest, NegativeCoefficients) {
    CSCMatrix m(2, 2, {{0, 0, -1.0}, {0, 1, 3.0}, {1, 1, -2.5}});
    std::vector<double> y = m.multiply({2.0, 4.0});
    ASSERT_EQ(y.size(), 2u);
    EXPECT_DOUBLE_EQ(y[0], 10.0);   // -1*2 + 3*4
    EXPECT_DOUBLE_EQ(y[1], -10.0);  // -2.5*4
}

TEST(CSCMatrixSpMVTest, NegativeVectorValues) {
    CSCMatrix m(2, 2, {{0, 0, 2.0}, {1, 1, -3.0}});
    std::vector<double> y = m.multiply({-1.0, -2.0});
    ASSERT_EQ(y.size(), 2u);
    EXPECT_DOUBLE_EQ(y[0], -2.0);
    EXPECT_DOUBLE_EQ(y[1], 6.0);
}

TEST(CSCMatrixSpMVTest, ZeroEntriesInVector) {
    CSCMatrix m(2, 3, {{0, 0, 5.0}, {0, 2, 7.0}, {1, 1, -4.0}});
    std::vector<double> y = m.multiply({2.0, 0.0, 0.0});
    ASSERT_EQ(y.size(), 2u);
    EXPECT_DOUBLE_EQ(y[0], 10.0);
    EXPECT_DOUBLE_EQ(y[1], 0.0);
}

TEST(CSCMatrixSpMVTest, EmptyMatrix) {
    CSCMatrix m;
    std::vector<double> y = m.multiply({});
    EXPECT_TRUE(y.empty());
}

TEST(CSCMatrixSpMVTest, DimensionMismatchThrows) {
    CSCMatrix m(3, 4, {{0, 0, 1.0}});
    EXPECT_THROW(m.multiply({1.0, 2.0, 3.0}), std::invalid_argument);
    EXPECT_THROW(m.multiply({1.0, 2.0, 3.0, 4.0, 5.0}), std::invalid_argument);
}

TEST(CSCMatrixSpMVTest, LargeValues) {
    CSCMatrix m(1, 2, {{0, 0, 1.0e300}, {0, 1, -1.0e300}});
    std::vector<double> y = m.multiply({2.0, 1.0});
    ASSERT_EQ(y.size(), 1u);
    EXPECT_DOUBLE_EQ(y[0], 1.0e300);
}

TEST(CSCMatrixSpMVTest, MatchesCSRResult) {
    const std::vector<Triplet> triplets = {
        {0, 0, 2.0},
        {0, 2, 5.0},
        {1, 1, 3.0},
        {2, 0, 1.0},
        {2, 2, 4.0},
    };
    CSRMatrix csr(3, 3, triplets);
    CSCMatrix csc(3, 3, triplets);
    std::vector<double> x = {2.0, 3.0, 1.0};
    EXPECT_EQ(csc.multiply(x), csr.multiply(x));
}

TEST(CSCMatrixTransposeSpMVTest, BasicTransposeMultiply) {
    CSCMatrix m(
        3, 3,
        {
            {0, 0, 2.0},
            {0, 2, 5.0},
            {1, 1, 3.0},
            {2, 0, 1.0},
            {2, 2, 4.0},
        });
    std::vector<double> x = {2.0, 3.0, 1.0};
    std::vector<double> y = m.transposeMultiply(x);
    ASSERT_EQ(y.size(), 3u);
    EXPECT_DOUBLE_EQ(y[0], 5.0);
    EXPECT_DOUBLE_EQ(y[1], 9.0);
    EXPECT_DOUBLE_EQ(y[2], 14.0);
}

TEST(CSCMatrixTransposeSpMVTest, IdentityMatrix) {
    CSCMatrix m(3, 3, {{0, 0, 1.0}, {1, 1, 1.0}, {2, 2, 1.0}});
    std::vector<double> y = m.transposeMultiply({4.0, -2.0, 7.0});
    ASSERT_EQ(y.size(), 3u);
    EXPECT_DOUBLE_EQ(y[0], 4.0);
    EXPECT_DOUBLE_EQ(y[1], -2.0);
    EXPECT_DOUBLE_EQ(y[2], 7.0);
}

TEST(CSCMatrixTransposeSpMVTest, ZeroMatrix) {
    CSCMatrix m(3, 3, {});
    std::vector<double> y = m.transposeMultiply({1.0, 2.0, 3.0});
    ASSERT_EQ(y.size(), 3u);
    EXPECT_DOUBLE_EQ(y[0], 0.0);
    EXPECT_DOUBLE_EQ(y[1], 0.0);
    EXPECT_DOUBLE_EQ(y[2], 0.0);
}

TEST(CSCMatrixTransposeSpMVTest, SingleNonzero) {
    CSCMatrix m(2, 3, {{1, 2, 4.0}});
    std::vector<double> y = m.transposeMultiply({5.0, 6.0});
    ASSERT_EQ(y.size(), 3u);
    EXPECT_DOUBLE_EQ(y[0], 0.0);
    EXPECT_DOUBLE_EQ(y[1], 0.0);
    EXPECT_DOUBLE_EQ(y[2], 24.0);
}

TEST(CSCMatrixTransposeSpMVTest, MultipleRowsAndColumns) {
    CSCMatrix m(
        3, 4,
        {
            {0, 0, 1.0},
            {0, 3, 2.0},
            {1, 1, 3.0},
            {1, 2, 4.0},
            {2, 3, 5.0},
        });
    std::vector<double> y = m.transposeMultiply({2.0, 3.0, 4.0});
    ASSERT_EQ(y.size(), 4u);
    EXPECT_DOUBLE_EQ(y[0], 2.0);   // 1*2
    EXPECT_DOUBLE_EQ(y[1], 9.0);   // 3*3
    EXPECT_DOUBLE_EQ(y[2], 12.0);  // 4*3
    EXPECT_DOUBLE_EQ(y[3], 24.0);  // 2*2 + 5*4
}

TEST(CSCMatrixTransposeSpMVTest, NonSquareMatrix) {
    CSCMatrix m(2, 4, {{0, 1, 2.0}, {1, 3, 5.0}});
    std::vector<double> y = m.transposeMultiply({3.0, 4.0});
    ASSERT_EQ(y.size(), 4u);
    EXPECT_DOUBLE_EQ(y[0], 0.0);
    EXPECT_DOUBLE_EQ(y[1], 6.0);
    EXPECT_DOUBLE_EQ(y[2], 0.0);
    EXPECT_DOUBLE_EQ(y[3], 20.0);
}

TEST(CSCMatrixTransposeSpMVTest, NegativeCoefficients) {
    CSCMatrix m(2, 2, {{0, 0, -1.0}, {0, 1, 3.0}, {1, 1, -2.5}});
    std::vector<double> y = m.transposeMultiply({2.0, 4.0});
    ASSERT_EQ(y.size(), 2u);
    EXPECT_DOUBLE_EQ(y[0], -2.0);  // -1*2
    EXPECT_DOUBLE_EQ(y[1], -4.0);  // 3*2 + -2.5*4
}

TEST(CSCMatrixTransposeSpMVTest, NegativeVectorValues) {
    CSCMatrix m(2, 2, {{0, 0, 2.0}, {1, 1, -3.0}});
    std::vector<double> y = m.transposeMultiply({-1.0, -2.0});
    ASSERT_EQ(y.size(), 2u);
    EXPECT_DOUBLE_EQ(y[0], -2.0);
    EXPECT_DOUBLE_EQ(y[1], 6.0);
}

TEST(CSCMatrixTransposeSpMVTest, ZeroEntriesInVector) {
    CSCMatrix m(2, 3, {{0, 0, 5.0}, {0, 2, 7.0}, {1, 1, -4.0}});
    std::vector<double> y = m.transposeMultiply({2.0, 0.0});
    ASSERT_EQ(y.size(), 3u);
    EXPECT_DOUBLE_EQ(y[0], 10.0);
    EXPECT_DOUBLE_EQ(y[1], 0.0);
    EXPECT_DOUBLE_EQ(y[2], 14.0);
}

TEST(CSCMatrixTransposeSpMVTest, EmptyMatrix) {
    CSCMatrix m;
    std::vector<double> y = m.transposeMultiply({});
    EXPECT_TRUE(y.empty());
}

TEST(CSCMatrixTransposeSpMVTest, DimensionMismatchThrows) {
    CSCMatrix m(3, 4, {{0, 0, 1.0}});
    EXPECT_THROW(m.transposeMultiply({1.0, 2.0}), std::invalid_argument);
    EXPECT_THROW(m.transposeMultiply({1.0, 2.0, 3.0, 4.0}), std::invalid_argument);
}

TEST(CSCMatrixTransposeSpMVTest, LargeValues) {
    CSCMatrix m(2, 1, {{0, 0, 1.0e300}, {1, 0, -1.0e300}});
    std::vector<double> y = m.transposeMultiply({2.0, 1.0});
    ASSERT_EQ(y.size(), 1u);
    EXPECT_DOUBLE_EQ(y[0], 1.0e300);
}

TEST(CSCMatrixTransposeSpMVTest, CrossCheckWithCSR) {
    const std::vector<Triplet> triplets = {
        {0, 0, 2.0},
        {0, 2, 5.0},
        {1, 1, 3.0},
        {2, 0, 1.0},
        {2, 2, 4.0},
    };
    CSRMatrix csr(3, 3, triplets);
    CSCMatrix csc(3, 3, triplets);
    std::vector<double> x = {2.0, 3.0, 1.0};
    EXPECT_EQ(csc.transposeMultiply(x), csr.transposeMultiply(x));
}

TEST(CSCMatrixTransposeSpMVTest, CrossCheckNonSquareManual) {
    const std::vector<Triplet> triplets = {
        {0, 0, 1.0},
        {0, 2, 3.0},
        {1, 1, -2.0},
        {1, 3, 4.0},
    };
    CSCMatrix m(2, 4, triplets);
    std::vector<double> x = {2.0, -3.0};
    std::vector<double> y = m.transposeMultiply(x);
    ASSERT_EQ(y.size(), 4u);
    EXPECT_DOUBLE_EQ(y[0], 2.0);   // 1*2
    EXPECT_DOUBLE_EQ(y[1], 6.0);   // -2*-3
    EXPECT_DOUBLE_EQ(y[2], 6.0);   // 3*2
    EXPECT_DOUBLE_EQ(y[3], -12.0); // 4*-3
}
