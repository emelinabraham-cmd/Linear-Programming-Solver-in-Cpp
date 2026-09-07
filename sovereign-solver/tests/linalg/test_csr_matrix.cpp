#include <gtest/gtest.h>

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "sovereign/linalg/csr_matrix.hpp"

using namespace sovereign::linalg;

namespace {

const CSRMatrix& example() {
    static const CSRMatrix m(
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

TEST(CSRMatrixTest, EmptyMatrix) {
    CSRMatrix m;
    EXPECT_EQ(m.rows(), 0u);
    EXPECT_EQ(m.cols(), 0u);
    EXPECT_EQ(m.nonzeros(), 0u);
    EXPECT_TRUE(m.values().empty());
    EXPECT_TRUE(m.columnIndices().empty());
    ASSERT_EQ(m.rowOffsets().size(), 1u);
    EXPECT_EQ(m.rowOffsets()[0], 0u);
}

TEST(CSRMatrixTest, ZeroMatrix) {
    CSRMatrix m(3, 3, {});
    EXPECT_EQ(m.rows(), 3u);
    EXPECT_EQ(m.cols(), 3u);
    EXPECT_EQ(m.nonzeros(), 0u);
    EXPECT_TRUE(m.values().empty());
    EXPECT_TRUE(m.columnIndices().empty());
    ASSERT_EQ(m.rowOffsets().size(), 4u);
    EXPECT_EQ(m.rowOffsets()[0], 0u);
    EXPECT_EQ(m.rowOffsets()[1], 0u);
    EXPECT_EQ(m.rowOffsets()[2], 0u);
    EXPECT_EQ(m.rowOffsets()[3], 0u);
    EXPECT_DOUBLE_EQ(m.coefficient(0, 0), 0.0);
    EXPECT_DOUBLE_EQ(m.coefficient(2, 2), 0.0);
}

TEST(CSRMatrixTest, SingleNonzero) {
    CSRMatrix m(2, 3, {{1, 2, 4.0}});
    EXPECT_EQ(m.nonzeros(), 1u);
    ASSERT_EQ(m.rowOffsets().size(), 3u);
    EXPECT_EQ(m.rowOffsets(), (std::vector<std::size_t>{0, 0, 1}));
    EXPECT_DOUBLE_EQ(m.values()[0], 4.0);
    EXPECT_EQ(m.columnIndices()[0], 2u);
    EXPECT_DOUBLE_EQ(m.coefficient(1, 2), 4.0);
    EXPECT_DOUBLE_EQ(m.coefficient(0, 0), 0.0);
}

TEST(CSRMatrixTest, MultipleNonzeros) {
    CSRMatrix m(1, 5, {{0, 1, 1.0}, {0, 3, 3.0}, {0, 4, -7.0}});
    EXPECT_EQ(m.nonzeros(), 3u);
    ASSERT_EQ(m.rowOffsets().size(), 2u);
    EXPECT_EQ(m.rowOffsets(), (std::vector<std::size_t>{0, 3}));
    EXPECT_EQ(m.columnIndices(), (std::vector<std::size_t>{1, 3, 4}));
    EXPECT_DOUBLE_EQ(m.coefficient(0, 1), 1.0);
    EXPECT_DOUBLE_EQ(m.coefficient(0, 3), 3.0);
    EXPECT_DOUBLE_EQ(m.coefficient(0, 4), -7.0);
    EXPECT_DOUBLE_EQ(m.coefficient(0, 0), 0.0);
}

TEST(CSRMatrixTest, MultipleRows) {
    const CSRMatrix& m = example();
    EXPECT_EQ(m.rows(), 3u);
    EXPECT_EQ(m.cols(), 4u);
    EXPECT_EQ(m.nonzeros(), 4u);
    EXPECT_EQ(m.rowOffsets(), (std::vector<std::size_t>{0, 2, 3, 4}));
    EXPECT_EQ(m.columnIndices(), (std::vector<std::size_t>{0, 3, 2, 0}));
    EXPECT_DOUBLE_EQ(m.coefficient(0, 0), 2.0);
    EXPECT_DOUBLE_EQ(m.coefficient(0, 3), 5.0);
    EXPECT_DOUBLE_EQ(m.coefficient(1, 2), 3.0);
    EXPECT_DOUBLE_EQ(m.coefficient(2, 0), 1.0);
}

TEST(CSRMatrixTest, ElementLookup) {
    const CSRMatrix& m = example();
    EXPECT_DOUBLE_EQ(m.coefficient(0, 0), 2.0);
    EXPECT_DOUBLE_EQ(m.coefficient(0, 1), 0.0);
    EXPECT_DOUBLE_EQ(m.coefficient(0, 3), 5.0);
    EXPECT_DOUBLE_EQ(m.coefficient(1, 2), 3.0);
    EXPECT_DOUBLE_EQ(m.coefficient(2, 0), 1.0);
    EXPECT_DOUBLE_EQ(m.coefficient(2, 3), 0.0);
}

TEST(CSRMatrixTest, NegativeValues) {
    CSRMatrix m(2, 2, {{0, 0, -1.0}, {1, 1, -2.5}});
    EXPECT_EQ(m.nonzeros(), 2u);
    EXPECT_DOUBLE_EQ(m.coefficient(0, 0), -1.0);
    EXPECT_DOUBLE_EQ(m.coefficient(1, 1), -2.5);
    EXPECT_DOUBLE_EQ(m.values()[0], -1.0);
    EXPECT_DOUBLE_EQ(m.values()[1], -2.5);
}

TEST(CSRMatrixTest, DuplicateTripletAccumulation) {
    CSRMatrix m(2, 2, {{0, 1, 3.0}, {0, 1, 2.0}, {0, 1, -1.0}});
    EXPECT_EQ(m.nonzeros(), 1u);
    EXPECT_EQ(m.rowOffsets(), (std::vector<std::size_t>{0, 1, 1}));
    EXPECT_EQ(m.columnIndices(), (std::vector<std::size_t>{1}));
    EXPECT_DOUBLE_EQ(m.coefficient(0, 1), 4.0);
}

TEST(CSRMatrixTest, DuplicateTripletsCancelToZero) {
    CSRMatrix m(1, 1, {{0, 0, 2.0}, {0, 0, -2.0}});
    EXPECT_EQ(m.nonzeros(), 0u);
    EXPECT_EQ(m.rowOffsets(), (std::vector<std::size_t>{0, 0}));
    EXPECT_DOUBLE_EQ(m.coefficient(0, 0), 0.0);
}

TEST(CSRMatrixTest, ZeroValueTripletsDropped) {
    CSRMatrix m(2, 2, {{0, 0, 0.0}, {1, 1, 0.0}, {1, 0, 5.0}});
    EXPECT_EQ(m.nonzeros(), 1u);
    EXPECT_EQ(m.columnIndices(), (std::vector<std::size_t>{0}));
    EXPECT_DOUBLE_EQ(m.coefficient(1, 0), 5.0);
    EXPECT_DOUBLE_EQ(m.coefficient(0, 0), 0.0);
}

TEST(CSRMatrixTest, CorrectRowOffsets) {
    const CSRMatrix& m = example();
    ASSERT_EQ(m.rowOffsets().size(), m.rows() + 1u);
    EXPECT_EQ(m.rowOffsets()[0], 0u);
    EXPECT_EQ(m.rowOffsets().back(), m.nonzeros());
    EXPECT_EQ(m.rowOffsets(), (std::vector<std::size_t>{0, 2, 3, 4}));
}

TEST(CSRMatrixTest, CorrectNonzeroCount) {
    const CSRMatrix& m = example();
    EXPECT_EQ(m.nonzeros(), m.values().size());
    EXPECT_EQ(m.nonzeros(), m.columnIndices().size());
    EXPECT_EQ(m.nonzeros(), m.rowOffsets().back());
}

TEST(CSRMatrixTest, ColumnIndicesMatchValues) {
    CSRMatrix m(2, 3, {{0, 2, 9.0}, {1, 0, -4.0}});
    EXPECT_DOUBLE_EQ(m.values()[0], 9.0);
    EXPECT_EQ(m.columnIndices()[0], 2u);
    EXPECT_DOUBLE_EQ(m.values()[1], -4.0);
    EXPECT_EQ(m.columnIndices()[1], 0u);
}

TEST(CSRMatrixTest, OutOfRangeTripletThrows) {
    EXPECT_THROW(CSRMatrix(2, 2, {{2, 0, 1.0}}), std::out_of_range);
    EXPECT_THROW(CSRMatrix(2, 2, {{0, 2, 1.0}}), std::out_of_range);
}

TEST(CSRMatrixTest, OutOfRangeLookupThrows) {
    const CSRMatrix& m = example();
    EXPECT_THROW(m.coefficient(3, 0), std::out_of_range);
    EXPECT_THROW(m.coefficient(0, 4), std::out_of_range);
}

TEST(CSRMatrixSpMVTest, BasicMultiply) {
    CSRMatrix m(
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

TEST(CSRMatrixSpMVTest, IdentityMatrix) {
    CSRMatrix m(3, 3, {{0, 0, 1.0}, {1, 1, 1.0}, {2, 2, 1.0}});
    std::vector<double> y = m.multiply({4.0, -2.0, 7.0});
    ASSERT_EQ(y.size(), 3u);
    EXPECT_DOUBLE_EQ(y[0], 4.0);
    EXPECT_DOUBLE_EQ(y[1], -2.0);
    EXPECT_DOUBLE_EQ(y[2], 7.0);
}

TEST(CSRMatrixSpMVTest, ZeroMatrix) {
    CSRMatrix m(3, 3, {});
    std::vector<double> y = m.multiply({1.0, 2.0, 3.0});
    ASSERT_EQ(y.size(), 3u);
    EXPECT_DOUBLE_EQ(y[0], 0.0);
    EXPECT_DOUBLE_EQ(y[1], 0.0);
    EXPECT_DOUBLE_EQ(y[2], 0.0);
}

TEST(CSRMatrixSpMVTest, SingleNonzero) {
    CSRMatrix m(2, 3, {{1, 2, 4.0}});
    std::vector<double> y = m.multiply({1.0, 2.0, 3.0});
    ASSERT_EQ(y.size(), 2u);
    EXPECT_DOUBLE_EQ(y[0], 0.0);
    EXPECT_DOUBLE_EQ(y[1], 12.0);
}

TEST(CSRMatrixSpMVTest, MultipleRowsAndColumns) {
    CSRMatrix m(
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

TEST(CSRMatrixSpMVTest, NonSquareMatrix) {
    CSRMatrix m(2, 4, {{0, 1, 2.0}, {1, 3, 5.0}});
    std::vector<double> y = m.multiply({1.0, 2.0, 3.0, 4.0});
    ASSERT_EQ(y.size(), 2u);
    EXPECT_DOUBLE_EQ(y[0], 4.0);
    EXPECT_DOUBLE_EQ(y[1], 20.0);
}

TEST(CSRMatrixSpMVTest, NegativeCoefficients) {
    CSRMatrix m(2, 2, {{0, 0, -1.0}, {0, 1, 3.0}, {1, 1, -2.5}});
    std::vector<double> y = m.multiply({2.0, 4.0});
    ASSERT_EQ(y.size(), 2u);
    EXPECT_DOUBLE_EQ(y[0], 10.0);  // -1*2 + 3*4
    EXPECT_DOUBLE_EQ(y[1], -10.0); // -2.5*4
}

TEST(CSRMatrixSpMVTest, NegativeVectorValues) {
    CSRMatrix m(2, 2, {{0, 0, 2.0}, {1, 1, -3.0}});
    std::vector<double> y = m.multiply({-1.0, -2.0});
    ASSERT_EQ(y.size(), 2u);
    EXPECT_DOUBLE_EQ(y[0], -2.0);
    EXPECT_DOUBLE_EQ(y[1], 6.0);
}

TEST(CSRMatrixSpMVTest, ZeroEntriesInVector) {
    CSRMatrix m(2, 3, {{0, 0, 5.0}, {0, 2, 7.0}, {1, 1, -4.0}});
    std::vector<double> y = m.multiply({2.0, 0.0, 0.0});
    ASSERT_EQ(y.size(), 2u);
    EXPECT_DOUBLE_EQ(y[0], 10.0);
    EXPECT_DOUBLE_EQ(y[1], 0.0);
}

TEST(CSRMatrixSpMVTest, EmptyMatrix) {
    CSRMatrix m;
    std::vector<double> y = m.multiply({});
    EXPECT_TRUE(y.empty());
}

TEST(CSRMatrixSpMVTest, DimensionMismatchThrows) {
    CSRMatrix m(3, 4, {{0, 0, 1.0}});
    EXPECT_THROW(m.multiply({1.0, 2.0, 3.0}), std::invalid_argument);
    EXPECT_THROW(m.multiply({1.0, 2.0, 3.0, 4.0, 5.0}), std::invalid_argument);
}

TEST(CSRMatrixSpMVTest, LargeValues) {
    CSRMatrix m(1, 2, {{0, 0, 1.0e300}, {0, 1, -1.0e300}});
    std::vector<double> y = m.multiply({2.0, 1.0});
    ASSERT_EQ(y.size(), 1u);
    EXPECT_DOUBLE_EQ(y[0], 1.0e300);
}

TEST(CSRMatrixTransposeSpMVTest, BasicTransposeMultiply) {
    CSRMatrix m(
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

TEST(CSRMatrixTransposeSpMVTest, IdentityMatrix) {
    CSRMatrix m(3, 3, {{0, 0, 1.0}, {1, 1, 1.0}, {2, 2, 1.0}});
    std::vector<double> y = m.transposeMultiply({4.0, -2.0, 7.0});
    ASSERT_EQ(y.size(), 3u);
    EXPECT_DOUBLE_EQ(y[0], 4.0);
    EXPECT_DOUBLE_EQ(y[1], -2.0);
    EXPECT_DOUBLE_EQ(y[2], 7.0);
}

TEST(CSRMatrixTransposeSpMVTest, ZeroMatrix) {
    CSRMatrix m(3, 3, {});
    std::vector<double> y = m.transposeMultiply({1.0, 2.0, 3.0});
    ASSERT_EQ(y.size(), 3u);
    EXPECT_DOUBLE_EQ(y[0], 0.0);
    EXPECT_DOUBLE_EQ(y[1], 0.0);
    EXPECT_DOUBLE_EQ(y[2], 0.0);
}

TEST(CSRMatrixTransposeSpMVTest, SingleNonzero) {
    CSRMatrix m(2, 3, {{1, 2, 4.0}});
    std::vector<double> y = m.transposeMultiply({5.0, 6.0});
    ASSERT_EQ(y.size(), 3u);
    EXPECT_DOUBLE_EQ(y[0], 0.0);
    EXPECT_DOUBLE_EQ(y[1], 0.0);
    EXPECT_DOUBLE_EQ(y[2], 24.0);
}

TEST(CSRMatrixTransposeSpMVTest, MultipleRowsAndColumns) {
    CSRMatrix m(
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

TEST(CSRMatrixTransposeSpMVTest, NonSquareMatrix) {
    CSRMatrix m(2, 4, {{0, 1, 2.0}, {1, 3, 5.0}});
    std::vector<double> y = m.transposeMultiply({3.0, 4.0});
    ASSERT_EQ(y.size(), 4u);
    EXPECT_DOUBLE_EQ(y[0], 0.0);
    EXPECT_DOUBLE_EQ(y[1], 6.0);
    EXPECT_DOUBLE_EQ(y[2], 0.0);
    EXPECT_DOUBLE_EQ(y[3], 20.0);
}

TEST(CSRMatrixTransposeSpMVTest, NegativeCoefficients) {
    CSRMatrix m(2, 2, {{0, 0, -1.0}, {0, 1, 3.0}, {1, 1, -2.5}});
    std::vector<double> y = m.transposeMultiply({2.0, 4.0});
    ASSERT_EQ(y.size(), 2u);
    EXPECT_DOUBLE_EQ(y[0], -2.0);  // -1*2
    EXPECT_DOUBLE_EQ(y[1], -4.0);  // 3*2 + -2.5*4
}

TEST(CSRMatrixTransposeSpMVTest, NegativeVectorValues) {
    CSRMatrix m(2, 2, {{0, 0, 2.0}, {1, 1, -3.0}});
    std::vector<double> y = m.transposeMultiply({-1.0, -2.0});
    ASSERT_EQ(y.size(), 2u);
    EXPECT_DOUBLE_EQ(y[0], -2.0);
    EXPECT_DOUBLE_EQ(y[1], 6.0);
}

TEST(CSRMatrixTransposeSpMVTest, ZeroEntriesInVector) {
    CSRMatrix m(2, 3, {{0, 0, 5.0}, {0, 2, 7.0}, {1, 1, -4.0}});
    std::vector<double> y = m.transposeMultiply({2.0, 0.0});
    ASSERT_EQ(y.size(), 3u);
    EXPECT_DOUBLE_EQ(y[0], 10.0);
    EXPECT_DOUBLE_EQ(y[1], 0.0);
    EXPECT_DOUBLE_EQ(y[2], 14.0);
}

TEST(CSRMatrixTransposeSpMVTest, EmptyMatrix) {
    CSRMatrix m;
    std::vector<double> y = m.transposeMultiply({});
    EXPECT_TRUE(y.empty());
}

TEST(CSRMatrixTransposeSpMVTest, DimensionMismatchThrows) {
    CSRMatrix m(3, 4, {{0, 0, 1.0}});
    EXPECT_THROW(m.transposeMultiply({1.0, 2.0}), std::invalid_argument);
    EXPECT_THROW(m.transposeMultiply({1.0, 2.0, 3.0, 4.0}), std::invalid_argument);
}

TEST(CSRMatrixTransposeSpMVTest, LargeValues) {
    CSRMatrix m(2, 1, {{0, 0, 1.0e300}, {1, 0, -1.0e300}});
    std::vector<double> y = m.transposeMultiply({2.0, 1.0});
    ASSERT_EQ(y.size(), 1u);
    EXPECT_DOUBLE_EQ(y[0], 1.0e300);
}
