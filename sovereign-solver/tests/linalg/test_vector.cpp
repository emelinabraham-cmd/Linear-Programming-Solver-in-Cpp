#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "sovereign/linalg/vector.hpp"

using namespace sovereign::linalg;

TEST(VectorTest, EmptyVector) {
    std::vector<double> v;
    EXPECT_TRUE(v.empty());
    EXPECT_DOUBLE_EQ(dot(v, v), 0.0);
    EXPECT_DOUBLE_EQ(norm2(v), 0.0);
    scale(3.0, v);
    EXPECT_TRUE(v.empty());
}

TEST(VectorTest, Size) {
    std::vector<double> v = {1.0, 2.0, 3.0};
    EXPECT_EQ(v.size(), 3u);
}

TEST(VectorTest, ElementAccess) {
    std::vector<double> v = {4.0, 5.0, 6.0};
    EXPECT_DOUBLE_EQ(v[0], 4.0);
    EXPECT_DOUBLE_EQ(v[2], 6.0);
}

TEST(VectorTest, DotProduct) {
    std::vector<double> x = {1.0, 2.0, 3.0};
    std::vector<double> y = {4.0, 5.0, 6.0};
    EXPECT_DOUBLE_EQ(dot(x, y), 32.0);
}

TEST(VectorTest, DotProductNegativeValues) {
    std::vector<double> x = {1.0, -2.0, 3.0};
    std::vector<double> y = {-4.0, 5.0, -6.0};
    EXPECT_DOUBLE_EQ(dot(x, y), -32.0);
}

TEST(VectorTest, DotProductWithZeros) {
    std::vector<double> x = {0.0, 2.0, 0.0};
    std::vector<double> y = {5.0, 0.0, 3.0};
    EXPECT_DOUBLE_EQ(dot(x, y), 0.0);
}

TEST(VectorTest, DotProductDimensionMismatch) {
    std::vector<double> x = {1.0, 2.0};
    std::vector<double> y = {1.0, 2.0, 3.0};
    EXPECT_THROW(dot(x, y), std::invalid_argument);
}

TEST(VectorTest, Scaling) {
    std::vector<double> x = {1.0, 2.0, 3.0};
    scale(2.0, x);
    EXPECT_DOUBLE_EQ(x[0], 2.0);
    EXPECT_DOUBLE_EQ(x[1], 4.0);
    EXPECT_DOUBLE_EQ(x[2], 6.0);
}

TEST(VectorTest, ScalingByZero) {
    std::vector<double> x = {1.0, 2.0, 3.0};
    scale(0.0, x);
    EXPECT_DOUBLE_EQ(x[0], 0.0);
    EXPECT_DOUBLE_EQ(x[1], 0.0);
    EXPECT_DOUBLE_EQ(x[2], 0.0);
}

TEST(VectorTest, ScalingByNegativeValue) {
    std::vector<double> x = {1.0, -2.0, 3.0};
    scale(-1.5, x);
    EXPECT_DOUBLE_EQ(x[0], -1.5);
    EXPECT_DOUBLE_EQ(x[1], 3.0);
    EXPECT_DOUBLE_EQ(x[2], -4.5);
}

TEST(VectorTest, AXPY) {
    std::vector<double> x = {1.0, 2.0, 3.0};
    std::vector<double> y = {4.0, 5.0, 6.0};
    axpy(2.0, x, y);
    EXPECT_DOUBLE_EQ(y[0], 6.0);
    EXPECT_DOUBLE_EQ(y[1], 9.0);
    EXPECT_DOUBLE_EQ(y[2], 12.0);
}

TEST(VectorTest, AXPYWithZeroAlpha) {
    std::vector<double> x = {1.0, 2.0, 3.0};
    std::vector<double> y = {4.0, 5.0, 6.0};
    axpy(0.0, x, y);
    EXPECT_DOUBLE_EQ(y[0], 4.0);
    EXPECT_DOUBLE_EQ(y[1], 5.0);
    EXPECT_DOUBLE_EQ(y[2], 6.0);
}

TEST(VectorTest, AXPYWithNegativeAlpha) {
    std::vector<double> x = {1.0, 2.0, 3.0};
    std::vector<double> y = {4.0, 5.0, 6.0};
    axpy(-1.0, x, y);
    EXPECT_DOUBLE_EQ(y[0], 3.0);
    EXPECT_DOUBLE_EQ(y[1], 3.0);
    EXPECT_DOUBLE_EQ(y[2], 3.0);
}

TEST(VectorTest, AXPYDimensionMismatch) {
    std::vector<double> x = {1.0, 2.0};
    std::vector<double> y = {1.0, 2.0, 3.0};
    EXPECT_THROW(axpy(1.0, x, y), std::invalid_argument);
}

TEST(VectorTest, EuclideanNorm) {
    std::vector<double> x = {3.0, 4.0};
    EXPECT_DOUBLE_EQ(norm2(x), 5.0);
}

TEST(VectorTest, NormOfZeroVector) {
    std::vector<double> x = {0.0, 0.0, 0.0};
    EXPECT_DOUBLE_EQ(norm2(x), 0.0);
}

TEST(VectorTest, NormWithNegativeValues) {
    std::vector<double> x = {-3.0, -4.0};
    EXPECT_DOUBLE_EQ(norm2(x), 5.0);
}

TEST(VectorTest, KnownManuallyCalculatedResult) {
    std::vector<double> x = {1.0, 2.0, 3.0};
    std::vector<double> y = {4.0, 5.0, 6.0};
    EXPECT_DOUBLE_EQ(dot(x, y), 32.0);

    axpy(2.0, x, y);
    EXPECT_DOUBLE_EQ(y[0], 6.0);
    EXPECT_DOUBLE_EQ(y[1], 9.0);
    EXPECT_DOUBLE_EQ(y[2], 12.0);

    std::vector<double> v = {3.0, 4.0};
    EXPECT_DOUBLE_EQ(norm2(v), 5.0);
}
