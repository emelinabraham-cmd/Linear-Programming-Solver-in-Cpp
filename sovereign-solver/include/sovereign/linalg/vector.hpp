#pragma once

#include <cstddef>
#include <vector>

namespace sovereign::linalg {

// Dense vector utilities.
//
// These operate on std::vector<double> to stay consistent with the dense
// vectors already returned by the sparse matrix-vector routines. They form the
// small building blocks (dot, scale, axpy, norm) that future optimization
// algorithms will rely on.

// Computes a^T b = sum(a[i] * b[i]).
// Throws std::invalid_argument if a.size() != b.size().
double dot(const std::vector<double>& a, const std::vector<double>& b);

// Computes x <- alpha * x in place.
void scale(double alpha, std::vector<double>& x);

// Computes y <- alpha * x + y in place.
// Throws std::invalid_argument if x.size() != y.size().
void axpy(double alpha, const std::vector<double>& x, std::vector<double>& y);

// Computes ||x||_2 = sqrt(sum(x[i] * x[i])).
double norm2(const std::vector<double>& x);

} // namespace sovereign::linalg
