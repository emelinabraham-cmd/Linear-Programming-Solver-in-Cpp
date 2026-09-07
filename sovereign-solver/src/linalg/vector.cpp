#include "sovereign/linalg/vector.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace sovereign::linalg {

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument(
            "dot: vector sizes differ (" + std::to_string(a.size()) + " vs " +
            std::to_string(b.size()) + ").");
    }

    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

void scale(double alpha, std::vector<double>& x) {
    for (double& xi : x) {
        xi *= alpha;
    }
}

void axpy(double alpha, const std::vector<double>& x, std::vector<double>& y) {
    if (x.size() != y.size()) {
        throw std::invalid_argument(
            "axpy: vector sizes differ (" + std::to_string(x.size()) + " vs " +
            std::to_string(y.size()) + ").");
    }

    for (std::size_t i = 0; i < y.size(); ++i) {
        y[i] += alpha * x[i];
    }
}

double norm2(const std::vector<double>& x) {
    double sum = 0.0;
    for (double xi : x) {
        sum += xi * xi;
    }
    return std::sqrt(sum);
}

} // namespace sovereign::linalg
