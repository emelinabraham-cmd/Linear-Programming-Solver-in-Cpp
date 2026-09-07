#include "sovereign/linalg/csr_matrix.hpp"

#include <map>
#include <stdexcept>
#include <string>

namespace sovereign::linalg {

CSRMatrix::CSRMatrix()
    : rows_(0), cols_(0), values_(), column_indices_(), row_offsets_(1, 0) {}

CSRMatrix::CSRMatrix(std::size_t rows, std::size_t cols,
                     std::vector<Triplet> triplets)
    : rows_(rows), cols_(cols) {
    for (const auto& t : triplets) {
        if (t.row >= rows_ || t.column >= cols_) {
            throw std::out_of_range(
                "Triplet index (" + std::to_string(t.row) + ", " +
                std::to_string(t.column) +
                ") is out of range for a " + std::to_string(rows_) + "x" +
                std::to_string(cols_) + " matrix.");
        }
    }

    std::map<std::pair<std::size_t, std::size_t>, double> accumulated;
    for (const auto& t : triplets) {
        accumulated[{t.row, t.column}] += t.value;
    }

    values_.reserve(accumulated.size());
    column_indices_.reserve(accumulated.size());
    row_offsets_.assign(rows_ + 1, 0);

    for (const auto& entry : accumulated) {
        if (entry.second == 0.0) {
            continue;
        }
        values_.push_back(entry.second);
        column_indices_.push_back(entry.first.second);
        ++row_offsets_[entry.first.first + 1];
    }

    for (std::size_t i = 0; i < rows_; ++i) {
        row_offsets_[i + 1] += row_offsets_[i];
    }
}

std::size_t CSRMatrix::rows() const noexcept { return rows_; }

std::size_t CSRMatrix::cols() const noexcept { return cols_; }

std::size_t CSRMatrix::nonzeros() const noexcept { return values_.size(); }

const std::vector<double>& CSRMatrix::values() const noexcept { return values_; }

const std::vector<std::size_t>& CSRMatrix::columnIndices() const noexcept {
    return column_indices_;
}

const std::vector<std::size_t>& CSRMatrix::rowOffsets() const noexcept {
    return row_offsets_;
}

std::vector<double> CSRMatrix::multiply(const std::vector<double>& x) const {
    if (x.size() != cols_) {
        throw std::invalid_argument(
            "CSR multiply: vector size " + std::to_string(x.size()) +
            " does not match matrix column count " + std::to_string(cols_) + ".");
    }

    std::vector<double> y(rows_, 0.0);
    for (std::size_t row = 0; row < rows_; ++row) {
        double sum = 0.0;
        for (std::size_t i = row_offsets_[row]; i < row_offsets_[row + 1]; ++i) {
            sum += values_[i] * x[column_indices_[i]];
        }
        y[row] = sum;
    }
    return y;
}

std::vector<double> CSRMatrix::transposeMultiply(
    const std::vector<double>& x) const {
    if (x.size() != rows_) {
        throw std::invalid_argument(
            "CSR transposeMultiply: vector size " + std::to_string(x.size()) +
            " does not match matrix row count " + std::to_string(rows_) + ".");
    }

    std::vector<double> y(cols_, 0.0);
    for (std::size_t row = 0; row < rows_; ++row) {
        const double xr = x[row];
        if (xr == 0.0) {
            continue;
        }
        for (std::size_t i = row_offsets_[row]; i < row_offsets_[row + 1]; ++i) {
            y[column_indices_[i]] += values_[i] * xr;
        }
    }
    return y;
}

double CSRMatrix::coefficient(std::size_t row, std::size_t column) const {
    if (row >= rows_ || column >= cols_) {
        throw std::out_of_range(
            "coefficient(" + std::to_string(row) + ", " +
            std::to_string(column) +
            ") is out of range for a " + std::to_string(rows_) + "x" +
            std::to_string(cols_) + " matrix.");
    }

    const std::size_t begin = row_offsets_[row];
    const std::size_t end = row_offsets_[row + 1];
    for (std::size_t i = begin; i < end; ++i) {
        if (column_indices_[i] == column) {
            return values_[i];
        }
    }
    return 0.0;
}

} // namespace sovereign::linalg
