#include "sovereign/linalg/csc_matrix.hpp"

#include <map>
#include <stdexcept>
#include <string>

namespace sovereign::linalg {

CSCMatrix::CSCMatrix()
    : rows_(0), cols_(0), values_(), row_indices_(), column_offsets_(1, 0) {}

CSCMatrix::CSCMatrix(std::size_t rows, std::size_t cols,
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
        accumulated[{t.column, t.row}] += t.value;
    }

    values_.reserve(accumulated.size());
    row_indices_.reserve(accumulated.size());
    column_offsets_.assign(cols_ + 1, 0);

    for (const auto& entry : accumulated) {
        if (entry.second == 0.0) {
            continue;
        }
        values_.push_back(entry.second);
        row_indices_.push_back(entry.first.second);
        ++column_offsets_[entry.first.first + 1];
    }

    for (std::size_t i = 0; i < cols_; ++i) {
        column_offsets_[i + 1] += column_offsets_[i];
    }
}

std::size_t CSCMatrix::rows() const noexcept { return rows_; }

std::size_t CSCMatrix::cols() const noexcept { return cols_; }

std::size_t CSCMatrix::nonzeros() const noexcept { return values_.size(); }

const std::vector<double>& CSCMatrix::values() const noexcept { return values_; }

const std::vector<std::size_t>& CSCMatrix::rowIndices() const noexcept {
    return row_indices_;
}

const std::vector<std::size_t>& CSCMatrix::columnOffsets() const noexcept {
    return column_offsets_;
}

std::vector<double> CSCMatrix::multiply(const std::vector<double>& x) const {
    if (x.size() != cols_) {
        throw std::invalid_argument(
            "CSC multiply: vector size " + std::to_string(x.size()) +
            " does not match matrix column count " + std::to_string(cols_) + ".");
    }

    std::vector<double> y(rows_, 0.0);
    for (std::size_t col = 0; col < cols_; ++col) {
        const double xc = x[col];
        if (xc == 0.0) {
            continue;
        }
        for (std::size_t i = column_offsets_[col]; i < column_offsets_[col + 1];
             ++i) {
            y[row_indices_[i]] += values_[i] * xc;
        }
    }
    return y;
}

std::vector<double> CSCMatrix::transposeMultiply(
    const std::vector<double>& x) const {
    if (x.size() != rows_) {
        throw std::invalid_argument(
            "CSC transposeMultiply: vector size " + std::to_string(x.size()) +
            " does not match matrix row count " + std::to_string(rows_) + ".");
    }

    std::vector<double> y(cols_, 0.0);
    for (std::size_t col = 0; col < cols_; ++col) {
        double sum = 0.0;
        for (std::size_t i = column_offsets_[col]; i < column_offsets_[col + 1];
             ++i) {
            sum += values_[i] * x[row_indices_[i]];
        }
        y[col] = sum;
    }
    return y;
}

double CSCMatrix::coefficient(std::size_t row, std::size_t column) const {
    if (row >= rows_ || column >= cols_) {
        throw std::out_of_range(
            "coefficient(" + std::to_string(row) + ", " +
            std::to_string(column) +
            ") is out of range for a " + std::to_string(rows_) + "x" +
            std::to_string(cols_) + " matrix.");
    }

    const std::size_t begin = column_offsets_[column];
    const std::size_t end = column_offsets_[column + 1];
    for (std::size_t i = begin; i < end; ++i) {
        if (row_indices_[i] == row) {
            return values_[i];
        }
    }
    return 0.0;
}

} // namespace sovereign::linalg
