#include "sovereign/lp/basis.hpp"

#include <stdexcept>
#include <string>

namespace sovereign::lp {

Basis::Basis(const Matrix& A, const std::vector<std::size_t>& basic_indices)
    : rows_(A.size()),
      cols_(A.empty() ? 0 : A.front().size()),
      A_(A),
      basic_indices_(basic_indices),
      basic_position_(cols_, not_basic_) {
    if (rows_ == 0) {
        throw std::invalid_argument("Basis: constraint matrix A has zero rows.");
    }
    if (cols_ == 0) {
        throw std::invalid_argument(
            "Basis: constraint matrix A has zero columns.");
    }

    for (const auto& row : A_) {
        if (row.size() != cols_) {
            throw std::invalid_argument(
                "Basis: constraint matrix A is not rectangular.");
        }
    }

    if (basic_indices_.size() != rows_) {
        throw std::invalid_argument(
            "Basis: expected " + std::to_string(rows_) +
            " basic variables for a matrix with " + std::to_string(rows_) +
            " rows, got " + std::to_string(basic_indices_.size()) + ".");
    }

    for (std::size_t position = 0; position < basic_indices_.size(); ++position) {
        const std::size_t column = basic_indices_[position];
        if (column >= cols_) {
            throw std::out_of_range(
                "Basis: basic index " + std::to_string(column) +
                " is out of range for a matrix with " + std::to_string(cols_) +
                " columns.");
        }
        if (basic_position_[column] != not_basic_) {
            throw std::invalid_argument(
                "Basis: basic index " + std::to_string(column) +
                " is duplicated.");
        }
        basic_position_[column] = position;
    }
}

std::size_t Basis::rowCount() const noexcept { return rows_; }

std::size_t Basis::columnCount() const noexcept { return cols_; }

std::size_t Basis::basisSize() const noexcept { return basic_indices_.size(); }

const std::vector<std::size_t>& Basis::basicIndices() const noexcept {
    return basic_indices_;
}

bool Basis::isBasic(std::size_t column) const {
    if (column >= cols_) {
        throw std::out_of_range(
            "Basis::isBasic: column " + std::to_string(column) +
            " is out of range for a matrix with " + std::to_string(cols_) +
            " columns.");
    }
    return basic_position_[column] != not_basic_;
}

bool Basis::isNonBasic(std::size_t column) const {
    if (column >= cols_) {
        throw std::out_of_range(
            "Basis::isNonBasic: column " + std::to_string(column) +
            " is out of range for a matrix with " + std::to_string(cols_) +
            " columns.");
    }
    return basic_position_[column] == not_basic_;
}

std::size_t Basis::basicPosition(std::size_t column) const {
    if (column >= cols_) {
        throw std::out_of_range(
            "Basis::basicPosition: column " + std::to_string(column) +
            " is out of range for a matrix with " + std::to_string(cols_) +
            " columns.");
    }
    const std::size_t position = basic_position_[column];
    if (position == not_basic_) {
        throw std::out_of_range(
            "Basis::basicPosition: column " + std::to_string(column) +
            " is not a basic variable.");
    }
    return position;
}

Basis::Matrix Basis::basisMatrix() const {
    Matrix B(rows_, std::vector<double>(basic_indices_.size(), 0.0));
    for (std::size_t row = 0; row < rows_; ++row) {
        for (std::size_t position = 0; position < basic_indices_.size();
             ++position) {
            B[row][position] = A_[row][basic_indices_[position]];
        }
    }
    return B;
}

void Basis::replaceBasicVariable(std::size_t position,
                                 std::size_t entering_column) {
    if (position >= basic_indices_.size()) {
        throw std::out_of_range(
            "Basis::replaceBasicVariable: position " + std::to_string(position) +
            " is out of range for a basis of size " +
            std::to_string(basic_indices_.size()) + ".");
    }
    if (entering_column >= cols_) {
        throw std::out_of_range(
            "Basis::replaceBasicVariable: entering column " +
            std::to_string(entering_column) +
            " is out of range for a matrix with " + std::to_string(cols_) +
            " columns.");
    }
    if (basic_position_[entering_column] != not_basic_) {
        throw std::invalid_argument(
            "Basis::replaceBasicVariable: entering column " +
            std::to_string(entering_column) + " is already basic.");
    }

    const std::size_t leaving_column = basic_indices_[position];
    basic_position_[leaving_column] = not_basic_;
    basic_indices_[position] = entering_column;
    basic_position_[entering_column] = position;
}

} // namespace sovereign::lp
