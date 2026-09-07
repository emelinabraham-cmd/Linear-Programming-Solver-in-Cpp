#pragma once

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "sovereign/core/model.hpp"

namespace sovereign::io {

class MPSParseError : public std::runtime_error {
public:
    MPSParseError(const std::string& filename, int line,
                  const std::string& message);
};

struct RowDef {
    char type;        // 'N', 'E', 'L', or 'G'
    std::string name;
};

struct BoundState {
    std::optional<double> lower;  // nullopt = -infinity
    std::optional<double> upper;  // nullopt = +infinity
};

class MPSParser {
public:
    sovereign::core::OptimizationModel parse(const std::string& filename);

    const std::vector<RowDef>& rows() const noexcept;
    const std::vector<std::string>& columnVariables() const noexcept;
    double columnCoefficient(const std::string& variable,
                             const std::string& row) const;
    double rhsValue(const std::string& row) const;
    BoundState boundState(const std::string& variable) const;

private:
    std::vector<RowDef> rows_;
    std::vector<std::string> columnVariables_;
    std::unordered_map<std::string, std::size_t> columnIndex_;
    std::unordered_map<std::string,
                       std::unordered_map<std::string, double>> columnCoefficients_;
    std::unordered_map<std::string, double> rhsValues_;
    std::unordered_map<std::string, BoundState> bounds_;
};

} // namespace sovereign::io
