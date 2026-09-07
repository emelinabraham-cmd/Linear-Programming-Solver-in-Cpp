#pragma once

#include <string>
#include <unordered_map>

namespace sovereign::core {

enum class ConstraintSense {
    LESS_EQUAL,
    EQUAL,
    GREATER_EQUAL
};

class Constraint {
public:
    using Coefficients = std::unordered_map<std::string, double>;

    Constraint(std::string name, Coefficients coefficients,
               ConstraintSense sense, double rhs);

    const std::string& name() const noexcept;
    const Coefficients& coefficients() const noexcept;
    ConstraintSense sense() const noexcept;
    double rhs() const noexcept;

    double coefficient(const std::string& variableName) const noexcept;

private:
    std::string name_;
    Coefficients coefficients_;
    ConstraintSense sense_;
    double rhs_;
};

const char* constraintSenseToString(ConstraintSense sense) noexcept;

} // namespace sovereign::core
