#include "sovereign/core/constraint.hpp"

#include <utility>

namespace sovereign::core {

Constraint::Constraint(std::string name, Coefficients coefficients,
                       ConstraintSense sense, double rhs)
    : name_(std::move(name)),
      coefficients_(std::move(coefficients)),
      sense_(sense),
      rhs_(rhs) {}

const std::string& Constraint::name() const noexcept { return name_; }

const Constraint::Coefficients& Constraint::coefficients() const noexcept {
    return coefficients_;
}

ConstraintSense Constraint::sense() const noexcept { return sense_; }

double Constraint::rhs() const noexcept { return rhs_; }

double Constraint::coefficient(const std::string& variableName) const noexcept {
    auto it = coefficients_.find(variableName);
    return it == coefficients_.end() ? 0.0 : it->second;
}

const char* constraintSenseToString(ConstraintSense sense) noexcept {
    switch (sense) {
        case ConstraintSense::LESS_EQUAL:
            return "<=";
        case ConstraintSense::EQUAL:
            return "=";
        case ConstraintSense::GREATER_EQUAL:
            return ">=";
    }
    return "?";
}

} // namespace sovereign::core
