#include "sovereign/core/objective.hpp"

#include <utility>

namespace sovereign::core {

Objective::Objective() noexcept : sense_(ObjectiveSense::MINIMIZE) {}

Objective::Objective(ObjectiveSense sense, Coefficients coefficients)
    : sense_(sense), coefficients_(std::move(coefficients)) {}

ObjectiveSense Objective::sense() const noexcept { return sense_; }

const Objective::Coefficients& Objective::coefficients() const noexcept {
    return coefficients_;
}

double Objective::coefficient(const std::string& variableName) const noexcept {
    auto it = coefficients_.find(variableName);
    return it == coefficients_.end() ? 0.0 : it->second;
}

const char* objectiveSenseToString(ObjectiveSense sense) noexcept {
    switch (sense) {
        case ObjectiveSense::MINIMIZE:
            return "MINIMIZE";
        case ObjectiveSense::MAXIMIZE:
            return "MAXIMIZE";
    }
    return "?";
}

} // namespace sovereign::core
