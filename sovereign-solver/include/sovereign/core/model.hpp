#pragma once

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#include "sovereign/core/constraint.hpp"
#include "sovereign/core/objective.hpp"
#include "sovereign/core/variable.hpp"

namespace sovereign::core {

class OptimizationModel {
public:
    OptimizationModel() = default;

    void setName(std::string name);
    const std::string& name() const noexcept;

    void addVariable(const Variable& variable);
    void addVariable(std::string name,
                     Variable::Bound lower = 0.0,
                     Variable::Bound upper = std::nullopt,
                     VariableType type = VariableType::CONTINUOUS);

    bool hasVariable(const std::string& name) const noexcept;
    const Variable& getVariable(const std::string& name) const;

    void addConstraint(const Constraint& constraint);
    bool hasConstraint(const std::string& name) const noexcept;
    const Constraint& getConstraint(const std::string& name) const;

    void setObjective(const Objective& objective);
    void setObjective(ObjectiveSense sense, Objective::Coefficients coefficients);
    const Objective& objective() const noexcept;

    std::size_t variableCount() const noexcept;
    std::size_t constraintCount() const noexcept;
    std::size_t nonzeroCount() const noexcept;

    const std::vector<std::string>& variableNames() const noexcept;
    const std::vector<std::string>& constraintNames() const noexcept;

private:
    void validateVariableReferences(
        const std::unordered_map<std::string, double>& coefficients) const;

    std::string name_;
    std::unordered_map<std::string, Variable> variables_;
    std::vector<std::string> variableOrder_;
    std::unordered_map<std::string, Constraint> constraints_;
    std::vector<std::string> constraintOrder_;
    Objective objective_;
};

} // namespace sovereign::core
