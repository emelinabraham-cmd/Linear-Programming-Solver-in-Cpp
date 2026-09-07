#include "sovereign/core/model.hpp"

#include <stdexcept>
#include <utility>

namespace sovereign::core {

void OptimizationModel::setName(std::string name) { name_ = std::move(name); }

const std::string& OptimizationModel::name() const noexcept { return name_; }

void OptimizationModel::addVariable(const Variable& variable) {
    const auto& name = variable.name();
    if (variables_.count(name) > 0) {
        throw std::invalid_argument("Variable '" + name + "' already exists.");
    }
    variables_.emplace(name, variable);
    variableOrder_.push_back(name);
}

void OptimizationModel::addVariable(std::string name, Variable::Bound lower,
                                    Variable::Bound upper, VariableType type) {
    addVariable(Variable(std::move(name), std::move(lower), std::move(upper), type));
}

bool OptimizationModel::hasVariable(const std::string& name) const noexcept {
    return variables_.count(name) > 0;
}

const Variable& OptimizationModel::getVariable(const std::string& name) const {
    auto it = variables_.find(name);
    if (it == variables_.end()) {
        throw std::out_of_range("Variable '" + name + "' does not exist.");
    }
    return it->second;
}

void OptimizationModel::addConstraint(const Constraint& constraint) {
    const auto& name = constraint.name();
    if (constraints_.count(name) > 0) {
        throw std::invalid_argument("Constraint '" + name + "' already exists.");
    }
    validateVariableReferences(constraint.coefficients());
    constraints_.emplace(name, constraint);
    constraintOrder_.push_back(name);
}

bool OptimizationModel::hasConstraint(const std::string& name) const noexcept {
    return constraints_.count(name) > 0;
}

const Constraint& OptimizationModel::getConstraint(const std::string& name) const {
    auto it = constraints_.find(name);
    if (it == constraints_.end()) {
        throw std::out_of_range("Constraint '" + name + "' does not exist.");
    }
    return it->second;
}

void OptimizationModel::setObjective(const Objective& objective) {
    validateVariableReferences(objective.coefficients());
    objective_ = objective;
}

void OptimizationModel::setObjective(ObjectiveSense sense,
                                     Objective::Coefficients coefficients) {
    setObjective(Objective(sense, std::move(coefficients)));
}

const Objective& OptimizationModel::objective() const noexcept { return objective_; }

std::size_t OptimizationModel::variableCount() const noexcept {
    return variables_.size();
}

std::size_t OptimizationModel::constraintCount() const noexcept {
    return constraints_.size();
}

std::size_t OptimizationModel::nonzeroCount() const noexcept {
    std::size_t count = 0;
    for (const auto& name : constraintOrder_) {
        const auto& coefficients = constraints_.at(name).coefficients();
        for (const auto& entry : coefficients) {
            if (entry.second != 0.0) {
                ++count;
            }
        }
    }
    return count;
}

const std::vector<std::string>& OptimizationModel::variableNames() const noexcept {
    return variableOrder_;
}

const std::vector<std::string>& OptimizationModel::constraintNames() const noexcept {
    return constraintOrder_;
}

void OptimizationModel::validateVariableReferences(
    const std::unordered_map<std::string, double>& coefficients) const {
    for (const auto& entry : coefficients) {
        if (!hasVariable(entry.first)) {
            throw std::invalid_argument("Reference to unknown variable '" +
                                        entry.first + "'.");
        }
    }
}

} // namespace sovereign::core
