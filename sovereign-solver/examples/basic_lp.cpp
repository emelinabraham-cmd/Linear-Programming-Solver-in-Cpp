#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>

#include "sovereign/core/constraint.hpp"
#include "sovereign/core/model.hpp"
#include "sovereign/core/objective.hpp"
#include "sovereign/core/variable.hpp"

using namespace sovereign::core;

namespace {

std::string boundToString(const Variable::Bound& bound) {
    if (bound.has_value()) {
        std::ostringstream oss;
        oss << *bound;
        return oss.str();
    }
    return "+inf";
}

std::string coefficientPrefix(double coefficient) {
    if (coefficient == 1.0) {
        return "";
    }
    if (coefficient == -1.0) {
        return "-";
    }
    std::ostringstream oss;
    oss << coefficient;
    return oss.str();
}

std::string linearExpression(
    const OptimizationModel& model,
    const std::unordered_map<std::string, double>& coefficients) {
    std::ostringstream oss;
    bool first = true;
    for (const auto& name : model.variableNames()) {
        auto it = coefficients.find(name);
        if (it == coefficients.end()) {
            continue;
        }
        if (!first) {
            oss << " + ";
        }
        oss << coefficientPrefix(it->second) << name;
        first = false;
    }
    return oss.str();
}

} // namespace

int main() {
    OptimizationModel model;

    model.addVariable("x", 0.0, std::nullopt);
    model.addVariable("y", 0.0, std::nullopt);

    model.addConstraint(Constraint("c1", {{"x", 2.0}, {"y", 1.0}},
                                   ConstraintSense::GREATER_EQUAL, 4.0));

    model.addConstraint(Constraint("c2", {{"x", 1.0}, {"y", 2.0}},
                                   ConstraintSense::GREATER_EQUAL, 3.0));

    model.setObjective(
        Objective(ObjectiveSense::MINIMIZE, {{"x", 5.0}, {"y", 2.0}}));

    std::cout << "## SOVEREIGN OPTIMIZER\n\n";

    std::cout << "Objective:\n";
    std::cout << objectiveSenseToString(model.objective().sense()) << " "
              << linearExpression(model, model.objective().coefficients()) << "\n\n";

    std::cout << "Constraints:\n";
    for (const auto& name : model.constraintNames()) {
        const auto& constraint = model.getConstraint(name);
        std::cout << linearExpression(model, constraint.coefficients()) << " "
                  << constraintSenseToString(constraint.sense()) << " "
                  << constraint.rhs() << "\n";
    }
    std::cout << "\n";

    std::cout << "Variables:\n";
    for (const auto& name : model.variableNames()) {
        const auto& variable = model.getVariable(name);
        std::cout << name << " [" << boundToString(variable.lower()) << ", "
                  << boundToString(variable.upper()) << "]\n";
    }
    std::cout << "\n";

    std::cout << "Statistics:\n";
    std::cout << "Variables: " << model.variableCount() << "\n";
    std::cout << "Constraints: " << model.constraintCount() << "\n";
    std::cout << "Nonzeros: " << model.nonzeroCount() << "\n\n";

    std::cout << "Status:\n";
    std::cout << "Model constructed successfully\n";

    return 0;
}
