#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "sovereign/core/model.hpp"

namespace sovereign::lp {

enum class PresolveStatus {
    REDUCED,
    UNCHANGED,
    INFEASIBLE,
    UNBOUNDED
};

struct PresolveConfig {
    bool removeFixedVariables = true;
    bool removeEmptyRows = true;
    bool removeEmptyColumns = true;
    bool tightenBounds = true;
    bool removeRedundantSimpleBounds = true;
    double tolerance = 1e-9;
};

// Result of running the presolver. It owns a reduced model and the metadata
// needed to restore the original variable values afterward.
struct PresolveResult {
    PresolveStatus status = PresolveStatus::UNCHANGED;

    core::OptimizationModel reducedModel;

    int originalVariableCount = 0;
    int originalConstraintCount = 0;

    int reducedVariableCount = 0;
    int reducedConstraintCount = 0;

    int removedVariableCount = 0;
    int removedConstraintCount = 0;

    // Human-readable descriptions of each reduction applied.
    std::vector<std::string> reductions;

    // Constant term removed from the objective by fixing/eliminating variables.
    // The true original objective is:
    //     reduced objective + objectiveOffset
    double objectiveOffset = 0.0;

    // Original variable order, used to reconstruct the original solution.
    std::vector<std::string> originalVariableOrder;

    // Values assigned to variables that were eliminated (fixed variables and
    // empty columns). Variables still present in reducedModel are not listed.
    std::unordered_map<std::string, double> fixedVariables;

    // Names of constraints removed by presolve.
    std::vector<std::string> removedConstraintNames;

    bool changed() const noexcept;

    // Rebuilds the full original variable-value map from a reduced solution.
    // Reduced values must contain an entry for every variable still present in
    // reducedModel; eliminated variables are restored from fixedVariables.
    std::unordered_map<std::string, double> restoreVariableValues(
        const std::unordered_map<std::string, double>& reducedValues) const;
};

class Presolver {
public:
    explicit Presolver(PresolveConfig config = {});

    // Analyzes and reduces a copy of `model`. The original model is never
    // mutated.
    PresolveResult presolve(const core::OptimizationModel& model) const;

private:
    PresolveConfig config_;
};

} // namespace sovereign::lp
