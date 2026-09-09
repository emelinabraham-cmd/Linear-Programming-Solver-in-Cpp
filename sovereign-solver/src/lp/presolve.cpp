#include "sovereign/lp/presolve.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace sovereign::lp {

namespace {

struct WorkingVar {
    std::optional<double> lo;
    std::optional<double> hi;
};

struct WorkingConstraint {
    std::string name;
    std::unordered_map<std::string, double> coeffs;
    core::ConstraintSense sense;
    double rhs;
};

struct State {
    std::vector<std::string> survivingVarOrder;
    std::unordered_map<std::string, WorkingVar> vars;

    std::vector<std::string> survivingConstraintOrder;
    std::unordered_map<std::string, WorkingConstraint> constraints;

    std::unordered_map<std::string, double> objectiveCoeffs;
    core::ObjectiveSense sense = core::ObjectiveSense::MINIMIZE;

    double objectiveOffset = 0.0;
    std::unordered_map<std::string, double> fixedVariables;
    std::vector<std::string> removedConstraintNames;
    std::vector<std::string> reductions;
    bool changed = false;

    // Monotonic counter used to detect whether a reduction sweep made any
    // progress. Unlike `changed`, it is never reset, so comparing it before and
    // after a sweep is reliable even after `changed` has been true for a while.
    std::size_t progressCounter = 0;
};

bool isZero(double v, double tol) { return std::abs(v) <= tol; }

bool hasNonzeroCoeff(const std::unordered_map<std::string, double>& coeffs,
                     double tol) {
    for (const auto& entry : coeffs) {
        if (!isZero(entry.second, tol)) {
            return true;
        }
    }
    return false;
}

// Removes a constraint from the working state and records its name.
void removeConstraint(State& state, const std::string& name) {
    state.constraints.erase(name);
    state.survivingConstraintOrder.erase(
        std::remove(state.survivingConstraintOrder.begin(),
                    state.survivingConstraintOrder.end(), name),
        state.survivingConstraintOrder.end());
    state.removedConstraintNames.push_back(name);
    state.changed = true;
    ++state.progressCounter;
}

// Eliminates a variable at a fixed value, substituting it out of every
// constraint and shifting the objective constant accordingly.
void eliminateVariable(State& state, const std::string& name, double value,
                       const std::string& reason) {
    state.vars.erase(name);
    state.survivingVarOrder.erase(
        std::remove(state.survivingVarOrder.begin(),
                    state.survivingVarOrder.end(), name),
        state.survivingVarOrder.end());

    auto objIt = state.objectiveCoeffs.find(name);
    const double c = objIt == state.objectiveCoeffs.end() ? 0.0 : objIt->second;
    state.objectiveOffset += c * value;
    state.objectiveCoeffs.erase(name);

    for (auto& entry : state.constraints) {
        auto coeffIt = entry.second.coeffs.find(name);
        if (coeffIt != entry.second.coeffs.end()) {
            entry.second.rhs -= coeffIt->second * value;
            entry.second.coeffs.erase(coeffIt);
        }
    }

    state.fixedVariables[name] = value;
    state.reductions.push_back(reason);
    state.changed = true;
    ++state.progressCounter;
}

} // namespace

bool PresolveResult::changed() const noexcept {
    return status == PresolveStatus::REDUCED;
}

std::unordered_map<std::string, double> PresolveResult::restoreVariableValues(
    const std::unordered_map<std::string, double>& reducedValues) const {
    std::unordered_map<std::string, double> result;
    result.reserve(originalVariableOrder.size());
    for (const auto& name : originalVariableOrder) {
        auto fixed = fixedVariables.find(name);
        if (fixed != fixedVariables.end()) {
            result.emplace(name, fixed->second);
        } else {
            auto it = reducedValues.find(name);
            if (it == reducedValues.end()) {
                throw std::out_of_range(
                    "PresolveResult::restoreVariableValues: reduced solution "
                    "is missing value for variable '" +
                    name + "'.");
            }
            result.emplace(name, it->second);
        }
    }
    return result;
}

Presolver::Presolver(PresolveConfig config) : config_(std::move(config)) {}

PresolveResult Presolver::presolve(const core::OptimizationModel& model) const {
    State state;
    state.sense = model.objective().sense();
    state.objectiveCoeffs = model.objective().coefficients();

    for (const auto& name : model.variableNames()) {
        const auto& var = model.getVariable(name);
        state.vars.emplace(name, WorkingVar{var.lower(), var.upper()});
        state.survivingVarOrder.push_back(name);
    }

    for (const auto& name : model.constraintNames()) {
        const auto& con = model.getConstraint(name);
        state.constraints.emplace(
            name, WorkingConstraint{name, con.coefficients(), con.sense(),
                                    con.rhs()});
        state.survivingConstraintOrder.push_back(name);
    }

    const double tol = config_.tolerance;

    // A pass either returns whether it changed the state, or a terminal status
    // (INFEASIBLE / UNBOUNDED) that must stop the presolver immediately.
    auto emptyRowsPass = [&]() -> std::optional<PresolveStatus> {
        for (auto it = state.constraints.begin();
             it != state.constraints.end();) {
            const auto& con = it->second;
            if (hasNonzeroCoeff(con.coeffs, tol)) {
                ++it;
                continue;
            }

            const double rhs = con.rhs;
            bool satisfied = false;
            switch (con.sense) {
                case core::ConstraintSense::LESS_EQUAL:
                    satisfied = rhs >= -tol;
                    break;
                case core::ConstraintSense::GREATER_EQUAL:
                    satisfied = rhs <= tol;
                    break;
                case core::ConstraintSense::EQUAL:
                    satisfied = std::abs(rhs) <= tol;
                    break;
            }

            if (!satisfied) {
                return PresolveStatus::INFEASIBLE;
            }

            const std::string name = con.name;
            state.reductions.push_back("Removed empty constraint '" + name +
                                       "' (always satisfied).");
            it = state.constraints.erase(it);
            removeConstraint(state, name);
        }
        return std::nullopt;
    };

    auto fixedVariablesPass = [&]() -> std::optional<PresolveStatus> {
        if (!config_.removeFixedVariables) {
            return std::nullopt;
        }
        // Collect names first so we can erase while iterating safely.
        std::vector<std::string> fixed;
        for (const auto& entry : state.vars) {
            const auto& wv = entry.second;
            if (wv.lo.has_value() && wv.hi.has_value() &&
                std::abs(*wv.lo - *wv.hi) <= tol) {
                fixed.push_back(entry.first);
            }
        }
        for (const auto& name : fixed) {
            const double value = *state.vars.at(name).lo;
            eliminateVariable(state, name, value,
                              "Fixed variable '" + name + "' at " +
                                  std::to_string(value) + ".");
        }
        return std::nullopt;
    };

    auto emptyColumnsPass = [&]() -> std::optional<PresolveStatus> {
        if (!config_.removeEmptyColumns) {
            return std::nullopt;
        }
        std::vector<std::string> empty;
        for (const auto& name : state.survivingVarOrder) {
            bool appears = false;
            for (const auto& entry : state.constraints) {
                auto it = entry.second.coeffs.find(name);
                if (it != entry.second.coeffs.end() &&
                    !isZero(it->second, tol)) {
                    appears = true;
                    break;
                }
            }
            if (!appears) {
                empty.push_back(name);
            }
        }

        for (const auto& name : empty) {
            const auto& wv = state.vars.at(name);
            auto objIt = state.objectiveCoeffs.find(name);
            const double c = objIt == state.objectiveCoeffs.end()
                                 ? 0.0
                                 : objIt->second;
            const bool minimize =
                state.sense == core::ObjectiveSense::MINIMIZE;

            std::optional<double> chosen;
            if (isZero(c, tol)) {
                chosen = wv.lo.has_value() ? wv.lo
                         : wv.hi.has_value() ? wv.hi
                                             : std::optional<double>(0.0);
            } else if (minimize) {
                if (c > tol) {
                    chosen = wv.lo;
                    if (!chosen.has_value()) {
                        return PresolveStatus::UNBOUNDED;
                    }
                } else {
                    chosen = wv.hi;
                    if (!chosen.has_value()) {
                        return PresolveStatus::UNBOUNDED;
                    }
                }
            } else {  // MAXIMIZE
                if (c > tol) {
                    chosen = wv.hi;
                    if (!chosen.has_value()) {
                        return PresolveStatus::UNBOUNDED;
                    }
                } else {
                    chosen = wv.lo;
                    if (!chosen.has_value()) {
                        return PresolveStatus::UNBOUNDED;
                    }
                }
            }

            eliminateVariable(state, name, *chosen,
                              "Removed empty column '" + name + "' fixed at " +
                                  std::to_string(*chosen) + ".");
        }
        return std::nullopt;
    };

    auto boundTighteningPass = [&]() -> std::optional<PresolveStatus> {
        if (!config_.tightenBounds) {
            return std::nullopt;
        }
        bool tightenedAny = false;
        for (const auto& entry : state.constraints) {
            const auto& con = entry.second;

            std::string singleVar;
            double singleCoeff = 0.0;
            std::size_t nonzeroCount = 0;
            for (const auto& coeffEntry : con.coeffs) {
                if (isZero(coeffEntry.second, tol)) {
                    continue;
                }
                ++nonzeroCount;
                singleVar = coeffEntry.first;
                singleCoeff = coeffEntry.second;
                if (nonzeroCount > 1) {
                    break;
                }
            }
            if (nonzeroCount != 1) {
                continue;
            }

            auto& wv = state.vars.at(singleVar);
            const double rhs = con.rhs;
            const double bound = rhs / singleCoeff;

            if (con.sense == core::ConstraintSense::EQUAL) {
                if (wv.lo.has_value() && *wv.lo > bound + tol) {
                    return PresolveStatus::INFEASIBLE;
                }
                if (wv.hi.has_value() && *wv.hi < bound - tol) {
                    return PresolveStatus::INFEASIBLE;
                }
                if ((wv.lo.has_value() &&
                     std::abs(*wv.lo - bound) > tol) ||
                    (wv.hi.has_value() &&
                     std::abs(*wv.hi - bound) > tol) ||
                    !wv.lo.has_value() || !wv.hi.has_value()) {
                    wv.lo = bound;
                    wv.hi = bound;
                    tightenedAny = true;
                    state.changed = true;
                    ++state.progressCounter;
                }
            } else if (con.sense == core::ConstraintSense::LESS_EQUAL) {
                if (singleCoeff > 0.0) {
                    // x <= bound
                    if (wv.lo.has_value() && *wv.lo > bound + tol) {
                        return PresolveStatus::INFEASIBLE;
                    }
                    if (!wv.hi.has_value() || bound < *wv.hi) {
                        wv.hi = bound;
                        tightenedAny = true;
                        state.changed = true;
                        ++state.progressCounter;
                    }
                } else {
                    // x >= bound
                    if (wv.hi.has_value() && *wv.hi < bound - tol) {
                        return PresolveStatus::INFEASIBLE;
                    }
                    if (!wv.lo.has_value() || bound > *wv.lo) {
                        wv.lo = bound;
                        tightenedAny = true;
                        state.changed = true;
                        ++state.progressCounter;
                    }
                }
            } else {  // GREATER_EQUAL
                if (singleCoeff > 0.0) {
                    // x >= bound
                    if (wv.hi.has_value() && *wv.hi < bound - tol) {
                        return PresolveStatus::INFEASIBLE;
                    }
                    if (!wv.lo.has_value() || bound > *wv.lo) {
                        wv.lo = bound;
                        tightenedAny = true;
                        state.changed = true;
                        ++state.progressCounter;
                    }
                } else {
                    // x <= bound
                    if (wv.lo.has_value() && *wv.lo > bound + tol) {
                        return PresolveStatus::INFEASIBLE;
                    }
                    if (!wv.hi.has_value() || bound < *wv.hi) {
                        wv.hi = bound;
                        tightenedAny = true;
                        state.changed = true;
                        ++state.progressCounter;
                    }
                }
            }
        }
        (void)tightenedAny;
        return std::nullopt;
    };

    // Run reduction passes to a fixed point. This ordering guarantees that
    // newly-fixed variables and newly-empty rows are re-examined.
    auto earlyReturn = [&](PresolveStatus status) {
        PresolveResult result;
        result.status = status;
        result.originalVariableCount = static_cast<int>(model.variableCount());
        result.originalConstraintCount =
            static_cast<int>(model.constraintCount());
        result.removedVariableCount =
            static_cast<int>(result.originalVariableCount -
                             state.survivingVarOrder.size());
        result.removedConstraintCount =
            static_cast<int>(result.originalConstraintCount -
                             state.survivingConstraintOrder.size());
        result.reductions = state.reductions;
        return result;
    };

    while (true) {
        const std::size_t before = state.progressCounter;

        if (auto status = emptyRowsPass()) {
            return earlyReturn(*status);
        }
        if (auto status = fixedVariablesPass()) {
            return earlyReturn(*status);
        }
        if (auto status = emptyColumnsPass()) {
            return earlyReturn(*status);
        }
        if (auto status = boundTighteningPass()) {
            return earlyReturn(*status);
        }

        if (state.progressCounter == before) {
            break;
        }
    }

    // Stage E: remove single-variable constraints that are already implied by
    // the variable's current bounds.
    if (config_.removeRedundantSimpleBounds) {
        for (auto it = state.constraints.begin();
             it != state.constraints.end();) {
            const auto& con = it->second;

            std::string singleVar;
            double singleCoeff = 0.0;
            std::size_t nonzeroCount = 0;
            for (const auto& coeffEntry : con.coeffs) {
                if (isZero(coeffEntry.second, tol)) {
                    continue;
                }
                ++nonzeroCount;
                singleVar = coeffEntry.first;
                singleCoeff = coeffEntry.second;
                if (nonzeroCount > 1) {
                    break;
                }
            }

            bool redundant = false;
            if (nonzeroCount == 1) {
                const auto& wv = state.vars.at(singleVar);
                const double bound = con.rhs / singleCoeff;

                if (con.sense == core::ConstraintSense::LESS_EQUAL) {
                    if (singleCoeff > 0.0) {
                        redundant = wv.hi.has_value() &&
                                    *wv.hi <= bound + tol;
                    } else {
                        redundant = wv.lo.has_value() &&
                                    *wv.lo >= bound - tol;
                    }
                } else if (con.sense == core::ConstraintSense::GREATER_EQUAL) {
                    if (singleCoeff > 0.0) {
                        redundant = wv.lo.has_value() &&
                                    *wv.lo >= bound - tol;
                    } else {
                        redundant = wv.hi.has_value() &&
                                    *wv.hi <= bound + tol;
                    }
                } else {  // EQUAL
                    redundant = wv.lo.has_value() && wv.hi.has_value() &&
                                std::abs(*wv.lo - *wv.hi) <= tol &&
                                std::abs(*wv.lo - bound) <= tol;
                }
            }

            if (redundant) {
                const std::string name = con.name;
                state.reductions.push_back(
                    "Removed redundant simple bound constraint '" + name +
                    "'.");
                it = state.constraints.erase(it);
                removeConstraint(state, name);
            } else {
                ++it;
            }
        }
    }

    // Build the reduced model. Only surviving variables and constraints are
    // copied, in their original relative order.
    core::OptimizationModel reduced;
    reduced.setName(model.name());

    for (const auto& name : state.survivingVarOrder) {
        const auto& wv = state.vars.at(name);
        reduced.addVariable(name, wv.lo, wv.hi);
    }

    {
        core::Objective::Coefficients coeffs;
        for (const auto& name : state.survivingVarOrder) {
            auto it = state.objectiveCoeffs.find(name);
            if (it != state.objectiveCoeffs.end() && !isZero(it->second, tol)) {
                coeffs.emplace(name, it->second);
            }
        }
        reduced.setObjective(core::Objective(state.sense, std::move(coeffs)));
    }

    for (const auto& name : state.survivingConstraintOrder) {
        const auto& con = state.constraints.at(name);
        core::Constraint::Coefficients coeffs;
        for (const auto& entry : con.coeffs) {
            if (!isZero(entry.second, tol) &&
                state.vars.count(entry.first) > 0) {
                coeffs.emplace(entry.first, entry.second);
            }
        }
        reduced.addConstraint(
            core::Constraint(con.name, std::move(coeffs), con.sense, con.rhs));
    }

    PresolveResult result;
    result.status = state.changed ? PresolveStatus::REDUCED
                                  : PresolveStatus::UNCHANGED;
    result.reducedModel = std::move(reduced);
    result.originalVariableCount = static_cast<int>(model.variableCount());
    result.originalConstraintCount = static_cast<int>(model.constraintCount());
    result.reducedVariableCount = static_cast<int>(state.survivingVarOrder.size());
    result.reducedConstraintCount =
        static_cast<int>(state.survivingConstraintOrder.size());
    result.removedVariableCount =
        result.originalVariableCount - result.reducedVariableCount;
    result.removedConstraintCount =
        result.originalConstraintCount - result.reducedConstraintCount;
    result.reductions = std::move(state.reductions);
    result.objectiveOffset = state.objectiveOffset;
    result.originalVariableOrder = model.variableNames();
    result.fixedVariables = std::move(state.fixedVariables);
    result.removedConstraintNames = std::move(state.removedConstraintNames);
    return result;
}

} // namespace sovereign::lp
