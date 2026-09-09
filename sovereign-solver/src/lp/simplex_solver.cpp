#include "sovereign/lp/simplex_solver.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "sovereign/linalg/lu_factorization.hpp"

namespace sovereign::lp {

namespace {

constexpr double kInfinity = std::numeric_limits<double>::infinity();

bool isFinite(double v) { return std::isfinite(v); }

} // anonymous namespace

SimplexSolver::SimplexSolver(const core::OptimizationModel& model,
                             SimplexConfig config)
    : model_(model),
      config_(std::move(config)),
      activeModel_(&model) {}

solution::Solution SimplexSolver::solve() {
    const auto wallStart = std::chrono::steady_clock::now();
    iterationCount_ = 0;
    objectiveOffset_ = 0.0;
    activeModel_ = &model_;
    presolveResult_.reset();
    maximizeProblem_ =
        model_.objective().sense() == core::ObjectiveSense::MAXIMIZE;

    auto finish = [&](solution::SolverStatus s, std::string msg = "") {
        solution::Solution sol;
        sol.setStatus(s);
        sol.setIterationCount(iterationCount_);
        sol.setSolveTime(std::chrono::steady_clock::now() - wallStart);
        sol.setMessage(std::move(msg));
        return sol;
    };

    try {
        if (config_.presolve) {
            Presolver presolver;
            PresolveResult pr = presolver.presolve(model_);

            switch (pr.status) {
                case PresolveStatus::INFEASIBLE:
                    return finish(solution::SolverStatus::INFEASIBLE,
                                  "LP is infeasible: presolve detected an "
                                  "impossible empty row or contradictory "
                                  "bounds.");
                case PresolveStatus::UNBOUNDED:
                    return finish(solution::SolverStatus::UNBOUNDED,
                                  "LP is unbounded: presolve detected an "
                                  "objective-improving direction without a "
                                  "finite bound.");
                case PresolveStatus::REDUCED:
                case PresolveStatus::UNCHANGED:
                    break;
            }

            presolveResult_ = std::move(pr);
            if (presolveResult_->status == PresolveStatus::REDUCED) {
                activeModel_ = &presolveResult_->reducedModel;
            }
        }

        buildStandardForm();
        buildInitialBasis();

        if (!runPhaseI()) {
            return finish(status_, std::move(statusMessage_));
        }

        if (!runPhaseII()) {
            return finish(status_, std::move(statusMessage_));
        }

        solution::Solution sol = extractSolution();
        sol.setStatus(solution::SolverStatus::OPTIMAL);
        sol.setIterationCount(iterationCount_);
        sol.setSolveTime(std::chrono::steady_clock::now() - wallStart);
        sol.setMessage("Optimal solution found.");
        return sol;

    } catch (const sovereign::linalg::LUFactorizationError& e) {
        return finish(solution::SolverStatus::NUMERICAL_ERROR,
                      std::string("Basis factorization failed: ") + e.what());
    } catch (const std::exception& e) {
        return finish(solution::SolverStatus::NUMERICAL_ERROR,
                      std::string("Unexpected error: ") + e.what());
    }
}

void SimplexSolver::buildStandardForm() {
    const core::OptimizationModel& model = *activeModel_;
    const std::size_t nOrig = model.variableCount();
    const std::size_t mOrig = model.constraintCount();
    const auto& varNames = model.variableNames();

    // Classify each variable's bound kind.
    sf_.vars.clear();
    sf_.vars.reserve(nOrig);
    std::size_t numBoundRows = 0;
    std::size_t numVarCols = 0;
    for (std::size_t vi = 0; vi < nOrig; ++vi) {
        const auto& var = model.getVariable(varNames[vi]);
        const bool hasLo = var.hasLowerBound();
        const bool hasHi = var.hasUpperBound();
        const double lo = hasLo ? *var.lower() : -kInfinity;
        const double hi = hasHi ? *var.upper() : kInfinity;

        if (!hasLo && !hasHi) {
            sf_.vars.push_back({VarKind::FREE, 0.0, 0.0, numVarCols, 2});
            numVarCols += 2;
        } else if (hasLo && !hasHi) {
            sf_.vars.push_back({VarKind::LOWER_ONLY, lo, 0.0, numVarCols, 1});
            numVarCols += 1;
        } else if (!hasLo && hasHi) {
            sf_.vars.push_back({VarKind::UPPER_ONLY, 0.0, hi, numVarCols, 1});
            numVarCols += 1;
        } else {
            if (hi < lo - config_.feasibilityTolerance) {
                throw std::runtime_error(
                    "Variable '" + varNames[vi] +
                    "': lower bound exceeds upper bound.");
            }
            if (std::abs(hi - lo) <= config_.feasibilityTolerance) {
                // Fixed variable: treat as constant via offset.
                sf_.vars.push_back({VarKind::LOWER_ONLY, lo, hi, numVarCols, 0});
            } else {
                sf_.vars.push_back({VarKind::BOUNDED, lo, hi, numVarCols, 1});
                if (isFinite(hi)) {
                    ++numBoundRows;
                }
                numVarCols += 1;
            }
        }
    }
    sf_.numVarCols = numVarCols;
    sf_.numBoundRows = numBoundRows;

    const std::size_t numRows = mOrig + numBoundRows;
    sf_.numRows = numRows;

    // Count slack and artificial columns for the original rows.
    // Determine effective sense per original row (accounting for negative-rhs
    // negation, which flips an inequality direction) and the resulting RHS.
    std::vector<double> effRhs(mOrig, 0.0);
    std::vector<bool> effNegate(mOrig, false);
    std::vector<core::ConstraintSense> effSense(mOrig);
    for (std::size_t ci = 0; ci < mOrig; ++ci) {
        const auto& con = model.getConstraint(model.constraintNames()[ci]);
        const auto& coeffs = con.coefficients();
        double rhs = con.rhs();
        for (std::size_t vi = 0; vi < nOrig; ++vi) {
            const auto& sv = sf_.vars[vi];
            const double coeff =
                coeffs.count(varNames[vi]) ? coeffs.at(varNames[vi]) : 0.0;
            switch (sv.kind) {
                case VarKind::FREE:
                    break;
                case VarKind::LOWER_ONLY:
                    if (sv.numCols == 1) {
                        rhs -= coeff * sv.lo;
                    }
                    break;
                case VarKind::UPPER_ONLY:
                    rhs -= coeff * sv.hi;
                    break;
                case VarKind::BOUNDED:
                    rhs -= coeff * sv.lo;
                    break;
            }
        }
        core::ConstraintSense sense = con.sense();
        if (rhs < 0.0) {
            rhs = -rhs;
            effNegate[ci] = true;
            switch (sense) {
                case core::ConstraintSense::LESS_EQUAL:
                    sense = core::ConstraintSense::GREATER_EQUAL;
                    break;
                case core::ConstraintSense::GREATER_EQUAL:
                    sense = core::ConstraintSense::LESS_EQUAL;
                    break;
                case core::ConstraintSense::EQUAL:
                    break;
            }
        }
        effRhs[ci] = rhs;
        effSense[ci] = sense;
    }

    // Count slack and artificial columns based on effective senses.
    std::size_t slackCount = 0;
    std::size_t artCount = 0;
    for (std::size_t ci = 0; ci < mOrig; ++ci) {
        if (effSense[ci] == core::ConstraintSense::LESS_EQUAL) {
            ++slackCount;
        } else if (effSense[ci] == core::ConstraintSense::GREATER_EQUAL) {
            ++slackCount;
            ++artCount;
        } else {
            ++artCount;
        }
    }

    // Each bound row for a bounded variable gets a slack column.
    slackCount += numBoundRows;

    sf_.numSlackCols = slackCount;
    sf_.numArtCols = artCount;
    sf_.totalCols = numVarCols + slackCount + artCount;

    // Allocate.
    sf_.A.assign(numRows, std::vector<double>(sf_.totalCols, 0.0));
    sf_.b.assign(numRows, 0.0);
    sf_.c.assign(sf_.totalCols, 0.0);
    sf_.slackCol.assign(numRows, -1);
    sf_.artCol.assign(numRows, -1);

    // Pre-assign slack and artificial columns to original rows.
    {
        std::size_t slackIdx = 0;
        std::size_t artIdx = 0;
        for (std::size_t ci = 0; ci < mOrig; ++ci) {
            if (effSense[ci] == core::ConstraintSense::LESS_EQUAL ||
                effSense[ci] == core::ConstraintSense::GREATER_EQUAL) {
                sf_.slackCol[ci] = static_cast<int>(numVarCols + slackIdx++);
            }
            if (effSense[ci] == core::ConstraintSense::GREATER_EQUAL ||
                effSense[ci] == core::ConstraintSense::EQUAL) {
                sf_.artCol[ci] =
                    static_cast<int>(numVarCols + slackCount + artIdx++);
            }
        }
    }

    // Fill the original constraint rows.
    for (std::size_t ci = 0; ci < mOrig; ++ci) {
        const auto& cname = model.constraintNames()[ci];
        const auto& con = model.getConstraint(cname);
        const auto& coeffs = con.coefficients();

        // Structural variable contribution.
        for (std::size_t vi = 0; vi < nOrig; ++vi) {
            const auto& sv = sf_.vars[vi];
            const double coeff =
                coeffs.count(varNames[vi]) ? coeffs.at(varNames[vi]) : 0.0;

            switch (sv.kind) {
                case VarKind::FREE:
                    sf_.A[ci][sv.startCol] = coeff;
                    sf_.A[ci][sv.startCol + 1] = -coeff;
                    break;
                case VarKind::LOWER_ONLY:
                    if (sv.numCols == 1) {
                        sf_.A[ci][sv.startCol] = coeff;
                    }
                    break;
                case VarKind::UPPER_ONLY:
                    sf_.A[ci][sv.startCol] = -coeff;
                    break;
                case VarKind::BOUNDED:
                    sf_.A[ci][sv.startCol] = coeff;
                    break;
            }
        }

        if (effNegate[ci]) {
            for (std::size_t j = 0; j < sf_.totalCols; ++j) {
                sf_.A[ci][j] = -sf_.A[ci][j];
            }
        }

        // Set slack/surplus and artificial coefficients based on the
        // effective sense (after potential negation).
        if (sf_.slackCol[ci] >= 0) {
            double s = 1.0;
            if (effSense[ci] == core::ConstraintSense::GREATER_EQUAL) {
                s = -1.0;
            }
            sf_.A[ci][sf_.slackCol[ci]] = s;
        }
        if (sf_.artCol[ci] >= 0) {
            sf_.A[ci][sf_.artCol[ci]] = 1.0;
        }

        sf_.b[ci] = effRhs[ci];
    }

    // Fill the bound rows.
    std::size_t boundRow = mOrig;
    for (std::size_t vi = 0; vi < nOrig; ++vi) {
        const auto& sv = sf_.vars[vi];
        if (sv.kind == VarKind::BOUNDED && isFinite(sv.hi)) {
            // xp + ys = hi - lo
            const double range = sv.hi - sv.lo;
            sf_.A[boundRow][sv.startCol] = 1.0;
            sf_.slackCol[boundRow] =
                static_cast<int>(numVarCols + (slackCount - numBoundRows) +
                                 (boundRow - mOrig));
            sf_.A[boundRow][sf_.slackCol[boundRow]] = 1.0;
            sf_.b[boundRow] = range;
            ++boundRow;
        }
    }

    // Objective coefficients and offset.
    std::size_t col = 0;
    for (std::size_t vi = 0; vi < nOrig; ++vi) {
        const auto& sv = sf_.vars[vi];
        const double z = maximizeProblem_
                             ? -model.objective().coefficient(varNames[vi])
                             : model.objective().coefficient(varNames[vi]);

        switch (sv.kind) {
            case VarKind::FREE:
                sf_.c[sv.startCol] = z;
                sf_.c[sv.startCol + 1] = -z;
                objectiveOffset_ += 0.0;
                break;
            case VarKind::LOWER_ONLY:
                if (sv.numCols == 1) {
                    sf_.c[sv.startCol] = z;
                }
                objectiveOffset_ += z * sv.lo;
                break;
            case VarKind::UPPER_ONLY:
                sf_.c[sv.startCol] = -z;
                objectiveOffset_ += z * sv.hi;
                break;
            case VarKind::BOUNDED:
                sf_.c[sv.startCol] = z;
                objectiveOffset_ += z * sv.lo;
                break;
        }
        (void)col;
    }
}

void SimplexSolver::buildInitialBasis() {
    const std::size_t numRows = sf_.numRows;
    std::vector<std::size_t> basisIndices(numRows);

    for (std::size_t r = 0; r < numRows; ++r) {
        // Prefer a slack column with a positive coefficient (+1), which gives
        // a valid basic value b >= 0. Otherwise use an artificial column.
        if (sf_.slackCol[r] >= 0 &&
            sf_.A[r][sf_.slackCol[r]] > config_.pivotTolerance) {
            basisIndices[r] = sf_.slackCol[r];
        } else if (sf_.artCol[r] >= 0) {
            basisIndices[r] = sf_.artCol[r];
        } else {
            throw std::runtime_error(
                "No initial basis column available for row " +
                std::to_string(r) + ".");
        }
    }

    if (basis_) {
        delete basis_;
    }
    basis_ = new Basis(sf_.A, basisIndices);
}

std::vector<double> SimplexSolver::solveDual(
    const Basis& B, const std::vector<double>& cB) const {
    const std::size_t m = B.basisSize();
    const Matrix Bm = B.basisMatrix();
    Matrix Bt(m, std::vector<double>(m, 0.0));
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
            Bt[j][i] = Bm[i][j];
        }
    }
    sovereign::linalg::LUFactorization lu(Bt, config_.pivotTolerance);
    return lu.solve(cB);
}

bool SimplexSolver::runPhaseI() {
    const std::size_t numRows = sf_.numRows;
    const std::size_t totalCols = sf_.totalCols;

    std::vector<double> c1(totalCols, 0.0);
    for (std::size_t r = 0; r < numRows; ++r) {
        if (sf_.artCol[r] >= 0) {
            c1[sf_.artCol[r]] = 1.0;
        }
    }

    Basis& currentBasis = *basis_;

    int iter = 0;
    while (iter < config_.maxIterations) {
        ++iter;
        ++iterationCount_;

        BasisSolver bs(currentBasis);
        std::vector<double> xb = bs.solve(sf_.b);

        const auto& bi = currentBasis.basicIndices();
        std::vector<double> cB(numRows);
        for (std::size_t i = 0; i < numRows; ++i) {
            cB[i] = c1[bi[i]];
        }

        std::vector<double> y = solveDual(currentBasis, cB);

        std::size_t enterCol = totalCols;
        double bestRc = -config_.optimalityTolerance;
        for (std::size_t j = 0; j < totalCols; ++j) {
            if (currentBasis.isBasic(j)) {
                continue;
            }
            double ajTy = 0.0;
            for (std::size_t r = 0; r < numRows; ++r) {
                ajTy += sf_.A[r][j] * y[r];
            }
            const double rj = c1[j] - ajTy;
            if (rj < bestRc) {
                bestRc = rj;
                enterCol = j;
            }
        }

        if (enterCol == totalCols) {
            // Phase I optimal. Check whether all artificials are zero.
            double artSum = 0.0;
            for (std::size_t r = 0; r < numRows; ++r) {
                if (sf_.artCol[r] >= 0 && currentBasis.isBasic(sf_.artCol[r])) {
                    artSum += std::abs(xb[currentBasis.basicPosition(sf_.artCol[r])]);
                }
            }
            if (artSum > config_.feasibilityTolerance) {
                status_ = solution::SolverStatus::INFEASIBLE;
                statusMessage_ = "LP is infeasible: Phase I objective remains "
                                 "positive.";
                return false;
            }
            return true;
        }

        std::vector<double> d(numRows);
        {
            std::vector<double> aj(numRows);
            for (std::size_t r = 0; r < numRows; ++r) {
                aj[r] = sf_.A[r][enterCol];
            }
            d = bs.solve(aj);
        }

        std::size_t leavePos = numRows;
        double minRatio = kInfinity;
        for (std::size_t i = 0; i < numRows; ++i) {
            if (d[i] > config_.pivotTolerance) {
                const double ratio = xb[i] / d[i];
                if (ratio < minRatio - config_.feasibilityTolerance) {
                    minRatio = ratio;
                    leavePos = i;
                } else if (ratio < minRatio + config_.feasibilityTolerance) {
                    if (leavePos < numRows) {
                        const bool thisArt = sf_.artCol[bi[i]] >= 0;
                        const bool leaveArt = sf_.artCol[bi[leavePos]] >= 0;
                        if (thisArt && !leaveArt) {
                            leavePos = i;
                            minRatio = ratio;
                        }
                    }
                }
            }
        }

        if (leavePos == numRows) {
            return false;
        }

        currentBasis.replaceBasicVariable(leavePos, enterCol);
    }

    status_ = solution::SolverStatus::ITERATION_LIMIT;
    statusMessage_ = "Iteration limit reached.";
    return false;
}

bool SimplexSolver::runPhaseII() {
    const std::size_t numRows = sf_.numRows;
    const std::size_t totalCols = sf_.totalCols;

    Basis& currentBasis = *basis_;

    int iter = 0;
    while (iter < config_.maxIterations) {
        ++iter;
        ++iterationCount_;

        BasisSolver bs(currentBasis);
        std::vector<double> xb = bs.solve(sf_.b);
        for (std::size_t i = 0; i < numRows; ++i) {
            if (std::abs(xb[i]) < config_.feasibilityTolerance) {
                xb[i] = 0.0;
            }
        }

        const auto& bi = currentBasis.basicIndices();
        std::vector<double> cB(numRows);
        for (std::size_t i = 0; i < numRows; ++i) {
            cB[i] = sf_.c[bi[i]];
        }

        std::vector<double> y = solveDual(currentBasis, cB);

        std::size_t enterCol = totalCols;
        double bestRc = -config_.optimalityTolerance;
        for (std::size_t j = 0; j < totalCols; ++j) {
            if (currentBasis.isBasic(j)) {
                continue;
            }
            // Artificial variables are never allowed to re-enter in Phase II.
            if (j >= sf_.numVarCols + sf_.numSlackCols) {
                continue;
            }
            double ajTy = 0.0;
            for (std::size_t r = 0; r < numRows; ++r) {
                ajTy += sf_.A[r][j] * y[r];
            }
            const double rj = sf_.c[j] - ajTy;
            if (rj < bestRc) {
                bestRc = rj;
                enterCol = j;
            }
        }

        if (enterCol == totalCols) {
            return true;
        }

        std::vector<double> d(numRows);
        {
            std::vector<double> aj(numRows);
            for (std::size_t r = 0; r < numRows; ++r) {
                aj[r] = sf_.A[r][enterCol];
            }
            d = bs.solve(aj);
        }

        std::size_t leavePos = numRows;
        double minRatio = kInfinity;
        for (std::size_t i = 0; i < numRows; ++i) {
            if (d[i] > config_.pivotTolerance) {
                const double ratio = xb[i] / d[i];
                if (ratio < minRatio - config_.feasibilityTolerance) {
                    minRatio = ratio;
                    leavePos = i;
                } else if (ratio < minRatio + config_.feasibilityTolerance) {
                    if (leavePos < numRows) {
                        const bool thisArt = sf_.artCol[bi[i]] >= 0;
                        const bool leaveArt = sf_.artCol[bi[leavePos]] >= 0;
                        const bool thisSlack = sf_.slackCol[bi[i]] >= 0;
                        const bool leaveSlack = sf_.slackCol[bi[leavePos]] >= 0;
                        if (thisArt && !leaveArt) {
                            leavePos = i;
                            minRatio = ratio;
                        } else if (thisSlack && !leaveSlack && !thisArt) {
                            leavePos = i;
                            minRatio = ratio;
                        }
                    }
                }
            }
        }

        if (leavePos == numRows) {
            status_ = solution::SolverStatus::UNBOUNDED;
            statusMessage_ = "LP is unbounded: no valid leaving variable exists.";
            return false;
        }

        currentBasis.replaceBasicVariable(leavePos, enterCol);
    }

    status_ = solution::SolverStatus::ITERATION_LIMIT;
    statusMessage_ = "Iteration limit reached.";
    return false;
}

solution::Solution SimplexSolver::extractSolution() const {
    const std::size_t numRows = sf_.numRows;
    const std::size_t totalCols = sf_.totalCols;
    const auto& bi = basis_->basicIndices();

    BasisSolver bs(*basis_);
    const std::vector<double> xb = bs.solve(sf_.b);

    std::vector<double> xStd(totalCols, 0.0);
    for (std::size_t i = 0; i < numRows; ++i) {
        if (bi[i] < totalCols) {
            xStd[bi[i]] = xb[i];
        }
    }

    const core::OptimizationModel& model = *activeModel_;
    solution::Solution sol;
    const auto& varNames = model.variableNames();
    double objVal = 0.0;

    std::unordered_map<std::string, double> activeValues;
    activeValues.reserve(varNames.size());

    for (std::size_t vi = 0; vi < varNames.size(); ++vi) {
        const auto& sv = sf_.vars[vi];
        const double z = model.objective().coefficient(varNames[vi]);
        double origVal = 0.0;

        switch (sv.kind) {
            case VarKind::FREE:
                origVal = xStd[sv.startCol] - xStd[sv.startCol + 1];
                break;
            case VarKind::LOWER_ONLY:
                origVal = (sv.numCols == 1 ? xStd[sv.startCol] : 0.0) + sv.lo;
                break;
            case VarKind::UPPER_ONLY:
                origVal = sv.hi - xStd[sv.startCol];
                break;
            case VarKind::BOUNDED:
                origVal = xStd[sv.startCol] + sv.lo;
                break;
        }

        activeValues.emplace(varNames[vi], origVal);
        objVal += z * origVal;
    }

    if (presolveResult_.has_value()) {
        const auto fullValues =
            presolveResult_->restoreVariableValues(activeValues);

        // The reduced objective plus the presolve offset equals the original
        // objective. The offset already accounts for the fixed/eliminated
        // variables, so we must not add their contribution a second time.
        sol.setObjectiveValue(objVal + presolveResult_->objectiveOffset);

        for (const auto& name : presolveResult_->originalVariableOrder) {
            sol.setVariableValue(name, fullValues.at(name));
        }
    } else {
        sol.setObjectiveValue(objVal);
        for (const auto& name : varNames) {
            sol.setVariableValue(name, activeValues.at(name));
        }
    }

    return sol;
}

} // namespace sovereign::lp
