#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "sovereign/core/model.hpp"
#include "sovereign/lp/basis.hpp"
#include "sovereign/lp/basis_solver.hpp"
#include "sovereign/lp/presolve.hpp"
#include "sovereign/solution/solution.hpp"

namespace sovereign::lp {

struct SimplexConfig {
    int maxIterations = 10000;
    double feasibilityTolerance = 1e-8;
    double optimalityTolerance = 1e-8;
    double pivotTolerance = 1e-10;
    bool presolve = false;
};

class SimplexSolver {
public:
    explicit SimplexSolver(const core::OptimizationModel& model,
                           SimplexConfig config = {});

    solution::Solution solve();

private:
    using Matrix = std::vector<std::vector<double>>;

    // Variable bound kinds.
    enum class VarKind { FREE, LOWER_ONLY, UPPER_ONLY, BOUNDED };

    struct StructVar {
        VarKind kind;
        double lo;
        double hi;
        std::size_t startCol;
        int numCols;
    };

    struct StandardForm {
        Matrix A;
        std::vector<double> b;
        std::vector<double> c;
        std::size_t numVarCols = 0;
        std::size_t numSlackCols = 0;
        std::size_t numArtCols = 0;
        std::size_t numBoundRows = 0;
        std::size_t numRows = 0;
        std::size_t totalCols = 0;

        std::vector<StructVar> vars;
        std::vector<int> slackCol;  // per row, -1 if none
        std::vector<int> artCol;    // per row, -1 if none
    };

    void buildStandardForm();
    void buildInitialBasis();
    bool runPhaseI();
    bool runPhaseII();
    solution::Solution extractSolution() const;

    std::vector<double> solveDual(const Basis& B,
                                  const std::vector<double>& cB) const;

    const core::OptimizationModel& model_;
    SimplexConfig config_;
    solution::SolverStatus status_ = solution::SolverStatus::UNKNOWN;
    std::string statusMessage_;
    int iterationCount_ = 0;
    double objectiveOffset_ = 0.0;
    bool maximizeProblem_ = false;

    StandardForm sf_;
    Basis* basis_ = nullptr;

    // When presolve is enabled, activeModel_ points at the reduced model that
    // the simplex phases operate on, and presolveResult_ holds the metadata
    // needed to map the reduced solution back to the original variables.
    const core::OptimizationModel* activeModel_ = nullptr;
    std::optional<PresolveResult> presolveResult_;
};

} // namespace sovereign::lp
