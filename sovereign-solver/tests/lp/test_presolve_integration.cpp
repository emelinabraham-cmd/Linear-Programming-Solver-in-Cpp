#include <cmath>
#include <string>

#include <gtest/gtest.h>

#include "sovereign/core/model.hpp"
#include "sovereign/io/mps_parser.hpp"
#include "sovereign/lp/simplex_solver.hpp"
#include "sovereign/solution/solution.hpp"

namespace {

using sovereign::core::Constraint;
using sovereign::core::ConstraintSense;
using sovereign::core::ObjectiveSense;
using sovereign::core::OptimizationModel;
using sovereign::io::MPSParser;
using sovereign::lp::SimplexConfig;
using sovereign::lp::SimplexSolver;
using sovereign::solution::Solution;
using sovereign::solution::SolverStatus;

constexpr double kTol = 1e-6;

std::string dataPath(const std::string& name) {
    return std::string(TEST_DATA_DIR) + "/" + name;
}

} // namespace

TEST(PresolveIntegration, DisabledMatchesBaseline) {
    OptimizationModel m;
    m.setName("presolve_off");
    m.addVariable("x", 0.0, std::nullopt);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"x", 1.0}, {"y", 1.0}},
                               ConstraintSense::GREATER_EQUAL, 4.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", 1.0}});

    SimplexConfig cfg;
    cfg.presolve = false;
    SimplexSolver solver(m, cfg);
    Solution s = solver.solve();

    EXPECT_EQ(SolverStatus::OPTIMAL, s.status());
    EXPECT_NEAR(4.0, s.objectiveValue(), kTol);
}

TEST(PresolveIntegration, EnabledFixedVariableObjectiveOffset) {
    OptimizationModel m;
    m.setName("presolve_fixed_obj");
    m.addVariable("x", 10.0, 10.0);  // fixed at 10
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"y", 1.0}}, ConstraintSense::LESS_EQUAL, 5.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 5.0}, {"y", 2.0}});

    SimplexConfig cfg;
    cfg.presolve = true;
    SimplexSolver solver(m, cfg);
    Solution s = solver.solve();

    EXPECT_EQ(SolverStatus::OPTIMAL, s.status());
    // Original objective: 5*x + 2*y with x=10, y minimized to 0 => 50.
    EXPECT_NEAR(50.0, s.objectiveValue(), kTol);
    // The fixed variable must be restored in the original solution.
    EXPECT_NEAR(s.variableValue("x"), 10.0, kTol);
    EXPECT_NEAR(s.variableValue("y"), 0.0, kTol);
    // Original model is unchanged.
    EXPECT_TRUE(m.hasVariable("x"));
    EXPECT_TRUE(m.hasConstraint("c1"));
}

TEST(PresolveIntegration, EnabledRestoresOriginalVariables) {
    OptimizationModel m;
    m.setName("presolve_restore");
    m.addVariable("a", 3.0, 3.0);
    m.addVariable("b", 0.0, std::nullopt);
    m.addVariable("c", 0.0, 7.0);
    m.addConstraint(Constraint("c1", {{"b", 1.0}}, ConstraintSense::LESS_EQUAL, 4.0));
    m.setObjective(ObjectiveSense::MAXIMIZE, {{"a", 1.0}, {"b", 2.0}, {"c", 0.0}});

    SimplexConfig cfg;
    cfg.presolve = true;
    SimplexSolver solver(m, cfg);
    Solution s = solver.solve();

    EXPECT_EQ(SolverStatus::OPTIMAL, s.status());
    EXPECT_NEAR(s.variableValue("a"), 3.0, kTol);
    EXPECT_NEAR(s.variableValue("b"), 4.0, kTol);
    // c has zero objective and is fixed to its lower bound (0).
    EXPECT_NEAR(s.variableValue("c"), 0.0, kTol);
    // objective: a + 2b = 3 + 8 = 11.
    EXPECT_NEAR(s.objectiveValue(), 11.0, kTol);
}

TEST(PresolveIntegration, EnabledDetectsInfeasibility) {
    OptimizationModel m;
    m.setName("presolve_infeasible");
    m.addVariable("x", 0.0, 10.0);
    m.addConstraint(Constraint("c1", {{"x", 1.0}}, ConstraintSense::GREATER_EQUAL, 20.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}});

    SimplexConfig cfg;
    cfg.presolve = true;
    SimplexSolver solver(m, cfg);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::INFEASIBLE, s.status());
}

TEST(PresolveIntegration, EnabledDetectsUnbounded) {
    OptimizationModel m;
    m.setName("presolve_unbounded");
    m.addVariable("x", 0.0, std::nullopt);
    m.addVariable("y", std::nullopt, std::nullopt);
    m.addConstraint(Constraint("c1", {{"x", 1.0}}, ConstraintSense::LESS_EQUAL, 5.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", -1.0}});

    SimplexConfig cfg;
    cfg.presolve = true;
    SimplexSolver solver(m, cfg);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::UNBOUNDED, s.status());
}

TEST(PresolveIntegration, BenchmarkStatusesAndObjectivesMatch) {
    const char* benchmarks[] = {
        "afiro.mps", "blend.mps", "sc105.mps", "sc205.mps",
        "scagr7.mps", "share1b.mps", "degen2.mps", "ship04l.mps",
    };

    for (const char* file : benchmarks) {
        SCOPED_TRACE(file);

        MPSParser parser;
        OptimizationModel model = parser.parse(dataPath(file));
        const auto origVars = model.variableCount();
        const auto origCons = model.constraintCount();

        SimplexConfig offCfg;
        offCfg.presolve = false;
        SimplexSolver offSolver(model, offCfg);
        Solution off = offSolver.solve();

        SimplexConfig onCfg;
        onCfg.presolve = true;
        SimplexSolver onSolver(model, onCfg);
        Solution on = onSolver.solve();

        // Neither path may falsely report infeasible/unbounded.
        EXPECT_NE(off.status(), SolverStatus::INFEASIBLE);
        EXPECT_NE(off.status(), SolverStatus::UNBOUNDED);
        EXPECT_NE(on.status(), SolverStatus::INFEASIBLE);
        EXPECT_NE(on.status(), SolverStatus::UNBOUNDED);

        // The original model must not be mutated.
        EXPECT_EQ(model.variableCount(), origVars);
        EXPECT_EQ(model.constraintCount(), origCons);

        // Statuses should agree, and objectives should match.
        EXPECT_EQ(on.status(), off.status());
        if (off.hasObjectiveValue() && on.hasObjectiveValue()) {
            EXPECT_NEAR(on.objectiveValue(), off.objectiveValue(), 1e-4);
        }
    }
}
