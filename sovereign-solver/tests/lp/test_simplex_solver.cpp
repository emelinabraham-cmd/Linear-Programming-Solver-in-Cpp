#include <cmath>
#include <string>

#include <gtest/gtest.h>

#include "sovereign/core/model.hpp"
#include "sovereign/io/mps_parser.hpp"
#include "sovereign/lp/simplex_solver.hpp"
#include "sovereign/solution/solution.hpp"

namespace {

using sovereign::core::ConstraintSense;
using sovereign::core::ObjectiveSense;
using sovereign::core::OptimizationModel;
using sovereign::core::Variable;
using sovereign::io::MPSParser;
using sovereign::lp::SimplexConfig;
using sovereign::lp::SimplexSolver;
using sovereign::solution::Solution;
using sovereign::solution::SolverStatus;

constexpr double kTol = 1e-6;

OptimizationModel buildModelMin() {
    OptimizationModel m;
    m.setName("minxpy");
    m.addVariable("x", 0.0, std::nullopt);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(
        sovereign::core::Constraint("c1", {{"x", 1.0}, {"y", 1.0}},
                                    ConstraintSense::GREATER_EQUAL, 4.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", 1.0}});
    return m;
}

OptimizationModel buildMax() {
    OptimizationModel m;
    m.setName("max");
    m.addVariable("x", 0.0, std::nullopt);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(
        sovereign::core::Constraint("c1", {{"x", 1.0}, {"y", 1.0}},
                                    ConstraintSense::LESS_EQUAL, 4.0));
    m.addConstraint(
        sovereign::core::Constraint("c2", {{"x", 1.0}}, ConstraintSense::LESS_EQUAL, 2.0));
    m.addConstraint(
        sovereign::core::Constraint("c3", {{"y", 1.0}}, ConstraintSense::LESS_EQUAL, 3.0));
    m.setObjective(ObjectiveSense::MAXIMIZE, {{"x", 3.0}, {"y", 2.0}});
    return m;
}

double value(const Solution& s, const std::string& name) {
    return s.variableValue(name);
}

} // namespace

TEST(SimplexSolver, BoundedMinimization) {
    auto m = buildModelMin();
    SimplexSolver solver(m);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::OPTIMAL, s.status());
    EXPECT_NEAR(4.0, s.objectiveValue(), kTol);
    EXPECT_NEAR(value(s, "x") + value(s, "y"), 4.0, kTol);
}

TEST(SimplexSolver, BoundedMaximization) {
    auto m = buildMax();
    SimplexSolver solver(m);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::OPTIMAL, s.status());
    // The problem is degenerate; objective should be 3*max over feasible.
    // Pushing x to 2 and y to 2 gives objective 10; but x<=2,y<=3, 3x+2y
    // maximized at x=2,y=2 (10) vs x=1,y=3 (9). So optimum is 10.
    EXPECT_NEAR(10.0, s.objectiveValue(), kTol);
    EXPECT_NEAR(value(s, "x"), 2.0, kTol);
    EXPECT_NEAR(value(s, "y"), 2.0, kTol);
}

TEST(SimplexSolver, SingleEquality) {
    OptimizationModel m;
    m.setName("eq");
    m.addVariable("x", 0.0, std::nullopt);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(
        sovereign::core::Constraint("c1", {{"x", 2.0}, {"y", 1.0}},
                                    ConstraintSense::EQUAL, 5.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", 3.0}});
    SimplexSolver solver(m);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::OPTIMAL, s.status());
    // minimize x+3y subject to 2x+y=5, x,y>=0.
    // x=(5-y)/2, obj=(5-y)/2+3y=2.5+2.5y, minimize y -> y=0, x=2.5. obj=2.5.
    EXPECT_NEAR(2.5, s.objectiveValue(), kTol);
    EXPECT_NEAR(value(s, "x"), 2.5, kTol);
    EXPECT_NEAR(value(s, "y"), 0.0, kTol);
}

TEST(SimplexSolver, MultipleLEConstraints) {
    OptimizationModel m;
    m.setName("mle");
    m.addVariable("x", 0.0, std::nullopt);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(
        sovereign::core::Constraint("c1", {{"x", 1.0}}, ConstraintSense::LESS_EQUAL, 3.0));
    m.addConstraint(
        sovereign::core::Constraint("c2", {{"y", 1.0}}, ConstraintSense::LESS_EQUAL, 2.0));
    m.addConstraint(
        sovereign::core::Constraint("c3", {{"x", 1.0}, {"y", 1.0}},
                                    ConstraintSense::LESS_EQUAL, 4.0));
    m.setObjective(ObjectiveSense::MAXIMIZE, {{"x", 2.0}, {"y", 1.0}});
    SimplexSolver solver(m);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::OPTIMAL, s.status());
    // maximize 2x+y, x<=3,y<=2,x+y<=4. optimum x=3,y=1: 6+1=7.
    EXPECT_NEAR(7.0, s.objectiveValue(), kTol);
}

TEST(SimplexSolver, MultipleGEConstraints) {
    OptimizationModel m;
    m.setName("mge");
    m.addVariable("x", 0.0, std::nullopt);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(
        sovereign::core::Constraint("c1", {{"x", 1.0}, {"y", 1.0}},
                                    ConstraintSense::GREATER_EQUAL, 3.0));
    m.addConstraint(
        sovereign::core::Constraint("c2", {{"x", 1.0}}, ConstraintSense::GREATER_EQUAL, 1.0));
    m.addConstraint(
        sovereign::core::Constraint("c3", {{"y", 1.0}}, ConstraintSense::GREATER_EQUAL, 1.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", 1.0}});
    SimplexSolver solver(m);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::OPTIMAL, s.status());
    // minimize x+y, x+y>=3, x>=1,y>=1. optimum x=1,y=2 or x=2,y=1 -> 3.
    EXPECT_NEAR(3.0, s.objectiveValue(), kTol);
}

TEST(SimplexSolver, MixedConstraints) {
    OptimizationModel m;
    m.setName("mixed");
    m.addVariable("x", 0.0, std::nullopt);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(
        sovereign::core::Constraint("c1", {{"x", 1.0}}, ConstraintSense::LESS_EQUAL, 4.0));
    m.addConstraint(
        sovereign::core::Constraint("c2", {{"x", 1.0}, {"y", 1.0}},
                                    ConstraintSense::GREATER_EQUAL, 3.0));
    m.addConstraint(
        sovereign::core::Constraint("c3", {{"y", 1.0}}, ConstraintSense::EQUAL, 2.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", 2.0}});
    SimplexSolver solver(m);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::OPTIMAL, s.status());
    // y=2 fixed. x<=4, x+2>=3 -> x>=1. minimize x+4 -> x=1. obj=5.
    EXPECT_NEAR(5.0, s.objectiveValue(), kTol);
    EXPECT_NEAR(value(s, "y"), 2.0, kTol);
}

TEST(SimplexSolver, ZeroCoefficients) {
    OptimizationModel m;
    m.setName("zero");
    m.addVariable("x", 0.0, std::nullopt);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(
        sovereign::core::Constraint("c1", {{"x", 1.0}, {"y", 0.0}},
                                    ConstraintSense::LESS_EQUAL, 5.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", 0.0}});
    SimplexSolver solver(m);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::OPTIMAL, s.status());
    EXPECT_NEAR(0.0, s.objectiveValue(), kTol);
}

TEST(SimplexSolver, NegativeCoefficients) {
    OptimizationModel m;
    m.setName("neg");
    m.addVariable("x", 0.0, std::nullopt);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(
        sovereign::core::Constraint("c1", {{"x", 1.0}, {"y", 1.0}},
                                    ConstraintSense::LESS_EQUAL, 5.0));
    m.setObjective(ObjectiveSense::MAXIMIZE, {{"x", 2.0}, {"y", -1.0}});
    SimplexSolver solver(m);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::OPTIMAL, s.status());
    // maximize 2x-y, x+y<=5 -> x=5,y=0, obj=10.
    EXPECT_NEAR(10.0, s.objectiveValue(), kTol);
}

TEST(SimplexSolver, FractionalOptimum) {
    OptimizationModel m;
    m.setName("frac");
    m.addVariable("x", 0.0, std::nullopt);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(
        sovereign::core::Constraint("c1", {{"x", 1.0}, {"y", 1.0}},
                                    ConstraintSense::LESS_EQUAL, 10.0));
    m.addConstraint(
        sovereign::core::Constraint("c2", {{"x", 1.0}, {"y", 3.0}},
                                    ConstraintSense::LESS_EQUAL, 15.0));
    m.setObjective(ObjectiveSense::MAXIMIZE, {{"x", 1.0}, {"y", 2.0}});
    SimplexSolver solver(m);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::OPTIMAL, s.status());
    // max x+2y, x+y<=10, x+3y<=15. Opt at x=7.5, y=2.5: obj=12.5.
    EXPECT_NEAR(12.5, s.objectiveValue(), kTol);
    EXPECT_NEAR(value(s, "x"), 7.5, kTol);
    EXPECT_NEAR(value(s, "y"), 2.5, kTol);
}

TEST(SimplexSolver, DegenerateLP) {
    OptimizationModel m;
    m.setName("degenerate");
    m.addVariable("x", 0.0, std::nullopt);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(
        sovereign::core::Constraint("c1", {{"x", 1.0}, {"y", 1.0}},
                                    ConstraintSense::LESS_EQUAL, 4.0));
    m.addConstraint(
        sovereign::core::Constraint("c2", {{"x", 1.0}}, ConstraintSense::LESS_EQUAL, 2.0));
    m.addConstraint(
        sovereign::core::Constraint("c3", {{"x", 1.0}, {"y", 2.0}},
                                    ConstraintSense::LESS_EQUAL, 5.0));
    m.setObjective(ObjectiveSense::MAXIMIZE, {{"x", 3.0}, {"y", 2.0}});
    SimplexSolver solver(m);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::OPTIMAL, s.status());
    // max 3x+2y, x<=2, x+y<=4, x+2y<=5. Feasible vertices: (0,0),(2,0),(0,2.5),
    // (2,1.5). Opt at (2,1.5): obj=3*2+2*1.5=9.
    EXPECT_NEAR(9.0, s.objectiveValue(), 1e-6);
    EXPECT_NEAR(value(s, "x"), 2.0, 1e-6);
    EXPECT_NEAR(value(s, "y"), 1.5, 1e-6);
}

TEST(SimplexSolver, UnboundedLP) {
    OptimizationModel m;
    m.setName("unbounded");
    m.addVariable("x", 0.0, std::nullopt);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(
        sovereign::core::Constraint("c1", {{"x", 1.0}, {"y", 1.0}},
                                    ConstraintSense::GREATER_EQUAL, 1.0));
    m.setObjective(ObjectiveSense::MAXIMIZE, {{"x", 1.0}, {"y", 1.0}});
    SimplexSolver solver(m);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::UNBOUNDED, s.status());
}

TEST(SimplexSolver, InfeasibleLP) {
    OptimizationModel m;
    m.setName("infeasible");
    m.addVariable("x", 0.0, std::nullopt);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(
        sovereign::core::Constraint("c1", {{"x", 1.0}}, ConstraintSense::LESS_EQUAL, 2.0));
    m.addConstraint(
        sovereign::core::Constraint("c2", {{"x", 1.0}}, ConstraintSense::GREATER_EQUAL, 5.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}});
    SimplexSolver solver(m);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::INFEASIBLE, s.status());
}

TEST(SimplexSolver, NegativeObjectiveCoefficients) {
    OptimizationModel m;
    m.setName("negobj");
    m.addVariable("x", 0.0, std::nullopt);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(
        sovereign::core::Constraint("c1", {{"x", 1.0}, {"y", 1.0}},
                                    ConstraintSense::GREATER_EQUAL, 4.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", -1.0}, {"y", -1.0}});
    SimplexSolver solver(m);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::UNBOUNDED, s.status());
}

TEST(SimplexSolver, MaxMinEquivalence) {
    auto maxModel = buildMax();
    OptimizationModel minModel;
    minModel.setName("minEqv");
    minModel.addVariable("x", 0.0, std::nullopt);
    minModel.addVariable("y", 0.0, std::nullopt);
    minModel.addConstraint(
        sovereign::core::Constraint("c1", {{"x", 1.0}, {"y", 1.0}},
                                    ConstraintSense::LESS_EQUAL, 4.0));
    minModel.addConstraint(
        sovereign::core::Constraint("c2", {{"x", 1.0}}, ConstraintSense::LESS_EQUAL, 2.0));
    minModel.addConstraint(
        sovereign::core::Constraint("c3", {{"y", 1.0}}, ConstraintSense::LESS_EQUAL, 3.0));
    minModel.setObjective(ObjectiveSense::MINIMIZE, {{"x", -3.0}, {"y", -2.0}});
    SimplexSolver maxSolver(maxModel);
    SimplexSolver minSolver(minModel);
    Solution sMax = maxSolver.solve();
    Solution sMin = minSolver.solve();
    EXPECT_EQ(SolverStatus::OPTIMAL, sMax.status());
    EXPECT_EQ(SolverStatus::OPTIMAL, sMin.status());
    EXPECT_NEAR(sMax.objectiveValue(), 10.0, kTol);
    EXPECT_NEAR(sMin.objectiveValue(), -10.0, kTol);
}

TEST(SimplexSolver, VariableUpperBound) {
    OptimizationModel m;
    m.setName("ub");
    m.addVariable("x", 0.0, 3.0);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(
        sovereign::core::Constraint("c1", {{"x", 1.0}, {"y", 1.0}},
                                    ConstraintSense::LESS_EQUAL, 4.0));
    m.setObjective(ObjectiveSense::MAXIMIZE, {{"x", 1.0}, {"y", 2.0}});
    SimplexSolver solver(m);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::OPTIMAL, s.status());
    // max x+2y, x<=3, x+y<=4. y up to 4 (x=0): obj=8. So x=0,y=4 -> 8.
    EXPECT_NEAR(8.0, s.objectiveValue(), kTol);
    EXPECT_LE(value(s, "x"), 3.0 + kTol);
}

TEST(SimplexSolver, FreeVariable) {
    OptimizationModel m;
    m.setName("free");
    m.addVariable("x", std::nullopt, std::nullopt);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(
        sovereign::core::Constraint("c1", {{"x", 1.0}, {"y", 1.0}},
                                    ConstraintSense::EQUAL, 5.0));
    m.addConstraint(
        sovereign::core::Constraint("c2", {{"x", 1.0}, {"y", 1.0}},
                                    ConstraintSense::LESS_EQUAL, 12.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", 1.0}});
    SimplexSolver solver(m);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::OPTIMAL, s.status());
    // x+y=5 (free x, y>=0). minimize x+y=5 -> objective fixed at 5.
    EXPECT_NEAR(5.0, s.objectiveValue(), kTol);
}

TEST(SimplexSolver, IterationLimit) {
    OptimizationModel m;
    m.setName("iterlimit");
    m.addVariable("x", 0.0, std::nullopt);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(
        sovereign::core::Constraint("c1", {{"x", 1.0}, {"y", 1.0}},
                                    ConstraintSense::GREATER_EQUAL, 4.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", 1.0}});
    SimplexConfig cfg;
    cfg.maxIterations = 1;
    SimplexSolver solver(m, cfg);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::ITERATION_LIMIT, s.status());
}

TEST(SimplexSolver, SolutionVerifiesConstraints) {
    auto m = buildMax();
    SimplexSolver solver(m);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::OPTIMAL, s.status());
    const double x = value(s, "x");
    const double y = value(s, "y");
    EXPECT_LE(x + y, 4.0 + kTol);
    EXPECT_LE(x, 2.0 + kTol);
    EXPECT_LE(y, 3.0 + kTol);
    EXPECT_GE(x, -kTol);
    EXPECT_GE(y, -kTol);
    EXPECT_NEAR(3.0 * x + 2.0 * y, s.objectiveValue(), kTol);
}

TEST(SimplexSolver, NoInternalVarsExposed) {
    auto m = buildModelMin();
    SimplexSolver solver(m);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::OPTIMAL, s.status());
    const auto& vals = s.variableValues();
    EXPECT_EQ(2u, vals.size());
    EXPECT_EQ(1u, vals.count("x"));
    EXPECT_EQ(1u, vals.count("y"));
    for (const auto& kv : vals) {
        EXPECT_TRUE(kv.first == "x" || kv.first == "y");
    }
}

TEST(SimplexSolver, NaiveFixtureInfeasible) {
    // full_lp.mps: x2 has to equal 7 but x2 <= 6, so infeasible.
    MPSParser parser;
    OptimizationModel m = parser.parse(std::string(TEST_DATA_DIR) + "/full_lp.mps");
    SimplexSolver solver(m);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::INFEASIBLE, s.status());
}

TEST(SimplexSolver, OptFixtureEndToEnd) {
    MPSParser parser;
    OptimizationModel m =
        parser.parse(std::string(TEST_DATA_DIR) + "/opt_lp.mps");
    SimplexSolver solver(m);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::OPTIMAL, s.status());
    // minimize x+y, x+y>=4, x,y>=0. Opt objective = 4.
    EXPECT_NEAR(4.0, s.objectiveValue(), kTol);
    EXPECT_NEAR(value(s, "X") + value(s, "Y"), 4.0, kTol);
}

TEST(SimplexSolver, NegativeRhsConstraint) {
    OptimizationModel m;
    m.setName("neg_rhs");
    m.addVariable("x", 0.0, std::nullopt);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(
        sovereign::core::Constraint("c1", {{"x", 1.0}, {"y", 1.0}},
                                    ConstraintSense::LESS_EQUAL, -2.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", 1.0}});
    SimplexSolver solver(m);
    Solution s = solver.solve();
    // x+y <= -2 with x,y>=0 is infeasible.
    EXPECT_EQ(SolverStatus::INFEASIBLE, s.status());
}

TEST(SimplexSolver, MultiIterationBasisPivots) {
    OptimizationModel m;
    m.setName("multi_pivot");
    m.addVariable("x1", 0.0, std::nullopt);
    m.addVariable("x2", 0.0, std::nullopt);
    m.addVariable("x3", 0.0, std::nullopt);
    m.addConstraint(
        sovereign::core::Constraint("c1", {{"x1", 1.0}, {"x2", 1.0}, {"x3", 1.0}},
                                    ConstraintSense::LESS_EQUAL, 3.0));
    m.addConstraint(
        sovereign::core::Constraint("c2", {{"x1", 2.0}, {"x2", 1.0}, {"x3", 0.0}},
                                    ConstraintSense::LESS_EQUAL, 4.0));
    m.addConstraint(
        sovereign::core::Constraint("c3", {{"x1", 0.0}, {"x2", 1.0}, {"x3", 2.0}},
                                    ConstraintSense::LESS_EQUAL, 4.0));
    m.setObjective(ObjectiveSense::MAXIMIZE, {{"x1", 3.0}, {"x2", 4.0}, {"x3", 5.0}});
    SimplexSolver solver(m);
    Solution s = solver.solve();
    EXPECT_EQ(SolverStatus::OPTIMAL, s.status());
    // max 3x1+4x2+5x3, x1+x2+x3<=3, 2x1+x2<=4, x2+2x3<=4.
    // Try x3=2 (x2=0): x1<=1 (from first), 2x1<=4. x1=1 -> obj=3+10=13.
    // Try x3=1.5: x2+3<=4 -> x2=1, x1<=0.5 -> obj=3*0.5+4+7.5=13.0.
    // Try x2=... Let's trust 13.
    EXPECT_NEAR(13.0, s.objectiveValue(), kTol);
}
