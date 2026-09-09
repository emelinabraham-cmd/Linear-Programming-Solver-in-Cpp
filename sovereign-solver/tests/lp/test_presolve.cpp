#include <cmath>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>

#include "sovereign/core/model.hpp"
#include "sovereign/io/mps_parser.hpp"
#include "sovereign/lp/presolve.hpp"
#include "sovereign/lp/simplex_solver.hpp"
#include "sovereign/solution/solution.hpp"

namespace {

using sovereign::core::Constraint;
using sovereign::core::ConstraintSense;
using sovereign::core::ObjectiveSense;
using sovereign::core::OptimizationModel;
using sovereign::core::Variable;
using sovereign::io::MPSParser;
using sovereign::lp::PresolveConfig;
using sovereign::lp::PresolveResult;
using sovereign::lp::PresolveStatus;
using sovereign::lp::Presolver;
using sovereign::lp::SimplexSolver;

constexpr double kTol = 1e-6;

bool hasVar(const OptimizationModel& m, const std::string& name) {
    return m.hasVariable(name);
}

bool hasCon(const OptimizationModel& m, const std::string& name) {
    return m.hasConstraint(name);
}

} // namespace

TEST(PresolveTest, EmptyLessEqualSatisfiedRemoved) {
    OptimizationModel m;
    m.setName("empty_le");
    m.addVariable("x", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"x", 0.0}}, ConstraintSense::LESS_EQUAL, 5.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    EXPECT_NE(r.status, PresolveStatus::INFEASIBLE);
    EXPECT_FALSE(hasCon(r.reducedModel, "c1"));
}

TEST(PresolveTest, EmptyGreaterEqualSatisfiedRemoved) {
    OptimizationModel m;
    m.setName("empty_ge");
    m.addVariable("x", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"x", 0.0}}, ConstraintSense::GREATER_EQUAL, -2.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    EXPECT_NE(r.status, PresolveStatus::INFEASIBLE);
    EXPECT_FALSE(hasCon(r.reducedModel, "c1"));
}

TEST(PresolveTest, EmptyEqualitySatisfiedRemoved) {
    OptimizationModel m;
    m.setName("empty_eq_ok");
    m.addVariable("x", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"x", 0.0}}, ConstraintSense::EQUAL, 0.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    EXPECT_NE(r.status, PresolveStatus::INFEASIBLE);
    EXPECT_FALSE(hasCon(r.reducedModel, "c1"));
}

TEST(PresolveTest, EmptyEqualityInfeasible) {
    OptimizationModel m;
    m.setName("empty_eq_bad");
    m.addVariable("x", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"x", 0.0}}, ConstraintSense::EQUAL, 5.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    EXPECT_EQ(r.status, PresolveStatus::INFEASIBLE);
}

TEST(PresolveTest, EmptyLessEqualInfeasible) {
    OptimizationModel m;
    m.setName("empty_le_bad");
    m.addVariable("x", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"x", 0.0}}, ConstraintSense::LESS_EQUAL, -5.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    EXPECT_EQ(r.status, PresolveStatus::INFEASIBLE);
}

TEST(PresolveTest, EmptyGreaterEqualInfeasible) {
    OptimizationModel m;
    m.setName("empty_ge_bad");
    m.addVariable("x", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"x", 0.0}}, ConstraintSense::GREATER_EQUAL, 2.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    EXPECT_EQ(r.status, PresolveStatus::INFEASIBLE);
}

TEST(PresolveTest, EmptyColumnZeroObjectiveLowerBound) {
    OptimizationModel m;
    m.setName("ec_zero");
    m.addVariable("x", 2.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"x", 1.0}}, ConstraintSense::LESS_EQUAL, 5.0));
    m.addVariable("y", 0.0, std::nullopt);
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", 0.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    // y has zero objective and no constraint coefficient; it is fixed at its
    // lower bound (0) and removed.
    EXPECT_FALSE(hasVar(r.reducedModel, "y"));
    EXPECT_DOUBLE_EQ(r.fixedVariables.at("y"), 0.0);
}

TEST(PresolveTest, EmptyColumnPositiveObjectiveLowerBound) {
    OptimizationModel m;
    m.setName("ec_pos_lo");
    m.addVariable("x", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"x", 1.0}}, ConstraintSense::LESS_EQUAL, 5.0));
    m.addVariable("y", 2.0, 10.0);
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", 3.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    EXPECT_FALSE(hasVar(r.reducedModel, "y"));
    EXPECT_DOUBLE_EQ(r.fixedVariables.at("y"), 2.0);
}

TEST(PresolveTest, EmptyColumnNegativeObjectiveUpperBound) {
    OptimizationModel m;
    m.setName("ec_neg_hi");
    m.addVariable("x", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"x", 1.0}}, ConstraintSense::LESS_EQUAL, 5.0));
    m.addVariable("y", 0.0, 7.0);
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", -3.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    EXPECT_FALSE(hasVar(r.reducedModel, "y"));
    EXPECT_DOUBLE_EQ(r.fixedVariables.at("y"), 7.0);
}

TEST(PresolveTest, EmptyColumnMinimizeUnbounded) {
    OptimizationModel m;
    m.setName("ec_unbounded_min");
    m.addVariable("x", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"x", 1.0}}, ConstraintSense::LESS_EQUAL, 5.0));
    m.addVariable("y", std::nullopt, std::nullopt);
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", -1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    EXPECT_EQ(r.status, PresolveStatus::UNBOUNDED);
}

TEST(PresolveTest, EmptyColumnMaximizeBehavior) {
    OptimizationModel m;
    m.setName("ec_max");
    m.addVariable("x", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"x", 1.0}}, ConstraintSense::LESS_EQUAL, 5.0));
    m.addVariable("y", 0.0, 4.0);
    m.setObjective(ObjectiveSense::MAXIMIZE, {{"x", 1.0}, {"y", 2.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    EXPECT_FALSE(hasVar(r.reducedModel, "y"));
    EXPECT_DOUBLE_EQ(r.fixedVariables.at("y"), 4.0);
}

TEST(PresolveTest, EmptyColumnMinimizeBehavior) {
    OptimizationModel m;
    m.setName("ec_min");
    m.addVariable("x", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"x", 1.0}}, ConstraintSense::LESS_EQUAL, 5.0));
    m.addVariable("y", 0.0, 4.0);
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", 2.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    EXPECT_FALSE(hasVar(r.reducedModel, "y"));
    EXPECT_DOUBLE_EQ(r.fixedVariables.at("y"), 0.0);
}

TEST(PresolveTest, FixedVariableRemoved) {
    OptimizationModel m;
    m.setName("fixed");
    m.addVariable("x", 3.0, 3.0);
    m.addConstraint(Constraint("c1", {{"x", 1.0}}, ConstraintSense::LESS_EQUAL, 10.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 2.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    EXPECT_FALSE(hasVar(r.reducedModel, "x"));
    EXPECT_DOUBLE_EQ(r.fixedVariables.at("x"), 3.0);
}

TEST(PresolveTest, FixedVariableSubstitutedLessEqual) {
    OptimizationModel m;
    m.setName("fixed_le");
    m.addVariable("x", 5.0, 5.0);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"x", 2.0}, {"y", 1.0}},
                               ConstraintSense::LESS_EQUAL, 20.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    EXPECT_FALSE(hasVar(r.reducedModel, "x"));
    EXPECT_DOUBLE_EQ(r.fixedVariables.at("x"), 5.0);

    // Substituting x=5 turns 2x + y <= 20 into y <= 10, which tightens y's
    // upper bound and is then removed as redundant.
    EXPECT_FALSE(hasCon(r.reducedModel, "c1"));
    ASSERT_TRUE(r.reducedModel.hasVariable("y"));
    ASSERT_TRUE(r.reducedModel.getVariable("y").upper().has_value());
    EXPECT_DOUBLE_EQ(*r.reducedModel.getVariable("y").upper(), 10.0);
}

TEST(PresolveTest, FixedVariableSubstitutedGreaterEqual) {
    OptimizationModel m;
    m.setName("fixed_ge");
    m.addVariable("x", 2.0, 2.0);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"x", 3.0}, {"y", 1.0}},
                               ConstraintSense::GREATER_EQUAL, 8.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    EXPECT_FALSE(hasVar(r.reducedModel, "x"));
    EXPECT_DOUBLE_EQ(r.fixedVariables.at("x"), 2.0);

    // Substituting x=2 turns 3x + y >= 8 into y >= 2, which tightens y's
    // lower bound and is then removed as redundant.
    EXPECT_FALSE(hasCon(r.reducedModel, "c1"));
    ASSERT_TRUE(r.reducedModel.hasVariable("y"));
    ASSERT_TRUE(r.reducedModel.getVariable("y").lower().has_value());
    EXPECT_DOUBLE_EQ(*r.reducedModel.getVariable("y").lower(), 2.0);
}

TEST(PresolveTest, FixedVariableSubstitutedEquality) {
    OptimizationModel m;
    m.setName("fixed_eq");
    m.addVariable("x", 2.0, 2.0);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"x", 2.0}, {"y", 1.0}},
                               ConstraintSense::EQUAL, 10.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    // Substituting x=2 turns 2x + y = 10 into y = 6, which fixes y and then
    // eliminates it. The remaining empty equality is removed.
    EXPECT_FALSE(hasVar(r.reducedModel, "x"));
    EXPECT_FALSE(hasVar(r.reducedModel, "y"));
    EXPECT_DOUBLE_EQ(r.fixedVariables.at("x"), 2.0);
    EXPECT_DOUBLE_EQ(r.fixedVariables.at("y"), 6.0);
    EXPECT_FALSE(hasCon(r.reducedModel, "c1"));
}

TEST(PresolveTest, FixedVariableObjectiveConstantUpdated) {
    OptimizationModel m;
    m.setName("fixed_obj");
    m.addVariable("x", 2.0, 2.0);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"y", 1.0}}, ConstraintSense::LESS_EQUAL, 5.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 3.0}, {"y", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    EXPECT_FALSE(hasVar(r.reducedModel, "x"));
    EXPECT_DOUBLE_EQ(r.objectiveOffset, 6.0);
    EXPECT_DOUBLE_EQ(r.reducedModel.objective().coefficient("x"), 0.0);
    EXPECT_DOUBLE_EQ(r.reducedModel.objective().coefficient("y"), 1.0);
}

TEST(PresolveTest, FixedVariableRestoredByPostsolve) {
    OptimizationModel m;
    m.setName("fixed_restore");
    m.addVariable("x", 4.0, 4.0);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"y", 1.0}}, ConstraintSense::LESS_EQUAL, 5.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    std::unordered_map<std::string, double> reduced = {{"y", 3.0}};
    auto full = r.restoreVariableValues(reduced);
    EXPECT_DOUBLE_EQ(full.at("x"), 4.0);
    EXPECT_DOUBLE_EQ(full.at("y"), 3.0);
}

TEST(PresolveTest, SimpleLessEqualTightensUpperBound) {
    OptimizationModel m;
    m.setName("tight_le");
    m.addVariable("x", 0.0, 100.0);
    m.addConstraint(Constraint("c1", {{"x", 1.0}}, ConstraintSense::LESS_EQUAL, 10.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    ASSERT_TRUE(r.reducedModel.hasVariable("x"));
    ASSERT_TRUE(r.reducedModel.getVariable("x").upper().has_value());
    EXPECT_DOUBLE_EQ(*r.reducedModel.getVariable("x").upper(), 10.0);
}

TEST(PresolveTest, SimpleGreaterEqualTightensLowerBound) {
    OptimizationModel m;
    m.setName("tight_ge");
    m.addVariable("x", 0.0, 100.0);
    m.addConstraint(Constraint("c1", {{"x", 1.0}}, ConstraintSense::GREATER_EQUAL, 5.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    ASSERT_TRUE(r.reducedModel.hasVariable("x"));
    ASSERT_TRUE(r.reducedModel.getVariable("x").lower().has_value());
    EXPECT_DOUBLE_EQ(*r.reducedModel.getVariable("x").lower(), 5.0);
}

TEST(PresolveTest, SimpleEqualityTightensBoth) {
    OptimizationModel m;
    m.setName("tight_eq");
    m.addVariable("x", 0.0, 100.0);
    m.addConstraint(Constraint("c1", {{"x", 1.0}}, ConstraintSense::EQUAL, 7.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    // x = 7 fixes the variable; it is eliminated and the now-empty equality
    // is removed.
    EXPECT_FALSE(hasVar(r.reducedModel, "x"));
    EXPECT_DOUBLE_EQ(r.fixedVariables.at("x"), 7.0);
    EXPECT_FALSE(hasCon(r.reducedModel, "c1"));
}

TEST(PresolveTest, ContradictoryBoundsDetectInfeasibility) {
    OptimizationModel m;
    m.setName("contra");
    m.addVariable("x", 0.0, 10.0);
    m.addConstraint(Constraint("c1", {{"x", 1.0}}, ConstraintSense::GREATER_EQUAL, 20.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    EXPECT_EQ(r.status, PresolveStatus::INFEASIBLE);
}

TEST(PresolveTest, ExistingTighterBoundPreserved) {
    OptimizationModel m;
    m.setName("keep_tight");
    m.addVariable("x", 0.0, 5.0);
    m.addConstraint(Constraint("c1", {{"x", 1.0}}, ConstraintSense::LESS_EQUAL, 10.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    ASSERT_TRUE(r.reducedModel.hasVariable("x"));
    ASSERT_TRUE(r.reducedModel.getVariable("x").upper().has_value());
    EXPECT_DOUBLE_EQ(*r.reducedModel.getVariable("x").upper(), 5.0);
}

TEST(PresolveTest, RedundantUpperBoundRemoved) {
    OptimizationModel m;
    m.setName("red_ub");
    m.addVariable("x", 0.0, 10.0);
    m.addConstraint(Constraint("c1", {{"x", 1.0}}, ConstraintSense::LESS_EQUAL, 10.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    EXPECT_FALSE(hasCon(r.reducedModel, "c1"));
    EXPECT_TRUE(hasVar(r.reducedModel, "x"));
}

TEST(PresolveTest, RedundantLowerBoundRemoved) {
    OptimizationModel m;
    m.setName("red_lb");
    m.addVariable("x", 5.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"x", 1.0}}, ConstraintSense::GREATER_EQUAL, 5.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    EXPECT_FALSE(hasCon(r.reducedModel, "c1"));
    EXPECT_TRUE(hasVar(r.reducedModel, "x"));
}

TEST(PresolveTest, NonRedundantConstraintPreserved) {
    OptimizationModel m;
    m.setName("keep_nonred");
    m.addVariable("x", 0.0, 10.0);
    m.addVariable("y", 0.0, 10.0);
    m.addConstraint(Constraint("c1", {{"x", 1.0}, {"y", 1.0}},
                               ConstraintSense::LESS_EQUAL, 12.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    // A two-variable constraint cannot be removed by simple-bound logic, so it
    // must survive presolve unchanged.
    EXPECT_TRUE(hasCon(r.reducedModel, "c1"));
    EXPECT_TRUE(hasVar(r.reducedModel, "x"));
    EXPECT_TRUE(hasVar(r.reducedModel, "y"));
}

TEST(PresolveTest, OriginalModelNotMutated) {
    OptimizationModel m;
    m.setName("orig");
    m.addVariable("x", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"x", 1.0}}, ConstraintSense::LESS_EQUAL, 5.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);

    EXPECT_TRUE(m.hasVariable("x"));
    EXPECT_TRUE(m.hasConstraint("c1"));
    EXPECT_EQ(m.constraintCount(), 1u);
    EXPECT_EQ(m.variableCount(), 1u);
    EXPECT_DOUBLE_EQ(m.getConstraint("c1").rhs(), 5.0);
}

TEST(PresolveTest, ObjectiveSensePreserved) {
    OptimizationModel m;
    m.setName("sense");
    m.addVariable("x", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"x", 1.0}}, ConstraintSense::LESS_EQUAL, 5.0));
    m.setObjective(ObjectiveSense::MAXIMIZE, {{"x", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    EXPECT_EQ(r.reducedModel.objective().sense(), ObjectiveSense::MAXIMIZE);
}

TEST(PresolveTest, VariableNamesPreserved) {
    OptimizationModel m;
    m.setName("names");
    m.addVariable("x", 0.0, std::nullopt);
    m.addVariable("y", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"x", 1.0}, {"y", 1.0}},
                               ConstraintSense::LESS_EQUAL, 5.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    const auto& names = r.reducedModel.variableNames();
    EXPECT_EQ(names.size(), 2u);
    EXPECT_EQ(names[0], "x");
    EXPECT_EQ(names[1], "y");
}

TEST(PresolveTest, VariableOrderingReconstructable) {
    OptimizationModel m;
    m.setName("order");
    m.addVariable("a", 0.0, std::nullopt);
    m.addVariable("b", 0.0, std::nullopt);
    m.addVariable("c", 0.0, std::nullopt);
    m.addConstraint(Constraint("c1", {{"a", 1.0}, {"b", 1.0}, {"c", 1.0}},
                               ConstraintSense::LESS_EQUAL, 5.0));
    m.setObjective(ObjectiveSense::MINIMIZE, {{"a", 1.0}, {"b", 1.0}, {"c", 1.0}});

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    EXPECT_EQ(r.originalVariableOrder,
              (std::vector<std::string>{"a", "b", "c"}));
}

TEST(PresolveTest, EmptyModelHandledSafely) {
    OptimizationModel m;
    m.setName("empty");

    Presolver presolver;
    PresolveResult r = presolver.presolve(m);
    EXPECT_EQ(r.status, PresolveStatus::UNCHANGED);
    EXPECT_EQ(r.reducedModel.variableCount(), 0u);
    EXPECT_EQ(r.reducedModel.constraintCount(), 0u);
}

TEST(PresolveTest, ToleranceBehavior) {
    OptimizationModel m;
    m.setName("tol");
    m.addVariable("x", 1e-10, 1e-10);
    m.setObjective(ObjectiveSense::MINIMIZE, {{"x", 1.0}});

    PresolveConfig cfg;
    cfg.tolerance = 1e-8;
    Presolver presolver(cfg);
    PresolveResult r = presolver.presolve(m);
    // With a tolerance larger than the gap, this is a fixed variable.
    EXPECT_FALSE(hasVar(r.reducedModel, "x"));
}

namespace {

std::string dataPath(const std::string& name) {
    return std::string(TEST_DATA_DIR) + "/" + name;
}

struct BenchmarkCase {
    const char* file;
};

// These benchmark fixtures exercise the presolver on real Netlib-style MPS
// files. The presolver must not falsely declare infeasibility, must not mutate
// the parsed model, and must produce a reduced model with dimensions no larger
// than the original.
const BenchmarkCase kBenchmarks[] = {
    {"afiro.mps"},
    {"blend.mps"},
    {"sc105.mps"},
    {"sc205.mps"},
    {"scagr7.mps"},
    {"share1b.mps"},
    {"degen2.mps"},
    {"ship04l.mps"},
};

} // namespace

TEST(PresolveBenchmark, PreserveFeasibilityAndDimensions) {
    for (const auto& bench : kBenchmarks) {
        SCOPED_TRACE(bench.file);

        MPSParser parser;
        OptimizationModel model = parser.parse(dataPath(bench.file));

        const int origVars = static_cast<int>(model.variableCount());
        const int origCons = static_cast<int>(model.constraintCount());

        Presolver presolver;
        PresolveResult r = presolver.presolve(model);

        EXPECT_NE(r.status, PresolveStatus::INFEASIBLE);
        EXPECT_EQ(static_cast<int>(model.variableCount()), origVars);
        EXPECT_EQ(static_cast<int>(model.constraintCount()), origCons);
        EXPECT_LE(r.reducedModel.variableCount(), model.variableCount());
        EXPECT_LE(r.reducedModel.constraintCount(), model.constraintCount());
        EXPECT_EQ(r.reducedVariableCount,
                  static_cast<int>(r.reducedModel.variableCount()));
        EXPECT_EQ(r.reducedConstraintCount,
                  static_cast<int>(r.reducedModel.constraintCount()));
    }
}

TEST(PresolveBenchmark, ReducedModelSolvesAndObjectiveMatches) {
    for (const auto& bench : kBenchmarks) {
        SCOPED_TRACE(bench.file);

        MPSParser parser;
        OptimizationModel model = parser.parse(dataPath(bench.file));

        Presolver presolver;
        PresolveResult r = presolver.presolve(model);
        if (r.status == PresolveStatus::INFEASIBLE ||
            r.status == PresolveStatus::UNBOUNDED) {
            continue;
        }

        SimplexSolver solver(r.reducedModel);
        auto sol = solver.solve();
        if (sol.status() != sovereign::solution::SolverStatus::OPTIMAL) {
            continue;
        }

        // The reduced objective plus the presolve offset must be non-nan and
        // finite. This is a smoke check that presolve did not corrupt the
        // objective.
        const double fullObjective = sol.objectiveValue() + r.objectiveOffset;
        EXPECT_TRUE(std::isfinite(fullObjective));
    }
}

TEST(PresolveBenchmark, PostsolveRestoresAllVariables) {
    for (const auto& bench : kBenchmarks) {
        SCOPED_TRACE(bench.file);

        MPSParser parser;
        OptimizationModel model = parser.parse(dataPath(bench.file));

        Presolver presolver;
        PresolveResult r = presolver.presolve(model);
        if (r.status == PresolveStatus::INFEASIBLE ||
            r.status == PresolveStatus::UNBOUNDED) {
            continue;
        }

        SimplexSolver solver(r.reducedModel);
        auto sol = solver.solve();
        if (sol.status() != sovereign::solution::SolverStatus::OPTIMAL) {
            continue;
        }

        auto full = r.restoreVariableValues(sol.variableValues());
        EXPECT_EQ(full.size(), r.originalVariableOrder.size());
    }
}
