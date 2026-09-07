#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

#include "sovereign/core/constraint.hpp"
#include "sovereign/core/model.hpp"
#include "sovereign/core/objective.hpp"
#include "sovereign/core/variable.hpp"

using namespace sovereign::core;

namespace {

OptimizationModel makeSmallLp() {
    OptimizationModel model;
    model.addVariable("x", 0.0, std::nullopt);
    model.addVariable("y", 0.0, std::nullopt);
    model.addConstraint(Constraint("c1", {{"x", 2.0}, {"y", 1.0}},
                                   ConstraintSense::GREATER_EQUAL, 4.0));
    model.addConstraint(Constraint("c2", {{"x", 1.0}, {"y", 2.0}},
                                   ConstraintSense::GREATER_EQUAL, 3.0));
    model.setObjective(
        Objective(ObjectiveSense::MINIMIZE, {{"x", 5.0}, {"y", 2.0}}));
    return model;
}

} // namespace

TEST(VariableTest, CreationWithDefaultContinuousBounds) {
    Variable x("x", 0.0, std::nullopt);
    EXPECT_EQ(x.name(), "x");
    EXPECT_EQ(x.type(), VariableType::CONTINUOUS);
    EXPECT_TRUE(x.hasLowerBound());
    EXPECT_FALSE(x.hasUpperBound());
    EXPECT_DOUBLE_EQ(*x.lower(), 0.0);
}

TEST(ConstraintTest, Creation) {
    Constraint c("c1", {{"x", 2.0}, {"y", 3.0}}, ConstraintSense::LESS_EQUAL, 10.0);
    EXPECT_EQ(c.name(), "c1");
    EXPECT_EQ(c.sense(), ConstraintSense::LESS_EQUAL);
    EXPECT_DOUBLE_EQ(c.rhs(), 10.0);
    EXPECT_DOUBLE_EQ(c.coefficient("x"), 2.0);
    EXPECT_DOUBLE_EQ(c.coefficient("y"), 3.0);
    EXPECT_DOUBLE_EQ(c.coefficient("z"), 0.0);
}

TEST(ObjectiveTest, Creation) {
    Objective obj(ObjectiveSense::MINIMIZE, {{"x", 5.0}, {"y", 2.0}});
    EXPECT_EQ(obj.sense(), ObjectiveSense::MINIMIZE);
    EXPECT_DOUBLE_EQ(obj.coefficient("x"), 5.0);
    EXPECT_DOUBLE_EQ(obj.coefficient("y"), 2.0);
}

TEST(ModelTest, Construction) {
    OptimizationModel model = makeSmallLp();
    EXPECT_EQ(model.variableCount(), 2u);
    EXPECT_EQ(model.constraintCount(), 2u);
    EXPECT_EQ(model.objective().sense(), ObjectiveSense::MINIMIZE);
    EXPECT_DOUBLE_EQ(model.objective().coefficient("x"), 5.0);
    EXPECT_DOUBLE_EQ(model.getConstraint("c1").coefficient("y"), 1.0);
}

TEST(ModelTest, DuplicateVariableFails) {
    OptimizationModel model;
    model.addVariable("x", 0.0, std::nullopt);
    EXPECT_THROW(model.addVariable("x", 0.0, std::nullopt), std::invalid_argument);
}

TEST(ModelTest, DuplicateConstraintFails) {
    OptimizationModel model;
    model.addVariable("x", 0.0, std::nullopt);
    model.addVariable("y", 0.0, std::nullopt);
    model.addConstraint(Constraint("c1", {{"x", 1.0}}, ConstraintSense::LESS_EQUAL, 1.0));
    EXPECT_THROW(model.addConstraint(Constraint("c1", {{"y", 1.0}},
                                                ConstraintSense::LESS_EQUAL, 1.0)),
                 std::invalid_argument);
}

TEST(ModelTest, InvalidBoundsFail) {
    EXPECT_THROW(Variable("x", 5.0, 1.0), std::invalid_argument);

    OptimizationModel model;
    EXPECT_THROW(model.addVariable("y", 5.0, 1.0), std::invalid_argument);
}

TEST(ModelTest, UnknownVariableInConstraintFails) {
    OptimizationModel model;
    model.addVariable("x", 0.0, std::nullopt);
    EXPECT_THROW(model.addConstraint(Constraint("c1", {{"x", 1.0}, {"y", 1.0}},
                                                ConstraintSense::LESS_EQUAL, 1.0)),
                 std::invalid_argument);
}

TEST(ModelTest, UnknownVariableInObjectiveFails) {
    OptimizationModel model;
    model.addVariable("x", 0.0, std::nullopt);
    EXPECT_THROW(model.setObjective(
                     Objective(ObjectiveSense::MINIMIZE, {{"x", 1.0}, {"y", 1.0}})),
                 std::invalid_argument);
}

TEST(ModelTest, NonzeroCount) {
    OptimizationModel model = makeSmallLp();
    EXPECT_EQ(model.nonzeroCount(), 4u);
}
