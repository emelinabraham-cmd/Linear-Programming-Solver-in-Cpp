#include <gtest/gtest.h>

#include <optional>
#include <string>

#include "sovereign/io/mps_parser.hpp"

using namespace sovereign::io;

namespace {

std::string dataPath(const std::string& name) {
    return std::string(TEST_DATA_DIR) + "/" + name;
}

} // namespace

TEST(MPSParserTest, ValidNameAndRows) {
    MPSParser parser;
    auto model = parser.parse(dataPath("valid_name_rows.mps"));

    EXPECT_EQ(model.name(), "TESTPROB");

    ASSERT_EQ(parser.rows().size(), 4u);
    EXPECT_EQ(parser.rows()[0].type, 'N');
    EXPECT_EQ(parser.rows()[0].name, "COST");
    EXPECT_EQ(parser.rows()[1].type, 'L');
    EXPECT_EQ(parser.rows()[1].name, "LIMIT1");
    EXPECT_EQ(parser.rows()[2].type, 'G');
    EXPECT_EQ(parser.rows()[2].name, "LIMIT2");
    EXPECT_EQ(parser.rows()[3].type, 'E');
    EXPECT_EQ(parser.rows()[3].name, "BALANCE");
}

TEST(MPSParserTest, InvalidRowType) {
    MPSParser parser;
    EXPECT_THROW(parser.parse(dataPath("invalid_row_type.mps")), MPSParseError);
}

TEST(MPSParserTest, MissingRequiredSection) {
    MPSParser parser;
    EXPECT_THROW(parser.parse(dataPath("missing_rows.mps")), MPSParseError);
}

TEST(MPSParserTest, SingleVariableSingleCoefficient) {
    MPSParser parser;
    parser.parse(dataPath("columns_simple.mps"));

    ASSERT_EQ(parser.columnVariables().size(), 1u);
    EXPECT_EQ(parser.columnVariables()[0], "X1");
    EXPECT_DOUBLE_EQ(parser.columnCoefficient("X1", "COST"), 5.0);
    EXPECT_DOUBLE_EQ(parser.columnCoefficient("X1", "LIMIT1"), 2.0);
}

TEST(MPSParserTest, SingleVariableMultipleRows) {
    MPSParser parser;
    parser.parse(dataPath("columns_multi_row.mps"));

    ASSERT_EQ(parser.columnVariables().size(), 1u);
    EXPECT_DOUBLE_EQ(parser.columnCoefficient("X1", "COST"), 5.0);
    EXPECT_DOUBLE_EQ(parser.columnCoefficient("X1", "LIMIT1"), 2.0);
    EXPECT_DOUBLE_EQ(parser.columnCoefficient("X1", "LIMIT2"), 1.0);
    EXPECT_DOUBLE_EQ(parser.columnCoefficient("X1", "BALANCE"), 0.0);
}

TEST(MPSParserTest, MultipleVariables) {
    MPSParser parser;
    parser.parse(dataPath("columns_multi_var.mps"));

    ASSERT_EQ(parser.columnVariables().size(), 2u);
    EXPECT_EQ(parser.columnVariables()[0], "X1");
    EXPECT_EQ(parser.columnVariables()[1], "X2");
    EXPECT_DOUBLE_EQ(parser.columnCoefficient("X1", "COST"), 5.0);
    EXPECT_DOUBLE_EQ(parser.columnCoefficient("X2", "COST"), 3.0);
    EXPECT_DOUBLE_EQ(parser.columnCoefficient("X2", "LIMIT1"), 4.0);
}

TEST(MPSParserTest, RepeatedColumnRecordsAccumulate) {
    MPSParser parser;
    parser.parse(dataPath("columns_repeated.mps"));

    ASSERT_EQ(parser.columnVariables().size(), 1u);
    EXPECT_DOUBLE_EQ(parser.columnCoefficient("X1", "LIMIT1"), 5.0);
}

TEST(MPSParserTest, MultiplePairsOnOneLine) {
    MPSParser parser;
    parser.parse(dataPath("columns_multi_value.mps"));

    ASSERT_EQ(parser.columnVariables().size(), 2u);
    EXPECT_DOUBLE_EQ(parser.columnCoefficient("X1", "COST"), 5.0);
    EXPECT_DOUBLE_EQ(parser.columnCoefficient("X1", "LIMIT1"), 2.0);
    EXPECT_DOUBLE_EQ(parser.columnCoefficient("X2", "LIMIT1"), 4.0);
    EXPECT_DOUBLE_EQ(parser.columnCoefficient("X2", "LIMIT2"), 1.0);
}

TEST(MPSParserTest, UnknownRowReference) {
    MPSParser parser;
    EXPECT_THROW(parser.parse(dataPath("columns_unknown_row.mps")), MPSParseError);
}

TEST(MPSParserTest, MalformedCoefficient) {
    MPSParser parser;
    EXPECT_THROW(parser.parse(dataPath("columns_bad_number.mps")), MPSParseError);
}

TEST(MPSParserTest, SingleRhsValue) {
    MPSParser parser;
    parser.parse(dataPath("rhs_single.mps"));

    EXPECT_DOUBLE_EQ(parser.rhsValue("LIMIT1"), 10.0);
    EXPECT_DOUBLE_EQ(parser.rhsValue("COST"), 0.0);
}

TEST(MPSParserTest, MultipleRhsValues) {
    MPSParser parser;
    parser.parse(dataPath("rhs_multiple.mps"));

    EXPECT_DOUBLE_EQ(parser.rhsValue("LIMIT1"), 10.0);
    EXPECT_DOUBLE_EQ(parser.rhsValue("LIMIT2"), 4.0);
    EXPECT_DOUBLE_EQ(parser.rhsValue("BALANCE"), 7.0);
}

TEST(MPSParserTest, TwoRhsPairsOnOneLine) {
    MPSParser parser;
    parser.parse(dataPath("rhs_two_pairs.mps"));

    EXPECT_DOUBLE_EQ(parser.rhsValue("LIMIT1"), 10.0);
    EXPECT_DOUBLE_EQ(parser.rhsValue("LIMIT2"), 4.0);
}

TEST(MPSParserTest, ZeroRhsValue) {
    MPSParser parser;
    parser.parse(dataPath("rhs_zero.mps"));

    EXPECT_DOUBLE_EQ(parser.rhsValue("LIMIT1"), 0.0);
}

TEST(MPSParserTest, UnknownRhsRowReference) {
    MPSParser parser;
    EXPECT_THROW(parser.parse(dataPath("rhs_unknown_row.mps")), MPSParseError);
}

TEST(MPSParserTest, MalformedRhsValue) {
    MPSParser parser;
    EXPECT_THROW(parser.parse(dataPath("rhs_bad_number.mps")), MPSParseError);
}

TEST(MPSParserTest, MultipleRhsVectorsRejected) {
    MPSParser parser;
    EXPECT_THROW(parser.parse(dataPath("rhs_multiple_vectors.mps")), MPSParseError);
}

TEST(MPSParserTest, NamedRhsVectorStillWorks) {
    MPSParser parser;
    parser.parse(dataPath("rhs_single.mps"));
    EXPECT_DOUBLE_EQ(parser.rhsValue("LIMIT1"), 10.0);
    EXPECT_DOUBLE_EQ(parser.rhsValue("COST"), 0.0);
}

TEST(MPSParserTest, BlankRhsVectorNameWorks) {
    MPSParser parser;
    parser.parse(dataPath("rhs_blank_vector.mps"));

    EXPECT_DOUBLE_EQ(parser.rhsValue("65"), 23.26);
    EXPECT_DOUBLE_EQ(parser.rhsValue("66"), 5.25);
    EXPECT_DOUBLE_EQ(parser.rhsValue("67"), 26.32);
    EXPECT_DOUBLE_EQ(parser.rhsValue("68"), 21.05);
    EXPECT_DOUBLE_EQ(parser.rhsValue("69"), 13.45);
    EXPECT_DOUBLE_EQ(parser.rhsValue("70"), 2.58);
    EXPECT_DOUBLE_EQ(parser.rhsValue("71"), 10.0);
    EXPECT_DOUBLE_EQ(parser.rhsValue("72"), 10.0);
}

TEST(MPSParserTest, BlankRhsVectorTwoPairsOnOneLine) {
    MPSParser parser;
    parser.parse(dataPath("rhs_blank_vector.mps"));

    // First record carries two pairs (65 and 66).
    EXPECT_DOUBLE_EQ(parser.rhsValue("65"), 23.26);
    EXPECT_DOUBLE_EQ(parser.rhsValue("66"), 5.25);
}

TEST(MPSParserTest, MultipleBlankRhsRecordsAccumulate) {
    MPSParser parser;
    parser.parse(dataPath("rhs_blank_vector.mps"));

    EXPECT_DOUBLE_EQ(parser.rhsValue("67"), 26.32);
    EXPECT_DOUBLE_EQ(parser.rhsValue("71"), 10.0);
    EXPECT_DOUBLE_EQ(parser.rhsValue("72"), 10.0);
}

TEST(MPSParserTest, UnknownRowInBlankVectorRhsRejected) {
    MPSParser parser;
    EXPECT_THROW(parser.parse(dataPath("rhs_blank_vector_unknown_row.mps")),
                 MPSParseError);
}

TEST(MPSParserTest, MalformedValueInBlankVectorRhsRejected) {
    MPSParser parser;
    EXPECT_THROW(parser.parse(dataPath("rhs_blank_vector_bad_number.mps")),
                 MPSParseError);
}

TEST(MPSParserTest, BlankRhsVectorModelAssembly) {
    MPSParser parser;
    auto model = parser.parse(dataPath("rhs_blank_vector.mps"));

    EXPECT_EQ(model.name(), "TESTPROB");
    EXPECT_EQ(model.variableCount(), 1u);
    EXPECT_EQ(model.constraintCount(), 8u);

    EXPECT_DOUBLE_EQ(model.getConstraint("65").rhs(), 23.26);
    EXPECT_DOUBLE_EQ(model.getConstraint("66").rhs(), 5.25);
    EXPECT_DOUBLE_EQ(model.getConstraint("67").rhs(), 26.32);
    EXPECT_DOUBLE_EQ(model.getConstraint("68").rhs(), 21.05);
    EXPECT_DOUBLE_EQ(model.getConstraint("69").rhs(), 13.45);
    EXPECT_DOUBLE_EQ(model.getConstraint("70").rhs(), 2.58);
    EXPECT_DOUBLE_EQ(model.getConstraint("71").rhs(), 10.0);
    EXPECT_DOUBLE_EQ(model.getConstraint("72").rhs(), 10.0);
}

TEST(MPSParserTest, ParseBlendIntegration) {
    MPSParser parser;
    auto model = parser.parse(dataPath("blend.mps"));

    EXPECT_EQ(model.name(), "BLEND");
    EXPECT_GT(model.variableCount(), 0u);
    EXPECT_GT(model.constraintCount(), 0u);
    EXPECT_GT(model.nonzeroCount(), 0u);
    EXPECT_EQ(model.objective().sense(),
              sovereign::core::ObjectiveSense::MINIMIZE);
}

TEST(MPSParserTest, LowerBound) {
    MPSParser parser;
    parser.parse(dataPath("bounds_lo.mps"));

    auto b = parser.boundState("X1");
    ASSERT_TRUE(b.lower.has_value());
    EXPECT_DOUBLE_EQ(*b.lower, 5.0);
    EXPECT_FALSE(b.upper.has_value());
}

TEST(MPSParserTest, UpperBound) {
    MPSParser parser;
    parser.parse(dataPath("bounds_up.mps"));

    auto b = parser.boundState("X1");
    ASSERT_TRUE(b.upper.has_value());
    EXPECT_DOUBLE_EQ(*b.upper, 10.0);
    EXPECT_TRUE(b.lower.has_value());
    EXPECT_DOUBLE_EQ(*b.lower, 0.0);
}

TEST(MPSParserTest, FixedBound) {
    MPSParser parser;
    parser.parse(dataPath("bounds_fx.mps"));

    auto b = parser.boundState("X1");
    ASSERT_TRUE(b.lower.has_value());
    ASSERT_TRUE(b.upper.has_value());
    EXPECT_DOUBLE_EQ(*b.lower, 7.0);
    EXPECT_DOUBLE_EQ(*b.upper, 7.0);
}

TEST(MPSParserTest, FreeBound) {
    MPSParser parser;
    parser.parse(dataPath("bounds_fr.mps"));

    auto b = parser.boundState("X1");
    EXPECT_FALSE(b.lower.has_value());
    EXPECT_FALSE(b.upper.has_value());
}

TEST(MPSParserTest, MinusInfinityLowerBound) {
    MPSParser parser;
    parser.parse(dataPath("bounds_mi.mps"));

    auto b = parser.boundState("X1");
    EXPECT_FALSE(b.lower.has_value());
    EXPECT_FALSE(b.upper.has_value());
}

TEST(MPSParserTest, PlusInfinityUpperBound) {
    MPSParser parser;
    parser.parse(dataPath("bounds_pl.mps"));

    auto b = parser.boundState("X1");
    EXPECT_TRUE(b.lower.has_value());
    EXPECT_DOUBLE_EQ(*b.lower, 0.0);
    EXPECT_FALSE(b.upper.has_value());
}

TEST(MPSParserTest, MultipleBoundsOnOneVariable) {
    MPSParser parser;
    parser.parse(dataPath("bounds_multiple.mps"));

    auto b = parser.boundState("X1");
    ASSERT_TRUE(b.lower.has_value());
    ASSERT_TRUE(b.upper.has_value());
    EXPECT_DOUBLE_EQ(*b.lower, 5.0);
    EXPECT_DOUBLE_EQ(*b.upper, 10.0);
}

TEST(MPSParserTest, UnknownVariableInBounds) {
    MPSParser parser;
    EXPECT_THROW(parser.parse(dataPath("bounds_unknown_var.mps")), MPSParseError);
}

TEST(MPSParserTest, MalformedBoundValue) {
    MPSParser parser;
    EXPECT_THROW(parser.parse(dataPath("bounds_bad_number.mps")), MPSParseError);
}

TEST(MPSParserTest, DefaultBounds) {
    MPSParser parser;
    parser.parse(dataPath("bounds_default.mps"));

    auto b = parser.boundState("X1");
    ASSERT_TRUE(b.lower.has_value());
    EXPECT_DOUBLE_EQ(*b.lower, 0.0);
    EXPECT_FALSE(b.upper.has_value());
}

TEST(MPSParserTest, ContradictoryBoundsRejected) {
    MPSParser parser;
    EXPECT_THROW(parser.parse(dataPath("bounds_contradictory.mps")), MPSParseError);
}

TEST(MPSParserTest, CompleteModelAssembly) {
    MPSParser parser;
    auto model = parser.parse(dataPath("full_lp.mps"));

    EXPECT_EQ(model.name(), "FULLPROB");
    EXPECT_EQ(model.variableCount(), 2u);
    EXPECT_EQ(model.constraintCount(), 3u);
    EXPECT_EQ(model.nonzeroCount(), 5u);

    const auto& x1 = model.getVariable("X1");
    ASSERT_TRUE(x1.lower().has_value());
    EXPECT_DOUBLE_EQ(*x1.lower(), 1.0);
    EXPECT_FALSE(x1.upper().has_value());

    const auto& x2 = model.getVariable("X2");
    EXPECT_TRUE(x2.lower().has_value());
    EXPECT_DOUBLE_EQ(*x2.lower(), 0.0);
    ASSERT_TRUE(x2.upper().has_value());
    EXPECT_DOUBLE_EQ(*x2.upper(), 6.0);

    EXPECT_EQ(model.getConstraint("LIMIT1").sense(),
              sovereign::core::ConstraintSense::LESS_EQUAL);
    EXPECT_EQ(model.getConstraint("LIMIT2").sense(),
              sovereign::core::ConstraintSense::GREATER_EQUAL);
    EXPECT_EQ(model.getConstraint("BALANCE").sense(),
              sovereign::core::ConstraintSense::EQUAL);

    EXPECT_DOUBLE_EQ(model.getConstraint("LIMIT1").rhs(), 10.0);
    EXPECT_DOUBLE_EQ(model.getConstraint("LIMIT2").rhs(), 4.0);
    EXPECT_DOUBLE_EQ(model.getConstraint("BALANCE").rhs(), 7.0);

    EXPECT_EQ(model.objective().sense(),
              sovereign::core::ObjectiveSense::MINIMIZE);
    EXPECT_DOUBLE_EQ(model.objective().coefficient("X1"), 5.0);
    EXPECT_DOUBLE_EQ(model.objective().coefficient("X2"), 2.0);
}

TEST(MPSParserTest, DefaultBoundsInAssembly) {
    MPSParser parser;
    auto model = parser.parse(dataPath("full_default_bounds.mps"));

    EXPECT_EQ(model.variableCount(), 2u);
    const auto& x1 = model.getVariable("X1");
    const auto& x2 = model.getVariable("X2");
    ASSERT_TRUE(x1.lower().has_value());
    ASSERT_TRUE(x2.lower().has_value());
    EXPECT_DOUBLE_EQ(*x1.lower(), 0.0);
    EXPECT_DOUBLE_EQ(*x2.lower(), 0.0);
    EXPECT_FALSE(x1.upper().has_value());
    EXPECT_FALSE(x2.upper().has_value());
}

TEST(MPSParserTest, VariableInMultipleConstraints) {
    MPSParser parser;
    auto model = parser.parse(dataPath("multi_constraint_var.mps"));

    EXPECT_EQ(model.variableCount(), 1u);
    EXPECT_EQ(model.constraintCount(), 3u);
    EXPECT_EQ(model.nonzeroCount(), 3u);

    EXPECT_DOUBLE_EQ(model.getConstraint("C1").coefficient("X1"), 1.0);
    EXPECT_DOUBLE_EQ(model.getConstraint("C2").coefficient("X1"), 2.0);
    EXPECT_DOUBLE_EQ(model.getConstraint("C3").coefficient("X1"), 3.0);
}
