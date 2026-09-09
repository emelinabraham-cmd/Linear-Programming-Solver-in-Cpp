#include "sovereign/io/mps_parser.hpp"

#include <cerrno>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace sovereign::io {

MPSParseError::MPSParseError(const std::string& filename, int line,
                             const std::string& message)
    : std::runtime_error("MPS parse error in '" + filename + "' at line " +
                         std::to_string(line) + ": " + message) {}

namespace {

enum class Section { NONE, NAME, ROWS, COLUMNS, RHS, RANGES, BOUNDS, ENDATA };

bool hasLeadingWhitespace(const std::string& s) {
    return !s.empty() && (s[0] == ' ' || s[0] == '\t');
}

// In fixed-field MPS, the RHS vector name occupies columns 5-12 (0-based
// indices 4..11). Returns true when that field contains no non-whitespace
// character, meaning the record has an omitted/blank vector name and begins
// directly with (row, value) pairs.
bool isRhsVectorNameBlank(const std::string& line) {
    constexpr std::size_t begin = 4;
    constexpr std::size_t end = 12;
    for (std::size_t i = begin; i < end && i < line.size(); ++i) {
        const char c = line[i];
        if (c != ' ' && c != '\t') {
            return false;
        }
    }
    return true;
}

std::string trim(const std::string& s) {
    std::size_t first = s.find_first_not_of(" \t");
    if (first == std::string::npos) {
        return {};
    }
    std::size_t last = s.find_last_not_of(" \t");
    return s.substr(first, last - first + 1);
}

bool isSectionKeyword(const std::string& token) {
    return token == "NAME" || token == "ROWS" || token == "COLUMNS" ||
           token == "RHS" || token == "BOUNDS" || token == "ENDATA" ||
           token == "RANGES";
}

std::vector<std::string> tokenize(const std::string& line) {
    std::istringstream iss(line);
    std::vector<std::string> tokens;
    std::string token;
    while (iss >> token) {
        tokens.push_back(token);
    }
    return tokens;
}

bool isSupportedRowType(const std::string& token) {
    return token == "N" || token == "E" || token == "L" || token == "G";
}

double parseDouble(const std::string& token) {
    if (token.empty()) {
        throw std::invalid_argument("empty numeric token");
    }
    const char* begin = token.c_str();
    char* end = nullptr;
    errno = 0;
    double value = std::strtod(begin, &end);
    if (end == begin) {
        throw std::invalid_argument("invalid number '" + token + "'");
    }
    if (*end != '\0') {
        throw std::invalid_argument("invalid number '" + token + "'");
    }
    if (errno == ERANGE) {
        throw std::invalid_argument("number out of range '" + token + "'");
    }
    return value;
}

} // namespace

sovereign::core::OptimizationModel MPSParser::parse(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw MPSParseError(filename, 0, "cannot open file");
    }

    rows_.clear();
    columnVariables_.clear();
    columnIndex_.clear();
    columnCoefficients_.clear();
    rhsValues_.clear();
    bounds_.clear();

    Section section = Section::NONE;
    bool seenName = false;
    bool seenRows = false;
    bool seenColumns = false;
    std::string problemName;
    std::string rhsVectorName;
    bool rhsVectorSet = false;

    std::string line;
    int lineNumber = 0;

    while (std::getline(file, line)) {
        ++lineNumber;

        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }

        std::string trimmed = trim(line);
        if (trimmed.empty()) {
            continue;
        }
        if (trimmed[0] == '*') {
            continue;
        }

        std::vector<std::string> tokens = tokenize(line);
        if (tokens.empty()) {
            continue;
        }

        if (!hasLeadingWhitespace(line) && isSectionKeyword(tokens[0])) {
            const std::string& keyword = tokens[0];
            if (keyword == "NAME") {
                section = Section::NAME;
                seenName = true;
                if (tokens.size() >= 2) {
                    problemName = tokens[1];
                }
            } else if (keyword == "ROWS") {
                section = Section::ROWS;
                seenRows = true;
            } else if (keyword == "COLUMNS") {
                section = Section::COLUMNS;
                seenColumns = true;
            } else if (keyword == "RHS") {
                section = Section::RHS;
            } else if (keyword == "RANGES") {
                section = Section::RANGES;
            } else if (keyword == "BOUNDS") {
                section = Section::BOUNDS;
            } else if (keyword == "ENDATA") {
                section = Section::ENDATA;
            }
            continue;
        }

        if (section == Section::ROWS) {
            if (tokens.size() < 2) {
                throw MPSParseError(filename, lineNumber,
                                    "malformed ROWS record: expected type and name");
            }
            if (!isSupportedRowType(tokens[0])) {
                throw MPSParseError(filename, lineNumber,
                                    "invalid row type '" + tokens[0] + "'");
            }
            const std::string& rowName = tokens[1];
            for (const auto& row : rows_) {
                if (row.name == rowName) {
                    throw MPSParseError(filename, lineNumber,
                                        "duplicate row name '" + rowName + "'");
                }
            }
            rows_.push_back({tokens[0][0], rowName});
        } else if (section == Section::COLUMNS) {
            if (tokens.size() < 3) {
                throw MPSParseError(
                    filename, lineNumber,
                    "malformed COLUMNS record: expected variable, row, coefficient");
            }

            const std::string& variable = tokens[0];

            const std::size_t pairTokens = tokens.size() - 1;
            if (pairTokens % 2 != 0) {
                throw MPSParseError(
                    filename, lineNumber,
                    "malformed COLUMNS record: variable must be followed by "
                    "(row, coefficient) pairs");
            }

            if (columnIndex_.count(variable) == 0) {
                columnIndex_.emplace(variable, columnVariables_.size());
                columnVariables_.push_back(variable);
            }

            auto& rowMap = columnCoefficients_[variable];
            for (std::size_t i = 1; i < tokens.size(); i += 2) {
                const std::string& row = tokens[i];

                bool rowExists = false;
                for (const auto& r : rows_) {
                    if (r.name == row) {
                        rowExists = true;
                        break;
                    }
                }
                if (!rowExists) {
                    throw MPSParseError(filename, lineNumber,
                                        "unknown row '" + row +
                                            "' referenced by variable '" +
                                            variable + "'");
                }

                double coefficient = 0.0;
                try {
                    coefficient = parseDouble(tokens[i + 1]);
                } catch (const std::invalid_argument& e) {
                    throw MPSParseError(
                        filename, lineNumber,
                        std::string("malformed coefficient: ") + e.what());
                }

                auto found = rowMap.find(row);
                if (found == rowMap.end()) {
                    rowMap.emplace(row, coefficient);
                } else {
                    found->second += coefficient;
                }
            }
        } else if (section == Section::RHS) {
            // Fixed-field MPS RHS records are either:
            //
            //   <vector> <row> <value> [<row> <value>]
            //
            // or, when the vector-name field (columns 5-12) is blank:
            //
            //   <row> <value> [<row> <value>]
            //
            // The presence of the vector name is decided by the fixed field,
            // not by whitespace splitting, so a blank field is never mistaken
            // for a row name.
            const bool blankVector = isRhsVectorNameBlank(line);
            const std::string vector = blankVector ? std::string() : tokens[0];
            const std::size_t firstPairToken = blankVector ? 0 : 1;

            const std::size_t pairTokens = tokens.size() - firstPairToken;
            if (pairTokens == 0 || pairTokens % 2 != 0) {
                throw MPSParseError(
                    filename, lineNumber,
                    "malformed RHS record: expected (row, value) pairs");
            }

            if (!rhsVectorSet) {
                rhsVectorName = vector;
                rhsVectorSet = true;
            } else if (vector != rhsVectorName) {
                throw MPSParseError(filename, lineNumber,
                                    "unsupported multiple RHS vectors: '" +
                                        rhsVectorName + "' and '" + vector +
                                        "'");
            }

            for (std::size_t i = firstPairToken; i < tokens.size(); i += 2) {
                const std::string& row = tokens[i];

                bool rowExists = false;
                for (const auto& r : rows_) {
                    if (r.name == row) {
                        rowExists = true;
                        break;
                    }
                }
                if (!rowExists) {
                    throw MPSParseError(filename, lineNumber,
                                        "unknown row '" + row +
                                            "' referenced in RHS vector '" +
                                            vector + "'");
                }

                double value = 0.0;
                try {
                    value = parseDouble(tokens[i + 1]);
                } catch (const std::invalid_argument& e) {
                    throw MPSParseError(filename, lineNumber,
                                        std::string("malformed RHS value: ") +
                                            e.what());
                }

                auto found = rhsValues_.find(row);
                if (found == rhsValues_.end()) {
                    rhsValues_.emplace(row, value);
                } else {
                    found->second = value;
                }
            }
        } else if (section == Section::BOUNDS) {
            if (tokens.size() < 2) {
                throw MPSParseError(filename, lineNumber,
                                    "malformed BOUNDS record: expected bound type "
                                    "and variable");
            }

            const std::string& type = tokens[0];
            const std::string& variable = tokens[2];

            if (columnIndex_.count(variable) == 0) {
                throw MPSParseError(filename, lineNumber,
                                    "bound references unknown variable '" +
                                        variable + "'");
            }

            if (type != "LO" && type != "UP" && type != "FX" && type != "FR" &&
                type != "MI" && type != "PL") {
                throw MPSParseError(filename, lineNumber,
                                    "invalid bound type '" + type + "'");
            }

            const bool needsValue = (type == "LO" || type == "UP" || type == "FX");
            if (needsValue && tokens.size() < 4) {
                throw MPSParseError(filename, lineNumber,
                                    "bound type '" + type +
                                        "' requires a numeric value");
            }

            double value = 0.0;
            if (needsValue) {
                try {
                    value = parseDouble(tokens[3]);
                } catch (const std::invalid_argument& e) {
                    throw MPSParseError(filename, lineNumber,
                                        std::string("malformed bound value: ") +
                                            e.what());
                }
            }

            if (bounds_.count(variable) == 0) {
                bounds_[variable] = BoundState{0.0, std::nullopt};
            }
            auto& bound = bounds_[variable];
            if (type == "LO") {
                bound.lower = value;
            } else if (type == "UP") {
                bound.upper = value;
            } else if (type == "FX") {
                bound.lower = value;
                bound.upper = value;
            } else if (type == "FR") {
                bound.lower = std::nullopt;
                bound.upper = std::nullopt;
            } else if (type == "MI") {
                bound.lower = std::nullopt;
            } else if (type == "PL") {
                bound.upper = std::nullopt;
            }

            if (bound.lower.has_value() && bound.upper.has_value() &&
                *bound.lower > *bound.upper) {
                throw MPSParseError(filename, lineNumber,
                                    "contradictory bounds for variable '" +
                                        variable + "': lower " +
                                        std::to_string(*bound.lower) + " > upper " +
                                        std::to_string(*bound.upper));
            }
        }
    }

    if (!seenName) {
        throw MPSParseError(filename, 0, "missing NAME section");
    }
    if (!seenRows) {
        throw MPSParseError(filename, 0, "missing ROWS section");
    }
    if (!seenColumns) {
        throw MPSParseError(filename, 0, "missing COLUMNS section");
    }

    // Identify the single objective (N) row.
    std::string objectiveRow;
    std::size_t objectiveRowCount = 0;
    for (const auto& row : rows_) {
        if (row.type == 'N') {
            ++objectiveRowCount;
            objectiveRow = row.name;
        }
    }
    if (objectiveRowCount == 0) {
        throw MPSParseError(filename, 0, "no objective (N) row found");
    }
    if (objectiveRowCount > 1) {
        throw MPSParseError(filename, 0,
                            "multiple objective (N) rows are not supported");
    }

    sovereign::core::OptimizationModel model;
    model.setName(problemName);

    // Create variables with parsed bounds or MPS default {0.0, +inf}.
    for (const auto& name : columnVariables_) {
        BoundState bound = bounds_.count(name) == 0
                               ? BoundState{0.0, std::nullopt}
                               : bounds_.at(name);
        model.addVariable(name, bound.lower, bound.upper);
    }

    // Build the objective from the N row.
    {
        sovereign::core::Objective::Coefficients coefficients;
        for (const auto& variable : columnVariables_) {
            double value = columnCoefficient(variable, objectiveRow);
            if (value != 0.0) {
                coefficients.emplace(variable, value);
            }
        }
        model.setObjective(
            sovereign::core::Objective(sovereign::core::ObjectiveSense::MINIMIZE,
                                       std::move(coefficients)));
    }

    // Build constraints from E/L/G rows.
    for (const auto& row : rows_) {
        if (row.type == 'N') {
            continue;
        }

        sovereign::core::ConstraintSense sense;
        if (row.type == 'L') {
            sense = sovereign::core::ConstraintSense::LESS_EQUAL;
        } else if (row.type == 'G') {
            sense = sovereign::core::ConstraintSense::GREATER_EQUAL;
        } else {
            sense = sovereign::core::ConstraintSense::EQUAL;
        }

        sovereign::core::Constraint::Coefficients coefficients;
        for (const auto& variable : columnVariables_) {
            double value = columnCoefficient(variable, row.name);
            if (value != 0.0) {
                coefficients.emplace(variable, value);
            }
        }

        double rhs = 0.0;
        auto rhsIt = rhsValues_.find(row.name);
        if (rhsIt != rhsValues_.end()) {
            rhs = rhsIt->second;
        }

        model.addConstraint(
            sovereign::core::Constraint(row.name, std::move(coefficients), sense,
                                        rhs));
    }

    return model;
}

const std::vector<RowDef>& MPSParser::rows() const noexcept { return rows_; }

const std::vector<std::string>& MPSParser::columnVariables() const noexcept {
    return columnVariables_;
}

double MPSParser::columnCoefficient(const std::string& variable,
                                    const std::string& row) const {
    auto it = columnCoefficients_.find(variable);
    if (it == columnCoefficients_.end()) {
        return 0.0;
    }
    auto found = it->second.find(row);
    return found == it->second.end() ? 0.0 : found->second;
}

double MPSParser::rhsValue(const std::string& row) const {
    auto it = rhsValues_.find(row);
    return it == rhsValues_.end() ? 0.0 : it->second;
}

BoundState MPSParser::boundState(const std::string& variable) const {
    auto it = bounds_.find(variable);
    if (it == bounds_.end()) {
        return {0.0, std::nullopt};
    }
    return it->second;
}

} // namespace sovereign::io
