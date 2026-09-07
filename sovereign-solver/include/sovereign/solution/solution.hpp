#pragma once

#include <chrono>
#include <optional>
#include <string>
#include <unordered_map>

namespace sovereign::solution {

enum class SolverStatus {
    OPTIMAL,
    INFEASIBLE,
    UNBOUNDED,
    ITERATION_LIMIT,
    NUMERICAL_ERROR,
    UNKNOWN
};

class Solution {
public:
    Solution() = default;

    SolverStatus status() const noexcept;
    void setStatus(SolverStatus status) noexcept;

    bool hasObjectiveValue() const noexcept;
    double objectiveValue() const;
    void setObjectiveValue(double value) noexcept;

    const std::unordered_map<std::string, double>& variableValues() const noexcept;
    void setVariableValue(const std::string& name, double value);
    void setVariableValues(const std::unordered_map<std::string, double>& values);
    double variableValue(const std::string& name) const;

    int iterationCount() const noexcept;
    void setIterationCount(int count) noexcept;

    std::chrono::duration<double> solveTime() const noexcept;
    void setSolveTime(std::chrono::duration<double> time) noexcept;

    const std::string& message() const noexcept;
    void setMessage(std::string message);

private:
    SolverStatus status_ = SolverStatus::UNKNOWN;
    std::optional<double> objectiveValue_;
    std::unordered_map<std::string, double> variableValues_;
    int iterationCount_ = 0;
    std::chrono::duration<double> solveTime_{0.0};
    std::string message_;
};

const char* solverStatusToString(SolverStatus status) noexcept;

} // namespace sovereign::solution
