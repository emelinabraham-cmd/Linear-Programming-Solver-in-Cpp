#include "sovereign/solution/solution.hpp"

#include <stdexcept>
#include <utility>

namespace sovereign::solution {

SolverStatus Solution::status() const noexcept { return status_; }

void Solution::setStatus(SolverStatus status) noexcept { status_ = status; }

bool Solution::hasObjectiveValue() const noexcept { return objectiveValue_.has_value(); }

double Solution::objectiveValue() const {
    if (!objectiveValue_.has_value()) {
        throw std::logic_error("Objective value has not been set.");
    }
    return *objectiveValue_;
}

void Solution::setObjectiveValue(double value) noexcept { objectiveValue_ = value; }

const std::unordered_map<std::string, double>& Solution::variableValues() const noexcept {
    return variableValues_;
}

void Solution::setVariableValue(const std::string& name, double value) {
    variableValues_[name] = value;
}

void Solution::setVariableValues(
    const std::unordered_map<std::string, double>& values) {
    variableValues_ = values;
}

double Solution::variableValue(const std::string& name) const {
    auto it = variableValues_.find(name);
    if (it == variableValues_.end()) {
        throw std::out_of_range("Variable '" + name + "' has no recorded value.");
    }
    return it->second;
}

int Solution::iterationCount() const noexcept { return iterationCount_; }

void Solution::setIterationCount(int count) noexcept { iterationCount_ = count; }

std::chrono::duration<double> Solution::solveTime() const noexcept { return solveTime_; }

void Solution::setSolveTime(std::chrono::duration<double> time) noexcept {
    solveTime_ = time;
}

const std::string& Solution::message() const noexcept { return message_; }

void Solution::setMessage(std::string message) { message_ = std::move(message); }

const char* solverStatusToString(SolverStatus status) noexcept {
    switch (status) {
        case SolverStatus::OPTIMAL:
            return "OPTIMAL";
        case SolverStatus::INFEASIBLE:
            return "INFEASIBLE";
        case SolverStatus::UNBOUNDED:
            return "UNBOUNDED";
        case SolverStatus::ITERATION_LIMIT:
            return "ITERATION_LIMIT";
        case SolverStatus::NUMERICAL_ERROR:
            return "NUMERICAL_ERROR";
        case SolverStatus::UNKNOWN:
            return "UNKNOWN";
    }
    return "?";
}

} // namespace sovereign::solution
