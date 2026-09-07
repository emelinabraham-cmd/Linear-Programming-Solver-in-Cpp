#pragma once

#include <optional>
#include <string>

namespace sovereign::core {

enum class VariableType {
    CONTINUOUS,
    INTEGER,   // reserved for future steps
    BINARY     // reserved for future steps
};

class Variable {
public:
    using Bound = std::optional<double>;

    Variable(std::string name, Bound lower, Bound upper,
             VariableType type = VariableType::CONTINUOUS);

    const std::string& name() const noexcept;
    VariableType type() const noexcept;
    const Bound& lower() const noexcept;
    const Bound& upper() const noexcept;

    bool hasLowerBound() const noexcept;
    bool hasUpperBound() const noexcept;

private:
    std::string name_;
    Bound lower_;
    Bound upper_;
    VariableType type_;
};

} // namespace sovereign::core
