#pragma once

#include <string>
#include <unordered_map>

namespace sovereign::core {

enum class ObjectiveSense {
    MINIMIZE,
    MAXIMIZE
};

class Objective {
public:
    using Coefficients = std::unordered_map<std::string, double>;

    Objective() noexcept;
    Objective(ObjectiveSense sense, Coefficients coefficients);

    ObjectiveSense sense() const noexcept;
    const Coefficients& coefficients() const noexcept;

    double coefficient(const std::string& variableName) const noexcept;

private:
    ObjectiveSense sense_;
    Coefficients coefficients_;
};

const char* objectiveSenseToString(ObjectiveSense sense) noexcept;

} // namespace sovereign::core
