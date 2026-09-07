#include "sovereign/core/variable.hpp"

#include <stdexcept>
#include <utility>

namespace sovereign::core {

Variable::Variable(std::string name, Bound lower, Bound upper, VariableType type)
    : name_(std::move(name)),
      lower_(std::move(lower)),
      upper_(std::move(upper)),
      type_(type) {
    if (lower_.has_value() && upper_.has_value() && *lower_ > *upper_) {
        throw std::invalid_argument("Variable '" + name_ +
                                    "' has invalid bounds: lower > upper.");
    }
}

const std::string& Variable::name() const noexcept { return name_; }

VariableType Variable::type() const noexcept { return type_; }

const Variable::Bound& Variable::lower() const noexcept { return lower_; }

const Variable::Bound& Variable::upper() const noexcept { return upper_; }

bool Variable::hasLowerBound() const noexcept { return lower_.has_value(); }

bool Variable::hasUpperBound() const noexcept { return upper_.has_value(); }

} // namespace sovereign::core
