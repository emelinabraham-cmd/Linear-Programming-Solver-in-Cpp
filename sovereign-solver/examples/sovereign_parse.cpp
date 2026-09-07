#include <iostream>
#include <string>

#include "sovereign/io/mps_parser.hpp"
#include "sovereign/lp/simplex_solver.hpp"
#include "sovereign/solution/solution.hpp"

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: sovereign_parse <file.mps>\n";
        return 2;
    }

    try {
        sovereign::io::MPSParser parser;
        auto model = parser.parse(argv[1]);

        std::cout << "Problem name: " << model.name() << "\n";
        std::cout << "Variables: " << model.variableCount() << "\n";
        std::cout << "Constraints: " << model.constraintCount() << "\n";
        std::cout << "Nonzeros: " << model.nonzeroCount() << "\n";
        std::cout << "Objective: "
                  << (model.objective().sense() ==
                              sovereign::core::ObjectiveSense::MINIMIZE
                          ? "MINIMIZE"
                          : "MAXIMIZE")
                  << "\n";

        // Solve the model using our Revised Simplex solver.
        sovereign::lp::SimplexSolver solver(model);
        auto solution = solver.solve();

        std::cout << "Status: "
                  << sovereign::solution::solverStatusToString(solution.status())
                  << "\n";

        if (solution.hasObjectiveValue()) {
            std::cout << "Objective value: "
                      << solution.objectiveValue()
                      << "\n";
        }

        std::cout << "Iterations: "
                  << solution.iterationCount()
                  << "\n";

        std::cout << "Solve time: "
                  << solution.solveTime().count()
                  << " seconds\n";

        if (!solution.message().empty()) {
            std::cout << "Message: "
                      << solution.message()
                      << "\n";
        }

        return 0;

    } catch (const sovereign::io::MPSParseError& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}