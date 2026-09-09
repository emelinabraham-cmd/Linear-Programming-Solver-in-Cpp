#include <iostream>
#include <string>

#include "sovereign/io/mps_parser.hpp"
#include "sovereign/lp/simplex_solver.hpp"
#include "sovereign/solution/solution.hpp"

int main(int argc, char* argv[]) {
    std::string filename;
    bool presolve = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--presolve") {
            presolve = true;
        } else if (filename.empty()) {
            filename = arg;
        } else {
            std::cerr << "Usage: sovereign_parse [--presolve] <file.mps>\n";
            return 2;
        }
    }

    if (filename.empty()) {
        std::cerr << "Usage: sovereign_parse [--presolve] <file.mps>\n";
        return 2;
    }

    try {
        sovereign::io::MPSParser parser;
        auto model = parser.parse(filename);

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
        sovereign::lp::SimplexConfig config;
        config.presolve = presolve;
        sovereign::lp::SimplexSolver solver(model, config);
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
