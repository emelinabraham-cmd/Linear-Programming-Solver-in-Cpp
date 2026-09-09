#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

#include "sovereign/io/mps_parser.hpp"
#include "sovereign/lp/presolve.hpp"
#include "sovereign/lp/simplex_solver.hpp"
#include "sovereign/solution/solution.hpp"

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: sovereign_presolve <file.mps>\n";
        return 2;
    }

    try {
        sovereign::io::MPSParser parser;
        auto model = parser.parse(argv[1]);

        // Run the original model without presolve and with presolve, using the
        // integrated SimplexSolver path for both. This is a development
        // benchmark, not the final CLI.
        sovereign::lp::SimplexConfig offCfg;
        offCfg.presolve = false;
        sovereign::lp::SimplexSolver offSolver(model, offCfg);
        auto off = offSolver.solve();

        sovereign::lp::SimplexConfig onCfg;
        onCfg.presolve = true;
        sovereign::lp::SimplexSolver onSolver(model, onCfg);
        auto on = onSolver.solve();

        sovereign::lp::Presolver presolver;
        auto result = presolver.presolve(model);

        std::cout << "Problem: " << model.name() << "\n\n";

        std::cout << "              WITHOUT        WITH\n";
        std::cout << "Variables     " << std::setw(14) << model.variableCount()
                  << std::setw(14) << result.reducedVariableCount << "\n";
        std::cout << "Constraints   " << std::setw(14)
                  << model.constraintCount() << std::setw(14)
                  << result.reducedConstraintCount << "\n";
        std::cout << "Nonzeros      " << std::setw(14) << model.nonzeroCount()
                  << std::setw(14) << result.reducedModel.nonzeroCount() << "\n\n";

        std::cout << "Status        "
                  << std::setw(14)
                  << sovereign::solution::solverStatusToString(off.status())
                  << std::setw(14)
                  << sovereign::solution::solverStatusToString(on.status())
                  << "\n";

        std::cout << "Objective     ";
        if (off.hasObjectiveValue()) {
            std::cout << std::setw(14) << std::setprecision(6) << std::fixed
                      << off.objectiveValue();
        } else {
            std::cout << std::setw(14) << "n/a";
        }
        if (on.hasObjectiveValue()) {
            std::cout << std::setw(14) << std::setprecision(6) << std::fixed
                      << on.objectiveValue();
        } else {
            std::cout << std::setw(14) << "n/a";
        }
        std::cout << "\n";

        std::cout << "Iterations    " << std::setw(14) << off.iterationCount()
                  << std::setw(14) << on.iterationCount() << "\n";
        std::cout << "Time (s)      " << std::setw(14) << std::fixed
                  << std::setprecision(4) << off.solveTime().count()
                  << std::setw(14) << on.solveTime().count() << "\n";

        return 0;
    } catch (const sovereign::io::MPSParseError& e) {
        std::cerr << e.what() << "\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
