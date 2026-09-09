"""Thin orchestration layer over the existing C++ Sovereign solver.

This module runs the compiled ``sovereign_parse`` executable and parses its
human-readable output. It contains no optimization logic — the C++ solver is
the single source of truth for parsing and solving.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DATA_DIR = os.path.join(_PROJECT_ROOT, "tests", "data")
_SOLVER_EXE = os.path.join(_PROJECT_ROOT, "build", "sovereign_parse")


@dataclass
class SolveResult:
    problem: str = ""
    variables: str = ""
    constraints: str = ""
    nonzeros: str = ""
    objective_sense: str = ""
    status: str = ""
    objective: str = ""
    iterations: str = ""
    solve_time: str = ""
    message: str = ""


class SolverError(Exception):
    """Raised when the C++ solver cannot run or returns an error."""


def project_root() -> str:
    return _PROJECT_ROOT


def data_dir() -> str:
    return _DATA_DIR


def solver_executable() -> str:
    return _SOLVER_EXE


def solver_available() -> bool:
    return os.path.isfile(_SOLVER_EXE)


def resolve_mps_path(path: str) -> str:
    """Resolve a user-supplied MPS path.

    Relative paths are resolved against the project root first, then against
    the bundled ``tests/data`` directory, so users can type either a full
    relative path (``tests/data/afiro.mps``) or a bare name (``afiro``).
    """
    candidate = path
    if not os.path.isabs(candidate):
        candidate = os.path.join(_PROJECT_ROOT, path)
    if os.path.isfile(candidate):
        return candidate

    if not os.path.isabs(path):
        candidate = os.path.join(_DATA_DIR, path)
    if os.path.isfile(candidate):
        return candidate

    if not os.path.isabs(path) and not path.endswith(".mps"):
        candidate = os.path.join(_DATA_DIR, path + ".mps")
    if os.path.isfile(candidate):
        return candidate

    return path


def _parse_output(stdout: str) -> SolveResult:
    result = SolveResult()
    for line in stdout.splitlines():
        if line.startswith("Problem name:"):
            result.problem = line.split(":", 1)[1].strip()
        elif line.startswith("Variables:"):
            result.variables = line.split(":", 1)[1].strip()
        elif line.startswith("Constraints:"):
            result.constraints = line.split(":", 1)[1].strip()
        elif line.startswith("Nonzeros:"):
            result.nonzeros = line.split(":", 1)[1].strip()
        elif line.startswith("Objective:"):
            result.objective_sense = line.split(":", 1)[1].strip()
        elif line.startswith("Status:"):
            result.status = line.split(":", 1)[1].strip()
        elif line.startswith("Objective value:"):
            result.objective = line.split(":", 1)[1].strip()
        elif line.startswith("Iterations:"):
            result.iterations = line.split(":", 1)[1].strip()
        elif line.startswith("Solve time:"):
            result.solve_time = line.split(":", 1)[1].strip()
        elif line.startswith("Message:"):
            result.message = line.split(":", 1)[1].strip()
    return result


def solve(mps_path: str, presolve: bool = True,
          timeout: float = 600.0) -> SolveResult:
    """Run the C++ solver on ``mps_path`` and return a parsed result."""
    if not solver_available():
        raise SolverError(
            "Solver executable not found at:\n"
            f"  {_SOLVER_EXE}\n"
            "Build it first with:\n"
            "  cmake --build build -j"
        )

    resolved = resolve_mps_path(mps_path)
    if not os.path.isfile(resolved):
        raise SolverError(f"MPS file not found: {mps_path}")

    command = [_SOLVER_EXE]
    if presolve:
        command.append("--presolve")
    command.append(resolved)

    try:
        proc = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        raise SolverError(
            f"Solver timed out after {timeout:g}s on {os.path.basename(resolved)}."
        )
    except FileNotFoundError:
        raise SolverError(
            "Solver executable not found at:\n"
            f"  {_SOLVER_EXE}\n"
            "Build it first with:\n"
            "  cmake --build build -j"
        )

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise SolverError(
            f"Solver returned an error on {os.path.basename(resolved)}.\n"
            f"{detail}"
        )

    return _parse_output(proc.stdout)
