"""Interactive curses-based REPL for the Sovereign Solver CLI.

This module owns the terminal UI only. It calls into ``core.solver`` to run
the existing C++ solver and renders the results.
"""

from __future__ import annotations

import curses
import sys
import textwrap

from core.banner import banner_lines
from core import solver

_BENCHMARKS = [
    ("AFIRO", "afiro.mps"),
    ("BLEND", "blend.mps"),
    ("SC105", "sc105.mps"),
    ("SC205", "sc205.mps"),
    ("SCAGR7", "scagr7.mps"),
    ("SHARE1B", "share1b.mps"),
    ("SHIP04L", "ship04l.mps"),
    ("BOEING1", "boeing1.mps"),
    ("DEGEN2", "degen2.mps"),
    ("ADLITTLE", "adlittle.mps"),
    ("SC50A", "sc50a.mps"),
    ("SC50B", "sc50b.mps"),
    ("BANDM", "bandm.mps"),
]


def _draw_lines(stdscr, lines: list[str], start_row: int = 0) -> int:
    """Draw a list of lines and return the row after the last one."""
    row = start_row
    height, width = stdscr.getmaxyx()
    for line in lines:
        if row >= height:
            break
        try:
            stdscr.addstr(row, 0, line[: max(0, width - 1)])
        except curses.error:
            pass
        row += 1
    return row


def _draw_title(stdscr, title: str) -> int:
    """Draw a boxed title and return the row after it."""
    lines = [
        "=" * 60,
        title.center(60),
        "=" * 60,
    ]
    return _draw_lines(stdscr, lines, 0)


def _menu(stdscr, options: list[str], title: str) -> int:
    """Display a selectable menu and return the chosen index.

    Returns -1 if the user presses 'q' or ESC.
    """
    current = 0
    while True:
        stdscr.erase()
        row = _draw_title(stdscr, title)
        row += 1

        for idx, option in enumerate(options):
            prefix = "> " if idx == current else "  "
            if idx == current:
                try:
                    stdscr.addstr(row, 0, f"{prefix}{option}", curses.A_REVERSE)
                except curses.error:
                    stdscr.addstr(row, 0, f"{prefix}{option}")
            else:
                try:
                    stdscr.addstr(row, 0, f"{prefix}{option}")
                except curses.error:
                    pass
            row += 1

        row += 1
        try:
            stdscr.addstr(row, 0, "Use UP/DOWN to move, ENTER to select.")
        except curses.error:
            pass

        stdscr.refresh()
        key = stdscr.getch()

        if key in (curses.KEY_UP, ord("k")):
            current = (current - 1) % len(options)
        elif key in (curses.KEY_DOWN, ord("j")):
            current = (current + 1) % len(options)
        elif key in (curses.KEY_ENTER, ord("\n"), ord("\r")):
            return current
        elif key in (27, ord("q")):
            return -1


def _show_screen(stdscr, title: str, body_lines: list[str]) -> None:
    """Show a result/info screen and wait for a key press."""
    stdscr.erase()
    row = _draw_title(stdscr, title)
    row += 1
    row = _draw_lines(stdscr, body_lines, row)
    row += 1
    try:
        stdscr.addstr(row, 0, "Press ENTER to continue.")
    except curses.error:
        pass
    stdscr.refresh()

    while True:
        key = stdscr.getch()
        if key in (curses.KEY_ENTER, ord("\n"), ord("\r"), ord(" "), ord("q"),
                   27):
            break


def _solve_screen(stdscr) -> None:
    """Prompt for an MPS file and run the solver."""
    stdscr.erase()
    _draw_title(stdscr, "SOLVE LP PROBLEM")
    _draw_lines(stdscr, [
        "Enter an MPS file path, or a bare benchmark name",
        "(for example: tests/data/afiro.mps  or  afiro).",
        "",
    ], 1)

    prompt_row = 4
    stdscr.addstr(prompt_row, 0, "File: ")
    stdscr.refresh()

    curses.echo()
    curses.nocbreak()
    try:
        raw = stdscr.getstr(prompt_row, 6, 120).decode("utf-8", "replace")
    finally:
        curses.noecho()
        curses.cbreak()
    path = raw.strip()

    if not path:
        path = "afiro"

    lines = _format_result(path)
    _show_screen(stdscr, "SOLVING PROBLEM", lines)


def _format_result(path: str) -> list[str]:
    try:
        result = solver.solve(path, presolve=True)
    except solver.SolverError as exc:
        return [
            f"File: {path}",
            "",
            "ERROR",
            "----",
        ] + textwrap.wrap(str(exc), 56)

    lines = [
        f"File          : {path}",
        f"Problem       : {result.problem}",
        f"Variables     : {result.variables}",
        f"Constraints   : {result.constraints}",
        f"Nonzeros      : {result.nonzeros}",
        "",
        "Method        : Revised Simplex",
        "Presolve      : ON",
        "",
        f"Status        : {result.status}",
    ]
    if result.objective:
        lines.append(f"Objective     : {result.objective}")
    lines += [
        f"Iterations    : {result.iterations}",
        f"Solve Time    : {result.solve_time}",
    ]
    if result.message:
        lines += ["", f"Message       : {result.message}"]
    return lines


def _benchmark_screen(stdscr) -> None:
    """Interactive benchmark selection menu."""
    options = [name for name, _ in _BENCHMARKS] + ["Run All Benchmarks", "Back"]
    while True:
        choice = _menu(stdscr, options, "BENCHMARK SUITE")
        if choice == -1 or choice == len(options) - 1:
            return
        if choice == len(options) - 2:
            _run_all_benchmarks(stdscr)
            continue
        name, filename = _BENCHMARKS[choice]
        try:
            result = solver.solve(filename, presolve=True)
        except solver.SolverError as exc:
            _show_screen(stdscr, f"BENCHMARK: {name}",
                         [f"File: {filename}", "", "ERROR"] +
                         textwrap.wrap(str(exc), 56))
            continue
        lines = [
            f"Benchmark     : {name}",
            f"Variables     : {result.variables}",
            f"Constraints   : {result.constraints}",
            f"Nonzeros      : {result.nonzeros}",
            "",
            f"Status        : {result.status}",
        ]
        if result.objective:
            lines.append(f"Objective     : {result.objective}")
        lines += [
            f"Iterations    : {result.iterations}",
            f"Solve Time    : {result.solve_time}",
        ]
        if result.message:
            lines += ["", f"Message       : {result.message}"]
        _show_screen(stdscr, f"BENCHMARK: {name}", lines)


def _run_all_benchmarks(stdscr) -> None:
    """Run every benchmark sequentially and display a compact table."""
    rows: list[list[str]] = []
    for name, filename in _BENCHMARKS:
        try:
            result = solver.solve(filename, presolve=True)
            objective = result.objective or "-"
            rows.append([
                name, result.status, objective, result.iterations,
                result.solve_time,
            ])
        except solver.SolverError:
            rows.append([name, "ERROR", "-", "-", "-"])
        except Exception:  # noqa: BLE001 - never let one failure stop the suite
            rows.append([name, "ERROR", "-", "-", "-"])

    header = ["Problem", "Status", "Objective", "Iterations", "Time"]
    table = _format_table(header, rows)
    _show_screen(stdscr, "BENCHMARK RESULTS", table)


def _format_table(header: list[str], rows: list[list[str]]) -> list[str]:
    widths = [len(h) for h in header]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(header))
    sep = "-" * len(line)
    out = [line, sep]
    for row in rows:
        out.append("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))
    return out


def _info_screen(stdscr) -> None:
    lines = [
        "SOVEREIGN SOLVER",
        "",
        "Language       : C++20",
        "Problem class  : Linear Programming",
        "Input format   : MPS",
        "Algorithm      : Revised Simplex",
        "Presolve       : Supported",
        "Sparse matrices: CSR / CSC",
        "Linear algebra : Dense LU with partial pivoting",
        "Basis solving  : Basis + BasisSolver",
        "",
        "Solver statuses:",
        "  OPTIMAL",
        "  INFEASIBLE",
        "  UNBOUNDED",
        "  ITERATION_LIMIT",
        "  NUMERICAL_ERROR",
        "  UNKNOWN",
    ]
    _show_screen(stdscr, "SOLVER INFORMATION", lines)


def _main_menu(stdscr) -> int:
    """Banner + main options combined into a single selectable screen."""
    options = ["Solve LP Problem", "Run Benchmarks", "Solver Information", "Exit"]
    current = 0
    while True:
        stdscr.erase()
        row = _draw_lines(stdscr, banner_lines(), 0)
        row += 1
        for idx, option in enumerate(options):
            prefix = "> " if idx == current else "  "
            attr = curses.A_REVERSE if idx == current else curses.A_NORMAL
            try:
                stdscr.addstr(row, 0, f"{prefix}{option}", attr)
            except curses.error:
                pass
            row += 1
        row += 1
        try:
            stdscr.addstr(row, 0, "Use UP/DOWN to move, ENTER to select.")
        except curses.error:
            pass
        stdscr.refresh()

        key = stdscr.getch()
        if key in (curses.KEY_UP, ord("k")):
            current = (current - 1) % len(options)
        elif key in (curses.KEY_DOWN, ord("j")):
            current = (current + 1) % len(options)
        elif key in (curses.KEY_ENTER, ord("\n"), ord("\r")):
            return current
        elif key in (27, ord("q")):
            return -1


def _main(stdscr) -> None:
    curses.curs_set(0)
    try:
        stdscr.keypad(True)
    except curses.error:
        pass

    while True:
        choice = _main_menu(stdscr)
        if choice == -1 or choice == 3:
            return
        if choice == 0:
            _solve_screen(stdscr)
        elif choice == 1:
            _benchmark_screen(stdscr)
        elif choice == 2:
            _info_screen(stdscr)


def run() -> None:
    """Entry point for the interactive CLI."""
    try:
        curses.wrapper(_main)
    except KeyboardInterrupt:
        pass
    finally:
        # Ensure the terminal is left in a sane state.
        sys.stdout.flush()
