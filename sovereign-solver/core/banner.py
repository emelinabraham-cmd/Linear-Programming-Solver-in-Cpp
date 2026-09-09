"""Sovereign Solver banner.

Preserves the teammate banner style while keeping the text centralized so both
the splash screen and the interactive REPL can reuse it.
"""

from __future__ import annotations

WIDTH = 60

_BANNER = (
    "============================================================",
    "                  SOVEREIGN SOLVER",
    "              LP OPTIMIZATION ENGINE",
    "============================================================",
    "",
    "Team       : AGNI VEERS",
    "Project    : SOVEREIGN SOLVER",
    "Problem St.: SIH26119 - Indigenous GPU-Accelerated",
    "             Optimization Solver",
    "",
    "============================================================",
)


def banner_lines() -> list[str]:
    """Return the banner as a list of text lines."""
    return list(_BANNER)


def print_banner() -> None:
    """Print the banner to standard output."""
    for line in _BANNER:
        print(line)
