# Step 2 — MPS Parser

Status: STEP 2 — COMPLETE

## Summary

The MPS parser is fully implemented and validated. It converts a standard MPS
file into an internal `OptimizationModel` with no external solver dependency.

## Implemented

- `NAME`, `ROWS`, `COLUMNS`, `RHS`, `BOUNDS`, `ENDATA` sections.
- Row types: `N` (objective), `L` (<=), `G` (>=), `E` (=).
- Bound types: `LO`, `UP`, `FX`, `FR`, `MI`, `PL`.
- Variable discovery from COLUMNS, coefficient accumulation, multi-pair records,
  repeated-record summation, unknown-row validation.
- RHS parsing: single vector, one/two pairs per record, zero values, unknown-row
  validation, multiple-vector rejection.
- Bound parsing with MPS default `{0.0, +inf}` and contradictory-bound rejection.
- Final model assembly: variables, constraints, objective (MINIMIZE), and model name.

## Files

- `include/sovereign/io/mps_parser.hpp`
- `src/io/mps_parser.cpp`
- `tests/io/test_mps_parser.cpp`
- `tests/data/*.mps` fixtures
- `examples/sovereign_parse.cpp`
- `README.md` (Step 2 documentation)

## Validation

- 41/41 tests pass.
- Zero compiler warnings with `-Wall -Wextra -Wpedantic`.
- Clean build with C++20.

## Limitations

- Single RHS vector only.
- Single objective (`N`) row only.
- Objective direction defaults to MINIMIZE.
- Fixed-field column widths not enforced (whitespace-separated parsing).

## Notes

- No AFIRO.mps found locally, so AFIRO integration was not run.
- GoogleTest is fetched at configure time (FetchContent); tests are deterministic
  and require no network at run time.

No optimization algorithm is implemented yet.
