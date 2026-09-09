# Sovereign Solver

## Project

Sovereign mathematical optimization solver.

## Goal

Build an independent optimization engine from mathematical foundations. The
long-term objective is a solver capable of Linear Programming (LP),
Mixed-Integer Linear Programming (MILP), Quadratic Programming (QP), and later
MIQP, NLP, and MINLP — targeting large, sparse, and numerically difficult
industrial problems (refinery scheduling, crude blending, production planning,
logistics, power dispatch, transportation, supply chain).

The optimization algorithms are implemented from scratch. This project does not
wrap Gurobi, CPLEX, HiGHS, CBC, GLPK, SCIP, OR-Tools, COIN-OR, `scipy.optimize`,
or any other optimization engine.

## Current status

STEP 1 — CORE MODEL FOUNDATION (complete)
STEP 2 — MPS PARSER (complete)
STEP 3 — SPARSE MATRIX REPRESENTATION (complete: CSR + CSC)
STEP — REVISED SIMPLEX (complete: first dense implementation)
STEP — PRESOLVE (complete: first structural presolver)

### Implemented

- Variable representation (continuous variables with bounds)
- Constraint representation
- Objective representation
- Optimization model
- Solution representation
- Basic model validation
- MPS parser
- CSR sparse matrix foundation
- CSC sparse matrix foundation
- Dense LU factorization
- Basis and BasisSolver
- Revised Simplex solver
- Structural presolver
- Unit tests

### Not implemented yet

- Matrix addition
- Matrix multiplication
- Sparse matrix factorization / sparse LU
- Advanced presolve reductions (see presolve section)
- Interior Point
- MILP
- QP
- Benchmarking

## Sparse matrices (STEP 3 — in progress)

### What sparse matrices are

A sparse matrix is a matrix in which most entries are zero. Instead of storing
every entry (including the zeros), a sparse representation stores only the
non-zero entries together with their positions.

### Why industrial optimization problems need sparse storage

Real-world LP/MILP models — refinery scheduling, production planning,
transportation, power dispatch — routinely contain millions of variables and
constraints, yet each constraint references only a handful of variables. Storing
such matrices densely would be infeasible in both memory and time. Sparse
storage keeps memory proportional to the number of non-zero entries and lets
later algorithms touch only the entries that matter.

### What CSR means

CSR (Compressed Sparse Row) is a row-oriented sparse storage format. The matrix
is stored using three arrays:

- `values`: the non-zero values, ordered by row and then by column.
- `column_indices`: the column index of each corresponding value.
- `row_offsets`: an array of length `rows + 1`; `row_offsets[r]` is the index
  into `values`/`column_indices` where row `r` begins, and
  `row_offsets[r + 1] - row_offsets[r]` is the number of non-zeros in row `r`.

For example, the matrix

```
[ 2  0  0  5 ]
[ 0  0  3  0 ]
[ 1  0  0  0 ]
```

is stored as:

```
values         = [ 2, 5, 3, 1 ]
column_indices = [ 0, 3, 2, 0 ]
row_offsets    = [ 0, 2, 3, 4 ]
```

### CSRMatrix

The `sovereign::linalg::CSRMatrix` class implements the CSR foundation. It is
constructed from a row count, a column count, and a list of `(row, column,
value)` triplets.

- `rows()`, `cols()`, `nonzeros()` return the matrix dimensions and stored
  non-zero count.
- `values()`, `columnIndices()`, `rowOffsets()` expose the CSR arrays.
- `coefficient(row, column)` returns the stored value or `0.0`.

Duplicate triplets targeting the same `(row, column)` are accumulated (summed)
deterministically. Entries whose final value is exactly zero are dropped, and
out-of-range row/column indices throw `std::out_of_range`.

### CSR sparse matrix-vector multiplication (SpMV)

SpMV computes `y = A * x`, where `A` is a sparse matrix and `x` is a dense
vector. `CSRMatrix::multiply(x)` returns a dense vector of length `rows()`.

The implementation walks the CSR arrays directly: for each row it sums
`values_[i] * x[column_indices_[i]]` over the entries in that row's
`row_offsets` range. It never converts to a dense matrix and never touches the
zero elements, so the cost is proportional to the number of stored non-zeros,
`O(nnz)`. A mismatched `x` length throws `std::invalid_argument`.

This operation is a fundamental building block for large sparse optimization:
iterative solvers and simplex pricing spend most of their time multiplying the
constraint matrix by vectors, so keeping that multiply proportional to the
non-zero count is what makes industrial-scale models tractable.

### What CSC means

CSC (Compressed Sparse Column) is a column-oriented sparse storage format. It is
the transpose-oriented counterpart to CSR: instead of grouping entries by row,
it groups them by column.

- `values`: the non-zero values, ordered by column and then by row.
- `row_indices`: the row index of each corresponding value.
- `column_offsets`: an array of length `cols + 1`; `column_offsets[c]` is the
  index into `values`/`row_indices` where column `c` begins, and
  `column_offsets[c + 1] - column_offsets[c]` is the number of non-zeros in
  column `c`.

For the same example matrix, CSC stores:

```
values         = [ 2, 1, 3, 5 ]
row_indices    = [ 0, 2, 1, 0 ]
column_offsets = [ 0, 2, 2, 3, 4 ]
```

### How CSC differs from CSR

CSR answers "which columns are non-zero in this row" quickly, which suits
row-wise operations. CSC answers "which rows are non-zero in this column"
quickly, which suits column-wise operations. The two formats store the same
information but traverse it in different orders.

### Why column-oriented access is useful

Future optimization algorithms repeatedly need whole columns of the constraint
matrix — for example, when pricing variables, forming basis matrices, or
building factorization routines — so CSC makes those column sweeps
cache-friendly and cheap.

### CSCMatrix

The `sovereign::linalg::CSCMatrix` class implements the CSC foundation. It is
constructed from a row count, a column count, and the same `Triplet` input used
by `CSRMatrix`.

- `rows()`, `cols()`, `nonzeros()` return the matrix dimensions and stored
  non-zero count.
- `values()`, `rowIndices()`, `columnOffsets()` expose the CSC arrays.
- `coefficient(row, column)` returns the stored value or `0.0`.

As with `CSRMatrix`, duplicate triplets are accumulated deterministically,
zero-summed entries are dropped, and out-of-range indices throw
`std::out_of_range`.

### CSC sparse matrix-vector multiplication (SpMV)

`CSCMatrix::multiply(x)` computes `y = A * x` for a CSC-stored matrix and a
dense vector `x`, returning a dense vector of length `rows()`.

The multiplication proceeds column-wise: for each column `c`, the non-zero
entries in the range `column_offsets_[c] .. column_offsets_[c + 1]` are
scattered into `y[row_indices_[i]]`. Only stored non-zeros are touched, and the
column-oriented traversal maps directly onto the CSC layout. The cost is
proportional to the number of stored non-zeros, `O(nnz)`, and a mismatched `x`
length throws `std::invalid_argument`.

This complements the CSR form: where CSR SpMV sweeps rows, CSC SpMV sweeps
columns. Later algorithms that need column-wise access to the constraint matrix
can therefore multiply without an extra transpose.

### Transpose sparse matrix-vector multiplication

`transposeMultiply(x)` computes `y = A^T * x` for both `CSRMatrix` and
`CSCMatrix`. For a matrix with shape `rows x cols`, `x` must have length
`rows()` and the result has length `cols()`.

- `CSRMatrix::transposeMultiply` sweeps rows, scattering each stored entry
  `values_[i] * x[row]` into `y[column_indices_[i]]`.
- `CSCMatrix::transposeMultiply` sweeps columns, accumulating each column's dot
  product into `y[col]`.

Both work directly on the sparse arrays — no explicit `A^T`, no format
conversion, and no dense matrix — so the cost is `O(nnz)`. A mismatched `x`
length throws `std::invalid_argument`.

Transpose multiplication is ubiquitous in optimization: dual pricing,
reduced-cost computation, and interior-point normal equations all need
`A^T`-times-vector products, so a cheap transpose multiply keeps those
operations proportional to the non-zero count.

## Dense vector utilities

Sparse matrices still produce and consume dense vectors — `multiply` returns a
`std::vector<double>`, and future solvers will keep the right-hand side,
objective, solution, and reduced costs as dense arrays. The small helpers in
`sovereign/linalg/vector.hpp` provide the arithmetic those algorithms need.

- `dot(a, b)` — computes `aᵀb = Σ aᵢbᵢ`. Requires equal sizes.
- `scale(alpha, x)` — computes `x ← alpha*x` in place.
- `axpy(alpha, x, y)` — computes `y ← alpha*x + y` in place. Requires equal
  sizes.
- `norm2(x)` — computes `||x||₂ = sqrt(Σ xᵢ²)`.

All use `double` precision and standard C++ (`std::sqrt`). Mismatched vector
sizes throw `std::invalid_argument`, and empty vectors are handled naturally.
These are the building blocks for future optimization algorithms — dot products
for reduced costs, AXPY for updates, and norms for convergence checks — without
pulling in any external numerical library.

## Dense LU factorization

`sovereign::linalg::LUFactorization` factors a small dense square matrix `A`
into `P A = L U` using partial pivoting.

- `L` is unit lower triangular (ones on the diagonal).
- `U` is upper triangular.
- `P` is a permutation matrix represented by a row permutation vector.

Partial pivoting is required for numerical stability: at each step the largest
magnitude entry below the diagonal in the current column is chosen as the pivot,
then rows are swapped accordingly. Without this, a zero or tiny pivot would
produce garbage or division by zero.

The factorizer detects singular matrices by testing each pivot against a
scale-aware tolerance (`machine_epsilon * n * max_abs_entry`) and throws
`LUFactorizationError` when a pivot is effectively zero.

### Solving with forward and back substitution

`LUFactorization::solve(b)` completes the story by solving `Ax = b`. From
`P A = L U` it follows that `L U x = P b`, so the solve proceeds in three
steps:

1. Apply the permutation: `Pb[i] = b[permutation[i]]`.
2. Forward substitution: solve `L y = Pb` top to bottom. Since `L` is unit
   lower triangular, no division by the diagonal is needed.
3. Back substitution: solve `U x = y` bottom to top, dividing by the diagonal
   of `U` (a zero diagonal throws `LUFactorizationError`).

The individual `forwardSubstitute` and `backSubstitute` helpers are also
exposed for algorithms that need triangular solves directly. This is the dense
linear-algebra primitive that will later feed the basis-system solves inside
Revised Simplex.

## Simplex basis

### What a simplex basis is

A linear program in standard form is

```
A x = b
```

where `A` has `m` rows (one per constraint) and `n` columns (one per variable).
A **basis** is a selection of `m` columns of `A`; the selected columns are the
**basic** variables and the remaining `n - m` columns are the **non-basic**
variables. The non-basic variables are normally fixed at a bound (often zero),
so the basic values are determined by the `m`-by-`m` system

```
B x_B = b
```

where `B` is the basis matrix.

### Why a basis has one basic column per constraint

There are `m` equality constraints and `m` basic variables. This makes `B`
square, which is what allows a later solver to solve `B x_B = b` uniquely (when
`B` is non-singular). If a basis had fewer than `m` columns, the system would
be underdetermined; with more, it would be overdetermined.

### How B is formed from A

Partition the columns of `A` into basic and non-basic groups:

```
A = [ basic columns | non-basic columns ]
```

The basis matrix is just the basic columns in their chosen order:

```
B = A[:, basic_indices]
```

`basic_indices` preserves a deterministic order, and that same order is used
when extracting `B`.

### Basic vs. non-basic variables

- **Basic variables** correspond to the `m` columns in `B`; their values are
  solved for from the constraints.
- **Non-basic variables** are the remaining columns; they sit at their bounds
  and contribute to the right-hand side through the corresponding columns of
  `A`.

### What this component does

`sovereign::lp::Basis` is purely **structural**. It:

- validates that a basis has exactly one basic column per constraint,
- tracks which columns are basic and non-basic,
- records the position of each basic column inside `B`,
- extracts `B = A[:, basic_indices]` without modifying the original `A`,
- performs requested structural swaps via `replaceBasicVariable`.

It performs **no** numerical factorization and **no** singularity test. A later
solver layer will hand `B` to `sovereign::linalg::LUFactorization` (or a future
sparse factorization) and solve `B x_B = b`.

### Not implemented

Revised Simplex and LP solving are **not** implemented yet. There are no
iterations, no entering/leaving-variable selection, no ratio test, no reduced
costs, no dual variables, and no optimality or feasibility checks.

## Basis solver

`sovereign::lp::BasisSolver` connects the structural `Basis` representation with
the numerical `LUFactorization` component.

The conceptual pipeline is:

```
A
↓
Basis
↓
B
↓
LUFactorization
↓
solve(Bx=b)
↓
x
```

When a `BasisSolver` is constructed:

1. `B = basis.basisMatrix()` extracts the square basis matrix from the
   constraint matrix in the order of `basicIndices()`.
2. `B` is factorized once with `sovereign::linalg::LUFactorization` and the
   factorization is stored.

`solve(b)` then computes the solution of `B x = b` by delegating to the stored
factorization's `solve`. It validates that `b` has the same size as the basis
dimension and throws `std::invalid_argument` otherwise. A singular basis
propagates `LUFactorizationError`.

`BasisSolver` owns a **snapshot** of the basis at construction time. If the
underlying `Basis` is later changed (for example with
`replaceBasicVariable`), the stored factorization does not silently update — a
new `BasisSolver` must be constructed for the new basis. Basis updates and LU
updates are intentionally not implemented yet; future Revised Simplex work may
add them.

## MPS parser

The MPS parser converts a standard MPS file into an internal
`OptimizationModel`. No optimization algorithm is implemented yet.

### Supported sections

`NAME`, `ROWS`, `COLUMNS`, `RHS`, `BOUNDS`, `ENDATA`.

### Supported row types

- `N` — objective row (exactly one required)
- `L` — less-than-or-equal constraint
- `G` — greater-than-or-equal constraint
- `E` — equality constraint

### Supported bound types

`LO` (lower), `UP` (upper), `FX` (fixed), `FR` (free), `MI` (minus infinity
lower), `PL` (plus infinity upper).

### How MPS is converted

1. `NAME` becomes the model name.
2. `ROWS` defines constraint senses and identifies the objective row.
3. `COLUMNS` discovers variables and accumulates coefficients per row.
4. `RHS` supplies right-hand sides for constraints.
5. `BOUNDS` overrides variable bounds; variables without entries default to
   `0 <= x < +inf`.
6. The parser then assembles variables, constraints, and the objective into an
   `OptimizationModel`.

The objective defaults to `MINIMIZE`.

### RHS vector-name field

MPS RHS records use a fixed-field layout in which the vector name occupies
columns 5-12. When that field is blank, the record begins directly with
`(row, value)` pairs rather than a vector name. The parser detects this blank
field explicitly and interprets such records as belonging to the empty
(unnamed) RHS vector, so valid blank-vector records such as BLEND's are
accepted.

### Limitations

- Single RHS vector only (multiple vectors are rejected); an unnamed/blank
  vector name and a named vector are treated as two distinct vectors.
- Single objective (`N`) row only.
- Fixed-field MPS column widths are not enforced for ROWS, COLUMNS, or BOUNDS;
  records are parsed on whitespace-separated fields. Only the RHS vector-name
  field (columns 5-12) is inspected positionally to decide whether a vector
  name is present.

### Example usage

```sh
./build/sovereign_parse path/to/problem.mps
```

This prints the problem name, variable count, constraint count, nonzero count,
and objective sense. It does not solve the problem.

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Test

```sh
ctest --test-dir build --output-on-failure
```

## Run the example

```sh
./build/basic_lp
```

## Presolve

`sovereign::lp::Presolver` reduces an `OptimizationModel` before it reaches the
Revised Simplex solver. It works on a private copy, so the original model is
never mutated.

### Pipeline

```
Original OptimizationModel
          ↓
      Presolver
          ↓
   Reduced OptimizationModel
          ↓
    Revised Simplex
          ↓
   Reduced Solution
          ↓
      Postsolve
          ↓
   Original Solution
```

The presolver currently implements these safe reductions:

- **Empty rows** — constraints with no non-zero coefficients are evaluated
  directly against their RHS; satisfied ones are removed and impossible ones
  report `INFEASIBLE`.
- **Empty columns** — variables with no non-zero coefficient in any constraint
  are fixed to an objective-improving feasible bound (or reported `UNBOUNDED`
  when the improving direction has no bound).
- **Fixed variables** — variables with `lower == upper` are substituted into
  every constraint and removed; the objective offset is updated.
- **Simple bound tightening** — single-variable `x <= b`, `x >= b`, and `x = b`
  constraints tighten variable bounds, with contradiction detection.
- **Redundant simple bounds** — single-variable constraints already implied by
  a variable's bounds are removed.

The reduction passes run to a fixed point, so a variable fixed by bound
tightening is substituted in the next sweep.

### Postsolve

`PresolveResult` records the original variable order, the values of eliminated
variables, removed constraint names, and the objective offset. The current
postsolve surface restores fixed-variable and empty-column values and rebuilds
the original variable ordering via
`PresolveResult::restoreVariableValues`. A full postsolve that recomputes
constraint activity for more advanced reductions will be added later.

### Tolerances

The presolver uses `PresolveConfig::tolerance` (default `1e-9`) for detecting
zero coefficients and fixed variables. It never relies on exact floating-point
equality.

### Known limitations

Only the structural reductions listed above are implemented. The following are
deliberately deferred: duplicate row/column detection, singleton-row
elimination beyond simple bounds, general bound propagation, aggregation,
coefficient scaling, dominated/parallel constraints, dual reductions, and
sparse presolve algorithms.

### Example

```sh
./build/sovereign_presolve tests/data/afiro.mps
```

## Revised Simplex solver (STEP — LP)

The first end-to-end LP solver is implemented in `sovereign::lp::SimplexSolver`
(see `include/sovereign/lp/simplex_solver.hpp` and
`src/lp/simplex_solver.cpp`).

### What Revised Simplex is

The Revised (or matrix) Simplex method is the standard way to solve a linear
program in practice. Instead of maintaining and updating a full simplex tableau,
it keeps only a representation of the current *basis* (a set of `m` columns that
form a square, invertible matrix `B`) and solves small linear systems with it at
each iteration. For a minimization problem over nonnegative structural and slack
variables, the algorithm alternates between two tasks:

1. Find basic variable values `x_B = B⁻¹ b`.
2. Determine which non-basic column improves the objective and which basic
   column leaves the basis.

### Why we use a basis

An LP has many more variables than constraints. At any vertex of the feasible
polytope, at most `m` variables (`m` = number of constraints) are nonzero; these
are the *basic* variables, and their columns form the basis matrix `B`. The
remaining *non-basic* variables are fixed at zero. Every simplex step moves from
one vertex (basis) to a neighboring, improving vertex by swapping exactly one
basic variable for one non-basic variable. Tracking the basis (rather than the
full tableau) is memory efficient and numerically cleaner.

### How BasisSolver is used

`sovereign::lp::Basis` stores the structural basis: which columns are basic and
the corresponding square matrix `B`. `sovereign::lp::BasisSolver` snapshots
`B`, factorizes it once with the dense `LUFactorization`, and solves
`B x = b` for any right-hand side. Revised Simplex uses it in two places each
iteration:

- The current basic solution: `x_B = B⁻¹ b`.
- The search direction for an entering column `a_j`: `d = B⁻¹ a_j`.

To compute the dual vector `y` from `Bᵀ y = c_B`, the transposed basis matrix is
formed and factorized directly. The solver never forms `B⁻¹` explicitly and never
recomputes a dense inverse.

### Standard-form conversion

`SimplexSolver` converts the user's model into an internal minimization
standard form (`A x = b`, `x >= 0`) without mutating the original model:

- `<=` constraints get a slack variable `+s`; `>=` constraints get a surplus
  variable `-s`; `=` constraints are used directly.
- Rows with negative RHS are multiplied by `-1` (this flips the inequality
  direction before adding slack/surplus).
- Each original variable is mapped to the internal variables:

  | original bound          | internal treatment                             |
  |-------------------------|------------------------------------------------|
  | `x >= 0`                | `x` as-is, `x >= 0`                            |
  | `x >= lo`               | `x = lo + x'`, `x' >= 0`                       |
  | `x <= u` (no lower)     | `x = u - ys`, `ys >= 0`                        |
  | `-inf < x < +inf`       | `x = x⁺ - x⁻`, `x⁺, x⁻ >= 0`                  |
  | `lo <= x <= u` (finite) | `x = lo + x'`, plus bound row `x' + ys = u-lo` |

  Fixed variables are folded into the right-hand side and objective offset. The
  solution is mapped back to the original variable values before being returned,
  so internal slack/surplus/artificial variables never appear in the result.

### Phase I / Phase II

- The initial basis is formed from obvious identity columns (slacks where the
  coefficient is `+1`, artificials elsewhere), so all `m` basic variables are
  nonnegative right away whenever the problem allows it.
- **Phase I** drives a sum of artificial variables to zero using the same
  Revised Simplex machinery. If Phase I ends with a positive artificial value,
  the LP is reported `INFEASIBLE`; otherwise the artificial variables are
  discarded and the feasible basis is carried into Phase II.
- **Phase II** runs Revised Simplex on the real objective and terminates with an
  optimal basis or detects unboundedness. Artificial columns are never allowed
  to re-enter in Phase II.

### Reduced costs

For non-basic column `j`, the reduced cost is

```
r_j = c_j - a_jᵀ y,    with Bᵀ y = c_B
```

For a minimization LP, a non-basic column with `r_j < -optimalityTolerance`
improves the objective, so it is a candidate to enter the basis.

### Entering variable

The solver uses a deterministic *most-improving* rule: among all eligible
non-basic columns (with `r_j < 0`), it enters the one with the most negative
reduced cost; ties are broken by the smallest column index. This keeps results
reproducible.

### Ratio test and leaving variable

Given the entering column `a_j` and its direction `d = B⁻¹ a_j`, only rows with
`d_i > pivotTolerance` limit the step. For each such row compute

```
theta_i = x_Bi / d_i
```

and leave with the row achieving the smallest nonnegative `theta`. Ties are
broken deterministically, preferring to remove artificial variables first. A
step of `theta = 0` (degenerate pivot) is allowed and is not treated as an
error. If no row has a positive direction component, the LP is `UNBOUNDED`.

### Basis replacement

The leaving basic column at the chosen row position is swapped out for the
entering column using `Basis::replaceBasicVariable`, yielding the new basis. A
fresh `BasisSolver` is constructed for the next iteration (basis factorization
updates, Forrest–Tomlin, and product-form updates are deliberate future
optimizations).

### Termination conditions

- All reduced costs are nonnegative (within tolerance):
  - Phase I: `INFEASIBLE` if artificials remain positive, else proceed to
    Phase II.
  - Phase II: `OPTIMAL`.
- No eligible leaving variable with a positive direction: `UNBOUNDED`.
- Phase I cannot reach feasibility: `INFEASIBLE`.
- Circumstances exceed `maxIterations`: `ITERATION_LIMIT`.
- The basis becomes numerically singular: `NUMERICAL_ERROR`.

### Solver statuses

The solver reports one of:

```
OPTIMAL  INFEASIBLE  UNBOUNDED  ITERATION_LIMIT  NUMERICAL_ERROR  UNKNOWN
```

### Conceptual flow

```
OptimizationModel
      ↓
Standard Form
      ↓
Initial Basis
      ↓
BasisSolver
      ↓
Basic Solution
      ↓
Dual Variables
      ↓
Reduced Costs
      ↓
Entering Variable
      ↓
Direction
      ↓
Ratio Test
      ↓
Leaving Variable
      ↓
Basis Replacement
      ↓
   Repeat
      ↓
OPTIMAL / INFEASIBLE / UNBOUNDED
```

### Tolerances

The solver is configured by `SimplexConfig` with sensible defaults:

- `feasibilityTolerance` (`1e-8`)
- `optimalityTolerance` (`1e-8`)
- `pivotTolerance` (`1e-10`)
- `maxIterations` (`10000`)

No floating-point value is compared against an exact `0.0`; magnitudes within
the applicable tolerance are treated as zero.

### Example

The LP

```
minimize  x + y
subject to x + y >= 4,  x >= 0,  y >= 0
```

is solved as an end-to-end test (`SimplexSolver.BoundedMinimization`) and via
the MPS fixture `tests/data/opt_lp.mps`. It returns `OPTIMAL` with objective
value `4`.

### Known limitations (first implementation)

- Dense basis factorization; no LU/Forrest–Tomlin updates, no product-form
  inverse, no sparse LU. Fine for small/medium problems, not yet for millions
  of variables.
- No presolve, no cycle-handling beyond deterministic pivots and the iteration
  cap.
- Upper bounds are transformed into additional constraint rows, which can grow
  the model for problems with many bounded variables.
- No MILP, QP, cutting planes, or branch-and-bound.
