# SciJo Developer Guide

This guide covers the conventions and standards used across the SciJo codebase. Follow these when contributing new code or modifying existing modules.

---

## Project Structure

```
scijo/
├── __init__.mojo              # Top-level package exports and type aliases
├── constants/                 # Mathematical and physical constants
├── differentiate/             # Numerical differentiation and gradients
├── fft/                       # Fast Fourier Transform algorithms
├── integrate/                 # Numerical integration and quadrature
├── interpolate/               # Interpolation methods
├── linalg/                    # Dense linear algebra
├── optimize/                  # Optimization and root-finding
├── special/                   # Special functions (gamma, erf, Bessel, ...)
└── types/                     # Numeric trait and its conformers
tests/
├── test_all.sh                # Runs all test files
├── test_differentiate.mojo
├── test_fft.mojo
├── ...
```

Each submodule follows the same internal layout:

- `__init__.mojo` - Public API re-exports.
- One or more implementation files (e.g., `derivative.mojo`, `jacobian.mojo`).
- `utility.mojo` - Internal helpers, result structs, and constants.

### Top-level `scijo` vs. `scijo.prelude`

`scijo/__init__.mojo` re-exports NuMojo's dtype aliases (`f16`, `f32`, `f64`,
`i8`...`i256`, `u8`...`u256`, `int`, `uint`, `boolean`, `bf16`) so that
`scijo.f64` works with no separate import. It does **not** re-export NuMojo's
array types (`NDArray`, `Shape`, etc.) - those come from `scijo.prelude`
(`from scijo.prelude import *`), which simply re-exports `numojo.prelude`.
Keep this split when adding new top-level re-exports: dtype aliases are cheap
and commonly needed even without array types, so they live at the top level;
everything else belongs in the prelude.

---

## Progressive Disclosure

A regular user should be able to do anything SciPy does by calling a plain
function on a `Scalar`/`SIMD` value — no need to know `scijo.types.Numeric`
exists. A power user who wants an exact derivative, or to run a kernel
generically over `SIMD`/`Dual`/`Complex`, opts into the `Numeric`-based
level. **Support both. Never require wrapper types for ordinary scalar or SIMD
calls** — a plain `Float64`/`Float32`/`SIMD` entry point is the default for
every numerical module, with `Numeric`-generic differentiation and complex
support layered cleanly on the same implementation.

`scijo/types/` and `scijo/special/` are the worked example — level 1 (plain
`Scalar`/`SIMD`) and level 2 (`Dual`/generic) are **the exact same code**,
with zero wrapper overhead:

- `scijo/types/numeric.mojo` defines a single `Numeric` trait (`+`, `-`, `*`,
  `/`, `exp`, `log`, `sqrt`, `sin`, `cos`, `abs`, `copysign`, `floor`, `ceil`,
  `trunc`, `erf`, `erfc`, `one()`, `constant()`) and retroactively conforms
  `SIMD` via `__extension SIMD(Numeric)`. Plain `Float64`, `Float32`, and
  multi-lane `SIMD[dtype, width]` satisfy `Numeric` directly — no wrapper
  struct is needed.
- For branch-free, SIMD-wide, GPU-safe kernels (series vs. asymptotic
  expansions, reflection formulas, domain guards), `scijo/types` provides
  `mask_ge`, `select`, `nonzero_or`, `max_of`, and `min_of`. On `Dual`,
  `mask_ge` inspects primal values only and `select` blends both value and
  derivative without control-flow divergence.
- `scijo/special/*.mojo` writes each algorithm **once**, generically over
  `T: Numeric`, using `Numeric` operations and `mask_ge`/`select`/`nonzero_or`
  with zero heap allocations. Calling `gamma(Float64(2.5))` or
  `gamma(SIMD[DType.float32, 4](...))` hits that generic function directly —
  that is level 1, with no `Numeric` import in sight.
- Level 2 is calling that exact same generic function with a `Dual` (via
  `variable`/`variable2`) or through the ergonomic functional AD wrappers
  `deriv`, `value_and_deriv`, `deriv2`, and `value_deriv_deriv2`. There is no
  second implementation and no hand-written derivative table: `Dual`'s own
  chain-rule arithmetic differentiates whichever branch is selected,
  automatically. This avoids unbounded derivative chains (e.g., `gamma'`
  needing `digamma`, `digamma'` needing `trigamma`, and so on).

This pattern is worth reaching for whenever a function's *algorithm* (not just
its closed-form derivative) is expressible in `Numeric`'s operation set plus
branchless selection. When it isn't — for example, a routine backed by a large
external algorithm or a primitive whose derivative requires an analytic rule —
a hand-written `Dual` method with a manual chain-rule formula (the pattern
`scijo/types/dual.mojo` uses for `exp`/`log`/`sin`/`cos`/`erf`/`erfc`) is the
right fallback, not a design smell.

When writing a new module (or a new function in an existing one):

1. Check whether the algorithm is expressible generically over `Numeric` using
   branchless `mask_ge`/`select`/`nonzero_or` helpers. If so, write it
   **once**, generically over `T: Numeric` — see `scijo/special/gamma.mojo`.
   Because `SIMD` conforms directly to `Numeric`, plain `Float64`/`Float32`/
   `SIMD` calls work out of the box, and `Dual` / `deriv` / `deriv2` / GPU
   execution come for free with no separate overload or derivative formula to
   maintain.
2. If the algorithm genuinely isn't expressible that way (it calls into
   something outside `Numeric`'s operation set, or its exact derivative needs
   a formula the algorithm itself can't express), write the concrete
   `Scalar`/`SIMD` version directly — this is the whole SciPy-parity surface
   for a regular user and must work with no other SciJo type involved — and
   only add a hand-written `Dual` method with a manual chain-rule formula if a
   generic/autodiff use case actually needs one (see `scijo/types/dual.mojo`).
3. Document both levels in the module's docstring, and give an example of each
   in `examples/` — one plain call, one through `Dual` or `deriv` — so both
   levels are discoverable without reading the source.

---

## File Header

Every `.mojo` file **must** start with the standard license block followed by a module docstring.

```
# ===----------------------------------------------------------------------=== #
# Scijo: <Submodule> - <File Description>
# Distributed under the Apache 2.0 License with LLVM Exceptions.
# See LICENSE and the LLVM License for more information.
# https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo/blob/main/LICENSE
# https://llvm.org/LICENSE.txt
#  ===----------------------------------------------------------------------=== #
```

Immediately after the header, include a module-level docstring:

```
"""<Submodule> Module - <Topic> (scijo.<submodule>.<file>)

Brief description of what this file provides. Keep it to 1-3 lines.

References:
    - <URL or citation>
"""
```

For `__init__.mojo` files, the docstring describes the submodule as a whole:

```
"""<Submodule> Module (scijo.<submodule>)

The `<submodule>` module provides ...
"""
```

---

## Docstring Format

Follow the [Mojo docstring style guide](https://docs.modular.com/mojo/manual/docstrings). Sections appear in this order (include only those that apply):
1. **Summary** - First line, imperative mood ("Computes...", "Returns...", "Finds...").
2. **Parameters:** - Compile-time parameters (dtype, func, etc.).
3. **Args:** - Runtime arguments. Use `Args:`, never `Arguments:`.
4. **Constraints:** - Compile-time constraints if any.
5. **Returns:** - What the function returns.
6. **Raises:** - Errors that can be raised.
7. **NOTES:** - Any notes for the user. 
8. **References:** - Only in module-level docstrings (indent with 4 spaces).
9. **Examples:** - Example usage of code wrapped within a code block (```mojo)

### Function docstring example

```mojo
def derivative[
    dtype: DType,
    F: def(Scalar[dtype]) -> Scalar[dtype],
](func: F, x0: Scalar[dtype], order: Int = 8) raises ScijoError -> DerivativeResult[dtype]:
    """Computes the first derivative of a scalar function using finite differences.

    Provides a unified interface for computing first-order derivatives using
    central, forward, or backward finite difference methods.

    Parameters:
        dtype: The floating-point data type.
        F: Inferred callable type of `func`.

    Args:
        func: Function to differentiate.
        x0: Point at which to evaluate the derivative.
        order: Accuracy order for finite differences.

    Returns:
        DerivativeResult[dtype] containing the derivative and convergence information.

    Raises:
        ScijoError: If the specified order is unsupported.
    """
```

### Struct docstring example

```mojo
struct DerivativeResult[dtype: DType](ImplicitlyCopyable, Writable):
    """Result structure for numerical differentiation operations.

    Encapsulates the computed derivative value, convergence information,
    and diagnostic data.

    Parameters:
        dtype: The floating-point data type (e.g., DType.float32, DType.float64).
    """

    var info: SolverInfo
    """Termination reason and evaluation counts."""
    var df: Scalar[Self.dtype]
    """The computed derivative value."""
    var error: Optional[Scalar[Self.dtype]]
    """Absolute change between successive estimates, when available."""
```

Key rules:

- Struct fields get their own single-line docstring directly below the declaration.
- Use `Parameters:` for the struct-level type parameters (not `Type Parameters:`).
- Do not add `Fields:` or `Usage:` sections - per-field docstrings replace these.

---

## Naming Conventions

Refer to Mojo style guide. 

---

## Error Handling

- Use `ScijoError` (from `scijo.errors`) with the matching `ScijoErrorKind`
  static constructor (`invalid_argument`, `shape`, `domain`, `numerical`,
  `convergence`, `singular`, `index`) and pass the function name as `location`:

```mojo
from scijo.errors import ScijoError

raise ScijoError.shape(
    "Expected y to be 1-D, received ndim=" + String(y.ndim),
    "trapezoid",
)
```

- Declare `raises ScijoError` on functions that only raise `ScijoError`, and
  untyped `raises` when calling NuMojo or user callbacks that may raise
  generic `Error`.

- Validate inputs early - check tolerances, step sizes, array shapes, etc. at the top of the function before doing any computation.

---

## NDArray Element Access

Never index an `NDArray`'s backing buffer directly (`arr._buf.ptr[i]`) -
`pixi run package` warns on it, and it reaches into an internal field that
isn't part of NuMojo's public API. Use the unsafe accessor methods instead:

```mojo
var v = arr.unsafe_load(i)          # read
arr.unsafe_store(i, v)              # write
```

These skip bounds checking, same as direct pointer access, so only use them
where the index is already known to be in range (e.g. inside a `for i in
range(arr.size)` loop). For bounds-checked access use `arr.item(i)` /
`arr.itemset(i, v)` instead.

---

## Result Structs

Each submodule that returns structured results should define a result struct in its `utility.mojo`. These follow a common pattern:

- Implement `ImplicitlyCopyable`, `Movable`, and `Writable` traits.
- Include a `write_to` method for pretty-printed output.
- Name it descriptively: `DerivativeResult`, `IntegralResult`, `RootResult`.
- For iterative results, store `SolverInfo` and derive `success()` and `message()` from the status.

---

## Comments

- **Do not write unnecessary comments.** The code and docstrings should be self-explanatory.
- Use `# TODO:` for planned work. These are preserved across cleanups.
- Do not leave `# !` debug notes, `# HACK`, or commented-out code blocks in the codebase. Remove them before committing.
- For inline section separators within large files (e.g., quadrature tables), use:

```
# ===----------------------------------------------------------------------=== #
# Section Title
# ===----------------------------------------------------------------------=== #
```

---

## Testing

Tests live in the `tests/` directory. Each submodule has a corresponding test file (e.g., `test_differentiate.mojo`).

- Use Mojo's built-in `testing` module (`assert_almost_equal`, `assert_equal`, `assert_true`) and other test functions in utility file. 
- Define test helper functions (e.g., mathematical functions for differentiation tests) at the top of the test file.
- Test functions should cover: basic correctness, edge cases, and error conditions.
- Run all tests with:

```sh
pixi run tests
```

This packages the library and runs `tests/test_all.sh`.

---

## Common Commands

| Task | Command |
|---|---|
| Format all code | `pixi run format` |
| Package the library | `pixi run package` |
| Run all tests | `pixi run tests` |
| Check files against these standards | `python3 scripts/check_mojo_standards.py scijo` |
| Sort/dedupe imports | `python3 scripts/organize_mojo_imports.py scijo` |

---

## Checklist Before Submitting

- [ ] Every new file has the standard license header.
- [ ] Every new file has a module-level docstring.
- [ ] All public functions and structs have docstrings with appropriate sections.
- [ ] `Args:` is used (not `Arguments:`), and `Parameters:` descriptions say "The floating-point data type." (not "The datatype" or "Data type of the scalar function").
- [ ] Struct fields have per-field docstrings.
- [ ] No commented-out code, `# !` notes, or stale `# HACK` comments.
- [ ] `# TODO:` comments are only for genuine planned work.
- [ ] `__init__.mojo` re-exports all public symbols from the submodule.
- [ ] Tests exist and pass for new functionality.
- [ ] `pixi run format` has been run.
- [ ] `pixi run package` has been run and the package compiles succesfully. 
- [ ] `pixi run tests` has been run and all the tests pass.
- [ ] `python3 scripts/check_mojo_standards.py scijo` reports no findings.
- [ ] `python3 scripts/organize_mojo_imports.py scijo --check` reports no changes needed.
