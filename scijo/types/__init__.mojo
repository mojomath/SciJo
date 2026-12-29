# ===----------------------------------------------------------------------=== #
# SciJo: Types module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Types Module (`scijo.types`)
===============================
A `Numeric` trait and the numeric types that conform to it,
so a single SciJo kernel can be called directly with a `SIMD` / `Float64` /
`Float32` value, a `Primal` value, a `Complex` value, or a `Dual` value that
also carries its own derivative.


Available Types
---------------
- `Numeric`  - the trait: `Self`-only `+`, `-`, `*`, `/`, `exp`, `log`,
  `sqrt`, `sin`, `cos`, `abs`, `copysign`, `floor`, `ceil`, `trunc`, `erf`,
  `erfc`, and the `one()`/`constant()` factories every conformer needs.
  `SIMD` conforms retroactively to `Numeric`.
- `NumericComparable` - `Numeric` plus `<`, `<=`, `>`, `==` and `Float64`
  mixed-literal arithmetic (`2.0 * x + 1.0`) for scalar algorithms that branch
  by magnitude (series vs. asymptotic, reflection formulas, convergence
  cutoffs) - see `scijo.special`.
- `ge_indicator`, `blend`, `max_of`, `min_of`, `guard_nonzero` - branchless,
  SIMD-wide, GPU-safe selection helpers built purely on `Numeric`.
- `Primal`   - a thin, zero-cost wrapper over `SIMD[dtype, width]`.
- `Complex`  - `re + im*i`, with the usual complex arithmetic and
  transcendentals (principal branch for `log`/`sqrt`).
- `Dual`     - forward-mode automatic differentiation: `(value, derivative)`.
  `Dual[Complex[f64]]` differentiates complex-valued kernels;
  `Dual[SIMD[DType.float32, 1]]` runs directly inside GPU threads.
- `variable`, `variable2` - free functions that build a `Dual`/nested `Dual`
  seeded at a point, without having to name the nested generic type.

Examples
--------
    ```mojo
    from scijo.types import Numeric, variable

    def f[T: Numeric](x: T) -> T:
        return x * x + T.constant(2.0) * x

    def main() raises:
        print(f(Float64(3.0)))               # 15.0
        print(f(variable(3.0)).deriv.v)      # f'(3) = 2*3 + 2 = 8.0
    ```
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from .comparable import NumericComparable
from .complex import Complex
from .dual import (
    Dual,
    variable,
    variable2,
)
from .numeric import (
    Numeric,
    blend,
    ge_indicator,
    guard_nonzero,
    max_of,
    min_of,
)
from .primal import Primal
