# ===----------------------------------------------------------------------=== #
# SciJo: Types module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Types Module (`scijo.types`)
===============================
A `Numeric` trait and the numeric types that conform to it,
so a single SciJo kernel can be called directly with a `SIMD` / `Float64` /
`Float32` value, a `Complex` value, or a `Dual` value that also carries its
own derivative.


Available Types
---------------
- `Numeric`  - the trait: `Self`-only `+`, `-`, `*`, `/`, `exp`, `log`,
  `sqrt`, `sin`, `cos`, `abs`, `copysign`, `floor`, `ceil`, `trunc`, `erf`,
  `erfc`, and the `one()`/`constant()` factories every conformer needs.
  `SIMD` conforms retroactively to `Numeric`.
- `mask_ge`, `select`, `max_of`, `min_of`, `nonzero_or` - branchless,
  SIMD-wide, GPU-safe selection helpers built purely on `Numeric`.
- `Complex`  - `re + im*i`, with the usual complex arithmetic and
  transcendentals (principal branch for `log`/`sqrt`).
- `Dual`     - forward-mode automatic differentiation: `(value, derivative)`.
  `Dual[Complex[f64]]` differentiates complex-valued kernels;
  `Dual[SIMD[DType.float32, 1]]` runs directly inside GPU threads.
- `Gradient` - vector-mode forward AD `(value, derivs)` for computing a
  full `N`-component gradient in a single pass, with `seed_gradient`, `grad`,
  and `value_and_grad` helpers.
- `DoubleFloat` (`DoubleDouble`) - extended-precision `(hi, lo)` pair
  arithmetic (~106-bit significand for `Float64`, ~48-bit for `Float32`),
  branchless and GPU-safe.
- `Interval` - closed interval `[lo, hi]` arithmetic with branchless outward
  ULP widening, monotonicity-aware transcendentals, and GPU safety.
- `variable`, `variable2` - free functions that build a `Dual`/nested `Dual`
  seeded at a point, without having to name the nested generic type.
- `deriv`, `value_and_deriv`, `deriv2`, `value_deriv_deriv2` - functional
  forward-mode AD wrappers for evaluating exact first and second derivatives
  of any `Numeric`-generic scalar function.

Examples
--------
    ```mojo
    from scijo.types import Numeric, deriv

    def f[T: Numeric](x: T) -> T:
        return x * x + T.constant(2.0) * x

    def main() raises:
        print(f(Float64(3.0)))           # 15.0
        print(deriv[f](Float64(3.0)))    # f'(3) = 2*3 + 2 = 8.0
    ```
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from .numeric import (
    Numeric,
    mask_ge,
    max_of,
    min_of,
    nonzero_or,
    select,
)
from .complex import Complex
from .double_float import DoubleDouble, DoubleFloat
from .dual import (
    Dual,
    deriv,
    deriv2,
    value_and_deriv,
    value_deriv_deriv2,
    variable,
    variable2,
)
from .gradient import Gradient, grad, seed_gradient, value_and_grad
from .interval import Interval
