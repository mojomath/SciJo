"""
Tutorial 3: Generic Numeric Programming and Automatic Differentiation.

Write ONE `[T: Numeric]` kernel combining `scijo.special` (`bessel_j0`, `erf`,
`gamma`) with arithmetic, and run it unchanged on:
  1. `Float64` and `SIMD[DType.float64, 4]`
  2. `Complex`
  3. `Dual` (1st and 2nd exact derivatives via `variable` / `variable2` /
     `deriv` / `deriv2`)
  4. `Gradient` (multi-variable vector forward-mode AD via `grad` /
     `value_and_grad`)
  5. `DoubleFloat` (~106-bit extended precision)
  6. `Interval` (rigorous outward-rounded enclosure bounds)

```bash
mojo run -I . -I tests/ examples/tutorial_03_numeric_ad.mojo
```
"""

from scijo.prelude import f64
from scijo.types import (
    Complex,
    DoubleFloat,
    Dual,
    Interval,
    Numeric,
    deriv,
    deriv2,
    grad,
    value_and_grad,
    variable,
    variable2,
)
from scijo.special import bessel_j0, erf, gamma


def physics_kernel[T: Numeric](x: T) -> T:
    """A smooth `Numeric`-generic scalar kernel combining special functions."""
    return bessel_j0(x) + T.constant(0.5) * erf(x) * T.exp(-T.constant(0.2) * x)


def multi_var_kernel[T: Numeric](v: Array[T, 2]) -> T:
    """A 2-variable `Numeric`-generic kernel for vector-mode AD (`Gradient`)."""
    var x = v[0]
    var y = v[1]
    return bessel_j0(x) * T.cos(y) + T.constant(0.5) * erf(x + y)


def main() raises:
    # 1. Plain Float64 and 4-wide SIMD
    var s = physics_kernel(Float64(1.5))
    var vec = physics_kernel(SIMD[DType.float64, 4](0.5, 1.0, 1.5, 2.0))
    print("1. Float64 :", s)
    print("   SIMD[4] :", vec)

    # 2. Complex arithmetic (using gamma/polynomial/transcendental Numeric ops)
    var z = Complex[f64, 1](1.5, 0.25)
    var cz = physics_kernel(z)
    print("2. Complex :", cz.re, "+", cz.im, "i")

    # 3. Dual: exact 1st & 2nd derivatives from the exact same kernel
    var d1 = physics_kernel(variable(Float64(1.5)))
    var d2 = physics_kernel(variable2(Float64(1.5)))
    print("3. Dual 1st:", d1.value, " f'(1.5) =", d1.deriv)
    print(
        "   Dual 2nd:",
        d2.value.value,
        " f'(1.5) =",
        d2.deriv.value,
        " f''(1.5) =",
        d2.deriv.deriv,
    )
    print(
        "   Helpers :",
        "deriv =",
        deriv[physics_kernel](Float64(1.5)),
        " deriv2 =",
        deriv2[physics_kernel](Float64(1.5)),
    )

    # 4. Gradient: single-pass multi-variable gradient
    var pt: Array[Float64, 2] = [1.0, 0.5]
    var val_g = value_and_grad[2, multi_var_kernel](pt)
    var g_only = grad[2, multi_var_kernel](pt)
    print("4. Gradient: val =", val_g[0], " grad =", g_only[0], g_only[1])

    # 5. DoubleFloat (~106-bit extended precision)
    var df_res = physics_kernel(DoubleFloat[DType.float64, 1].constant(1.5))
    var gam_df = gamma(DoubleFloat[DType.float64, 1].constant(4.5))
    print("5. DoubleFloat kernel: hi =", df_res.hi, " lo =", df_res.lo)
    print("   DoubleFloat gamma(4.5): hi =", gam_df.hi, " lo =", gam_df.lo)

    # 6. Interval: rigorous outward-rounded enclosure
    var iv = Interval[DType.float64, 1](
        SIMD[DType.float64, 1](1.49), SIMD[DType.float64, 1](1.51)
    )
    var iv_res = physics_kernel(iv)
    print("6. Interval [1.49, 1.51] -> [", iv_res.lo, ",", iv_res.hi, "]")
