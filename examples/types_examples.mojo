"""
A tour of `scijo.types`: a function written once, generically over
`Numeric`, works unchanged on a plain `Float64` / `SIMD`, on a `Complex`
value, and on a `Dual` (or via `deriv` / `value_and_deriv` / `deriv2` /
`value_deriv_deriv2`) for exact forward-mode derivatives.

```bash
mojo run -I . -I tests/ examples/types_examples.mojo
```
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.prelude import *
from scijo.types import (
    Complex,
    Numeric,
    deriv,
    deriv2,
    value_and_deriv,
    value_deriv_deriv2,
    variable,
    variable2,
)


def main() raises:
    plain_scalar_call()
    functional_ad_wrappers()
    exact_derivative_via_dual()
    second_derivative_via_nested_dual()
    same_kernel_on_complex()


# ===----------------------------------------------------------------------=== #
# The one kernel every example below reuses, written once against `Numeric`.
# ===----------------------------------------------------------------------=== #


def f[T: Numeric](x: T) -> T:
    """F(x) = x^3 - 2x^2 + x - 5, f'(x) = 3x^2 - 4x + 1, f''(x) = 6x - 4."""
    return x * x * x - T.constant(2.0) * x * x + x - T.constant(5.0)


# ===----------------------------------------------------------------------=== #
# Level 1: a plain `Float64` (and `SIMD`), no wrapper or derivative involved.
# ===----------------------------------------------------------------------=== #


def plain_scalar_call() raises:
    print("=" * 80)
    print("LEVEL 1: f on a plain Float64")
    print("=" * 80)

    var result = f(Float64(3.0))
    print("f(3.0)           =", result, " (expect 7.0)")


# ===----------------------------------------------------------------------=== #
# Ergonomic functional AD wrappers: `deriv`, `value_and_deriv`, `deriv2`,
# `value_deriv_deriv2`.
# ===----------------------------------------------------------------------=== #


def functional_ad_wrappers() raises:
    print()
    print("=" * 80)
    print(
        "Functional AD wrappers: deriv / value_and_deriv / deriv2 /"
        " value_deriv_deriv2"
    )
    print("=" * 80)

    print("deriv[f](3.0)    =", deriv[f](3.0), " (expect 16.0)")
    print("deriv2[f](3.0)   =", deriv2[f](3.0), " (expect 14.0)")

    var val: Float64
    var df: Float64
    val, df = value_and_deriv[f](3.0)
    print("value_and_deriv  =", val, ",", df, " (expect 7.0 , 16.0)")

    var v32: Float32
    var df32: Float32
    var d2f32: Float32
    v32, df32, d2f32 = value_deriv_deriv2[f](Float32(3.0))
    print(
        "value_deriv_deriv2 (f32) =",
        v32,
        ",",
        df32,
        ",",
        d2f32,
        " (expect 7.0 , 16.0 , 14.0)",
    )


# ===----------------------------------------------------------------------=== #
# Level 2: the same `f`, called through `Dual` directly for a free exact
# derivative - no hand-written `f'` anywhere.
# ===----------------------------------------------------------------------=== #


def exact_derivative_via_dual() raises:
    print()
    print("=" * 80)
    print("LEVEL 2: the same f, called through Dual for a free derivative")
    print("=" * 80)

    var x0 = 3.0
    var result = f(variable(x0))
    print("f(3.0)           =", result.value, " (expect 7.0)")
    print("f'(3.0)          =", result.deriv, " (expect 3*9 - 4*3 + 1 = 16)")


# ===----------------------------------------------------------------------=== #
# Level 2, nested: `variable2` seeds a `Dual[Dual[Float64]]`, so the same
# chain rule applied twice gets the second derivative for free too.
# ===----------------------------------------------------------------------=== #


def second_derivative_via_nested_dual() raises:
    print()
    print("=" * 80)
    print("Nested Dual: f''(x) from the same f, no new code for the order")
    print("=" * 80)

    var x0 = 3.0
    var result = f(variable2(x0))
    print("f(3.0)           =", result.value.value, " (expect 7.0)")
    print("f'(3.0)          =", result.deriv.value, " (expect 16.0)")
    print("f''(3.0)         =", result.deriv.deriv, " (expect 6*3 - 4 = 14)")


# ===----------------------------------------------------------------------=== #
# Level 2, complex: the same `f`, called on a `Complex` value - still no
# rewrite, since `Complex` conforms to `Numeric` too.
# ===----------------------------------------------------------------------=== #


def same_kernel_on_complex() raises:
    print()
    print("=" * 80)
    print("Complex: the same f, called on a Complex value")
    print("=" * 80)

    var z = Complex[f64](1.0, 2.0)
    var result = f(z)
    print("f(1+2i)          =", result.re, "+", result.im, "i")
