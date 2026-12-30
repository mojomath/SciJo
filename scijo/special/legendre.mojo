# ===----------------------------------------------------------------------=== #
# SciJo: Legendre polynomials for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Legendre Polynomials (`scijo.special.legendre`)
==================================================
`legendre(n, x) = P_n(x)`, the degree-`n` Legendre polynomial, via Bonnet's
recurrence `(k+1)*P_{k+1}(x) = (2k+1)*x*P_k(x) - k*P_{k-1}(x)`, starting
from `P_0 = 1`, `P_1 = x`. The polynomial accepts real `x` and is
conventionally evaluated on `-1 <= x <= 1`. Negative degrees return NaN.

References
----------
- Abramowitz & Stegun, "Handbook of Mathematical Functions", 8.5.3.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.utils.numerics import nan

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.types import Numeric

# ===----------------------------------------------------------------------=== #
# Legendre polynomials
# ===----------------------------------------------------------------------=== #


def legendre[T: Numeric](n: Int, x: T) -> T:
    """The degree-`n` Legendre polynomial, `P_n(x)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        n: The degree. Must be non-negative.
        x: The point at which to evaluate `P_n`.

    Returns:
        `P_n(x)`, or NaN if `n < 0`.

    Examples:
        ```mojo
        from scijo.special import legendre

        var y = legendre(2, Float64(0.5))  # (3*0.5^2 - 1)/2 == -0.125
        ```
    """
    if n < 0:
        return T.constant(nan[DType.float64]())
    if n == 0:
        return T.one()
    if n == 1:
        return x

    var one = T.one()
    var prev_poly = one
    var curr_poly = x
    var step = one
    for _ in range(1, n):
        var next_step = step + one
        var next_poly = (
            (step + next_step) * x * curr_poly - step * prev_poly
        ) / next_step
        prev_poly = curr_poly
        curr_poly = next_poly
        step = next_step
    return curr_poly
