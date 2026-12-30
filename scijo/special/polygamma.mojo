# ===----------------------------------------------------------------------=== #
# SciJo: Polygamma function for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Polygamma Function (`scijo.special.polygamma`)
=================================================
`polygamma(m, x) = psi^(m)(x)`, the `m`-th derivative of `digamma`. `m == 0`
is `digamma` itself; `m >= 1` uses the recurrence
`psi^(m)(x) = (-1)^(m+1)*m!/x^(m+1) + psi^(m)(x+1)` to shift into the
asymptotic-series region (`x >= 15`), then the asymptotic series in powers
of `1/x` with even Bernoulli-number coefficients. Domain: `x > 0`.

References
----------
- Abramowitz & Stegun, "Handbook of Mathematical Functions", 6.4.10.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.utils.numerics import nan

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.special.psi import digamma
from scijo.types import (
    Numeric,
    blend,
    ge_indicator,
)

# ===----------------------------------------------------------------------=== #
# Polygamma
# ===----------------------------------------------------------------------=== #
comptime _POLYGAMMA_SHIFT: Float64 = 15.0
comptime _B2: Float64 = 1.0 / 6.0
comptime _B4: Float64 = -1.0 / 30.0
comptime _B6: Float64 = 1.0 / 42.0
comptime _B8: Float64 = -1.0 / 30.0
comptime _B10: Float64 = 5.0 / 66.0
comptime _B12: Float64 = -691.0 / 2730.0


def _factorial_as[T: Numeric](n: Int) -> T:
    """`n!` computed in `T` (avoids runtime Float64 ops on GPU)."""
    var result = T.one()
    var factor = T.constant(2.0)
    var one = T.one()
    for _ in range(2, n + 1):
        result = result * factor
        factor = factor + one
    return result


def _rising_product_as[start: Int, T: Numeric](count: Int) -> T:
    """`(start+1) * (start+2) * ... * (start+count)` computed in `T`."""
    var result = T.one()
    var one = T.one()
    comptime start_f64 = Float64(start)
    var factor = T.constant(start_f64)
    for _ in range(count):
        factor = factor + one
        result = result * factor
    return result


def _power_int[T: Numeric](x: T, exponent: Int) -> T:
    """`x^exponent`, for the small non-negative integer exponents used here."""
    var result = T.one()
    for _ in range(exponent):
        result = result * x
    return result


def _polygamma_asymptotic[T: Numeric](m: Int, x: T) -> T:
    """`psi^(m)(x)` for large `x`, via A&S 6.4.10:
    `psi^(m)(x) ~ (-1)^(m+1) * [(m-1)!/x^m + m!/(2x^(m+1))
    + sum_k B_2k * (2k+m-1)!/(2k)! / x^(2k+m)]`.
    """
    var sign = -T.one() if m % 2 == 0 else T.one()
    var inv_x_pow_m = T.one() / _power_int(x, m)
    var series_sum = _factorial_as[T](m - 1) * inv_x_pow_m + (
        _factorial_as[T](m) * T.constant(0.5)
    ) * (inv_x_pow_m / x)

    var inv_x_sq = T.one() / (x * x)
    var term_power = inv_x_pow_m * inv_x_sq
    comptime for k in range(1, 7):
        comptime bernoulli: Float64 = (
            _B2 if k
            == 1 else (
                _B4 if k
                == 2 else (
                    _B6 if k
                    == 3 else (_B8 if k == 4 else (_B10 if k == 5 else _B12))
                )
            )
        )
        var coeff = T.constant(bernoulli) * _rising_product_as[2 * k, T](m - 1)
        series_sum = series_sum + coeff * term_power
        term_power = term_power * inv_x_sq
    return sign * series_sum


def polygamma[T: Numeric](m: Int, x: T) -> T:
    """The polygamma function, `psi^(m)(x)`, the `m`-th derivative of
    `digamma`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        m: The derivative order. `m == 0` is `digamma` itself.
        x: The point at which to evaluate `psi^(m)`. Must be positive.

    Returns:
        `psi^(m)(x)`. Negative orders and nonpositive inputs for positive
        orders return NaN. Order zero follows `digamma`.

    Examples:
        ```mojo
        from scijo.special import polygamma

        var y = polygamma(1, Float64(1.0))  # pi^2/6 (trigamma(1))
        ```
    """
    if m == 0:
        return digamma(x)
    if m < 0:
        return T.constant(nan[DType.float64]())

    var zero = T.constant(0.0)
    var one = T.one()
    var shift_threshold = T.constant(_POLYGAMMA_SHIFT)

    # 1 where x <= 0 (outside positive domain), 0 where x > 0.
    var is_nonpositive = ge_indicator(zero, x)
    # Replace invalid non-positive lanes with shift_threshold so the recurrence
    # stays finite; NaN is injected additively at the end.
    var shifted = blend(is_nonpositive, shift_threshold, x)

    var sign = -T.one() if m % 2 == 0 else T.one()
    var signed_factorial = sign * _factorial_as[T](m)
    var shift_correction = zero

    # Fixed 15-step upward recurrence: any shifted > 0 reaches >= 15 in <= 15 steps.
    comptime for _ in range(15):
        # 1 while shifted < 15, 0 once shifted >= 15.
        var needs_shift = one - ge_indicator(shifted, shift_threshold)
        shift_correction = (
            shift_correction
            + needs_shift * signed_factorial / _power_int(shifted, m + 1)
        )
        shifted = shifted + needs_shift

    var result = shift_correction + _polygamma_asymptotic(m, shifted)
    # Additive NaN injection on non-positive lanes (0/1=0 for x > 0, 0/0=NaN for x <= 0).
    return result + zero / (one - is_nonpositive)
