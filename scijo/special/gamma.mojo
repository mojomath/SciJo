# ===----------------------------------------------------------------------=== #
# SciJo: Gamma function for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Gamma Function (`scijo.special.gamma`)
=========================================
`gamma(x) = Gamma(x)` and `lngamma(x) = ln(|Gamma(x)|)`, via the Lanczos
approximation (`g = 7`, `n = 9` terms) for `x >= 0.5`, and the reflection
formula `Gamma(x)*Gamma(1-x) = pi/sin(pi*x)` for `x < 0.5`.

References
----------
- Lanczos, C. (1964). "A Precision Approximation of the Gamma Function."
- https://en.wikipedia.org/wiki/Lanczos_approximation
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import pi

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.types import (
    Numeric,
    select,
    mask_ge,
    nonzero_or,
)

# ===----------------------------------------------------------------------=== #
# Precomputed mathematical constants (compile-time literals so GPU targets
# without Float64 log/sqrt never emit runtime Float64 math).
# ===----------------------------------------------------------------------=== #
comptime _SQRT_TWO_PI: Float64 = 2.5066282746310002  # sqrt(2 * pi)
comptime _HALF_LOG_TWO_PI: Float64 = 0.9189385332046727  # 0.5 * ln(2 * pi)
comptime _LOG_PI: Float64 = 1.1447298858494002  # ln(pi)

# ===----------------------------------------------------------------------=== #
# Lanczos coefficients, g=7, n=9: the standard public-domain set (see
# Numerical Recipes / Wikipedia's Lanczos-approximation article).
# ===----------------------------------------------------------------------=== #
comptime _LANCZOS_G: Float64 = 7.0
comptime _LANCZOS_C0: Float64 = 0.99999999999980993
comptime _LANCZOS_C1: Float64 = 676.5203681218851
comptime _LANCZOS_C2: Float64 = -1259.1392167224028
comptime _LANCZOS_C3: Float64 = 771.32342877765313
comptime _LANCZOS_C4: Float64 = -176.61502916214059
comptime _LANCZOS_C5: Float64 = 12.507343278686905
comptime _LANCZOS_C6: Float64 = -0.13857109526572012
comptime _LANCZOS_C7: Float64 = 9.9843695780195716e-6
comptime _LANCZOS_C8: Float64 = 1.5056327351493116e-7


def _lanczos_sum_and_base[T: Numeric](x: T) -> Tuple[T, T]:
    """Shared Lanczos series: returns `(series_sum, base)` for `x >= 0.5`,
    where `Gamma(x) = sqrt(2*pi) * base^(x-0.5) * exp(-base) * series_sum`
    (with `x` shifted down by 1, as the Lanczos formula expects).
    """
    var shifted_x = x - T.one()
    var series_sum = T.constant(_LANCZOS_C0)
    series_sum = series_sum + T.constant(_LANCZOS_C1) / (
        shifted_x + T.constant(1.0)
    )
    series_sum = series_sum + T.constant(_LANCZOS_C2) / (
        shifted_x + T.constant(2.0)
    )
    series_sum = series_sum + T.constant(_LANCZOS_C3) / (
        shifted_x + T.constant(3.0)
    )
    series_sum = series_sum + T.constant(_LANCZOS_C4) / (
        shifted_x + T.constant(4.0)
    )
    series_sum = series_sum + T.constant(_LANCZOS_C5) / (
        shifted_x + T.constant(5.0)
    )
    series_sum = series_sum + T.constant(_LANCZOS_C6) / (
        shifted_x + T.constant(6.0)
    )
    series_sum = series_sum + T.constant(_LANCZOS_C7) / (
        shifted_x + T.constant(7.0)
    )
    series_sum = series_sum + T.constant(_LANCZOS_C8) / (
        shifted_x + T.constant(8.0)
    )
    var base = shifted_x + T.constant(_LANCZOS_G + 0.5)
    return (series_sum^, base^)


def gamma[T: Numeric](x: T) -> T:
    """The gamma function, `Gamma(x)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: The point at which to evaluate `Gamma`.

    Returns:
        `Gamma(x)`. Returns signed infinity at signed zero and NaN at negative
        integers.

    Examples:
        ```mojo
        from scijo.special import gamma

        var y = gamma(Float64(5.0))  # 24.0 == 4!
        ```
    """
    var zero = T.constant(0.0)
    var half = T.constant(0.5)
    var one = T.one()

    # Branchless domain and pole masks (each in {0, 1}).
    var is_at_least_half = mask_ge(x, half)  # 1 if x >= 0.5
    var is_nonpositive = mask_ge(zero, x)  # 1 if x <= 0
    var is_integer = mask_ge(zero, (x - x.floor()).abs())  # 1 if x is int
    var is_pole = is_nonpositive * is_integer  # 1 at 0, -1, -2, ...
    var is_zero = mask_ge(zero, x.abs())  # 1 at +0.0 or -0.0
    var is_negative_integer = is_pole * (one - is_zero)  # 1 at -1, -2, ...

    # Evaluate Lanczos once at lanczos_arg >= 0.5 (x if x >= 0.5, else 1 - x).
    var lanczos_arg = select(is_at_least_half, x, one - x)
    var series_sum: T
    var base: T
    series_sum, base = _lanczos_sum_and_base(lanczos_arg)
    var lanczos_gamma = (
        T.constant(_SQRT_TWO_PI)
        * ((lanczos_arg - half) * base.log() - base).exp()
        * series_sum
    )

    # Guard the reflection branch so inactive lanes (x >= 0.5 or poles)
    # evaluate pi / (sin(pi/2) * 1) and never divide by zero or overflow
    # Dual.__truediv__ by squaring a huge lanczos_gamma.
    var skip_reflection = is_at_least_half + is_pole
    var reflection_arg = select(skip_reflection, half, x)
    var sin_pi_x = (T.constant(pi) * reflection_arg).sin()
    var safe_gamma_denom = select(skip_reflection, one, lanczos_gamma)
    # nonzero_or protects against residual rounding to 0 near poles.
    var reflection_gamma = T.constant(pi) / nonzero_or(
        sin_pi_x * safe_gamma_denom
    )

    # Pick direct Lanczos for x >= 0.5, reflection formula for x < 0.5.
    var result = select(is_at_least_half, lanczos_gamma, reflection_gamma)

    # Additive pole injection avoids 0 * Inf/NaN poisoning of active lanes:
    # +-Inf at +-0.0 (preserving signed zero) and NaN at negative integers.
    result = result + (is_zero * one.copysign(x)) / (one - is_zero)
    result = result + zero / (one - is_negative_integer)
    return result


def lngamma[T: Numeric](x: T) -> T:
    """The log of the absolute gamma function, `ln(|Gamma(x)|)`. Returns
    positive infinity at non-positive integers.

    Avoids the overflow `gamma(x)` hits for large `x` (`Gamma(172)`
    already overflows `f64`).

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: The point at which to evaluate `ln(|Gamma|)`.

    Returns:
        `ln(|Gamma(x)|)`. Returns positive infinity at non-positive integers.

    Examples:
        ```mojo
        from scijo.special import lngamma

        var y = lngamma(Float64(172.0))  # finite, unlike gamma(172)
        ```
    """
    var zero = T.constant(0.0)
    var half = T.constant(0.5)
    var one = T.one()

    # Branchless domain and pole masks (each in {0, 1}).
    var is_at_least_half = mask_ge(x, half)  # 1 if x >= 0.5
    var is_nonpositive = mask_ge(zero, x)  # 1 if x <= 0
    var is_integer = mask_ge(zero, (x - x.floor()).abs())  # 1 if x is int
    var is_pole = is_nonpositive * is_integer  # 1 at 0, -1, -2, ...

    # Evaluate Lanczos once at lanczos_arg >= 0.5 (x if x >= 0.5, else 1 - x).
    var lanczos_arg = select(is_at_least_half, x, one - x)
    var series_sum: T
    var base: T
    series_sum, base = _lanczos_sum_and_base(lanczos_arg)
    var lanczos_lngamma = (
        T.constant(_HALF_LOG_TWO_PI)
        + (lanczos_arg - half) * base.log()
        - base
        + series_sum.log()
    )

    # Guard sin(pi*x) so inactive lanes (x >= 0.5 or poles) evaluate log(1) = 0.
    var skip_reflection = is_at_least_half + is_pole
    var reflection_arg = select(skip_reflection, half, x)
    var sin_abs = nonzero_or((T.constant(pi) * reflection_arg).sin().abs())
    var reflection_lngamma = (
        T.constant(_LOG_PI) - sin_abs.log() - lanczos_lngamma
    )

    # Pick direct Lanczos for x >= 0.5, reflection formula for x < 0.5.
    var result = select(is_at_least_half, lanczos_lngamma, reflection_lngamma)

    # Additive +Inf injection at non-positive integers (0/1=0 off poles, 1/0=+Inf on poles).
    result = result + is_pole / (one - is_pole)
    return result


def gammasgn[T: Numeric](x: T) -> T:
    """The sign of the gamma function, `sgn(Gamma(x))`.

    Returns `+1` for `x > 0` (and `+0.0`), `-1` for `-0.0`, `(-1)^floor(x)`
    for non-integer `x < 0` (matching the sign of `Gamma(x)` across poles),
    and `NaN` at negative integers (`-1, -2, ...`), matching
    `scipy.special.gammasgn`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: The point at which to evaluate `sgn(Gamma(x))`.

    Returns:
        `+1`, `-1`, or `NaN` at negative integers.

    Examples:
        ```mojo
        from scijo.special import gammasgn

        var s = gammasgn(Float64(-0.5))  # -1.0
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()
    var two = T.constant(2.0)

    var is_zero = mask_ge(zero, x.abs())  # 1 at +0.0 or -0.0
    var is_strictly_neg = mask_ge(zero, x) * (one - is_zero)  # 1 for x < 0
    var floor_x = x.floor()
    var is_integer = mask_ge(zero, (x - floor_x).abs())
    var is_neg_int = is_strictly_neg * is_integer

    # For non-integer x < 0, Gamma(x) has sign (-1)^floor(x):
    # (-1, 0) -> floor=-1 -> -1; (-2, -1) -> floor=-2 -> +1; etc.
    var half_floor = floor_x * T.constant(0.5)
    var is_even_floor = mask_ge(zero, (half_floor - half_floor.floor()).abs())
    var neg_sign = two * is_even_floor - one

    # For x >= 0 (including +-0.0), copysign(1, x) yields +1 for x >= +0.0 and -1 for -0.0.
    var nonneg_sign = one.copysign(x)
    var result = select(is_strictly_neg, neg_sign, nonneg_sign)
    # Additive NaN injection at negative integers and NaN propagation
    # (copysign alone strips NaN payload; 0 * exp(-|x|) is 0 for finite/+-Inf
    # and NaN for NaN, with zero Dual derivative).
    return result + zero / (one - is_neg_int) + zero * (-x.abs()).exp()
