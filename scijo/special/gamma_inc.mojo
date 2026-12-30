# ===----------------------------------------------------------------------=== #
# SciJo: Regularized incomplete gamma function for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Regularized Incomplete Gamma Function (`scijo.special.gamma_inc`)
====================================================================
`gamma_inc(a, x) = P(a, x)` (the regularized *lower* incomplete gamma
function) and `gamma_incc(a, x) = Q(a, x) = 1 - P(a, x)` (the regularized
*upper* incomplete gamma function), via a fixed-iteration power series for
`x < a + 1` and a fixed-iteration modified Lentz continued fraction for
`x >= a + 1` (the series converges everywhere, but loses accuracy once `x`
outgrows `a`; the continued fraction is the standard well-conditioned form
for that tail). Domain: `a > 0`, `x >= 0`.
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.special._continued_fraction import (
    _CONTINUED_FRACTION_MIN_DENOM,
    _clamp_small_denominator,
)
from scijo.special.gamma import lngamma
from scijo.types import (
    Numeric,
    blend,
    ge_indicator,
)

# ===----------------------------------------------------------------------=== #
# Regularized incomplete gamma function
# ===----------------------------------------------------------------------=== #
comptime _GAMMA_INC_MAXIT: Int = 200


def _gamma_inc_power_series[T: Numeric](a: T, x: T) -> T:
    """`P(a, x)` for `0 < x < a + 1`, via the series
    `P(a,x) = x^a*exp(-x)/Gamma(a) * sum_n x^n / (a*(a+1)*...*(a+n))`.
    """
    var one = T.one()
    var denom_param = a
    var term = one / a
    var series_sum = term
    for _ in range(1, _GAMMA_INC_MAXIT):
        denom_param = denom_param + one
        term = term * (x / denom_param)
        series_sum = series_sum + term
    return series_sum * (a * x.log() - x - lngamma(a)).exp()


def _gamma_inc_continued_fraction[T: Numeric](a: T, x: T) -> T:
    """`Q(a, x)` for `x >= a + 1`, via the modified Lentz continued fraction
    `Q(a,x) = x^a*exp(-x)/Gamma(a) / (x+1-a - 1*(1-a)/(x+3-a - 2*(2-a)/(x+5-a - ...)))`.
    """
    var one = T.one()
    var two = T.constant(2.0)
    var denom_b = x - a + one
    var lentz_c = T.constant(1.0 / _CONTINUED_FRACTION_MIN_DENOM)
    var lentz_d = one / _clamp_small_denominator(denom_b)
    var cf_estimate = lentz_d
    var step = one
    for _ in range(1, _GAMMA_INC_MAXIT):
        var numerator = (a - step) * step
        denom_b = denom_b + two
        lentz_d = _clamp_small_denominator(numerator * lentz_d + denom_b)
        lentz_c = _clamp_small_denominator(denom_b + numerator / lentz_c)
        lentz_d = one / lentz_d
        cf_estimate = cf_estimate * (lentz_d * lentz_c)
        step = step + one
    return (a * x.log() - x - lngamma(a)).exp() * cf_estimate


def gamma_inc[T: Numeric](a: T, x: T) -> T:
    """The regularized lower incomplete gamma function, `P(a, x)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        a: The shape parameter. Must be positive.
        x: The upper integration limit. Must be non-negative.

    Returns:
        `P(a, x)`, in `[0, 1]`.

    Examples:
        ```mojo
        from scijo.special import gamma_inc

        var y = gamma_inc(Float64(2.0), Float64(1.0))
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()

    # 1 where x <= 0 (boundary P(a, 0) = 0), 0 where x > 0.
    var is_nonpositive = ge_indicator(zero, x)
    # Guard log(x) against x <= 0 by substituting 1.0 on boundary lanes.
    var positive_x = blend(is_nonpositive, one, x)
    # 1 where x >= a + 1 (use continued fraction), 0 where x < a + 1 (use series).
    var use_continued_fraction = ge_indicator(positive_x, a + one)

    # Clamp each branch's input into its own convergent regime so inactive lanes
    # never overflow or lose stability.
    var series_x = blend(use_continued_fraction, a, positive_x)
    var cf_x = blend(use_continued_fraction, positive_x, a + T.constant(2.0))

    var series_lower = _gamma_inc_power_series(a, series_x)
    var cf_upper = _gamma_inc_continued_fraction(a, cf_x)

    # Select 1 - Q from continued fraction for x >= a + 1, else P from series.
    var interior_lower = blend(
        use_continued_fraction, one - cf_upper, series_lower
    )
    # Return 0.0 on x <= 0 boundary lanes.
    return blend(is_nonpositive, zero, interior_lower)


def gamma_incc[T: Numeric](a: T, x: T) -> T:
    """The regularized upper incomplete gamma function,
    `Q(a, x) = 1 - P(a, x)`, computed directly rather than by subtraction
    so it stays accurate where `P(a, x)` is too close to 1 to resolve it.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        a: The shape parameter. Must be positive.
        x: The upper integration limit. Must be non-negative.

    Returns:
        `Q(a, x)`, in `[0, 1]`.

    Examples:
        ```mojo
        from scijo.special import gamma_incc

        var y = gamma_incc(Float64(2.0), Float64(1.0))
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()

    # 1 where x <= 0 (boundary Q(a, 0) = 1), 0 where x > 0.
    var is_nonpositive = ge_indicator(zero, x)
    # Guard log(x) against x <= 0 by substituting 1.0 on boundary lanes.
    var positive_x = blend(is_nonpositive, one, x)
    # 1 where x >= a + 1 (use continued fraction), 0 where x < a + 1 (use series).
    var use_continued_fraction = ge_indicator(positive_x, a + one)

    # Clamp each branch's input into its own convergent regime so inactive lanes
    # never overflow or lose stability.
    var series_x = blend(use_continued_fraction, a, positive_x)
    var cf_x = blend(use_continued_fraction, positive_x, a + T.constant(2.0))

    var series_lower = _gamma_inc_power_series(a, series_x)
    var cf_upper = _gamma_inc_continued_fraction(a, cf_x)

    # Select Q from continued fraction for x >= a + 1, else 1 - P from series.
    var interior_upper = blend(
        use_continued_fraction, cf_upper, one - series_lower
    )
    # Return 1.0 on x <= 0 boundary lanes.
    return blend(is_nonpositive, one, interior_upper)
