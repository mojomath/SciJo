# ===----------------------------------------------------------------------=== #
# SciJo: Regularized incomplete gamma function for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Regularized Incomplete Gamma Function (`scijo.special.gamma_inc`)
====================================================================
`gamma_inc(a, x) = P(a, x)` (the regularized *lower* incomplete gamma
function), `gamma_incc(a, x) = Q(a, x) = 1 - P(a, x)` (the regularized
*upper* incomplete gamma function), and their inverses `gammaincinv(a, y)`
and `gammainccinv(a, y)`.

Forward evaluation uses a fixed-iteration power series for `x < a + 1` and a
fixed-iteration modified Lentz continued fraction for `x >= a + 1`. Inverse
evaluation combines the Wilson-Hilferty (1931) normal approximation, the
small-`p` power law `(p * Gamma(a + 1))^(1/a)`, and the small-`a`/small-`q`
asymptotic tail (DiDonato & Morris 1986) with 10 fixed damped Halley
iterations.

References
----------
- Wilson, E. B., & Hilferty, M. M. (1931). "The distribution of chi-square."
  *PNAS* 17(12), 684-688.
- DiDonato, A. R., & Morris, A. H. (1986). "Computation of the Incomplete
  Gamma Function Ratios and their Inverse." *ACM TOMS* 12(4), 377-393.
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.special._continued_fraction import (
    _CONTINUED_FRACTION_MIN_DENOM,
    _clamp_small_denominator,
)
from scijo.special.gamma import lngamma
from scijo.special.ndtr import ndtri
from scijo.types import (
    Numeric,
    mask_ge,
    max_of,
    min_of,
    nonzero_or,
    select,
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
    var is_nonpositive = mask_ge(zero, x)
    # Guard log(x) against x <= 0 by substituting 1.0 on boundary lanes.
    var positive_x = select(is_nonpositive, one, x)
    # 1 where x >= a + 1 (use continued fraction), 0 where x < a + 1 (use series).
    var use_continued_fraction = mask_ge(positive_x, a + one)

    # Clamp each branch's input into its own convergent regime so inactive lanes
    # never overflow or lose stability.
    var series_x = select(use_continued_fraction, a, positive_x)
    var cf_x = select(use_continued_fraction, positive_x, a + T.constant(2.0))

    var series_lower = _gamma_inc_power_series(a, series_x)
    var cf_upper = _gamma_inc_continued_fraction(a, cf_x)

    # Select 1 - Q from continued fraction for x >= a + 1, else P from series.
    var interior_lower = select(
        use_continued_fraction, one - cf_upper, series_lower
    )
    # Return 0.0 on x <= 0 boundary lanes.
    return select(is_nonpositive, zero, interior_lower)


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
    var is_nonpositive = mask_ge(zero, x)
    # Guard log(x) against x <= 0 by substituting 1.0 on boundary lanes.
    var positive_x = select(is_nonpositive, one, x)
    # 1 where x >= a + 1 (use continued fraction), 0 where x < a + 1 (use series).
    var use_continued_fraction = mask_ge(positive_x, a + one)

    # Clamp each branch's input into its own convergent regime so inactive lanes
    # never overflow or lose stability.
    var series_x = select(use_continued_fraction, a, positive_x)
    var cf_x = select(use_continued_fraction, positive_x, a + T.constant(2.0))

    var series_lower = _gamma_inc_power_series(a, series_x)
    var cf_upper = _gamma_inc_continued_fraction(a, cf_x)

    # Select Q from continued fraction for x >= a + 1, else 1 - P from series.
    var interior_upper = select(
        use_continued_fraction, cf_upper, one - series_lower
    )
    # Return 1.0 on x <= 0 boundary lanes.
    return select(is_nonpositive, one, interior_upper)


# ===----------------------------------------------------------------------=== #
# Inverses of regularized incomplete gamma functions
# ===----------------------------------------------------------------------=== #


def _gammainc_inv_core[T: Numeric](a: T, p: T, q: T, use_upper: T) -> T:
    """Shared branchless solver for `P(a, x) = p` (when `use_upper == 0`) and
    `Q(a, x) = q` (when `use_upper == 1`), for strictly interior `p, q in (0, 1)`
    and `a > 0`.

    Combines Wilson-Hilferty (1931) normal approximation with small-`p` power
    law and small-`a`/small-`q` asymptotic tail (DiDonato & Morris 1986),
    refined by 10 fixed damped Halley iterations.
    """
    var one = T.one()
    var half = T.constant(0.5)
    var lg_a = lngamma(a)

    # Normal quantile z = Phi^{-1}(p) = -Phi^{-1}(q), avoiding 1 - q cancellation.
    var ndtri_arg = select(use_upper, q, p)
    var z_raw = ndtri(ndtri_arg)
    var z = select(use_upper, -z_raw, z_raw)

    # 1. Wilson-Hilferty (1931): x_wh = a * max(1 - 1/(9a) + z/(3*sqrt(a)), 0.05)^3.
    var t = one - one / (T.constant(9.0) * a) + z / (T.constant(3.0) * a.sqrt())
    var t_pos = max_of(t, T.constant(0.05))
    var x_wh = a * t_pos * t_pos * t_pos

    # 2. Small-p power law: P(a, x) ~ x^a / Gamma(a + 1).
    var x_pl = nonzero_or(
        ((p.log() + lngamma(a + one)) / a).exp(), T.constant(1e-18)
    )

    # 3. Large-x tail for small a and small q: Q(a, x) ~ x^(a-1)*exp(-x)/Gamma(a).
    var u_tail = max_of(-q.log() - lg_a, half)
    var x_tail = max_of(u_tail + (a - one) * u_tail.log(), T.constant(0.1))

    # Select best initial guess per lane.
    var is_small_a = one - mask_ge(a, half)  # 1 where a < 0.5
    var use_tail = is_small_a * use_upper
    var use_pl = (one - mask_ge(t, T.constant(0.2))) + is_small_a * (
        one - use_upper
    )
    # Clamp use_pl indicator to {0, 1}.
    use_pl = mask_ge(use_pl, half)

    var x = select(use_pl, x_pl, x_wh)
    x = select(use_tail, x_tail, x)
    x = nonzero_or(x, T.constant(1e-18))

    # 10 damped Halley iterations on P(a, x) - p = 0 or Q(a, x) - q = 0.
    # P'(a, x) = exp((a - 1)*ln(x) - x - lngamma(a)), Q' = -P',
    # P''/P' = Q''/Q' = (a - 1)/x - 1.
    var a_minus_1 = a - one
    comptime for _ in range(10):
        var res_lower = gamma_inc(a, x) - p
        var res_upper = gamma_incc(a, x) - q
        var pdf = nonzero_or(
            (a_minus_1 * x.log() - x - lg_a).exp(), T.constant(1e-18)
        )
        # Newton step u = f / f' (Q' = -P' flips sign on upper branch).
        var u = select(use_upper, -res_upper / pdf, res_lower / pdf)
        var r = a_minus_1 / x - one
        var halley_denom = one - half * u * r
        # Fall back to Newton step if Halley denominator dips below 0.5.
        var use_halley = mask_ge(halley_denom, half)
        var safe_denom = select(use_halley, halley_denom, one)
        var delta = select(use_halley, u / safe_denom, u)
        # Clamp iterate to [0.1 * x, 10 * x] so x stays strictly positive;
        # inactive at convergence so Dual propagates exact 1 / P'(a, x).
        x = max_of(T.constant(0.1) * x, min_of(T.constant(10.0) * x, x - delta))

    return x


def gammaincinv[T: Numeric](a: T, y: T) -> T:
    """Inverse of the regularized lower incomplete gamma function, solving
    `gamma_inc(a, x) = y` for `a > 0` and `y in [0, 1]`.

    Returns `0` at `y == 0`, `+Inf` at `y == 1`, and `NaN` for `y < 0`,
    `y > 1`, or `a <= 0`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        a: Positive shape parameter.
        y: Target probability in `[0, 1]`.

    Returns:
        `x >= 0` such that `gamma_inc(a, x) == y`.

    Examples:
        ```mojo
        from scijo.special import gammaincinv

        var x = gammaincinv(Float64(2.0), Float64(0.5))
        ```
    """
    var zero = T.constant(0.0)
    var half = T.constant(0.5)
    var one = T.one()

    var is_zero = mask_ge(zero, y.abs())  # 1 at y == 0 -> 0
    var is_one = mask_ge(zero, (y - one).abs())  # 1 at y == 1 -> +Inf
    var is_bad_a = mask_ge(zero, a)  # 1 where a <= 0 -> NaN
    var is_below = mask_ge(zero, y) * (one - is_zero)
    var is_above = mask_ge(y, one) * (one - is_one)
    var is_nan_domain = mask_ge(is_bad_a + is_below + is_above, half)
    var is_special = mask_ge(is_zero + is_one + is_nan_domain, half)

    var safe_a = select(is_special, one, a)
    var safe_p = select(is_special, half, y)
    var safe_q = one - safe_p
    # Solve Q(a, x) = 1 - y when y > 0.5 to avoid cancellation near 1.
    var use_upper = one - mask_ge(half, safe_p)

    var interior = _gammainc_inv_core(safe_a, safe_p, safe_q, use_upper)
    var result = select(is_zero, zero, interior)
    # Additive +Inf at y == 1 and NaN outside domain.
    result = result + is_one / (one - is_one)
    return result + zero / (one - is_nan_domain)


def gammainccinv[T: Numeric](a: T, y: T) -> T:
    """Inverse of the regularized upper incomplete gamma function, solving
    `gamma_incc(a, x) = y` for `a > 0` and `y in [0, 1]`.

    Solves `Q(a, x) - y = 0` directly for `y <= 0.5` so small `y` (the large-`x`
    tail) stays accurate without `1 - y` cancellation. Returns `+Inf` at
    `y == 0`, `0` at `y == 1`, and `NaN` for `y < 0`, `y > 1`, or `a <= 0`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        a: Positive shape parameter.
        y: Target upper-tail probability in `[0, 1]`.

    Returns:
        `x >= 0` such that `gamma_incc(a, x) == y`.

    Examples:
        ```mojo
        from scijo.special import gammainccinv

        var x = gammainccinv(Float64(2.0), Float64(1e-6))
        ```
    """
    var zero = T.constant(0.0)
    var half = T.constant(0.5)
    var one = T.one()

    var is_zero = mask_ge(zero, y.abs())  # 1 at y == 0 -> +Inf
    var is_one = mask_ge(zero, (y - one).abs())  # 1 at y == 1 -> 0
    var is_bad_a = mask_ge(zero, a)  # 1 where a <= 0 -> NaN
    var is_below = mask_ge(zero, y) * (one - is_zero)
    var is_above = mask_ge(y, one) * (one - is_one)
    var is_nan_domain = mask_ge(is_bad_a + is_below + is_above, half)
    var is_special = mask_ge(is_zero + is_one + is_nan_domain, half)

    var safe_a = select(is_special, one, a)
    var safe_q = select(is_special, half, y)
    var safe_p = one - safe_q
    # Solve Q(a, x) = y directly when y <= 0.5; solve P(a, x) = 1 - y when y > 0.5.
    var use_upper = mask_ge(half, safe_q)

    var interior = _gammainc_inv_core(safe_a, safe_p, safe_q, use_upper)
    var result = select(is_one, zero, interior)
    # Additive +Inf at y == 0 and NaN outside domain.
    result = result + is_zero / (one - is_zero)
    return result + zero / (one - is_nan_domain)
