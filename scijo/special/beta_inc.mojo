# ===----------------------------------------------------------------------=== #
# SciJo: Regularized incomplete beta function for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Regularized Incomplete Beta Function (`scijo.special.beta_inc`)
==================================================================
`beta_inc(a, b, x) = I_x(a, b)`, its complement
`betaincc(a, b, x) = 1 - I_x(a, b) = I_{1-x}(b, a)`, and its inverse
`betaincinv(a, b, y)`.

Forward evaluation uses Lentz's modified continued fraction for
`x < (a+1)/(a+b+2)` and the symmetry relation `1 - I_{1-x}(b, a)` above that
threshold. Inverse evaluation folds `y > 0.5` by symmetry, uses the
Abramowitz & Stegun 26.5.22 normal approximation (Majumder & Bhattacharjee
1973) with a power-law fallback near `y = 0` or small `a, b`, and refines
with 10 fixed damped Halley iterations.

References
----------
- Abramowitz & Stegun (1964), "Handbook of Mathematical Functions", 26.5.8,
  26.5.22.
- Majumder, K. L., & Bhattacharjee, G. P. (1973). "Algorithm AS 64: Inverse
  of the Incomplete Beta Function Ratio." *Applied Statistics* 22(3),
  411-414.
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.special._continued_fraction import _clamp_small_denominator
from scijo.special.beta import lnbeta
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
# Regularized incomplete beta function
# ===----------------------------------------------------------------------=== #
comptime _BETA_INC_MAXIT: Int = 200


def _beta_inc_continued_fraction[T: Numeric](a: T, b: T, x: T) -> T:
    """Lentz's continued fraction for `I_x(a, b) / (x^a*(1-x)^b/(a*B(a,b)))`,
    valid for `0 < x < (a+1)/(a+b+2)`.
    """
    var one = T.one()
    var sum_ab = a + b
    var a_plus_1 = a + one
    var a_minus_1 = a - one
    var lentz_c = one
    var lentz_d = one / _clamp_small_denominator(one - sum_ab * x / a_plus_1)
    var cf_estimate = lentz_d
    var step = one
    for _ in range(1, _BETA_INC_MAXIT):
        var two_step = step + step
        # Even Lentz step
        var even_coeff = (
            step * (b - step) * x / ((a_minus_1 + two_step) * (a + two_step))
        )
        lentz_d = _clamp_small_denominator(one + even_coeff * lentz_d)
        lentz_c = _clamp_small_denominator(one + even_coeff / lentz_c)
        lentz_d = one / lentz_d
        cf_estimate = cf_estimate * (lentz_d * lentz_c)
        # Odd Lentz step
        var odd_coeff = (
            -(a + step)
            * (sum_ab + step)
            * x
            / ((a + two_step) * (a_plus_1 + two_step))
        )
        lentz_d = _clamp_small_denominator(one + odd_coeff * lentz_d)
        lentz_c = _clamp_small_denominator(one + odd_coeff / lentz_c)
        lentz_d = one / lentz_d
        cf_estimate = cf_estimate * (lentz_d * lentz_c)
        step = step + one
    return cf_estimate


def beta_inc[T: Numeric](a: T, b: T, x: T) -> T:
    """The regularized incomplete beta function, `I_x(a, b)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        a: The first shape parameter. Must be positive.
        b: The second shape parameter. Must be positive.
        x: The point at which to evaluate `I_x`. Must be in `[0, 1]`.

    Returns:
        `I_x(a, b)`, in `[0, 1]`.

    Examples:
        ```mojo
        from scijo.special import beta_inc

        var y = beta_inc(Float64(2.0), Float64(3.0), Float64(0.4))
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()

    # Boundary masks: 1 at x <= 0, 1 at x >= 1 (mutually exclusive).
    var is_le_zero = mask_ge(zero, x)
    var is_ge_one = mask_ge(x, one)
    var is_boundary = is_le_zero + is_ge_one

    # Guard x strictly inside (0, 1) so log(x) and log(1 - x) never hit -Inf
    # on boundary lanes; NaN inputs still propagate through select.
    var interior_x = select(is_boundary, T.constant(0.5), x)

    var prefactor = (
        lngamma(a + b)
        - lngamma(a)
        - lngamma(b)
        + a * interior_x.log()
        + b * (one - interior_x).log()
    ).exp()

    # 1 where x >= (a+1)/(a+b+2): swap to complement I_x(a,b) = 1 - I_{1-x}(b,a)
    # so the continued fraction is evaluated only once in its convergent regime.
    var use_symmetry = mask_ge(
        interior_x, (a + one) / (a + b + T.constant(2.0))
    )
    var eff_a = select(use_symmetry, b, a)
    var eff_b = select(use_symmetry, a, b)
    var eff_x = select(use_symmetry, one - interior_x, interior_x)

    var cf_value = (
        prefactor * _beta_inc_continued_fraction(eff_a, eff_b, eff_x) / eff_a
    )
    # Invert back to I_x(a, b) on lanes that used the symmetry relation.
    var interior_result = select(use_symmetry, one - cf_value, cf_value)
    # Apply exact boundary values 0.0 (for x <= 0) and 1.0 (for x >= 1).
    var result = select(is_le_zero, zero, interior_result)
    return select(is_ge_one, one, result)


def betaincc[T: Numeric](a: T, b: T, x: T) -> T:
    """Complement of the regularized incomplete beta function,
    `1 - I_x(a, b) = I_{1-x}(b, a)`.

    Evaluated directly via the symmetry relation `beta_inc(b, a, 1 - x)` so it
    stays accurate when `I_x(a, b)` is close to 1.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        a: The first shape parameter. Must be positive.
        b: The second shape parameter. Must be positive.
        x: The point at which to evaluate `1 - I_x(a, b)`. Must be in `[0, 1]`.

    Returns:
        `1 - I_x(a, b)`, in `[0, 1]`.

    Examples:
        ```mojo
        from scijo.special import betaincc

        var y = betaincc(Float64(2.0), Float64(3.0), Float64(0.4))
        ```
    """
    return beta_inc(b, a, T.one() - x)


def betaincinv[T: Numeric](a: T, b: T, y: T) -> T:
    """Inverse of the regularized incomplete beta function, solving
    `beta_inc(a, b, x) = y` for `a > 0`, `b > 0`, and `y in [0, 1]`.

    Uses symmetry `I^{-1}_y(a, b) = 1 - I^{-1}_{1-y}(b, a)` for `y > 0.5`,
    the Abramowitz & Stegun 26.5.22 normal approximation with power-law
    fallback near `y = 0` or small parameters, and 10 fixed damped Halley
    iterations. Returns `0` at `y == 0`, `1` at `y == 1`, and `NaN` outside
    the valid domain.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        a: First positive shape parameter.
        b: Second positive shape parameter.
        y: Target probability in `[0, 1]`.

    Returns:
        `x` in `[0, 1]` such that `beta_inc(a, b, x) == y`.

    Examples:
        ```mojo
        from scijo.special import betaincinv

        var x = betaincinv(Float64(2.0), Float64(3.0), Float64(0.5))
        ```
    """
    var zero = T.constant(0.0)
    var half = T.constant(0.5)
    var one = T.one()
    var two = T.constant(2.0)

    var is_zero = mask_ge(zero, y.abs())  # 1 at y == 0 -> 0
    var is_one = mask_ge(zero, (y - one).abs())  # 1 at y == 1 -> 1
    var is_bad_ab = mask_ge(zero, a) + mask_ge(zero, b)
    var is_below = mask_ge(zero, y) * (one - is_zero)
    var is_above = mask_ge(y, one) * (one - is_one)
    var is_nan_domain = mask_ge(is_bad_ab + is_below + is_above, half)
    var is_special = mask_ge(is_zero + is_one + is_nan_domain, half)

    # Guard inputs on boundary/invalid lanes.
    var safe_a = select(is_special, one, a)
    var safe_b = select(is_special, one, b)
    var safe_y = select(is_special, half, y)

    # Fold y > 0.5 via symmetry: betaincinv(a, b, y) = 1 - betaincinv(b, a, 1 - y).
    var swap = one - mask_ge(half, safe_y)
    var ea = select(swap, safe_b, safe_a)
    var eb = select(swap, safe_a, safe_b)
    var ey = select(swap, one - safe_y, safe_y)

    # 1. Abramowitz & Stegun 26.5.22 normal approximation (valid for ea, eb >= 1).
    var yp = -ndtri(ey)  # >= 0 since ey <= 0.5
    var lam = (yp * yp - T.constant(3.0)) / T.constant(6.0)
    var ea_s = max_of(ea, one)
    var eb_s = max_of(eb, one)
    var inv_2a_m1 = one / (two * ea_s - one)
    var inv_2b_m1 = one / (two * eb_s - one)
    var h = two / (inv_2a_m1 + inv_2b_m1)
    var h_plus_lam = max_of(h + lam, T.constant(1e-6))
    var w = yp * h_plus_lam.sqrt() / h - (inv_2b_m1 - inv_2a_m1) * (
        lam + T.constant(5.0 / 6.0) - two / (T.constant(3.0) * h)
    )
    var w_clamped = max_of(min_of(two * w, T.constant(50.0)), T.constant(-50.0))
    var x_as = ea / (ea + eb * w_clamped.exp())

    # 2. Small-y / small-parameter power-law approximation:
    #    I_x(ea, eb) ~ x^ea / (ea * B(ea, eb)).
    var lnb = lnbeta(ea, eb)
    var log_x_pl = min_of((ey.log() + ea.log() + lnb) / ea, T.constant(-1e-6))
    var x_pl = nonzero_or(log_x_pl.exp(), T.constant(1e-18))

    # Use A&S 26.5.22 when ea >= 1, eb >= 1, and ey >= 1e-4; else power-law.
    var use_as = (
        mask_ge(ea, one) * mask_ge(eb, one) * mask_ge(ey, T.constant(1e-4))
    )
    var x = select(use_as, x_as, min_of(x_pl, half))
    x = min_of(nonzero_or(x, T.constant(1e-18)), T.constant(1.0 - 1e-6))

    # 10 fixed damped Halley iterations on I_x(ea, eb) - ey = 0.
    # I'_x = exp((ea - 1)*ln(x) + (eb - 1)*ln(1 - x) - lnbeta(ea, eb)),
    # I''/I' = (ea - 1)/x - (eb - 1)/(1 - x).
    var ea_m1 = ea - one
    var eb_m1 = eb - one
    comptime for _ in range(10):
        var one_minus_x = nonzero_or(one - x, T.constant(1e-18))
        var f = beta_inc(ea, eb, x) - ey
        var pdf = nonzero_or(
            (ea_m1 * x.log() + eb_m1 * one_minus_x.log() - lnb).exp(),
            T.constant(1e-18),
        )
        var u = f / pdf
        var r = ea_m1 / x - eb_m1 / one_minus_x
        var halley_denom = one - half * u * r
        var use_halley = mask_ge(halley_denom, half)
        var safe_denom = select(use_halley, halley_denom, one)
        var delta = select(use_halley, u / safe_denom, u)
        # Keep x strictly inside [0.1*x, 1 - 0.1*(1 - x)] subset of (0, 1).
        var lo = T.constant(0.1) * x
        var hi = one - T.constant(0.1) * one_minus_x
        x = max_of(lo, min_of(hi, x - delta))

    var interior = select(swap, one - x, x)
    var result = select(is_zero, zero, interior)
    result = select(is_one, one, result)
    # Additive NaN injection outside valid domain.
    return result + zero / (one - is_nan_domain)
