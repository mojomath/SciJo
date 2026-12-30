# ===----------------------------------------------------------------------=== #
# SciJo: Confluent and Gauss hypergeometric functions for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Hypergeometric Functions (`scijo.special.hypergeom`)
======================================================
Kummer's confluent hypergeometric function `M(a, b, x) = 1F1(a; b; x)`
(`hyp1f1`) and Gauss's hypergeometric function `2F1(a, b; c; x)` (`hyp2f1`)
for real arguments, generic over `scijo.types.Numeric` (`Float64`, `Float32`,
`SIMD`, `Dual`) and implemented branchlessly with zero heap allocations.

Algorithms
----------
- `hyp1f1(a, b, x)`: applies Kummer's transformation
  `M(a, b, x) = exp(x) * M(b - a, b, -x)` (DLMF 13.2.39) for `x < 0` to
  eliminate alternating-series cancellation; evaluates the 120-term convergent
  power series (DLMF 13.2.2) for `|x| < 35` (or whenever the effective first
  parameter is a non-positive integer, where the series is an exact
  polynomial), and the 14-term asymptotic expansion (DLMF 13.7.2) for
  `|x| >= 35`.
- `hyp2f1(a, b, c, x)` for `x < 1`: maps `x < -0.5` into `(1/3, 1)` via
  Pfaff's linear transformation `(1 - x)^{-a} * 2F1(a, c - b; c; x / (x - 1))`
  (DLMF 15.8.1); evaluates `|z| <= 0.5` by an 80-term direct power series
  (DLMF 15.2.1), and `0.5 < z < 1` by the `1 - z` linear transformation
  (DLMF 15.8.4) with 4-point Richardson extrapolation in `c` when `c - a - b`
  is within `2e-2` of an integer.

References
----------
- DLMF (https://dlmf.nist.gov/), 13.2 (Kummer's function and Kummer's
  transformation 13.2.39), 13.7.2 (large-argument asymptotics of 1F1),
  15.2 (Gauss hypergeometric series), 15.8.1 (Pfaff transformation),
  15.8.4 (1 - z connection formula).
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.special.gamma import (
    gammasgn,
    lngamma,
)
from scijo.types import (
    Numeric,
    mask_ge,
    nonzero_or,
    select,
)

comptime _HYP1F1_SERIES_TERMS: Int = 120
comptime _HYP1F1_ASYM_TERMS: Int = 14
comptime _HYP1F1_ASYM_THRESHOLD: Float64 = 35.0
comptime _HYP2F1_SERIES_TERMS: Int = 80
comptime _HYP2F1_NEAR_INT_TOL: Float64 = 2.0e-2
comptime _HYP2F1_RICHARDSON_H: Float64 = 5.0e-4


def _is_nonpos_int[T: Numeric](u: T) -> T:
    """Returns `1` where `u` is a non-positive integer (`0, -1, -2, ...`),
    else `0`.
    """
    var zero = T.constant(0.0)
    var is_nonpos = mask_ge(zero, u)
    var is_int = mask_ge(zero, (u - u.floor()).abs())
    return is_nonpos * is_int


# ===----------------------------------------------------------------------=== #
# Confluent hypergeometric function 1F1(a; b; x)
# ===----------------------------------------------------------------------=== #


def _hyp1f1_series[T: Numeric](a: T, b: T, x: T) -> T:
    """120-term convergent power series `sum_{k=0}^{120} (a)_k / ((b)_k * k!) * x^k`
    (DLMF 13.2.2). Caller must ensure `b` is not a non-positive integer.
    """
    var term = T.one()
    var series_sum = term
    comptime for k in range(1, _HYP1F1_SERIES_TERMS + 1):
        comptime km1 = Float64(k - 1)
        comptime inv_k = 1.0 / Float64(k)
        var num = (a + T.constant(km1)) * x
        var den = nonzero_or(b + T.constant(km1))
        term = term * (num / den) * T.constant(inv_k)
        series_sum = series_sum + term
    return series_sum


def hyp1f1[T: Numeric](a: T, b: T, x: T) -> T:
    """Kummer's confluent hypergeometric function, `M(a, b, x) = 1F1(a; b; x)`.

    Uses Kummer's transformation `M(a, b, x) = exp(x) * M(b - a, b, -x)`
    (DLMF 13.2.39) for `x < 0` to avoid alternating-series cancellation, the
    120-term convergent power series (DLMF 13.2.2) for `|x| < 35`, and the
    14-term asymptotic expansion (DLMF 13.7.2) for `|x| >= 35` (when the
    effective first parameter is not a non-positive integer).

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        a: Upper (numerator) parameter.
        b: Lower (denominator) parameter. Returns `NaN` when `b` is a
            non-positive integer (`0, -1, -2, ...`).
        x: Real evaluation point.

    Returns:
        `1F1(a; b; x)`.

    Examples:
        ```mojo
        from scijo.special import hyp1f1

        var y = hyp1f1(Float64(1.0), Float64(2.0), Float64(1.0))  # e - 1
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()

    var is_b_pole = _is_nonpos_int(b)
    var b_safe = select(is_b_pole, one, b)

    # Kummer's transformation for x < 0: M(a, b, x) = exp(x) * M(b - a, b, -x).
    var is_zero_x = mask_ge(zero, x.abs())
    var is_neg_x = mask_ge(zero, x) * (one - is_zero_x)
    var a_eff = select(is_neg_x, b_safe - a, a)
    var x_pos = select(is_neg_x, -x, x)

    # Use asymptotic expansion for large |x| >= 35 unless a_eff is a non-positive
    # integer (in which case 1F1 terminates as an exact polynomial).
    var is_a_poly = _is_nonpos_int(a_eff)
    var use_asym = mask_ge(x_pos, T.constant(_HYP1F1_ASYM_THRESHOLD)) * (
        one - is_a_poly
    )

    # Series branch (guarded when asymptotic branch is active).
    var x_series = select(use_asym, one, x_pos)
    var x_neg_guarded = select(is_neg_x * (one - use_asym), x, zero)
    var series_val = x_neg_guarded.exp() * _hyp1f1_series(
        a_eff, b_safe, x_series
    )

    # Asymptotic branch (DLMF 13.7.2):
    # M(a_eff, b, x_pos) ~ (Gamma(b)/Gamma(a_eff)) * exp(x_pos) * x_pos^(a_eff - b)
    #                      * sum_{k=0}^{13} ((b - a_eff)_k * (1 - a_eff)_k / k!) * x_pos^(-k).
    # For x < 0, the Kummer factor exp(x) cancels exp(x_pos) = exp(-x) identically.
    var x_asym = select(use_asym, x_pos, T.constant(40.0))
    var a_asym = select(use_asym, a_eff, one)
    var inv_x = one / x_asym
    var asym_term = one
    var asym_sum = one
    comptime for k in range(1, _HYP1F1_ASYM_TERMS + 1):
        comptime km1 = Float64(k - 1)
        comptime inv_k = 1.0 / Float64(k)
        var f1 = b_safe - a_asym + T.constant(km1)
        var f2 = one - a_asym + T.constant(km1)
        asym_term = asym_term * f1 * f2 * inv_x * T.constant(inv_k)
        asym_sum = asym_sum + asym_term

    var exp_arg = select(is_neg_x, zero, x_asym)
    var asym_pref = (
        gammasgn(b_safe)
        * gammasgn(a_asym)
        * (
            lngamma(b_safe)
            - lngamma(a_asym)
            + exp_arg
            + (a_asym - b_safe) * x_asym.log()
        ).exp()
    )
    var asym_val = asym_pref * asym_sum

    var result = select(use_asym, asym_val, series_val)
    return result + zero / (one - is_b_pole)


# ===----------------------------------------------------------------------=== #
# Gauss hypergeometric function 2F1(a, b; c; x)
# ===----------------------------------------------------------------------=== #


def _hyp2f1_series[T: Numeric](a: T, b: T, c: T, z: T) -> T:
    """80-term direct power series `sum_{k=0}^{80} ((a)_k (b)_k / ((c)_k k!)) * z^k`
    (DLMF 15.2.1) for `|z| <= 0.5`.
    """
    var term = T.one()
    var series_sum = term
    comptime for k in range(1, _HYP2F1_SERIES_TERMS + 1):
        comptime km1 = Float64(k - 1)
        comptime inv_k = 1.0 / Float64(k)
        var num = (a + T.constant(km1)) * (b + T.constant(km1)) * z
        var den = nonzero_or(c + T.constant(km1))
        term = term * (num / den) * T.constant(inv_k)
        series_sum = series_sum + term
    return series_sum


def _gamma_ratio_2_2[T: Numeric](n1: T, n2: T, d1: T, d2: T) -> T:
    """Evaluates `Gamma(n1)*Gamma(n2) / (Gamma(d1)*Gamma(d2))` cleanly,
    returning `0` when either denominator argument is a non-positive integer.
    """
    var zero = T.constant(0.0)
    var one = T.one()

    var is_d1_pole = _is_nonpos_int(d1)
    var is_d2_pole = _is_nonpos_int(d2)
    var is_d_pole = mask_ge(is_d1_pole + is_d2_pole, one)

    var d1_safe = select(is_d1_pole, one, d1)
    var d2_safe = select(is_d2_pole, one, d2)

    var sgn = (
        gammasgn(n1) * gammasgn(n2) * gammasgn(d1_safe) * gammasgn(d2_safe)
    )
    var log_mag = (
        lngamma(n1) + lngamma(n2) - lngamma(d1_safe) - lngamma(d2_safe)
    )
    return select(is_d_pole, zero, sgn * log_mag.exp())


def _hyp2f1_near_one_raw[T: Numeric](a: T, b: T, c: T, z: T) -> T:
    """DLMF 15.8.4 `1 - z` linear transformation for `0.5 < z < 1`, assuming
    `s = c - a - b` is not an integer.
    """
    var one = T.one()
    var s = c - a - b
    var u = one - z  # in (0, 0.5)

    var c1 = _gamma_ratio_2_2(c, s, c - a, c - b)
    var c2 = _gamma_ratio_2_2(c, -s, a, b)

    var term1 = c1 * _hyp2f1_series(a, b, one - s, u)
    var term2 = (
        c2 * (s * u.log()).exp() * _hyp2f1_series(c - a, c - b, one + s, u)
    )
    return term1 + term2


def _hyp2f1_near_one[T: Numeric](a: T, b: T, c: T, z: T) -> T:
    """Evaluates `2F1(a, b; c; z)` for `0.5 < z < 1` via DLMF 15.8.4, using
    4-point Richardson extrapolation in `c` when `c - a - b` is within `2e-2`
    of an integer to avoid opposing-pole cancellation.
    """
    var half = T.constant(0.5)
    var s = c - a - b
    var dist_to_int = (s - (s + half).floor()).abs()
    var is_near_int = mask_ge(T.constant(_HYP2F1_NEAR_INT_TOL), dist_to_int)

    # Guard direct branch so inactive near-integer lanes never hit Gamma(-n).
    var c_direct = select(is_near_int, c + T.constant(0.25), c)
    var direct_val = _hyp2f1_near_one_raw(a, b, c_direct, z)

    # 4-point Richardson extrapolation in c (shifts s = c - a - b by +-h, +-2h).
    var h = T.constant(_HYP2F1_RICHARDSON_H)
    var two_h = T.constant(2.0 * _HYP2F1_RICHARDSON_H)
    var y_h = half * (
        _hyp2f1_near_one_raw(a, b, c + h, z)
        + _hyp2f1_near_one_raw(a, b, c - h, z)
    )
    var y_2h = half * (
        _hyp2f1_near_one_raw(a, b, c + two_h, z)
        + _hyp2f1_near_one_raw(a, b, c - two_h, z)
    )
    var rich_val = (T.constant(4.0) * y_h - y_2h) * T.constant(1.0 / 3.0)

    return select(is_near_int, rich_val, direct_val)


def hyp2f1[T: Numeric](a: T, b: T, c: T, x: T) -> T:
    """Gauss's hypergeometric function, `2F1(a, b; c; x)`, for real `x < 1`.

    Uses Pfaff's linear transformation (DLMF 15.8.1) for `x < -0.5` to map
    into `(1/3, 1)`, the 80-term direct power series (DLMF 15.2.1) for
    `|z| <= 0.5`, and the `1 - z` transformation (DLMF 15.8.4) with 4-point
    Richardson extrapolation near integer `c - a - b` for `0.5 < z < 1`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        a: First upper parameter.
        b: Second upper parameter.
        c: Lower parameter. Returns `NaN` when `c` is a non-positive integer
            (`0, -1, -2, ...`).
        x: Real evaluation point (`x < 1`; returns `NaN` for `x >= 1`).

    Returns:
        `2F1(a, b; c; x)`.

    Examples:
        ```mojo
        from scijo.special import hyp2f1

        var y = hyp2f1(
            Float64(0.5), Float64(0.5), Float64(1.0), Float64(0.5)
        )
        ```
    """
    var zero = T.constant(0.0)
    var half = T.constant(0.5)
    var one = T.one()

    var is_invalid_x = mask_ge(x, one)  # 1 if x >= 1
    var is_c_pole = _is_nonpos_int(c)  # 1 if c in {0, -1, -2, ...}
    var is_invalid = mask_ge(is_invalid_x + is_c_pole, one)

    var x_safe = select(is_invalid, zero, x)
    var c_safe = select(is_c_pole, one, c)

    # Fold x < -0.5 into w = x / (x - 1) in (1/3, 1) via Pfaff (DLMF 15.8.1):
    # 2F1(a, b; c; x) = (1 - x)^(-a) * 2F1(a, c - b; c; x / (x - 1)).
    var is_lt_neg_half = mask_ge(T.constant(-0.5), x_safe) * (
        one - mask_ge(zero, (x_safe + half).abs())
    )
    var one_minus_x = one - x_safe
    var w = x_safe / (-one_minus_x)
    var pfaff_scale = (-a * one_minus_x.log()).exp()

    var b_eff = select(is_lt_neg_half, c_safe - b, b)
    var z_eff = select(is_lt_neg_half, w, x_safe)
    var scale = select(is_lt_neg_half, pfaff_scale, one)

    # Split z_eff in [-0.5, 1) into |z| <= 0.5 (direct series) and
    # 0.5 < z < 1 (1 - z transformation).
    var use_near_one = mask_ge(z_eff, half) * (
        one - mask_ge(zero, (z_eff - half).abs())
    )
    var z_series = select(use_near_one, zero, z_eff)
    var z_near_one = select(use_near_one, z_eff, T.constant(0.75))

    var series_val = _hyp2f1_series(a, b_eff, c_safe, z_series)
    var near_one_val = _hyp2f1_near_one(a, b_eff, c_safe, z_near_one)

    var result = scale * select(use_near_one, near_one_val, series_val)
    return result + zero / (one - is_invalid)
