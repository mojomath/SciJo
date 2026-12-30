# ===----------------------------------------------------------------------=== #
# SciJo: Struve and modified Struve functions for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Struve Functions (`scijo.special.struve`)
===========================================
The Struve function `H_v(x)` (`struve`) and modified Struve function `L_v(x)`
(`modstruve`) for arbitrary real order `v` and `x >= 0`.

Algorithms
----------
- For `x < 20`: 55-term convergent power series (DLMF 11.2.1 for `H_v`,
  DLMF 11.2.2 for `L_v`). Negative half-integer orders `v = -n - 1/2`
  (`n >= 1`, where `Gamma(v + 3/2)` has poles) use the exact identities
  `H_{-n-1/2}(x) = Y_{-n-1/2}(x)` and `L_{-n-1/2}(x) = I_{n+1/2}(x)`
  (DLMF 11.4.7-11.4.8).
- For `x >= 20`: 14-term asymptotic expansions (DLMF 11.6.1 for `H_v`,
  DLMF 11.6.2 for `L_v`) built on `bessel_yv` and `bessel_iv` from
  `scijo.special.bessel_v`.

References
----------
- DLMF (https://dlmf.nist.gov/), 11.2 (power series), 11.4.7-11.4.8
  (half-integer order identities), 11.6.1-11.6.2 (asymptotic expansions).
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import pi

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.special.bessel_v import (
    bessel_iv,
    bessel_yv,
)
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

comptime _TWO_OVER_PI: Float64 = 2.0 / pi
comptime _INV_SQRT_PI: Float64 = 0.56418958354775628695  # 1 / sqrt(pi)
comptime _LN_GAMMA_1_5: Float64 = -0.12078223763524522  # ln(sqrt(pi) / 2)
comptime _STRUVE_ASYM_THRESHOLD: Float64 = 20.0
comptime _STRUVE_SERIES_TERMS: Int = 55
comptime _STRUVE_ASYM_TERMS: Int = 14


def _is_nonpos_int[T: Numeric](u: T) -> T:
    """Returns `1` where `u` is a non-positive integer (`0, -1, -2, ...`),
    else `0`.
    """
    var zero = T.constant(0.0)
    var is_nonpos = mask_ge(zero, u)
    var is_int = mask_ge(zero, (u - u.floor()).abs())
    return is_nonpos * is_int


def _struve_series[sign: Float64, T: Numeric](v: T, x: T) -> T:
    """55-term convergent power series for `H_v(x)` (`sign = -1.0`,
    DLMF 11.2.1) or `L_v(x)` (`sign = +1.0`, DLMF 11.2.2). Caller must
    ensure `x > 0` and `v + 1.5` is not a non-positive integer.
    """
    var half_x = T.constant(0.5) * x
    var vp15 = v + T.constant(1.5)
    var term = (
        gammasgn(vp15)
        * (
            (v + T.one()) * half_x.log()
            - T.constant(_LN_GAMMA_1_5)
            - lngamma(vp15)
        ).exp()
    )
    var series_sum = term
    var z = T.constant(sign) * half_x * half_x

    comptime for k in range(1, _STRUVE_SERIES_TERMS):
        comptime k_plus_half = Float64(k) + 0.5
        var denom = T.constant(k_plus_half) * nonzero_or(
            v + T.constant(k_plus_half)
        )
        term = term * z / denom
        series_sum = series_sum + term

    return series_sum


def _struve_asym_sum[sign: Float64, T: Numeric](v: T, x: T) -> T:
    """14-term asymptotic series `(1/pi) * sum_{k=0}^{13} (sign)^k *
    Gamma(k + 1/2) / (Gamma(v + 1/2 - k) * (x/2)^{2k - v + 1})`
    (DLMF 11.6.1 with `sign = +1.0`, DLMF 11.6.2 with `sign = -1.0`).
    """
    var zero = T.constant(0.0)
    var one = T.one()
    var half_x = T.constant(0.5) * x
    var vp05 = v + T.constant(0.5)

    # At v = -0.5, -1.5, ..., 1 / Gamma(v + 0.5 - k) == 0 for all k >= 0.
    var is_pole = _is_nonpos_int(vp05)
    var vp05_safe = select(is_pole, one, vp05)

    var term0 = (
        gammasgn(vp05_safe)
        * T.constant(_INV_SQRT_PI)
        * ((v - one) * half_x.log() - lngamma(vp05_safe)).exp()
    )
    var term = select(is_pole, zero, term0)
    var series_sum = term
    var inv_z = T.constant(sign) / (half_x * half_x)

    comptime for k in range(1, _STRUVE_ASYM_TERMS):
        comptime k_minus_half = Float64(k) - 0.5
        comptime half_minus_k = 0.5 - Float64(k)
        var factor = T.constant(k_minus_half) * (v + T.constant(half_minus_k))
        term = term * factor * inv_z
        series_sum = series_sum + term

    return series_sum


def struve[T: Numeric](v: T, x: T) -> T:
    """The Struve function of arbitrary real order `v`, `H_v(x)`.

    Defined for real `v` and `x >= 0`. Uses the 55-term convergent power
    series (DLMF 11.2.1) for `x < 20` and the 14-term asymptotic expansion
    `Y_v(x) + (1/pi) * sum` (DLMF 11.6.1) for `x >= 20`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        v: Real order of the Struve function.
        x: Evaluation point (`x >= 0`; returns `NaN` for `x < 0`).

    Returns:
        `H_v(x)`.

    Examples:
        ```mojo
        from scijo.special import struve

        var y = struve(Float64(1.0), Float64(2.0))
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()

    var is_zero_x = mask_ge(zero, x.abs())  # 1 if x == 0
    var is_neg_x = mask_ge(zero, x) * (one - is_zero_x)  # 1 if x < 0
    var x_pos = select(is_zero_x + is_neg_x, one, x)

    # Guard negative half-integer orders v = -1.5, -2.5, ... where Gamma(v+1.5)
    # has a pole; DLMF 11.4.7 gives H_{-n-1/2}(x) = Y_{-n-1/2}(x) exactly.
    var is_vp15_pole = _is_nonpos_int(v + T.constant(1.5))
    var use_asym = mask_ge(x_pos, T.constant(_STRUVE_ASYM_THRESHOLD))
    var skip_series = mask_ge(use_asym + is_vp15_pole, one)

    var v_series = select(skip_series, zero, v)
    var x_series = select(skip_series, one, x_pos)
    var x_asym = select(use_asym, x_pos, T.constant(_STRUVE_ASYM_THRESHOLD))

    var series_val = _struve_series[-1.0](v_series, x_series)
    var asym_val = bessel_yv(v, x_asym) + _struve_asym_sum[1.0](v, x_asym)
    var pole_val = bessel_yv(v, x_pos)

    var small_val = select(is_vp15_pole, pole_val, series_val)
    var main_val = select(use_asym, asym_val, small_val)

    # Exact values at x = 0: H_{-1}(0) = 2/pi, H_v(0) = 0 for v > -1.
    var is_v_neg1 = mask_ge(zero, (v + one).abs())
    var val_at_zero = select(is_v_neg1, T.constant(_TWO_OVER_PI), zero)

    var result = select(is_zero_x, val_at_zero, main_val)
    return result + zero / (one - is_neg_x)


def modstruve[T: Numeric](v: T, x: T) -> T:
    """The modified Struve function of arbitrary real order `v`, `L_v(x)`.

    Defined for real `v` and `x >= 0`. Uses the all-positive 55-term
    convergent power series (DLMF 11.2.2) for `x < 20` and the 14-term
    asymptotic expansion `I_v(x) - (1/pi) * sum` (DLMF 11.6.2) for `x >= 20`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        v: Real order of the modified Struve function.
        x: Evaluation point (`x >= 0`; returns `NaN` for `x < 0`).

    Returns:
        `L_v(x)`.

    Examples:
        ```mojo
        from scijo.special import modstruve

        var y = modstruve(Float64(1.0), Float64(2.0))
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()

    var is_zero_x = mask_ge(zero, x.abs())  # 1 if x == 0
    var is_neg_x = mask_ge(zero, x) * (one - is_zero_x)  # 1 if x < 0
    var x_pos = select(is_zero_x + is_neg_x, one, x)

    # Guard negative half-integer orders v = -1.5, -2.5, ... where Gamma(v+1.5)
    # has a pole; DLMF 11.4.8 gives L_{-n-1/2}(x) = I_{n+1/2}(x) exactly.
    var is_vp15_pole = _is_nonpos_int(v + T.constant(1.5))
    var use_asym = mask_ge(x_pos, T.constant(_STRUVE_ASYM_THRESHOLD))
    var skip_series = mask_ge(use_asym + is_vp15_pole, one)

    var v_series = select(skip_series, zero, v)
    var x_series = select(skip_series, one, x_pos)
    var x_asym = select(use_asym, x_pos, T.constant(_STRUVE_ASYM_THRESHOLD))

    var series_val = _struve_series[1.0](v_series, x_series)
    var asym_val = bessel_iv(v, x_asym) - _struve_asym_sum[-1.0](v, x_asym)
    var pole_val = bessel_iv(-v, x_pos)

    var small_val = select(is_vp15_pole, pole_val, series_val)
    var main_val = select(use_asym, asym_val, small_val)

    # Exact values at x = 0: L_{-1}(0) = 2/pi, L_v(0) = 0 for v > -1.
    var is_v_neg1 = mask_ge(zero, (v + one).abs())
    var val_at_zero = select(is_v_neg1, T.constant(_TWO_OVER_PI), zero)

    var result = select(is_zero_x, val_at_zero, main_val)
    return result + zero / (one - is_neg_x)
