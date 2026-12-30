# ===----------------------------------------------------------------------=== #
# SciJo: Real-order Bessel functions for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Real-Order Bessel Functions (`scijo.special.bessel_v`)
========================================================
Arbitrary real-order Bessel functions of the first kind (`bessel_jv`), second
kind (`bessel_yv`), modified first kind (`bessel_iv`, `bessel_ive`), and
modified second kind (`bessel_kv`, `bessel_kve`), all generic over
`scijo.types.Numeric` (`Float64`, `Float32`, `SIMD`, `Dual`) and implemented
branchlessly with zero heap allocations.

Algorithms
----------
- `J_v(x)` and `I_v(x)` (`I_ve(v, x)`): convergent power series (DLMF 10.2.2,
  10.25.2) with 60 terms for small/moderate `x`, handling negative integer
  orders via `J_{-n}(x) = (-1)^n J_n(x)` and `I_{-n}(x) = I_n(x)`; 14-term
  Hankel asymptotic expansions (DLMF 10.17.3, 10.40.1) for large `x >= 15`
  with `x >= 1.5*|v| + 8`.
- `Y_v(x)`: 14-term Hankel asymptotic expansion (DLMF 10.17.4) for large `x`
  (uniform across integer and non-integer `v`); for smaller `x`, the exact
  reflection identity `Y_v(x) = (J_v(x)*cos(v*pi) - J_{-v}(x)) / sin(v*pi)`
  (DLMF 10.2.3) with range-reduced `sin(v*pi)`/`cos(v*pi)` (so half-integers
  have exact zero cosine) and 4-point Richardson extrapolation in `v` when
  `|v - round(v)| <= 1e-2` to avoid `0/0` cancellation near integers.
- `K_v(x)` and `K_ve(v, x)`: symmetry `K_{-v}(x) = K_v(x)`, 14-term Hankel
  asymptotic expansion (DLMF 10.40.2) for large `x >= 16` with
  `x >= 1.5*|v| + 8`, and for smaller `x` or large `|v|`, adaptive-support
  trapezoidal quadrature of the all-positive integral representation
  `exp(x)*K_v(x) = (1/2) * int_{-inf}^{inf} exp(-2*x*sinh^2(t/2) + |v|*t) dt`
  (DLMF 10.32.9), which has zero cancellation and smooth `Dual` derivatives.

References
----------
- DLMF (https://dlmf.nist.gov/), 10.2 (definitions & power series),
  10.17 (Hankel asymptotics for J, Y), 10.25 (modified power series),
  10.32.9 (integral representation of K_v), 10.40 (Hankel asymptotics for I, K).
- Temme, N. M. (1975). "On the numerical evaluation of the modified Bessel
  function of the third kind." *J. Comput. Phys.* 19(3), 324-337.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import pi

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
    max_of,
    nonzero_or,
    select,
)

comptime _TWO_OVER_PI: Float64 = 2.0 / pi
comptime _TWO_PI: Float64 = 2.0 * pi
comptime _HALF_PI: Float64 = 0.5 * pi
comptime _SERIES_TERMS: Int = 60
comptime _HANKEL_TERMS: Int = 14
comptime _KVE_QUAD_STEPS: Int = 80
comptime _KVE_TAIL_EXP: Float64 = 21.0  # exp(-2*21) = exp(-42) ~ 5.8e-19
comptime _YV_NEAR_INT_TOL: Float64 = 1.0e-2
comptime _YV_RICHARDSON_H: Float64 = 1.0e-3


# ===----------------------------------------------------------------------=== #
# Internal helpers
# ===----------------------------------------------------------------------=== #


def _sinpi_cospi[T: Numeric](v: T) -> Tuple[T, T]:
    """Range-reduced `(sin(v*pi), cos(v*pi))` with exact zeros at integers
    (`sin`) and half-integers (`cos`).
    """
    var zero = T.constant(0.0)
    var half = T.constant(0.5)
    var one = T.one()
    var two = T.constant(2.0)

    var nearest = (v + half).floor()
    var rem = v - nearest  # in [-0.5, 0.5]
    var half_nearest = nearest * half
    var is_even = mask_ge(zero, (half_nearest - half_nearest.floor()).abs())
    var parity = two * is_even - one

    var sin_vpi = parity * (rem * T.constant(pi)).sin()
    # Express cos(rem*pi) as sin((0.5 - |rem|)*pi) so |rem| == 0.5 gives exact 0.
    var cos_vpi = parity * ((half - rem.abs()) * T.constant(pi)).sin()
    return (sin_vpi^, cos_vpi^)


def _bessel_jy_hankel[T: Numeric](v: T, x: T) -> Tuple[T, T]:
    """14-term Hankel asymptotic expansion for `(J_v(x), Y_v(x))`
    (DLMF 10.17.3-10.17.4). Valid for large `x` with `x > |v|`.
    """
    var mu = T.constant(4.0) * v * v
    var inv_8x = T.one() / (T.constant(8.0) * x)
    var term = T.one()
    var even_sum = term
    var odd_sum = T.constant(0.0)

    comptime for k in range(1, _HANKEL_TERMS + 1):
        comptime odd_sq = Float64((2 * k - 1) * (2 * k - 1))
        comptime inv_k = 1.0 / Float64(k)
        term = term * (mu - T.constant(odd_sq)) * (T.constant(inv_k) * inv_8x)
        comptime if k % 2 == 0:
            comptime if (k // 2) % 2 == 0:
                even_sum = even_sum + term
            else:
                even_sum = even_sum - term
        else:
            comptime if ((k - 1) // 2) % 2 == 0:
                odd_sum = odd_sum + term
            else:
                odd_sum = odd_sum - term

    var phase = x - (T.constant(0.5) * v + T.constant(0.25)) * T.constant(pi)
    var norm = (T.constant(_TWO_OVER_PI) / x).sqrt()
    var c = phase.cos()
    var s = phase.sin()
    var jv = norm * (even_sum * c - odd_sum * s)
    var yv = norm * (even_sum * s + odd_sum * c)
    return (jv^, yv^)


def _bessel_ji_series[sign: Float64, T: Numeric](v: T, x: T) -> T:
    """60-term convergent power series for `J_v(x)` (`sign = -1.0`, DLMF 10.2.2)
    or `I_v(x)` (`sign = +1.0`, DLMF 10.25.2). Caller must ensure `x > 0` and
    `v` is not a negative integer.
    """
    var half_x = T.constant(0.5) * x
    var vp1 = v + T.one()
    var prefactor = gammasgn(vp1) * (v * half_x.log() - lngamma(vp1)).exp()

    var z = T.constant(sign) * half_x * half_x
    var term = T.one()
    var series_sum = term
    comptime for k in range(1, _SERIES_TERMS + 1):
        comptime kf = Float64(k)
        var denom = T.constant(kf) * nonzero_or(v + T.constant(kf))
        term = term * z / denom
        series_sum = series_sum + term

    return prefactor * series_sum


def _bessel_ie_hankel[T: Numeric](v: T, x: T) -> T:
    """14-term Hankel asymptotic expansion for `exp(-x) * I_v(x)`
    (DLMF 10.40.1).
    """
    var mu = T.constant(4.0) * v * v
    var inv_8x = T.one() / (T.constant(8.0) * x)
    var term = T.one()
    var series_sum = term

    comptime for k in range(1, _HANKEL_TERMS + 1):
        comptime odd_sq = Float64((2 * k - 1) * (2 * k - 1))
        comptime inv_k = 1.0 / Float64(k)
        term = term * (mu - T.constant(odd_sq)) * (T.constant(inv_k) * inv_8x)
        comptime if k % 2 == 0:
            series_sum = series_sum + term
        else:
            series_sum = series_sum - term

    return series_sum / (T.constant(_TWO_PI) * x).sqrt()


def _bessel_ke_hankel[T: Numeric](v: T, x: T) -> T:
    """14-term Hankel asymptotic expansion for `exp(x) * K_v(x)`
    (DLMF 10.40.2).
    """
    var mu = T.constant(4.0) * v * v
    var inv_8x = T.one() / (T.constant(8.0) * x)
    var term = T.one()
    var series_sum = term

    comptime for k in range(1, _HANKEL_TERMS + 1):
        comptime odd_sq = Float64((2 * k - 1) * (2 * k - 1))
        comptime inv_k = 1.0 / Float64(k)
        term = term * (mu - T.constant(odd_sq)) * (T.constant(inv_k) * inv_8x)
        series_sum = series_sum + term

    return (T.constant(_HALF_PI) / x).sqrt() * series_sum


def _bessel_kve_quad[T: Numeric](av: T, x: T) -> T:
    """Adaptive-support trapezoidal quadrature of the all-positive integral
    `exp(x)*K_v(x) = 0.5 * int_{-inf}^{inf} exp(-2*x*sinh^2(t/2) + |v|*t) dt`
    (DLMF 10.32.9). Caller must ensure `av >= 0` and `x > 0`.
    """
    var half = T.constant(0.5)
    var one = T.one()
    var two = T.constant(2.0)

    # Peak location t0 = asinh(av / x) and peak curvature scale w = sqrt(x^2 + av^2).
    var ratio = av / x
    var t0 = (ratio + (ratio * ratio + one).sqrt()).log()
    var w = (x * x + av * av).sqrt()

    # Right tail bound where exponent drops by >= 42 below peak:
    # delta_r = 2 * asinh(sqrt(21 / w)).
    var q_r = (T.constant(_KVE_TAIL_EXP) / w).sqrt()
    var t_right = t0 + two * (q_r + (q_r * q_r + one).sqrt()).log()

    # Left tail bound: either where 2*x*sinh^2(t/2) reaches 42 (t < 0)
    # or where av*(t0 - t) reaches 42.
    var q_0 = (T.constant(_KVE_TAIL_EXP) / x).sqrt()
    var neg_bound = -two * (q_0 + (q_0 * q_0 + one).sqrt()).log()
    var left_from_peak = t0 - T.constant(2.0 * _KVE_TAIL_EXP) / max_of(
        av, T.constant(1.0e-12)
    )
    var t_left = max_of(neg_bound, left_from_peak)

    var step = (t_right - t_left) * T.constant(1.0 / Float64(_KVE_QUAD_STEPS))
    var acc = T.constant(0.0)

    comptime for k in range(_KVE_QUAD_STEPS + 1):
        comptime kf = Float64(k)
        var t = t_left + T.constant(kf) * step
        var exp_half_t = (half * t).exp()
        var sh_half = half * (exp_half_t - one / exp_half_t)
        var integrand = (-two * x * sh_half * sh_half + av * t).exp()
        comptime if k == 0 or k == _KVE_QUAD_STEPS:
            acc = acc + half * integrand
        else:
            acc = acc + integrand

    return half * step * acc


# ===----------------------------------------------------------------------=== #
# Public API: J_v, Y_v
# ===----------------------------------------------------------------------=== #


def bessel_jv[T: Numeric](v: T, x: T) -> T:
    """Bessel function of the first kind of arbitrary real order `v`, `J_v(x)`.

    Defined for real `v` and `x >= 0`. Uses the convergent power series
    (DLMF 10.2.2) for small/moderate `x` (with `J_{-n}(x) = (-1)^n J_n(x)` at
    negative integer orders) and the 14-term Hankel asymptotic expansion
    (DLMF 10.17.3) for large `x`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        v: Real order of the Bessel function.
        x: Evaluation point (`x >= 0`; returns `NaN` for `x < 0`).

    Returns:
        `J_v(x)`.

    Examples:
        ```mojo
        from scijo.special import bessel_jv

        var y = bessel_jv(Float64(2.5), Float64(3.0))
        ```
    """
    var zero = T.constant(0.0)
    var half = T.constant(0.5)
    var one = T.one()
    var two = T.constant(2.0)

    var is_zero_x = mask_ge(zero, x.abs())  # 1 if x == 0
    var is_neg_x = mask_ge(zero, x) * (one - is_zero_x)  # 1 if x < 0

    # Fold negative integer orders v = -n to +n using J_{-n}(x) = (-1)^n J_n(x).
    var is_neg_v = mask_ge(zero, v) * (one - mask_ge(zero, v.abs()))
    var is_int_v = mask_ge(zero, (v - v.floor()).abs())
    var is_neg_int_v = is_neg_v * is_int_v
    var v_eff = select(is_neg_int_v, -v, v)

    var half_v = v_eff * half
    var is_even_v = mask_ge(zero, (half_v - half_v.floor()).abs())
    var neg_int_sign = select(is_neg_int_v, two * is_even_v - one, one)

    # Guard x > 0 for log/division in series and Hankel branches.
    var x_pos = select(is_zero_x + is_neg_x, one, x)
    var use_hankel = mask_ge(x_pos, T.constant(15.0)) * mask_ge(
        x_pos, T.constant(1.5) * v_eff.abs() + T.constant(8.0)
    )
    var x_series = select(use_hankel, one, x_pos)
    var x_hankel = select(use_hankel, x_pos, T.constant(20.0))

    var series_val = _bessel_ji_series[-1.0](v_eff, x_series)
    var hankel_j: T
    var hankel_y_unused: T
    hankel_j, hankel_y_unused = _bessel_jy_hankel(v_eff, x_hankel)
    _ = hankel_y_unused
    var main_val = neg_int_sign * select(use_hankel, hankel_j, series_val)

    # Exact values at x = 0: J_0(0) = 1, J_v(0) = 0 for v > 0 or neg integer,
    # and NaN for negative non-integer v (singular at x = 0).
    var is_v_zero = mask_ge(zero, v_eff.abs())
    var is_v_neg_nonint = mask_ge(zero, v_eff) * (one - is_v_zero)
    var val_at_zero = select(is_v_zero, one, zero) + zero / (
        one - is_zero_x * is_v_neg_nonint
    )

    var result = select(is_zero_x, val_at_zero, main_val)
    return result + zero / (one - is_neg_x)


def _bessel_yv_reflection[T: Numeric](v: T, x: T) -> T:
    """Reflection formula `Y_v(x) = (J_v(x)*cos(v*pi) - J_{-v}(x)) / sin(v*pi)`
    (DLMF 10.2.3) for non-integer `v` and `x > 0`.
    """
    var sin_vpi: T
    var cos_vpi: T
    sin_vpi, cos_vpi = _sinpi_cospi(v)
    return (bessel_jv(v, x) * cos_vpi - bessel_jv(-v, x)) / nonzero_or(sin_vpi)


def bessel_yv[T: Numeric](v: T, x: T) -> T:
    """Bessel function of the second kind of arbitrary real order `v`, `Y_v(x)`.

    Defined for real `v` and `x > 0`. Uses the 14-term Hankel asymptotic
    expansion (DLMF 10.17.4) for large `x`, and the reflection formula
    (DLMF 10.2.3) with 4-point Richardson extrapolation near integer orders
    for smaller `x`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        v: Real order of the Bessel function.
        x: Evaluation point (`x > 0`; returns `NaN` for `x <= 0`).

    Returns:
        `Y_v(x)`.

    Examples:
        ```mojo
        from scijo.special import bessel_yv

        var y = bessel_yv(Float64(1.5), Float64(3.0))
        ```
    """
    var zero = T.constant(0.0)
    var half = T.constant(0.5)
    var one = T.one()

    var is_nonpos_x = mask_ge(zero, x)  # 1 if x <= 0
    var x_pos = select(is_nonpos_x, one, x)

    var use_hankel = mask_ge(x_pos, T.constant(15.0)) * mask_ge(
        x_pos, T.constant(1.5) * v.abs() + T.constant(8.0)
    )
    var x_series = select(use_hankel, one, x_pos)
    var x_hankel = select(use_hankel, x_pos, T.constant(20.0))

    # Detect proximity to an integer order where sin(v*pi) -> 0.
    var dist_to_int = (v - (v + half).floor()).abs()
    var is_near_int = mask_ge(T.constant(_YV_NEAR_INT_TOL), dist_to_int)

    # Direct reflection branch (guarded to v = 0.5 when near an integer).
    var v_direct = select(is_near_int, half, v)
    var y_direct = _bessel_yv_reflection(v_direct, x_series)

    # 4-point Richardson extrapolation in v for orders within 1e-2 of an integer:
    # Y(v) = (4 * (Y(v+h) + Y(v-h))/2 - (Y(v+2h) + Y(v-2h))/2) / 3 + O(h^4).
    var h = T.constant(_YV_RICHARDSON_H)
    var two_h = T.constant(2.0 * _YV_RICHARDSON_H)
    var y_h = half * (
        _bessel_yv_reflection(v + h, x_series)
        + _bessel_yv_reflection(v - h, x_series)
    )
    var y_2h = half * (
        _bessel_yv_reflection(v + two_h, x_series)
        + _bessel_yv_reflection(v - two_h, x_series)
    )
    var y_rich = (T.constant(4.0) * y_h - y_2h) * T.constant(1.0 / 3.0)

    var series_val = select(is_near_int, y_rich, y_direct)

    var hankel_j_unused: T
    var hankel_y: T
    hankel_j_unused, hankel_y = _bessel_jy_hankel(v, x_hankel)
    _ = hankel_j_unused

    var result = select(use_hankel, hankel_y, series_val)
    return result + zero / (one - is_nonpos_x)


# ===----------------------------------------------------------------------=== #
# Public API: I_v, I_ve
# ===----------------------------------------------------------------------=== #


def _bessel_iv_impl[scaled: Bool, T: Numeric](v: T, x: T) -> T:
    """Shared implementation of `bessel_iv` (`scaled = False`) and
    `bessel_ive` (`scaled = True`, multiplying by `exp(-x)`).
    """
    var zero = T.constant(0.0)
    var one = T.one()

    var is_zero_x = mask_ge(zero, x.abs())  # 1 if x == 0
    var is_neg_x = mask_ge(zero, x) * (one - is_zero_x)  # 1 if x < 0

    # Fold negative integer orders v = -n to +n using I_{-n}(x) = I_n(x).
    var is_neg_v = mask_ge(zero, v) * (one - mask_ge(zero, v.abs()))
    var is_int_v = mask_ge(zero, (v - v.floor()).abs())
    var is_neg_int_v = is_neg_v * is_int_v
    var v_eff = select(is_neg_int_v, -v, v)

    var x_pos = select(is_zero_x + is_neg_x, one, x)
    var use_hankel = mask_ge(x_pos, T.constant(16.0)) * mask_ge(
        x_pos, T.constant(1.5) * v_eff.abs() + T.constant(8.0)
    )
    var x_series = select(use_hankel, one, x_pos)
    var x_hankel = select(use_hankel, x_pos, T.constant(20.0))

    var series_raw = _bessel_ji_series[1.0](v_eff, x_series)
    var ie_hankel = _bessel_ie_hankel(v_eff, x_hankel)

    var main_val: T
    comptime if scaled:
        main_val = select(use_hankel, ie_hankel, (-x_series).exp() * series_raw)
    else:
        main_val = select(use_hankel, x_hankel.exp() * ie_hankel, series_raw)

    # Exact values at x = 0: I_0(0) = 1, I_v(0) = 0 for v > 0 or neg integer,
    # and NaN for negative non-integer v.
    var is_v_zero = mask_ge(zero, v_eff.abs())
    var is_v_neg_nonint = mask_ge(zero, v_eff) * (one - is_v_zero)
    var val_at_zero = select(is_v_zero, one, zero) + zero / (
        one - is_zero_x * is_v_neg_nonint
    )

    var result = select(is_zero_x, val_at_zero, main_val)
    return result + zero / (one - is_neg_x)


def bessel_iv[T: Numeric](v: T, x: T) -> T:
    """Modified Bessel function of the first kind of arbitrary real order `v`,
    `I_v(x)`.

    Defined for real `v` and `x >= 0`. Uses the all-positive convergent power
    series (DLMF 10.25.2) for small/moderate `x` (with `I_{-n}(x) = I_n(x)` at
    negative integer orders) and the 14-term Hankel asymptotic expansion
    (DLMF 10.40.1) for large `x`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        v: Real order of the modified Bessel function.
        x: Evaluation point (`x >= 0`; returns `NaN` for `x < 0`).

    Returns:
        `I_v(x)`.

    Examples:
        ```mojo
        from scijo.special import bessel_iv

        var y = bessel_iv(Float64(1.5), Float64(2.0))
        ```
    """
    return _bessel_iv_impl[False](v, x)


def bessel_ive[T: Numeric](v: T, x: T) -> T:
    """Exponentially scaled modified Bessel function of the first kind,
    `exp(-|x|) * I_v(x)`.

    Stays finite for large `x` where `I_v(x)` overflows, by cancelling the
    `exp(x)` factor analytically in the Hankel asymptotic expansion
    (DLMF 10.40.1).

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        v: Real order of the modified Bessel function.
        x: Evaluation point (`x >= 0`; returns `NaN` for `x < 0`).

    Returns:
        `exp(-|x|) * I_v(x)`.

    Examples:
        ```mojo
        from scijo.special import bessel_ive

        var y = bessel_ive(Float64(2.5), Float64(100.0))
        ```
    """
    return _bessel_iv_impl[True](v, x)


# ===----------------------------------------------------------------------=== #
# Public API: K_v, K_ve
# ===----------------------------------------------------------------------=== #


def bessel_kve[T: Numeric](v: T, x: T) -> T:
    """Exponentially scaled modified Bessel function of the second kind,
    `exp(x) * K_v(x)`.

    Even in `v` (`K_{-v}(x) = K_v(x)`). Uses the 14-term Hankel asymptotic
    expansion (DLMF 10.40.2) for large `x >= 16` with `x >= 1.5*|v| + 8`, and
    adaptive-support trapezoidal quadrature of the all-positive integral
    representation (DLMF 10.32.9) elsewhere. Stays finite for large `x` where
    `K_v(x)` underflows.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        v: Real order of the modified Bessel function.
        x: Evaluation point (`x > 0`; returns `NaN` for `x <= 0`).

    Returns:
        `exp(x) * K_v(x)`.

    Examples:
        ```mojo
        from scijo.special import bessel_kve

        var y = bessel_kve(Float64(1.5), Float64(100.0))
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()

    var is_nonpos_x = mask_ge(zero, x)  # 1 if x <= 0
    var x_pos = select(is_nonpos_x, one, x)
    var av = v.abs()

    var use_hankel = mask_ge(x_pos, T.constant(16.0)) * mask_ge(
        x_pos, T.constant(1.5) * av + T.constant(8.0)
    )
    var x_quad = select(use_hankel, one, x_pos)
    var x_hankel = select(use_hankel, x_pos, T.constant(20.0))

    var quad_val = _bessel_kve_quad(av, x_quad)
    var hankel_val = _bessel_ke_hankel(av, x_hankel)

    var result = select(use_hankel, hankel_val, quad_val)
    return result + zero / (one - is_nonpos_x)


def bessel_kv[T: Numeric](v: T, x: T) -> T:
    """Modified Bessel function of the second kind of arbitrary real order `v`,
    `K_v(x)`.

    Even in `v` (`K_{-v}(x) = K_v(x)`). Computed as `exp(-x) * bessel_kve(v, x)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        v: Real order of the modified Bessel function.
        x: Evaluation point (`x > 0`; returns `NaN` for `x <= 0`).

    Returns:
        `K_v(x)`.

    Examples:
        ```mojo
        from scijo.special import bessel_kv

        var y = bessel_kv(Float64(1.5), Float64(2.0))
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()
    var is_nonpos_x = mask_ge(zero, x)
    var x_pos = select(is_nonpos_x, one, x)
    return (-x_pos).exp() * bessel_kve(v, x_pos) + zero / (one - is_nonpos_x)
