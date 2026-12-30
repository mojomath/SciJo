# ===----------------------------------------------------------------------=== #
# SciJo: Riemann and Hurwitz zeta functions
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Zeta Functions (`scijo.special.zeta`)
========================================
Hurwitz zeta `zeta(x, q)`, Riemann zeta `zeta(x)`, and `zetac(x) = zeta(x) - 1`.

- `zeta(x, q)` uses Euler–Maclaurin summation with `N = 12` direct terms and
  even Bernoulli terms `B_2..B_14` (DLMF 25.11.43) for `x > 1, q > 0`.
- `zeta(x)` evaluates the Riemann zeta function for all real `x != 1`: via
  Euler–Maclaurin analytic continuation for `x >= 0` (`x != 1`) and the
  Riemann functional equation (DLMF 25.4.2) for `x < 0`.
- `zetac(x)` computes `zeta(x) - 1` without catastrophic cancellation for large
  `x` by using the identity `zeta(x) - 1 = zeta(x, 2)` for `x > 1`.

References
----------
- NIST Digital Library of Mathematical Functions (https://dlmf.nist.gov/),
  Sections 25.4 (Eq. 25.4.2) and 25.11 (Eq. 25.11.43).
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.special.gamma import lngamma
from scijo.types import (
    Numeric,
    mask_ge,
    select,
)

# ===----------------------------------------------------------------------=== #
# Compile-time constants: B_{2j} / (2j)! for j = 1..7 (B_2..B_14)
# ===----------------------------------------------------------------------=== #
comptime _EM_C1: Float64 = 1.0 / 12.0  # B_2 / 2!
comptime _EM_C2: Float64 = -1.0 / 720.0  # B_4 / 4!
comptime _EM_C3: Float64 = 1.0 / 30240.0  # B_6 / 6!
comptime _EM_C4: Float64 = -1.0 / 1209600.0  # B_8 / 8!
comptime _EM_C5: Float64 = 1.0 / 47900160.0  # B_10 / 10!
comptime _EM_C6: Float64 = -691.0 / 1307674368000.0  # B_12 / 12!
comptime _EM_C7: Float64 = 1.0 / 74724249600.0  # B_14 / 14!

comptime _PI: Float64 = 3.14159265358979323846
comptime _LOG_2: Float64 = 0.69314718055994530942
comptime _LOG_PI: Float64 = 1.14472988584940017414


def _hurwitz_euler_maclaurin[T: Numeric](x: T, q: T) -> T:
    """Euler–Maclaurin summation for `zeta(x, q)` (DLMF 25.11.43) with
    `N = 12` direct terms and Bernoulli terms `B_2..B_14`. Valid for all
    `x > -13` (`x != 1`) and `q > 0`.
    """
    var zero = T.constant(0.0)
    var one = T.one()

    # Direct sum: sum_{k=0}^{11} (k + q)^(-x).
    var direct_sum = zero
    comptime for k in range(12):
        var kq = q + T.constant(Float64(k))
        direct_sum = direct_sum + (-x * kq.log()).exp()

    # Integral and endpoint terms at a = 12 + q.
    var a = q + T.constant(12.0)
    var log_a = a.log()
    var a_pow_neg_x = (-x * log_a).exp()
    var integral_term = (a * a_pow_neg_x) / (x - one)
    var half_term = T.constant(0.5) * a_pow_neg_x

    # Bernoulli correction:
    # sum_{j=1}^7 (B_{2j} / (2j)!) * (x)_{2j-1} * a^(-x - 2j + 1).
    var inv_a = one / a
    var inv_a2 = inv_a * inv_a
    var poch = x  # (x)_1 = x
    var power = a_pow_neg_x * inv_a  # a^(-x - 1)
    var corr = T.constant(_EM_C1) * poch * power

    comptime for j in range(2, 8):
        comptime coeff: Float64 = (
            _EM_C2 if j
            == 2 else (
                _EM_C3 if j
                == 3 else (
                    _EM_C4 if j
                    == 4 else (
                        _EM_C5 if j == 5 else (_EM_C6 if j == 6 else _EM_C7)
                    )
                )
            )
        )
        poch = (
            poch
            * (x + T.constant(Float64(2 * j - 3)))
            * (x + T.constant(Float64(2 * j - 2)))
        )
        power = power * inv_a2
        corr = corr + T.constant(coeff) * poch * power

    return direct_sum + integral_term + half_term + corr


def zeta[T: Numeric](x: T, q: T) -> T:
    """Hurwitz zeta function `zeta(x, q) = sum_{k=0}^inf (k + q)^(-x)`.

    Defined for `x > 1` and `q > 0` via Euler–Maclaurin summation (DLMF
    25.11.43) with `N = 12` direct terms and Bernoulli terms `B_2..B_14`.
    Returns `+Inf` at `x == 1` (for `q > 0`) and `NaN` for `x < 1` or `q <= 0`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: Exponent (`x > 1`).
        q: Shift parameter (`q > 0`).

    Returns:
        `zeta(x, q)`, `+Inf` at `x == 1`, or `NaN` outside `x >= 1, q > 0`.

    Examples:
        ```mojo
        from scijo.special import zeta

        var y = zeta(Float64(2.0), Float64(1.0))  # pi^2 / 6
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()

    var q_bad = mask_ge(zero, q)  # 1 where q <= 0 -> NaN
    var x_is_one = mask_ge(zero, (x - one).abs())  # 1 at x == 1 -> +Inf
    var x_lt_one = one - mask_ge(x, one)  # 1 where x < 1 -> NaN
    var is_nan = mask_ge(q_bad + x_lt_one, one)
    var is_pole = x_is_one * (one - q_bad)
    var is_special = mask_ge(is_nan + is_pole, one)

    var safe_x = select(is_special, T.constant(2.0), x)
    var safe_q = select(is_special, one, q)

    var val = _hurwitz_euler_maclaurin(safe_x, safe_q)
    return val + is_pole / (one - is_pole) + zero / (one - is_nan)


def zeta[T: Numeric](x: T) -> T:
    """Riemann zeta function `zeta(x)` for real `x`.

    Evaluated via Euler–Maclaurin analytic continuation for `x >= 0` (`x != 1`)
    and the Riemann functional equation
    `zeta(x) = 2^x * pi^(x-1) * sin(pi*x/2) * Gamma(1 - x) * zeta(1 - x)` for
    `x < 0` (DLMF 25.4.2). Returns `+Inf` at `x == 1`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: Real argument.

    Returns:
        `zeta(x)`, or `+Inf` at `x == 1`.

    Examples:
        ```mojo
        from scijo.special import zeta

        var y = zeta(Float64(2.0))   # pi^2 / 6
        var z = zeta(Float64(-1.0))  # -1 / 12
        ```
    """
    var zero = T.constant(0.0)
    var half = T.constant(0.5)
    var one = T.one()

    var is_one = mask_ge(zero, (x - one).abs())  # 1 at x == 1 -> +Inf
    var is_neg = one - mask_ge(x, zero)  # 1 where x < 0

    # Non-negative branch (x >= 0, x != 1): direct Euler–Maclaurin.
    var pos_x = select(is_one + is_neg, T.constant(2.0), x)
    var pos_val = _hurwitz_euler_maclaurin(pos_x, one)

    # Negative branch (x < 0): Riemann functional equation with 1 - x > 1.
    var neg_x = select(is_neg, x, -one)
    var omx = one - neg_x  # > 1
    var zeta_omx = _hurwitz_euler_maclaurin(omx, one)
    var log_mag = (
        neg_x * T.constant(_LOG_2)
        + (neg_x - one) * T.constant(_LOG_PI)
        + lngamma(omx)
    )
    # Reduce x/2 mod 2 so sin(pi*x/2) is exact 0 at negative even integers.
    var half_x = half * neg_x
    var k_even = (half_x + half).floor()
    var reduced = half_x - k_even
    # (-1)^k_even via cos(pi * k_even) is exact for integer k_even.
    var sin_term = (reduced * T.constant(_PI)).sin() * (
        k_even * T.constant(_PI)
    ).cos()
    var neg_val = log_mag.exp() * sin_term * zeta_omx

    var result = select(is_neg, neg_val, pos_val)
    return result + is_one / (one - is_one)


def zetac[T: Numeric](x: T) -> T:
    """Riemann zeta function minus one: `zetac(x) = zeta(x) - 1`.

    For `x > 1`, avoids catastrophic cancellation when `zeta(x)` is close to
    `1` by dropping the `k = 0` term directly via the exact identity
    `zeta(x) - 1 = zeta(x, 2)`. Returns `+Inf` at `x == 1`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: Real argument.

    Returns:
        `zeta(x) - 1`, or `+Inf` at `x == 1`.

    Examples:
        ```mojo
        from scijo.special import zetac

        var y = zetac(Float64(50.0))  # ~ 8.881784197001252e-16
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()
    var two = T.constant(2.0)

    var is_one = mask_ge(zero, (x - one).abs())
    var is_gt_one = one - mask_ge(one, x)  # 1 where x > 1

    # For x > 1: zeta(x) - 1 == zeta(x, 2), completely cancellation-free.
    var gt_x = select(is_gt_one, x, two)
    var gt_val = _hurwitz_euler_maclaurin(gt_x, two)

    # For x < 1: zeta(x) - 1 has no cancellation.
    var lt_x = select(is_gt_one + is_one, zero, x)
    var lt_val = zeta(lt_x) - one

    var result = select(is_gt_one, gt_val, lt_val)
    return result + is_one / (one - is_one)
