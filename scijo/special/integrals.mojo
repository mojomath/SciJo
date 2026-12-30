# ===----------------------------------------------------------------------=== #
# SciJo: Exponential, sine/cosine, hyperbolic, and Fresnel integrals
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Special Integrals (`scijo.special.integrals`)
================================================
Exponential integrals `exp1`, `expi`, `expn`; sine and cosine integrals `sici`;
hyperbolic sine and cosine integrals `shichi`; and Fresnel integrals `fresnel`.

Every function is generic over `scijo.types.Numeric`, branchless, SIMD-wide,
GPU-safe (zero heap allocations, no runtime `Float64` math in `Float32`), and
supports forward-mode `Dual` differentiation.

References
----------
- NIST Digital Library of Mathematical Functions (https://dlmf.nist.gov/),
  Sections 6.2, 6.6, 6.9, 6.12, 7.2, 7.5, 7.6, 7.9, 7.12, and 8.19.
- Abramowitz & Stegun (1964), "Handbook of Mathematical Functions",
  Chapters 5 and 7.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.utils.numerics import nan

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.types import (
    Numeric,
    mask_ge,
    select,
)

# ===----------------------------------------------------------------------=== #
# Compile-time mathematical constants
# ===----------------------------------------------------------------------=== #
comptime _EULER_GAMMA: Float64 = 0.57721566490153286061
comptime _HALF_PI: Float64 = 1.57079632679489661923
comptime _INV_PI: Float64 = 0.31830988618379067154


# ===----------------------------------------------------------------------=== #
# Shared continued-fraction helper for E_n(x), x >= 1
# ===----------------------------------------------------------------------=== #


def _expn_cf[T: Numeric](n_val: T, x: T) -> T:
    """Evaluates `E_n(x)` for `x >= 1` and `n >= 1` via the positive-only
    backward continued fraction (DLMF 8.19.17 / A&S 5.1.22):
    `E_n(x) = exp(-x) / (x + c_0)`, where
    `c_k = (n + k) / (1 + (k + 1) / (x + c_{k+1}))`.
    """
    var one = T.one()
    var c = T.constant(0.0)
    comptime for k in range(79, -1, -1):
        var k_t = T.constant(Float64(k))
        var kp1 = T.constant(Float64(k + 1))
        c = (n_val + k_t) / (one + kp1 / (x + c))
    return (-x).exp() / (x + c)


# ===----------------------------------------------------------------------=== #
# Exponential integrals: exp1, expi, expn
# ===----------------------------------------------------------------------=== #


def exp1[T: Numeric](x: T) -> T:
    """Exponential integral `E_1(x) = int_x^inf (e^(-t) / t) dt` for `x > 0`.

    Uses the power series `-gamma - ln(x) - sum_{k=1}^{20} (-x)^k / (k * k!)`
    for `0 < x <= 1` (DLMF 6.6.2 / A&S 5.1.11) and the Laguerre continued
    fraction for `x > 1` (DLMF 6.9.1 / A&S 5.1.22). Returns `+Inf` at `x == 0`
    and `NaN` for `x < 0`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: Real argument (`x >= 0`).

    Returns:
        `E_1(x)`, `+Inf` at `0`, or `NaN` for `x < 0`.

    Examples:
        ```mojo
        from scijo.special import exp1

        var y = exp1(Float64(1.0))  # 0.21938393439552027...
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()

    var is_zero = mask_ge(zero, x.abs())  # 1 at x == 0 -> +Inf
    var is_neg = mask_ge(zero, x) * (one - is_zero)  # 1 where x < 0 -> NaN
    var is_invalid = is_zero + is_neg
    var is_large = one - mask_ge(one, x)  # 1 where x > 1

    # Power series branch on (0, 1]; clamp inactive lanes to 1.
    var series_x = select(is_invalid + is_large, one, x)
    var series_sum = zero
    var term = one
    comptime for k in range(1, 21):
        term = -term * series_x * T.constant(1.0 / Float64(k))
        series_sum = series_sum + term * T.constant(1.0 / Float64(k))
    var small_val = -T.constant(_EULER_GAMMA) - series_x.log() - series_sum

    # Continued fraction branch on (1, +Inf); clamp inactive lanes to 1.
    var cf_x = select(is_large, x, one)
    var large_val = _expn_cf(one, cf_x)

    var result = select(is_large, large_val, small_val)
    # Additive +Inf at x == 0 and NaN for x < 0 (preserves Dual derivatives).
    return result + is_zero / (one - is_zero) + zero / (one - is_neg)


def expi[T: Numeric](x: T) -> T:
    """Exponential integral `Ei(x)` (Cauchy principal value) for real `x`.

    Uses `Ei(x) = -E_1(-x)` for `x < 0` (DLMF 6.2.5), the all-positive power
    series `gamma + ln(x) + sum_{k=1}^{108} x^k / (k * k!)` for `0 < x < 40`
    (DLMF 6.6.1 / A&S 5.1.10), and the asymptotic expansion
    `(e^x / x) * sum_{k=0}^{39} k! / x^k` for `x >= 40` (DLMF 6.12.2).
    Returns `-Inf` at `x == 0`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: Real argument.

    Returns:
        `Ei(x)`, or `-Inf` at `x == 0`.

    Examples:
        ```mojo
        from scijo.special import expi

        var y = expi(Float64(1.0))  # 1.8951178163559368...
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()
    var asymp_thresh = T.constant(40.0)

    var is_zero = mask_ge(zero, x.abs())  # 1 at x == 0 -> -Inf
    var is_neg = mask_ge(zero, x) * (one - is_zero)  # 1 where x < 0
    var is_asymp = mask_ge(x, asymp_thresh)  # 1 where x >= 40
    var is_mid = one - is_zero - is_neg - is_asymp  # 1 where 0 < x < 40

    # Negative branch: Ei(x) = -E_1(-x).
    var neg_x = select(is_neg, -x, one)
    var neg_val = -exp1(neg_x)

    # Power series branch for 0 < x < 40 (all terms positive, no cancellation).
    var mid_x = select(is_mid, x, one)
    var series_sum = zero
    var term = one
    comptime for k in range(1, 109):
        term = term * mid_x * T.constant(1.0 / Float64(k))
        series_sum = series_sum + term * T.constant(1.0 / Float64(k))
    var mid_val = T.constant(_EULER_GAMMA) + mid_x.log() + series_sum

    # Asymptotic branch for x >= 40: (e^x / x) * sum_{k=0}^{39} k! / x^k.
    var asymp_x = select(is_asymp, x, asymp_thresh)
    var inv_x = one / asymp_x
    var asymp_sum = one
    var asymp_term = one
    comptime for k in range(1, 40):
        asymp_term = asymp_term * T.constant(Float64(k)) * inv_x
        asymp_sum = asymp_sum + asymp_term
    var asymp_val = asymp_x.exp() * inv_x * asymp_sum

    var pos_val = select(is_asymp, asymp_val, mid_val)
    var result = select(is_neg, neg_val, pos_val)
    return result - is_zero / (one - is_zero)


def expn[T: Numeric](n: Int, x: T) -> T:
    """Generalized exponential integral `E_n(x) = int_1^inf (e^(-x*t) / t^n) dt`.

    Defined for integer `n >= 0` and real `x >= 0`:
    - `n == 0`: `exp(-x) / x` (`+Inf` at `x == 0`).
    - `n == 1`: delegates to `exp1(x)`.
    - `n >= 2`: power series for `0 < x <= 1` (DLMF 8.19.8 / A&S 5.1.12),
      continued fraction for `x > 1` (DLMF 8.19.17 / A&S 5.1.22), and
      `1 / (n - 1)` at `x == 0`.

    Returns `NaN` for `n < 0` or `x < 0`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        n: Non-negative integer order.
        x: Real argument (`x >= 0`).

    Returns:
        `E_n(x)`, or `NaN` if `n < 0` or `x < 0`.

    Examples:
        ```mojo
        from scijo.special import expn

        var y = expn(2, Float64(1.0))  # 0.14849550677592205...
        ```
    """
    if n < 0:
        return T.constant(nan[DType.float64]())
    if n == 1:
        return exp1(x)

    var zero = T.constant(0.0)
    var one = T.one()
    var is_zero = mask_ge(zero, x.abs())
    var is_neg = mask_ge(zero, x) * (one - is_zero)

    if n == 0:
        var safe_x = select(is_zero + is_neg, one, x)
        var val = (-safe_x).exp() / safe_x
        return val + is_zero / (one - is_zero) + zero / (one - is_neg)

    var is_large = one - mask_ge(one, x)  # 1 where x > 1
    var is_small_pos = one - is_zero - is_neg - is_large  # 1 where 0 < x <= 1

    # Compute n and harmonic number H_{n-1} in T (no runtime Float64 math).
    var n_t = one
    var harmonic = zero
    var step = one
    for _ in range(1, n):
        harmonic = harmonic + one / step
        step = step + one
        n_t = step
    var nm1_t = n_t - one

    # Power series for 0 < x <= 1 (DLMF 8.19.8):
    # E_n(x) = ((-x)^(n-1) / (n-1)!) * (psi(n) - ln(x))
    #          - sum_{m=0, m != n-1}^{25} (-x)^m / ((m - n + 1) * m!).
    var series_x = select(is_small_pos, x, one)
    var psi_n = -T.constant(_EULER_GAMMA) + harmonic

    # Compute (-series_x)^(n-1) / (n-1)! iteratively so large n never overflows.
    var log_factor = one
    var j_t = one
    for _ in range(1, n):
        log_factor = -log_factor * series_x / j_t
        j_t = j_t + one
    var series_val = log_factor * (psi_n - series_x.log())

    # Accumulate the m != n - 1 terms (m = 0..25 suffices since 1/25! < 1e-25).
    var term = one  # (-series_x)^m / m!
    var m_t = zero
    for m in range(26):
        if m != n - 1:
            series_val = series_val - term / (m_t - nm1_t)
        m_t = m_t + one
        term = -term * series_x / m_t

    # Exact value at x == 0 is 1 / (n - 1).
    var zero_val = one / nm1_t
    var small_val = select(is_zero, zero_val, series_val)

    # Continued fraction for x > 1.
    var cf_x = select(is_large, x, one)
    var large_val = _expn_cf(n_t, cf_x)

    var result = select(is_large, large_val, small_val)
    return result + zero / (one - is_neg)


# ===----------------------------------------------------------------------=== #
# Sine and cosine integrals: sici
# ===----------------------------------------------------------------------=== #


def sici[T: Numeric](x: T) -> Tuple[T, T]:
    """Sine and cosine integrals `(Si(x), Ci(x))`.

    Defined as `Si(x) = int_0^x (sin(t) / t) dt` and
    `Ci(x) = gamma + ln(x) + int_0^x ((cos(t) - 1) / t) dt` (DLMF 6.2.9,
    6.2.11). Uses power series for `|x| < 4` (DLMF 6.6.5–6.6.6) and the
    auxiliary functions `f(x), g(x)` computed via the backward continued
    fraction for `e^(i*x) * E_1(i*x) = g(x) - i*f(x)` for `|x| >= 4`
    (DLMF 6.2.17–6.2.18, 6.9.2).

    `Si(x)` is odd and defined for all real `x`; `Ci(x)` returns `-Inf` at
    `x == 0` and `NaN` for `x < 0`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: Real argument.

    Returns:
        A tuple `(Si(x), Ci(x))`.

    Examples:
        ```mojo
        from scijo.special import sici

        var (si, ci) = sici(Float64(1.0))
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()
    var cf_thresh = T.constant(4.0)

    var is_zero = mask_ge(zero, x.abs())
    var is_nonneg = mask_ge(x, zero)
    var is_neg = one - is_nonneg
    var sign = select(is_nonneg, one, -one)
    var x_abs = x.abs()

    var is_large = mask_ge(x_abs, cf_thresh)  # 1 where |x| >= 4

    # Power series branch for |x| < 4.
    var sx = select(is_large, one, x_abs)
    var sx_safe = select(is_zero + is_large, one, x_abs)
    var sx2 = sx * sx

    var si_small = sx
    var si_term = sx
    var ci_sum = zero
    var ci_term = one
    comptime for k in range(1, 21):
        comptime c1 = 1.0 / Float64(2 * k * (2 * k + 1))
        comptime c2 = 1.0 / Float64((2 * k - 1) * (2 * k))
        si_term = -si_term * sx2 * T.constant(c1)
        si_small = si_small + si_term * T.constant(1.0 / Float64(2 * k + 1))
        ci_term = -ci_term * sx2 * T.constant(c2)
        ci_sum = ci_sum + ci_term * T.constant(1.0 / Float64(2 * k))
    var ci_small = T.constant(_EULER_GAMMA) + sx_safe.log() + ci_sum

    # Continued fraction branch for |x| >= 4:
    # e^(i*x) * E_1(i*x) = 1 / (i*x + c_0) = g(x) - i*f(x),
    # c_k = (k + 1) / (1 + (k + 1) / (i*x + c_{k+1})).
    var lx = select(is_large, x_abs, cf_thresh)
    var c_re = zero
    var c_im = zero
    comptime for k in range(59, -1, -1):
        var kp1 = T.constant(Float64(k + 1))
        var z_re = c_re
        var z_im = lx + c_im
        var z2 = z_re * z_re + z_im * z_im
        var d_re = one + kp1 * z_re / z2
        var d_im = -kp1 * z_im / z2
        var d2 = d_re * d_re + d_im * d_im
        c_re = kp1 * d_re / d2
        c_im = -kp1 * d_im / d2

    var final_im = lx + c_im
    var final_denom = c_re * c_re + final_im * final_im
    var g = c_re / final_denom
    var f = final_im / final_denom

    var sin_x = lx.sin()
    var cos_x = lx.cos()
    var si_large = T.constant(_HALF_PI) - f * cos_x - g * sin_x
    var ci_large = f * sin_x - g * cos_x

    var si_pos = select(is_large, si_large, si_small)
    var ci_pos = select(is_large, ci_large, ci_small)

    var si = sign * si_pos
    var ci = ci_pos - is_zero / (one - is_zero) + zero / (one - is_neg)
    return (si, ci)


# ===----------------------------------------------------------------------=== #
# Hyperbolic sine and cosine integrals: shichi
# ===----------------------------------------------------------------------=== #


def shichi[T: Numeric](x: T) -> Tuple[T, T]:
    """Hyperbolic sine and cosine integrals `(Shi(x), Chi(x))`.

    Defined as `Shi(x) = int_0^x (sinh(t) / t) dt` and
    `Chi(x) = gamma + ln(x) + int_0^x ((cosh(t) - 1) / t) dt` (DLMF 6.2.15–
    6.2.16). Uses all-positive power series for `|x| < 2` (DLMF 6.6.7–6.6.8)
    and the exact identities `Shi(x) = 0.5*(Ei(x) + E_1(x))`,
    `Chi(x) = 0.5*(Ei(x) - E_1(x))` for `|x| >= 2`.

    `Shi(x)` is odd and defined for all real `x`; `Chi(x)` returns `-Inf` at
    `x == 0` and `NaN` for `x < 0`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: Real argument.

    Returns:
        A tuple `(Shi(x), Chi(x))`.

    Examples:
        ```mojo
        from scijo.special import shichi

        var (shi, chi) = shichi(Float64(1.0))
        ```
    """
    var zero = T.constant(0.0)
    var half = T.constant(0.5)
    var one = T.one()
    var two = T.constant(2.0)

    var is_zero = mask_ge(zero, x.abs())
    var is_nonneg = mask_ge(x, zero)
    var is_neg = one - is_nonneg
    var sign = select(is_nonneg, one, -one)
    var x_abs = x.abs()

    var is_large = mask_ge(x_abs, two)  # 1 where |x| >= 2

    # Power series branch for |x| < 2 (all positive terms).
    var sx = select(is_large, one, x_abs)
    var sx_safe = select(is_zero + is_large, one, x_abs)
    var sx2 = sx * sx

    var shi_small = sx
    var shi_term = sx
    var chi_sum = zero
    var chi_term = one
    comptime for k in range(1, 16):
        comptime c1 = 1.0 / Float64(2 * k * (2 * k + 1))
        comptime c2 = 1.0 / Float64((2 * k - 1) * (2 * k))
        shi_term = shi_term * sx2 * T.constant(c1)
        shi_small = shi_small + shi_term * T.constant(1.0 / Float64(2 * k + 1))
        chi_term = chi_term * sx2 * T.constant(c2)
        chi_sum = chi_sum + chi_term * T.constant(1.0 / Float64(2 * k))
    var chi_small = T.constant(_EULER_GAMMA) + sx_safe.log() + chi_sum

    # Large branch for |x| >= 2: Shi = 0.5*(Ei + E_1), Chi = 0.5*(Ei - E_1).
    var lx = select(is_large, x_abs, two)
    var ei_val = expi(lx)
    var e1_val = exp1(lx)
    var shi_large = half * (ei_val + e1_val)
    var chi_large = half * (ei_val - e1_val)

    var shi_pos = select(is_large, shi_large, shi_small)
    var chi_pos = select(is_large, chi_large, chi_small)

    var shi = sign * shi_pos
    var chi = chi_pos - is_zero / (one - is_zero) + zero / (one - is_neg)
    return (shi, chi)


# ===----------------------------------------------------------------------=== #
# Fresnel integrals: fresnel
# ===----------------------------------------------------------------------=== #


def fresnel[T: Numeric](x: T) -> Tuple[T, T]:
    """Fresnel integrals `(S(x), C(x))` using the SciPy / DLMF 7.2.7–7.2.8
    convention: `S(x) = int_0^x sin(pi/2 * t^2) dt` and
    `C(x) = int_0^x cos(pi/2 * t^2) dt`.

    Uses power series for `|x| < 1.8` (DLMF 7.6.4–7.6.5) and the auxiliary
    functions `f(x), g(x)` via Laplace's continued fraction for
    `sqrt(pi) * v * exp(v^2) * erfc(v)` at `v^2 = -i * (pi/2) * x^2` for
    `|x| >= 1.8` (DLMF 7.2.10, 7.5.3–7.5.4, 7.9.3). Both `S` and `C` are odd.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: Real argument.

    Returns:
        A tuple `(S(x), C(x))`.

    Examples:
        ```mojo
        from scijo.special import fresnel

        var (s, c) = fresnel(Float64(1.0))
        ```
    """
    var zero = T.constant(0.0)
    var half = T.constant(0.5)
    var one = T.one()
    var cf_thresh = T.constant(1.8)

    var is_nonneg = mask_ge(x, zero)
    var sign = select(is_nonneg, one, -one)
    var x_abs = x.abs()
    var is_large = mask_ge(x_abs, cf_thresh)  # 1 where |x| >= 1.8

    # Power series branch for |x| < 1.8 (DLMF 7.6.4–7.6.5).
    var sx = select(is_large, one, x_abs)
    var u_small = T.constant(_HALF_PI) * sx * sx
    var u2_small = u_small * u_small

    var c_sum = one
    var c_term = one
    var s_sum = u_small * T.constant(1.0 / 3.0)
    var s_term = u_small
    comptime for k in range(1, 23):
        comptime c_fac = 1.0 / Float64((2 * k - 1) * (2 * k))
        comptime s_fac = 1.0 / Float64((2 * k) * (2 * k + 1))
        c_term = -c_term * u2_small * T.constant(c_fac)
        c_sum = c_sum + c_term * T.constant(1.0 / Float64(4 * k + 1))
        s_term = -s_term * u2_small * T.constant(s_fac)
        s_sum = s_sum + s_term * T.constant(1.0 / Float64(4 * k + 3))
    var s_small = sx * s_sum
    var c_small = sx * c_sum

    # Continued fraction branch for |x| >= 1.8:
    # With w = -i * u, u = (pi/2) * x^2:
    #   H(w) = w / (w + c_0), c_k = (k + 0.5) / (1 + (k + 1) / (w + c_{k+1})),
    #   g(x) + i*f(x) = (i / (pi * x)) * H(w).
    var lx = select(is_large, x_abs, cf_thresh)
    var u = T.constant(_HALF_PI) * lx * lx
    var c_re = zero
    var c_im = zero
    comptime for k in range(59, -1, -1):
        var k_half = T.constant(Float64(k) + 0.5)
        var kp1 = T.constant(Float64(k + 1))
        var z_re = c_re
        var z_im = c_im - u
        var z2 = z_re * z_re + z_im * z_im
        var d_re = one + kp1 * z_re / z2
        var d_im = -kp1 * z_im / z2
        var d2 = d_re * d_re + d_im * d_im
        c_re = k_half * d_re / d2
        c_im = -k_half * d_im / d2

    var den_re = c_re
    var den_im = c_im - u
    var den2 = den_re * den_re + den_im * den_im
    var scale = u * T.constant(_INV_PI) / (lx * den2)
    var g = den_re * scale
    var f = -den_im * scale

    var sin_u = u.sin()
    var cos_u = u.cos()
    var s_large = half - f * cos_u - g * sin_u
    var c_large = half + f * sin_u - g * cos_u

    var s_pos = select(is_large, s_large, s_small)
    var c_pos = select(is_large, c_large, c_small)
    return (sign * s_pos, sign * c_pos)
