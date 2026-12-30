# ===----------------------------------------------------------------------=== #
# SciJo: Carlson symmetric and Legendre elliptic integrals
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Elliptic Integrals (`scijo.special.elliptic`)
===============================================
Carlson symmetric elliptic integrals `elliprf`, `elliprd`, `elliprj`,
`elliprc`, and Legendre complete/incomplete elliptic integrals of the first
and second kinds (`ellipk`, `ellipkm1`, `ellipe`, `ellipkinc`, `ellipeinc`).

All Carlson integrals use fixed-iteration duplication algorithms (Carlson 1995)
so every function is branchless, SIMD-wide, GPU-safe, and `Dual`-differentiable.

References
----------
- Carlson, B. C. (1995). "Numerical computation of real or complex elliptic
  integrals." *Numerical Algorithms* 10, 13–26.
- NIST Digital Library of Mathematical Functions (https://dlmf.nist.gov/),
  Sections 19.16 and 19.25.
"""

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
comptime _PI: Float64 = 3.14159265358979323846
comptime _INV_PI: Float64 = 0.31830988618379067154


def _safe_sqrt[T: Numeric](u: T) -> T:
    """Computes `sqrt(u)` for `u >= 0` without `0 / 0` NaN in `Dual`
    derivatives when `u == 0` (e.g., constant zero arguments in Carlson
    integrals such as `K(m) = R_F(0, 1 - m, 1)`).
    """
    var zero = T.constant(0.0)
    var one = T.one()
    var is_zero = mask_ge(zero, u.abs())
    return select(is_zero, zero, select(is_zero, one, u).sqrt())


# ===----------------------------------------------------------------------=== #
# Carlson symmetric elliptic integrals
# ===----------------------------------------------------------------------=== #


def elliprf[T: Numeric](x: T, y: T, z: T) -> T:
    """Carlson's symmetric elliptic integral of the first kind `R_F(x, y, z)`.

    Defined as `0.5 * int_0^inf ((t+x)*(t+y)*(t+z))^(-1/2) dt` for
    `x >= 0, y >= 0, z >= 0` with at most one argument zero (Carlson 1995,
    Section 2, Eq. 5; DLMF 19.16.1). Uses 16 fixed duplication iterations.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: First non-negative argument.
        y: Second non-negative argument.
        z: Third non-negative argument.

    Returns:
        `R_F(x, y, z)`, `+Inf` if two or more arguments are zero, or `NaN` if
        any argument is negative.

    Examples:
        ```mojo
        from scijo.special import elliprf

        var y = elliprf(Float64(0.0), Float64(1.0), Float64(2.0))
        ```
    """
    var zero = T.constant(0.0)
    var quarter = T.constant(0.25)
    var one = T.one()

    var x_neg = one - mask_ge(x, zero)
    var y_neg = one - mask_ge(y, zero)
    var z_neg = one - mask_ge(z, zero)
    var any_neg = mask_ge(x_neg + y_neg + z_neg, one)

    var x_zero = mask_ge(zero, x.abs())
    var y_zero = mask_ge(zero, y.abs())
    var z_zero = mask_ge(zero, z.abs())
    # 1 where at least two arguments are zero -> +Inf (unless any_neg).
    var two_zeros = mask_ge(x_zero + y_zero + z_zero, T.constant(2.0)) * (
        one - any_neg
    )
    var is_invalid = mask_ge(any_neg + two_zeros, one)

    var xn = select(is_invalid, one, x)
    var yn = select(is_invalid, one, y)
    var zn = select(is_invalid, one, z)

    comptime for k in range(16):
        var sx: T
        var sy: T
        var sz: T
        comptime if k == 0:
            sx = _safe_sqrt(xn)
            sy = _safe_sqrt(yn)
            sz = _safe_sqrt(zn)
        else:
            sx = xn.sqrt()
            sy = yn.sqrt()
            sz = zn.sqrt()
        var lam = sx * sy + sy * sz + sz * sx
        xn = quarter * (xn + lam)
        yn = quarter * (yn + lam)
        zn = quarter * (zn + lam)

    var avg = (xn + yn + zn) * T.constant(1.0 / 3.0)
    var inv_avg = one / avg
    var dx = (avg - xn) * inv_avg
    var dy = (avg - yn) * inv_avg
    var dz = -dx - dy
    var e2 = dx * dy - dz * dz
    var e3 = dx * dy * dz

    # Carlson (1995) Eq. 5: 5th-order Taylor expansion in elementary symmetric polynomials.
    var poly = (
        one
        - e2 * T.constant(0.1)
        + e3 * T.constant(1.0 / 14.0)
        + e2 * e2 * T.constant(1.0 / 24.0)
        - e2 * e3 * T.constant(3.0 / 44.0)
    )
    var result = poly / avg.sqrt()
    return result + two_zeros / (one - two_zeros) + zero / (one - any_neg)


def elliprd[T: Numeric](x: T, y: T, z: T) -> T:
    """Carlson's symmetric elliptic integral of the second kind `R_D(x, y, z)`.

    Defined as `1.5 * int_0^inf ((t+x)*(t+y))^(-1/2) * (t+z)^(-3/2) dt` for
    `x >= 0, y >= 0, z > 0` with at most one of `x, y` zero (Carlson 1995,
    Section 4, Eq. 28; DLMF 19.16.5). Uses 16 fixed duplication iterations.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: First non-negative argument.
        y: Second non-negative argument.
        z: Third strictly positive argument.

    Returns:
        `R_D(x, y, z)`, `+Inf` if `z == 0` or both `x == 0` and `y == 0`, or
        `NaN` if any argument is negative.

    Examples:
        ```mojo
        from scijo.special import elliprd

        var y = elliprd(Float64(0.0), Float64(2.0), Float64(1.0))
        ```
    """
    var zero = T.constant(0.0)
    var quarter = T.constant(0.25)
    var one = T.one()

    var x_neg = one - mask_ge(x, zero)
    var y_neg = one - mask_ge(y, zero)
    var z_neg = one - mask_ge(z, zero)
    var any_neg = mask_ge(x_neg + y_neg + z_neg, one)

    var x_zero = mask_ge(zero, x.abs())
    var y_zero = mask_ge(zero, y.abs())
    var z_zero = mask_ge(zero, z.abs())
    var is_pole = mask_ge(z_zero + x_zero * y_zero, one) * (one - any_neg)
    var is_invalid = mask_ge(any_neg + is_pole, one)

    var xn = select(is_invalid, one, x)
    var yn = select(is_invalid, one, y)
    var zn = select(is_invalid, one, z)

    var acc = zero
    var fac = one
    comptime for k in range(16):
        var sx: T
        var sy: T
        var sz = zn.sqrt()
        comptime if k == 0:
            sx = _safe_sqrt(xn)
            sy = _safe_sqrt(yn)
        else:
            sx = xn.sqrt()
            sy = yn.sqrt()
        var lam = sx * sy + sy * sz + sz * sx
        acc = acc + fac / (sz * (zn + lam))
        fac = fac * quarter
        xn = quarter * (xn + lam)
        yn = quarter * (yn + lam)
        zn = quarter * (zn + lam)

    var avg = (xn + yn + T.constant(3.0) * zn) * T.constant(0.2)
    var inv_avg = one / avg
    var dx = (avg - xn) * inv_avg
    var dy = (avg - yn) * inv_avg
    var dz = -(dx + dy) * T.constant(1.0 / 3.0)

    # Carlson (1995) Eq. 28.
    var xy = dx * dy
    var z2 = dz * dz
    var e2 = xy - T.constant(6.0) * z2
    var e3 = (T.constant(3.0) * xy - T.constant(8.0) * z2) * dz
    var e4 = T.constant(3.0) * (xy - z2) * z2
    var e5 = xy * z2 * dz

    var poly = (
        one
        - e2 * T.constant(3.0 / 14.0)
        + e3 * T.constant(1.0 / 6.0)
        + e2 * e2 * T.constant(9.0 / 88.0)
        - e4 * T.constant(3.0 / 22.0)
        - e2 * e3 * T.constant(9.0 / 52.0)
        + e5 * T.constant(3.0 / 26.0)
    )
    var result = T.constant(3.0) * acc + fac * poly / (avg * avg.sqrt())
    return result + is_pole / (one - is_pole) + zero / (one - any_neg)


def elliprc[T: Numeric](x: T, y: T) -> T:
    """Carlson's degenerate elliptic integral `R_C(x, y) = R_F(x, y, y)`.

    Defined as `0.5 * int_0^inf (t+x)^(-1/2) * (t+y)^(-1) dt` for
    `x >= 0, y > 0` (Carlson 1995, Section 2, Eq. 12; DLMF 19.16.6). Uses 16
    fixed duplication iterations.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: First non-negative argument.
        y: Second strictly positive argument.

    Returns:
        `R_C(x, y)`, or `NaN` for `x < 0` or `y <= 0`.

    Examples:
        ```mojo
        from scijo.special import elliprc

        var y = elliprc(Float64(0.0), Float64(1.0))  # pi / 2
        ```
    """
    var zero = T.constant(0.0)
    var quarter = T.constant(0.25)
    var one = T.one()
    var two = T.constant(2.0)

    var x_neg = one - mask_ge(x, zero)
    var y_nonpos = mask_ge(zero, y)
    var is_invalid = mask_ge(x_neg + y_nonpos, one)

    var xn = select(is_invalid, one, x)
    var yn = select(is_invalid, one, y)

    comptime for k in range(16):
        var sx: T
        comptime if k == 0:
            sx = _safe_sqrt(xn)
        else:
            sx = xn.sqrt()
        var lam = two * sx * yn.sqrt() + yn
        xn = quarter * (xn + lam)
        yn = quarter * (yn + lam)

    var avg = (xn + two * yn) * T.constant(1.0 / 3.0)
    var s = (yn - avg) / avg

    # Carlson (1995) Eq. 12: Horner form of 7th-order Taylor expansion.
    var poly = one + s * s * (
        T.constant(0.3)
        + s
        * (
            T.constant(1.0 / 7.0)
            + s
            * (
                T.constant(0.375)
                + s
                * (
                    T.constant(9.0 / 22.0)
                    + s * (T.constant(159.0 / 208.0) + s * T.constant(1.125))
                )
            )
        )
    )
    var result = poly / avg.sqrt()
    return result + zero / (one - is_invalid)


def elliprj[T: Numeric](x: T, y: T, z: T, p: T) -> T:
    """Carlson's symmetric elliptic integral of the third kind
    `R_J(x, y, z, p)` for `p > 0`.

    Defined as `1.5 * int_0^inf ((t+x)*(t+y)*(t+z))^(-1/2) * (t+p)^(-1) dt`
    for `x >= 0, y >= 0, z >= 0, p > 0` with at most one of `x, y, z` zero
    (Carlson 1995, Section 3, Eqs. 20–22; DLMF 19.16.2). Uses 16 fixed
    duplication iterations.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: First non-negative argument.
        y: Second non-negative argument.
        z: Third non-negative argument.
        p: Fourth strictly positive argument.

    Returns:
        `R_J(x, y, z, p)`, `+Inf` if two or more of `x, y, z` are zero, or
        `NaN` if any of `x, y, z < 0` or `p <= 0`.

    Examples:
        ```mojo
        from scijo.special import elliprj

        var y = elliprj(Float64(0.0), Float64(1.0), Float64(2.0), Float64(3.0))
        ```
    """
    var zero = T.constant(0.0)
    var quarter = T.constant(0.25)
    var one = T.one()
    var two = T.constant(2.0)

    var x_neg = one - mask_ge(x, zero)
    var y_neg = one - mask_ge(y, zero)
    var z_neg = one - mask_ge(z, zero)
    var p_nonpos = mask_ge(zero, p)
    var any_bad = mask_ge(x_neg + y_neg + z_neg + p_nonpos, one)

    var x_zero = mask_ge(zero, x.abs())
    var y_zero = mask_ge(zero, y.abs())
    var z_zero = mask_ge(zero, z.abs())
    var two_zeros = mask_ge(x_zero + y_zero + z_zero, two) * (one - any_bad)
    var is_invalid = mask_ge(any_bad + two_zeros, one)

    var xn = select(is_invalid, one, x)
    var yn = select(is_invalid, one, y)
    var zn = select(is_invalid, one, z)
    var pn = select(is_invalid, one, p)

    var acc = zero
    var fac = one
    comptime for k in range(16):
        var sx: T
        var sy: T
        var sz: T
        comptime if k == 0:
            sx = _safe_sqrt(xn)
            sy = _safe_sqrt(yn)
            sz = _safe_sqrt(zn)
        else:
            sx = xn.sqrt()
            sy = yn.sqrt()
            sz = zn.sqrt()
        var lam = sx * sy + sy * sz + sz * sx
        # Carlson (1995) Eq. 22: alpha >= 0 and beta > 0 for all p > 0.
        var alpha_root = pn * (sx + sy + sz) + sx * sy * sz
        var alpha = alpha_root * alpha_root
        var p_plus_lam = pn + lam
        var beta = pn * p_plus_lam * p_plus_lam
        acc = acc + fac * elliprc(alpha, beta)
        fac = fac * quarter
        xn = quarter * (xn + lam)
        yn = quarter * (yn + lam)
        zn = quarter * (zn + lam)
        pn = quarter * (pn + lam)

    var avg = (xn + yn + zn + two * pn) * T.constant(0.2)
    var inv_avg = one / avg
    var dx = (avg - xn) * inv_avg
    var dy = (avg - yn) * inv_avg
    var dz = (avg - zn) * inv_avg
    var dp = -(dx + dy + dz) * T.constant(0.5)

    # Carlson (1995) Eq. 20.
    var p2 = dp * dp
    var e2 = dx * dy + dx * dz + dy * dz - T.constant(3.0) * p2
    var xyz = dx * dy * dz
    var e3 = xyz + two * dp * (e2 + two * p2)
    var e4 = (two * xyz + dp * (e2 + T.constant(3.0) * p2)) * dp
    var e5 = xyz * p2

    var poly = (
        one
        - e2 * T.constant(3.0 / 14.0)
        + e3 * T.constant(1.0 / 6.0)
        + e2 * e2 * T.constant(9.0 / 88.0)
        - e4 * T.constant(3.0 / 22.0)
        - e2 * e3 * T.constant(9.0 / 52.0)
        + e5 * T.constant(3.0 / 26.0)
    )
    var result = T.constant(3.0) * acc + fac * poly / (avg * avg.sqrt())
    return result + two_zeros / (one - two_zeros) + zero / (one - any_bad)


# ===----------------------------------------------------------------------=== #
# Complete and incomplete Legendre elliptic integrals
# ===----------------------------------------------------------------------=== #


def ellipk[T: Numeric](m: T) -> T:
    """Complete elliptic integral of the first kind `K(m)`.

    Computed as `R_F(0, 1 - m, 1)` for `m < 1` (DLMF 19.25.1). Returns `+Inf`
    at `m == 1` and `NaN` for `m > 1`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        m: Parameter (`m <= 1`).

    Returns:
        `K(m)`, `+Inf` at `m == 1`, or `NaN` for `m > 1`.

    Examples:
        ```mojo
        from scijo.special import ellipk

        var y = ellipk(Float64(0.5))  # 1.8540746773013719...
        ```
    """
    return elliprf(T.constant(0.0), T.one() - m, T.one())


def ellipkm1[T: Numeric](p: T) -> T:
    """Complete elliptic integral of the first kind `K(1 - p)` near `m = 1`.

    Computed directly as `R_F(0, p, 1)` for `p > 0` (DLMF 19.25.1), avoiding
    catastrophic cancellation in `1 - m` when `p = 1 - m` is tiny. Returns
    `+Inf` at `p == 0` and `NaN` for `p < 0`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        p: Complementary parameter `1 - m` (`p >= 0`).

    Returns:
        `K(1 - p)`, `+Inf` at `p == 0`, or `NaN` for `p < 0`.

    Examples:
        ```mojo
        from scijo.special import ellipkm1

        var y = ellipkm1(Float64(1e-12))
        ```
    """
    return elliprf(T.constant(0.0), p, T.one())


def ellipe[T: Numeric](m: T) -> T:
    """Complete elliptic integral of the second kind `E(m)`.

    Computed as `R_F(0, 1 - m, 1) - (m / 3) * R_D(0, 1 - m, 1)` for `m < 1`
    (DLMF 19.25.1). Returns `1` at `m == 1` and `NaN` for `m > 1`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        m: Parameter (`m <= 1`).

    Returns:
        `E(m)`, `1` at `m == 1`, or `NaN` for `m > 1`.

    Examples:
        ```mojo
        from scijo.special import ellipe

        var y = ellipe(Float64(0.5))  # 1.3506438810476755...
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()
    var omp = one - m

    var is_one = mask_ge(zero, omp.abs())  # 1 at m == 1 -> E(1) == 1
    var is_gt_one = one - mask_ge(omp, zero)  # 1 where m > 1 -> NaN
    var is_special = is_one + is_gt_one

    var safe_m = select(is_special, zero, m)
    var safe_omp = select(is_special, one, omp)
    var rf = elliprf(zero, safe_omp, one)
    var rd = elliprd(zero, safe_omp, one)
    var interior = rf - safe_m * T.constant(1.0 / 3.0) * rd

    var result = select(is_one, one, interior)
    return result + zero / (one - is_gt_one)


def ellipkinc[T: Numeric](phi: T, m: T) -> T:
    """Incomplete elliptic integral of the first kind `F(phi, m)`.

    Reduces `phi` modulo `pi` via `k = floor(phi / pi + 0.5)`, `r = phi - k*pi`
    in `[-pi/2, pi/2]`, and evaluates
    `F(phi, m) = 2 * k * K(m) + sin(r) * R_F(cos^2(r), 1 - m*sin^2(r), 1)`
    (DLMF 19.2.10, 19.25.5).

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        phi: Amplitude in radians.
        m: Parameter (`m * sin^2(phi) <= 1`).

    Returns:
        `F(phi, m)`.

    Examples:
        ```mojo
        from scijo.special import ellipkinc

        var y = ellipkinc(Float64(0.5), Float64(0.5))
        ```
    """
    var zero = T.constant(0.0)
    var half = T.constant(0.5)
    var one = T.one()
    var two = T.constant(2.0)

    var k = (phi * T.constant(_INV_PI) + half).floor()
    var r = phi - k * T.constant(_PI)
    var s = r.sin()
    var c = r.cos()
    var c2 = c * c
    var s2 = s * s

    var base = s * elliprf(c2, one - m * s2, one)

    # Guard K(m) when k == 0 so m >= 1 with |phi| < pi/2 does not produce 0 * Inf.
    var has_periods = one - mask_ge(zero, k.abs())
    var safe_m = select(has_periods, m, zero)
    var period_term = select(has_periods, two * k * ellipk(safe_m), zero)
    return period_term + base


def ellipeinc[T: Numeric](phi: T, m: T) -> T:
    """Incomplete elliptic integral of the second kind `E(phi, m)`.

    Reduces `phi` modulo `pi` via `k = floor(phi / pi + 0.5)`, `r = phi - k*pi`
    in `[-pi/2, pi/2]`, and evaluates
    `E(phi, m) = 2 * k * E(m) + sin(r) * R_F(c^2, 1 - m*s^2, 1)
    - (m / 3) * sin^3(r) * R_D(c^2, 1 - m*s^2, 1)` (DLMF 19.2.10, 19.25.9).

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        phi: Amplitude in radians.
        m: Parameter (`m * sin^2(phi) <= 1`).

    Returns:
        `E(phi, m)`.

    Examples:
        ```mojo
        from scijo.special import ellipeinc

        var y = ellipeinc(Float64(0.5), Float64(0.5))
        ```
    """
    var zero = T.constant(0.0)
    var half = T.constant(0.5)
    var one = T.one()
    var two = T.constant(2.0)

    var k = (phi * T.constant(_INV_PI) + half).floor()
    var r = phi - k * T.constant(_PI)
    var s = r.sin()
    var c = r.cos()
    var c2 = c * c
    var s2 = s * s
    var delta = one - m * s2

    # Guard the removable singularity at c^2 == 0 and delta == 0 (m == 1, |r| == pi/2),
    # where E(r, 1) == sin(r).
    var is_both_zero = mask_ge(zero, c2.abs()) * mask_ge(zero, delta.abs())
    var safe_c2 = select(is_both_zero, one, c2)
    var safe_delta = select(is_both_zero, one, delta)

    var rf = elliprf(safe_c2, safe_delta, one)
    var rd = elliprd(safe_c2, safe_delta, one)
    var interior_base = s * rf - m * T.constant(1.0 / 3.0) * s * s2 * rd
    var base = select(is_both_zero, s, interior_base)

    # Guard E(m) when k == 0 so m > 1 with 1 - m*sin^2(phi) >= 0 stays valid.
    var has_periods = one - mask_ge(zero, k.abs())
    var safe_m = select(has_periods, m, zero)
    var period_term = select(has_periods, two * k * ellipe(safe_m), zero)
    return period_term + base
