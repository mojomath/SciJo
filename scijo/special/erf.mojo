# ===----------------------------------------------------------------------=== #
# SciJo: Error function and its inverses for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Error Function (`scijo.special.erf`)
=======================================
`erf(x)`, `erfc(x) = 1 - erf(x)`, and their inverses `erfinv(y)` and
`erfcinv(y)`.

`erf` and `erfc` delegate directly to `Numeric.erf` and `Numeric.erfc` (1-ULP
`fdlibm` for `Float64`, `std.math` for other floating-point SIMD types, and
exact chain-rule derivatives for `Dual`).

`erfinv` and `erfcinv` use Winitzki (2008) for the central region and the
asymptotic inversion `sqrt(w - 0.5*ln(w))` (Blair, Edwards & Johnson 1976) for
the deep `erfc` tail, followed by fixed-iteration Halley refinement (cubic
convergence to full `Float64` precision). In the tail solver, `exp(x^2)` is
factored as two `exp(0.5*x^2)` multiplications so `erfcinv(y)` remains accurate
without intermediate overflow all the way down to `y = 1e-300`.

References
----------
- Abramowitz & Stegun (1964), "Handbook of Mathematical Functions", 7.1.
- Winitzki, S. (2008). "A handy approximation for the error function and its
  inverse." Eq. (7).
- Blair, J. M., Edwards, C. A., & Johnson, J. H. (1976). "Rational Chebyshev
  Approximations for the Inverse of the Error Function." *Mathematics of
  Computation* 30(136), 827-830.
- Giles, M. B. (2010). "Approximating the erfinv function." *GPU Computing Gems
  Jade Edition* (2011), pp. 109-116.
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
    mask_ge,
    max_of,
    select,
)

# Precomputed compile-time constants (no runtime Float64 math in Float32).
comptime _WINITZKI_A: Float64 = 0.147
comptime _WINITZKI_TWO_OVER_PI_A: Float64 = 2.0 / (pi * _WINITZKI_A)
comptime _WINITZKI_INV_A: Float64 = 1.0 / _WINITZKI_A
comptime _SQRT_PI_OVER_2: Float64 = 0.88622692545275801365  # sqrt(pi) / 2
comptime _HALF_LOG_PI: Float64 = 0.57236494292470008707  # 0.5 * ln(pi)

# ===----------------------------------------------------------------------=== #
# Error function
# ===----------------------------------------------------------------------=== #


def erf[T: Numeric](x: T) -> T:
    """The error function, `erf(x) = (2/sqrt(pi)) * integral_0^x e^(-t^2) dt`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: The point at which to evaluate `erf`.

    Returns:
        `erf(x)`, in `(-1, 1)`.

    Examples:
        ```mojo
        from scijo.special import erf

        var y = erf(Float64(1.0))  # 0.8427007929497149...
        ```
    """
    return x.erf()


def erfc[T: Numeric](x: T) -> T:
    """The complementary error function, `erfc(x) = 1 - erf(x)`, computed
    directly rather than by subtraction so it stays accurate for large `x`,
    where `erf(x)` is too close to 1 for the subtraction to resolve it.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: The point at which to evaluate `erfc`.

    Returns:
        `erfc(x)`, in `(0, 2)`.

    Examples:
        ```mojo
        from scijo.special import erfc

        var y = erfc(Float64(5.0))  # 1.5374597944280347e-12
        ```
    """
    return x.erfc()


# ===----------------------------------------------------------------------=== #
# Inverse error functions (Winitzki / asymptotic + Halley refinement)
# ===----------------------------------------------------------------------=== #


def _erfinv_central[T: Numeric](y: T) -> T:
    """Solves `erf(x) = y` for `|y| <= 0.5` via Winitzki (2008) Eq. (7) and
    3 fixed Halley iterations (`f''/f' = -2x`).
    """
    var one = T.one()
    var ay = y.abs()
    var log_1_minus_y2 = ((one - ay) * (one + ay)).log()
    var t = (
        T.constant(_WINITZKI_TWO_OVER_PI_A) + T.constant(0.5) * log_1_minus_y2
    )
    var radicand = max_of(
        (t * t - log_1_minus_y2 * T.constant(_WINITZKI_INV_A)).sqrt() - t,
        T.constant(1e-30),
    )
    var x = radicand.sqrt().copysign(y)
    # 3 Halley steps: cubic convergence from ~4e-4 reaches full Float64 precision
    # (and cleans up the 1e-15 floor at y == 0 while preserving exact Dual deriv).
    comptime for _ in range(3):
        var u = (x.erf() - y) * T.constant(_SQRT_PI_OVER_2) * (x * x).exp()
        x = x - u / (one + x * u)
    return x


def _erfcinv_tail[T: Numeric](z: T) -> T:
    """Solves `erfc(x) = z` for `z in (0, 0.5]` via Winitzki (2008) for
    `z >= 1e-2` and asymptotic inversion `sqrt(w - 0.5*ln(w))` (Blair et al.
    1976) for `z < 1e-2`, followed by 4 fixed Halley iterations.

    Factors `exp(x^2)` as two `exp(0.5*x^2)` multiplications so deep tails
    down to `z = 1e-300` never overflow intermediate products.
    """
    var one = T.one()
    var half = T.constant(0.5)
    var log_z = z.log()

    # Winitzki (2008) Eq. (7) written via ln(z*(2-z)) = ln(z) + ln(2-z).
    var log_term = log_z + (T.constant(2.0) - z).log()
    var t = T.constant(_WINITZKI_TWO_OVER_PI_A) + half * log_term
    var x_win = max_of(
        (t * t - log_term * T.constant(_WINITZKI_INV_A)).sqrt() - t,
        T.constant(1e-30),
    ).sqrt()

    # Asymptotic inversion of erfc(x) ~ exp(-x^2) / (sqrt(pi) * x) for z < 1e-2.
    var w = max_of(-log_z - T.constant(_HALF_LOG_PI), one)
    var x_asy = max_of(w - half * w.log(), T.constant(1e-30)).sqrt()

    # 1 where z >= 1e-2 (use Winitzki), 0 where z < 1e-2 (use asymptotic).
    var use_win = mask_ge(z, T.constant(1e-2))
    var x = select(use_win, x_win, x_asy)

    # 4 Halley steps on f(x) = erfc(x) - z, f'(x) = -(2/sqrt(pi))*exp(-x^2),
    # f''/f' = -2x -> u = -(erfc(x) - z) * (sqrt(pi)/2) * exp(x^2).
    comptime for _ in range(4):
        var half_exp = (half * x * x).exp()
        var u = -((x.erfc() - z) * half_exp) * (
            T.constant(_SQRT_PI_OVER_2) * half_exp
        )
        x = x - u / (one + x * u)
    return x


def erfinv[T: Numeric](y: T) -> T:
    """The inverse error function `erfinv(y)`, solving `erf(x) = y` for
    `y in (-1, 1)`.

    Returns `+Inf` at `y == 1`, `-Inf` at `y == -1`, and `NaN` for `|y| > 1`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        y: Value in `[-1, 1]`.

    Returns:
        `x` such that `erf(x) == y`.

    Examples:
        ```mojo
        from scijo.special import erfinv

        var x = erfinv(Float64(0.5))  # 0.4769362762044699...
        ```
    """
    var zero = T.constant(0.0)
    var half = T.constant(0.5)
    var one = T.one()

    var ay = y.abs()
    var is_unit = mask_ge(zero, (ay - one).abs())  # 1 at |y| == 1
    var is_outside = mask_ge(ay, one) * (one - is_unit)  # 1 for |y| > 1
    var is_special = is_unit + is_outside
    # 1 where |y| > 0.5 (use tail solver on 1 - |y| to avoid erf cancellation).
    var is_tail = (one - mask_ge(half, ay)) * (one - is_special)

    var safe_central_y = select(is_tail + is_special, zero, y)
    var safe_tail_z = select(is_tail, one - ay, half)

    var central_x = _erfinv_central(safe_central_y)
    var tail_x = _erfcinv_tail(safe_tail_z).copysign(y)
    var result = select(is_tail, tail_x, central_x)

    # Additive +-Inf injection at +-1 and NaN injection for |y| > 1.
    result = result + (is_unit * one.copysign(y)) / (one - is_unit)
    return result + zero / (one - is_outside)


def erfcinv[T: Numeric](y: T) -> T:
    """The inverse complementary error function `erfcinv(y)`, solving
    `erfc(x) = y` for `y in (0, 2)`.

    Returns `+Inf` at `y == 0`, `-Inf` at `y == 2`, and `NaN` outside
    `[0, 2]`. Uses a direct `erfc` tail solver for small `y` so it stays
    accurate down to `y = 1e-300` without `1 - y` cancellation.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        y: Value in `[0, 2]`.

    Returns:
        `x` such that `erfc(x) == y`.

    Examples:
        ```mojo
        from scijo.special import erfcinv

        var x = erfcinv(Float64(0.5))  # 0.4769362762044699...
        ```
    """
    var zero = T.constant(0.0)
    var half = T.constant(0.5)
    var one = T.one()
    var two = T.constant(2.0)

    var is_zero = mask_ge(zero, y.abs())  # 1 at y == 0 -> +Inf
    var is_two = mask_ge(zero, (y - two).abs())  # 1 at y == 2 -> -Inf
    var is_below = mask_ge(zero, y) * (one - is_zero)  # 1 for y < 0
    var is_above = mask_ge(y, two) * (one - is_two)  # 1 for y > 2
    var is_outside = is_below + is_above
    var is_special = is_zero + is_two + is_outside

    # Fold y > 1 via erfc(-x) = 2 - erfc(x) -> z = min(y, 2 - y) in (0, 1].
    var is_upper = one - mask_ge(one, y)  # 1 where y > 1
    var folded_z = select(is_upper, two - y, y)
    var sign = select(is_upper, -one, one)

    # Central band y in [0.5, 1.5] has z >= 0.5 and exact 1 - y (Sterbenz).
    var is_central = mask_ge(folded_z, half) * (one - is_special)
    var is_tail = (one - is_central) * (one - is_special)

    var safe_central_y = select(is_central, one - y, zero)
    var safe_tail_z = select(is_tail, folded_z, half)

    var central_x = _erfinv_central(safe_central_y)
    var tail_x = sign * _erfcinv_tail(safe_tail_z)
    var result = select(is_central, central_x, tail_x)

    # Additive +Inf at 0, -Inf at 2, and NaN outside [0, 2].
    result = result + is_zero / (one - is_zero) - is_two / (one - is_two)
    return result + zero / (one - is_outside)
