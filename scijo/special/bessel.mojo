# ===----------------------------------------------------------------------=== #
# SciJo: Bessel functions for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Bessel Functions (`scijo.special.bessel`)
============================================
Order-0 and order-1 Bessel functions of the first kind (`J0`, `J1`), second
kind (`Y0`, `Y1`), and the modified first kind (`I0`, `I1`) and second kind
(`K0`, `K1`). Each uses a fixed-iteration convergent power series for small
`|x|` and the shared asymptotic expansion (DLMF 10.17, 10.40) for large `|x|`,
where the series either converges too slowly (`J`, `Y`, `I`) or loses
precision to cancellation (`K`).

References
----------
- DLMF (https://dlmf.nist.gov/), 10.8 (power series), 10.17 and 10.40
  (asymptotic expansions).
- Abramowitz & Stegun, "Handbook of Mathematical Functions", 9.1, 9.6-9.8.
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
    blend,
    ge_indicator,
)

comptime _EULER_GAMMA: Float64 = 0.5772156649015329
comptime _TWO_OVER_PI: Float64 = 2.0 / pi
comptime _ONE_OVER_PI: Float64 = 1.0 / pi
comptime _TWO_PI: Float64 = 2.0 * pi
comptime _HALF_PI: Float64 = pi / 2.0
comptime _JYI_ASYM_THRESHOLD: Float64 = 15.0
comptime _K_ASYM_THRESHOLD: Float64 = 8.0
comptime _JYI_SERIES_TERMS: Int = 50
comptime _K_SERIES_TERMS: Int = 40

# ===----------------------------------------------------------------------=== #
# Shared asymptotic expansions (DLMF 10.17.3-10.17.4, 10.40.1-10.40.2): both
# families share the same coefficient recurrence
# `a_k(nu)/x^k = a_{k-1}(nu)/x^{k-1} * (4*nu^2 - (2k-1)^2) / (8*k*x)`.
# ===----------------------------------------------------------------------=== #


def _bessel_jy_asymptotic_pq[mu: Float64, T: Numeric](x: T) -> Tuple[T, T]:
    """Accumulates `P(nu, x)` and `Q(nu, x)` asymptotic sums in registers."""
    var inv_8x = T.one() / (T.constant(8.0) * x)
    var term = T.one()
    var even_sum = term
    var odd_sum = T.constant(0.0)
    comptime for k in range(1, 9):
        comptime coeff = (mu - Float64((2 * k - 1) * (2 * k - 1))) / Float64(k)
        term = term * (T.constant(coeff) * inv_8x)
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
    return (even_sum^, odd_sum^)


def _bessel_j_asymptotic[nu: Float64, mu: Float64, T: Numeric](x: T) -> T:
    """Asymptotic expansion for `J_nu(x)` at large `x >= 15`."""
    var even_sum: T
    var odd_sum: T
    even_sum, odd_sum = _bessel_jy_asymptotic_pq[mu](x)
    comptime phase_offset = nu * pi / 2.0 + pi / 4.0
    var phase = x - T.constant(phase_offset)
    var norm = (T.constant(_TWO_OVER_PI) / x).sqrt()
    return norm * (even_sum * phase.cos() - odd_sum * phase.sin())


def _bessel_y_asymptotic[nu: Float64, mu: Float64, T: Numeric](x: T) -> T:
    """Asymptotic expansion for `Y_nu(x)` at large `x >= 15`."""
    var even_sum: T
    var odd_sum: T
    even_sum, odd_sum = _bessel_jy_asymptotic_pq[mu](x)
    comptime phase_offset = nu * pi / 2.0 + pi / 4.0
    var phase = x - T.constant(phase_offset)
    var norm = (T.constant(_TWO_OVER_PI) / x).sqrt()
    return norm * (even_sum * phase.sin() + odd_sum * phase.cos())


def _bessel_i_asymptotic[mu: Float64, T: Numeric](x: T) -> T:
    """Asymptotic expansion for `I_nu(x)` at large `x >= 15`."""
    var inv_8x = T.one() / (T.constant(8.0) * x)
    var term = T.one()
    var series_sum = term
    comptime for k in range(1, 9):
        comptime coeff = (mu - Float64((2 * k - 1) * (2 * k - 1))) / Float64(k)
        term = term * (T.constant(coeff) * inv_8x)
        comptime if k % 2 == 0:
            series_sum = series_sum + term
        else:
            series_sum = series_sum - term
    return x.exp() / (T.constant(_TWO_PI) * x).sqrt() * series_sum


def _bessel_k_asymptotic[mu: Float64, T: Numeric](x: T) -> T:
    """Asymptotic expansion for `K_nu(x)` at large `x >= 8`."""
    var inv_8x = T.one() / (T.constant(8.0) * x)
    var term = T.one()
    var series_sum = term
    comptime for k in range(1, 9):
        comptime coeff = (mu - Float64((2 * k - 1) * (2 * k - 1))) / Float64(k)
        term = term * (T.constant(coeff) * inv_8x)
        series_sum = series_sum + term
    return (T.constant(_HALF_PI) / x).sqrt() * (-x).exp() * series_sum


# ===----------------------------------------------------------------------=== #
# J0, J1 (first kind), Y0, Y1 (second kind)
# ===----------------------------------------------------------------------=== #


def _j0_power_series[T: Numeric](x: T) -> T:
    """Convergent power series for `J0(x)` on `|x| < 15`."""
    var half_x = x * T.constant(0.5)
    var half_x_sq = half_x * half_x
    var one = T.one()
    var term = one
    var series_sum = one
    var step = one
    for _ in range(1, _JYI_SERIES_TERMS):
        term = term * (-half_x_sq / (step * step))
        series_sum = series_sum + term
        step = step + one
    return series_sum


def _j1_power_series[T: Numeric](x: T) -> T:
    """Convergent power series for `J1(x)` on `|x| < 15`."""
    var half_x = x * T.constant(0.5)
    var half_x_sq = half_x * half_x
    var one = T.one()
    var term = half_x
    var series_sum = term
    var step = one
    for _ in range(1, _JYI_SERIES_TERMS):
        var next_step = step + one
        term = term * (-half_x_sq / (step * next_step))
        series_sum = series_sum + term
        step = next_step
    return series_sum


def bessel_j0[T: Numeric](x: T) -> T:
    """The order-0 Bessel function of the first kind, `J0(x)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: The point at which to evaluate `J0`.

    Returns:
        `J0(x)`.
    """
    var abs_x = x.abs()
    var threshold = T.constant(_JYI_ASYM_THRESHOLD)
    # 1 where |x| >= 15 (use asymptotic expansion), 0 where |x| < 15 (use series).
    var use_asymptotic = ge_indicator(abs_x, threshold)
    # Guard each branch's input into its own well-conditioned domain.
    var series_x = blend(use_asymptotic, T.one(), abs_x)
    var asymptotic_x = blend(use_asymptotic, abs_x, threshold)
    return blend(
        use_asymptotic,
        _bessel_j_asymptotic[0.0, 0.0](asymptotic_x),
        _j0_power_series(series_x),
    )


def bessel_j1[T: Numeric](x: T) -> T:
    """The order-1 Bessel function of the first kind, `J1(x)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: The point at which to evaluate `J1`.

    Returns:
        `J1(x)`.
    """
    var abs_x = x.abs()
    var sign_x = T.one().copysign(x)
    var threshold = T.constant(_JYI_ASYM_THRESHOLD)
    # 1 where |x| >= 15 (use asymptotic expansion), 0 where |x| < 15 (use series).
    var use_asymptotic = ge_indicator(abs_x, threshold)
    # Guard each branch's input into its own well-conditioned domain.
    var series_x = blend(use_asymptotic, T.one(), abs_x)
    var asymptotic_x = blend(use_asymptotic, abs_x, threshold)
    var magnitude = blend(
        use_asymptotic,
        _bessel_j_asymptotic[1.0, 4.0](asymptotic_x),
        _j1_power_series(series_x),
    )
    return sign_x * magnitude


def bessel_y0[T: Numeric](x: T) -> T:
    """The order-0 Bessel function of the second kind, `Y0(x)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: The point at which to evaluate `Y0`. Must be positive.

    Returns:
        `Y0(x)`. Diverges as `x -> 0`.
    """
    var one = T.one()
    var threshold = T.constant(_JYI_ASYM_THRESHOLD)
    # 1 where x >= 15 (use asymptotic expansion), 0 where x < 15 (use series).
    var use_asymptotic = ge_indicator(x, threshold)
    # Guard each branch's input into its own well-conditioned domain.
    var series_x = blend(use_asymptotic, one, x)
    var asymptotic_x = blend(use_asymptotic, x, threshold)

    var half_x = series_x * T.constant(0.5)
    var half_x_sq = half_x * half_x
    var term = one
    var j0_sum = one
    var harmonic_weighted_sum = T.constant(0.0)
    var harmonic = T.constant(0.0)
    var step = one
    for _ in range(1, _JYI_SERIES_TERMS):
        term = term * (-half_x_sq / (step * step))
        j0_sum = j0_sum + term
        harmonic = harmonic + one / step
        harmonic_weighted_sum = harmonic_weighted_sum + term * harmonic
        step = step + one
    var log_term = half_x.log() + T.constant(_EULER_GAMMA)
    var series_val = T.constant(_TWO_OVER_PI) * (
        log_term * j0_sum - harmonic_weighted_sum
    )

    return blend(
        use_asymptotic,
        _bessel_y_asymptotic[0.0, 0.0](asymptotic_x),
        series_val,
    )


def bessel_y1[T: Numeric](x: T) -> T:
    """The order-1 Bessel function of the second kind, `Y1(x)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: The point at which to evaluate `Y1`. Must be positive.

    Returns:
        `Y1(x)`. Diverges as `x -> 0`.
    """
    var one = T.one()
    var threshold = T.constant(_JYI_ASYM_THRESHOLD)
    # 1 where x >= 15 (use asymptotic expansion), 0 where x < 15 (use series).
    var use_asymptotic = ge_indicator(x, threshold)
    # Guard each branch's input into its own well-conditioned domain.
    var series_x = blend(use_asymptotic, one, x)
    var asymptotic_x = blend(use_asymptotic, x, threshold)

    var half_x = series_x * T.constant(0.5)
    var half_x_sq = half_x * half_x
    var two_gamma = T.constant(2.0 * _EULER_GAMMA)
    var term = half_x
    var j1_sum = term
    var harmonic = one
    var harmonic_weighted_sum = term * (one - two_gamma)
    var step = one
    for _ in range(1, _JYI_SERIES_TERMS):
        var next_step = step + one
        term = term * (-half_x_sq / (step * next_step))
        j1_sum = j1_sum + term
        var next_harmonic = harmonic + one / next_step
        harmonic_weighted_sum = harmonic_weighted_sum + term * (
            harmonic + next_harmonic - two_gamma
        )
        harmonic = next_harmonic
        step = next_step
    var series_val = (
        T.constant(_TWO_OVER_PI) * (half_x.log() * j1_sum - one / series_x)
        - T.constant(_ONE_OVER_PI) * harmonic_weighted_sum
    )

    return blend(
        use_asymptotic,
        _bessel_y_asymptotic[1.0, 4.0](asymptotic_x),
        series_val,
    )


# ===----------------------------------------------------------------------=== #
# I0, I1 (modified, first kind), K0, K1 (modified, second kind)
# ===----------------------------------------------------------------------=== #


def _i0_power_series[T: Numeric](x: T) -> T:
    """Convergent power series for `I0(x)` on `|x| < 15`."""
    var half_x = x * T.constant(0.5)
    var half_x_sq = half_x * half_x
    var one = T.one()
    var term = one
    var series_sum = one
    var step = one
    for _ in range(1, _JYI_SERIES_TERMS):
        term = term * (half_x_sq / (step * step))
        series_sum = series_sum + term
        step = step + one
    return series_sum


def _i1_power_series[T: Numeric](x: T) -> T:
    """Convergent power series for `I1(x)` on `|x| < 15`."""
    var half_x = x * T.constant(0.5)
    var half_x_sq = half_x * half_x
    var one = T.one()
    var term = half_x
    var series_sum = term
    var step = one
    for _ in range(1, _JYI_SERIES_TERMS):
        var next_step = step + one
        term = term * (half_x_sq / (step * next_step))
        series_sum = series_sum + term
        step = next_step
    return series_sum


def bessel_i0[T: Numeric](x: T) -> T:
    """The order-0 modified Bessel function of the first kind, `I0(x)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: The point at which to evaluate `I0`.

    Returns:
        `I0(x)`.
    """
    var abs_x = x.abs()
    var threshold = T.constant(_JYI_ASYM_THRESHOLD)
    # 1 where |x| >= 15 (use asymptotic expansion), 0 where |x| < 15 (use series).
    var use_asymptotic = ge_indicator(abs_x, threshold)
    # Guard each branch's input into its own well-conditioned domain.
    var series_x = blend(use_asymptotic, T.one(), abs_x)
    var asymptotic_x = blend(use_asymptotic, abs_x, threshold)
    return blend(
        use_asymptotic,
        _bessel_i_asymptotic[0.0](asymptotic_x),
        _i0_power_series(series_x),
    )


def bessel_i1[T: Numeric](x: T) -> T:
    """The order-1 modified Bessel function of the first kind, `I1(x)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: The point at which to evaluate `I1`.

    Returns:
        `I1(x)`.
    """
    var abs_x = x.abs()
    var sign_x = T.one().copysign(x)
    var threshold = T.constant(_JYI_ASYM_THRESHOLD)
    # 1 where |x| >= 15 (use asymptotic expansion), 0 where |x| < 15 (use series).
    var use_asymptotic = ge_indicator(abs_x, threshold)
    # Guard each branch's input into its own well-conditioned domain.
    var series_x = blend(use_asymptotic, T.one(), abs_x)
    var asymptotic_x = blend(use_asymptotic, abs_x, threshold)
    var magnitude = blend(
        use_asymptotic,
        _bessel_i_asymptotic[4.0](asymptotic_x),
        _i1_power_series(series_x),
    )
    return sign_x * magnitude


def bessel_k0[T: Numeric](x: T) -> T:
    """The order-0 modified Bessel function of the second kind, `K0(x)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: The point at which to evaluate `K0`. Must be positive.

    Returns:
        `K0(x)`. Diverges as `x -> 0`.
    """
    var one = T.one()
    var threshold = T.constant(_K_ASYM_THRESHOLD)
    # 1 where x >= 8 (use asymptotic expansion), 0 where x < 8 (use series).
    var use_asymptotic = ge_indicator(x, threshold)
    # Guard each branch's input into its own well-conditioned domain.
    var series_x = blend(use_asymptotic, one, x)
    var asymptotic_x = blend(use_asymptotic, x, threshold)

    var half_x = series_x * T.constant(0.5)
    var half_x_sq = half_x * half_x
    var term = one
    var i0_sum = one
    var harmonic_weighted_sum = T.constant(0.0)
    var harmonic = T.constant(0.0)
    var step = one
    for _ in range(1, _K_SERIES_TERMS):
        term = term * (half_x_sq / (step * step))
        i0_sum = i0_sum + term
        harmonic = harmonic + one / step
        harmonic_weighted_sum = harmonic_weighted_sum + term * harmonic
        step = step + one
    var log_term = half_x.log() + T.constant(_EULER_GAMMA)
    var series_val = (-log_term) * i0_sum + harmonic_weighted_sum

    return blend(
        use_asymptotic,
        _bessel_k_asymptotic[0.0](asymptotic_x),
        series_val,
    )


def bessel_k1[T: Numeric](x: T) -> T:
    """The order-1 modified Bessel function of the second kind, `K1(x)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: The point at which to evaluate `K1`. Must be positive.

    Returns:
        `K1(x)`. Diverges as `x -> 0`.
    """
    var one = T.one()
    var threshold = T.constant(_K_ASYM_THRESHOLD)
    # 1 where x >= 8 (use asymptotic expansion), 0 where x < 8 (use series).
    var use_asymptotic = ge_indicator(x, threshold)
    # Guard each branch's input into its own well-conditioned domain.
    var series_x = blend(use_asymptotic, one, x)
    var asymptotic_x = blend(use_asymptotic, x, threshold)

    var half_x = series_x * T.constant(0.5)
    var half_x_sq = half_x * half_x
    var term = half_x
    var i1_sum = term
    var harmonic = one
    var harmonic_weighted_sum = term
    var step = one
    for _ in range(1, _K_SERIES_TERMS):
        var next_step = step + one
        term = term * (half_x_sq / (step * next_step))
        i1_sum = i1_sum + term
        var next_harmonic = harmonic + one / next_step
        harmonic_weighted_sum = harmonic_weighted_sum + term * (
            harmonic + next_harmonic
        )
        harmonic = next_harmonic
        step = next_step
    var log_term = half_x.log() + T.constant(_EULER_GAMMA)
    var series_val = (
        log_term * i1_sum
        + one / series_x
        - T.constant(0.5) * harmonic_weighted_sum
    )

    return blend(
        use_asymptotic,
        _bessel_k_asymptotic[4.0](asymptotic_x),
        series_val,
    )
