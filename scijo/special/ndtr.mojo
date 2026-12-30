# ===----------------------------------------------------------------------=== #
# SciJo: Standard normal CDF, log-CDF, and quantile for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Standard Normal Distribution (`scijo.special.ndtr`)
=====================================================
`ndtr(x) = Phi(x)`, `log_ndtr(x) = ln(Phi(x))`, and `ndtri(p) = Phi^{-1}(p)`
for the standard normal distribution `N(0, 1)`.

- `ndtr` evaluates `0.5 * erfc(-x / sqrt(2))` directly so the left tail stays
  accurate without `1 - Phi(-x)` cancellation.
- `log_ndtr` splits into three regimes:
  - `x > 2`: `log1p(-0.5 * erfc(x / sqrt(2)))` via Goldberg (1991) Theorem 4.
  - `-10 <= x <= 2`: `ln(0.5 * erfc(-x / sqrt(2)))`.
  - `x < -10`: `-x^2/2 - 0.5*ln(2*pi) - ln(-x) - log1p(cf(x^2))`, using the
    Laplace continued fraction (DLMF 7.9.3 / A&S 7.1.14) so it stays accurate
    to full `Float64` precision for arbitrarily negative `x` without `erfc`
    underflow.
- `ndtri` delegates to `erfcinv` symmetrically around `p = 0.5`.

References
----------
- Abramowitz & Stegun (1964), "Handbook of Mathematical Functions", 7.1.14,
  26.2.12, 26.2.29.
- NIST DLMF (https://dlmf.nist.gov/), 7.9.3 (Laplace continued fraction for
  `erfc`).
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.special.erf import erfc, erfcinv
from scijo.special.info import _log1p
from scijo.types import (
    Numeric,
    mask_ge,
    select,
)

# Precomputed compile-time constants (no runtime Float64 math in Float32).
comptime _INV_SQRT_2: Float64 = 0.70710678118654752440  # 1 / sqrt(2)
comptime _SQRT_2: Float64 = 1.41421356237309504880  # sqrt(2)
comptime _HALF_LOG_TWO_PI: Float64 = 0.91893853320467274178  # 0.5 * ln(2 * pi)

# ===----------------------------------------------------------------------=== #
# Standard normal CDF, log-CDF, and inverse CDF
# ===----------------------------------------------------------------------=== #


def ndtr[T: Numeric](x: T) -> T:
    """Standard normal cumulative distribution function `Phi(x)`.

    Computed directly as `0.5 * erfc(-x / sqrt(2))` (A&S 26.2.29) so the
    left tail remains accurate without `1 - Phi(-x)` cancellation.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: Quantile at which to evaluate `Phi`.

    Returns:
        `Phi(x)`, in `[0, 1]`.

    Examples:
        ```mojo
        from scijo.special import ndtr

        var p = ndtr(Float64(0.0))  # 0.5
        ```
    """
    return T.constant(0.5) * erfc(T.constant(-_INV_SQRT_2) * x)


def log_ndtr[T: Numeric](x: T) -> T:
    """Natural logarithm of the standard normal CDF, `ln(Phi(x))`.

    Accurate across all real `x`, including the deep left tail `x << -10`
    where `ndtr(x)` underflows to `0` and the right tail `x > 2` where
    `ndtr(x)` approaches `1`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: Quantile at which to evaluate `ln(Phi)`.

    Returns:
        `ln(Phi(x))`.

    Examples:
        ```mojo
        from scijo.special import log_ndtr

        var lp = log_ndtr(Float64(-50.0))
        ```
    """
    var one = T.one()
    var half = T.constant(0.5)

    # Disjoint regime masks: deep left (x < -10), right (x > 2), middle [-10, 2].
    var is_left = one - mask_ge(x, T.constant(-10.0))  # 1 where x < -10
    var is_right = one - mask_ge(T.constant(2.0), x)  # 1 where x > 2
    var is_mid = one - (is_left + is_right)

    # Right tail (x > 2): ln(1 - 0.5 * erfc(x / sqrt(2))).
    var right_x = select(is_right, x, T.constant(3.0))
    var right_val = _log1p(-half * erfc(T.constant(_INV_SQRT_2) * right_x))

    # Middle regime (-10 <= x <= 2): ln(0.5 * erfc(-x / sqrt(2))).
    var mid_x = select(is_mid, x, T.constant(0.0))
    var mid_val = (half * erfc(T.constant(-_INV_SQRT_2) * mid_x)).log()

    # Deep left tail (x < -10): Laplace continued fraction (DLMF 7.9.3) with
    # z = -x / sqrt(2), 2*z^2 = x^2:
    #   Phi(x) = exp(-x^2/2) / (sqrt(2*pi)*(-x)) * 1 / (1 + cf(x^2)),
    # where cf = 1/(x^2 + 2/(1 + 3/(x^2 + 4/(1 + ...)))).
    var left_x = select(is_left, x, T.constant(-10.0))
    var x2 = left_x * left_x
    var cf = T.constant(0.0)
    comptime for k in range(20, 0, -1):
        comptime if k % 2 == 1:
            cf = T.constant(Float64(k)) / (x2 + cf)
        else:
            cf = T.constant(Float64(k)) / (one + cf)
    var left_val = (
        -half * x2 - T.constant(_HALF_LOG_TWO_PI) - (-left_x).log() - _log1p(cf)
    )

    var result = select(is_right, right_val, mid_val)
    return select(is_left, left_val, result)


def ndtri[T: Numeric](p: T) -> T:
    """Inverse standard normal CDF (probit / quantile function), `Phi^{-1}(p)`.

    Computed symmetrically via `erfcinv` as `-sqrt(2) * erfcinv(2 * p)` for
    `p <= 0.5` and `sqrt(2) * erfcinv(2 * (1 - p))` for `p > 0.5`, preserving
    accuracy in both tails. Returns `-Inf` at `p == 0`, `+Inf` at `p == 1`,
    and `NaN` outside `[0, 1]`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        p: Probability in `[0, 1]`.

    Returns:
        `x` such that `ndtr(x) == p`.

    Examples:
        ```mojo
        from scijo.special import ndtri

        var z = ndtri(Float64(0.975))  # 1.959963984540054...
        ```
    """
    var zero = T.constant(0.0)
    var half = T.constant(0.5)
    var one = T.one()
    var two = T.constant(2.0)

    var is_zero = mask_ge(zero, p.abs())  # 1 at p == 0 -> -Inf
    var is_one = mask_ge(zero, (p - one).abs())  # 1 at p == 1 -> +Inf
    var is_below = mask_ge(zero, p) * (one - is_zero)
    var is_above = mask_ge(p, one) * (one - is_one)
    var is_outside = is_below + is_above
    var is_special = is_zero + is_one + is_outside

    # 1 where p > 0.5 (fold to 1 - p, exact by Sterbenz), 0 where p <= 0.5.
    var is_upper = one - mask_ge(half, p)
    var folded_p = select(is_upper, one - p, p)
    var safe_arg = select(is_special, one, two * folded_p)
    var sign = select(is_upper, one, -one)

    var interior = sign * T.constant(_SQRT_2) * erfcinv(safe_arg)
    # Additive -Inf at 0, +Inf at 1, and NaN outside [0, 1].
    var result = interior - is_zero / (one - is_zero) + is_one / (one - is_one)
    return result + zero / (one - is_outside)
