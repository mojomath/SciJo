# ===----------------------------------------------------------------------=== #
# SciJo: Spherical Bessel functions for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Spherical Bessel Functions (`scijo.special.spherical_bessel`)
===============================================================
Spherical Bessel functions of the first kind `spherical_jn(n, x) = j_n(x)`
and second kind `spherical_yn(n, x) = y_n(x)` for non-negative integer
order `n`.

- `j_0(x) = sin(x)/x` and `j_1(x) = sin(x)/x^2 - cos(x)/x` (DLMF 10.49.2),
  using Taylor series near `x = 0` (DLMF 10.53.1) to prevent catastrophic
  cancellation and preserve exact `Dual` derivatives at `x = 0`.
- For `n >= 2`, `spherical_jn` uses the three-term recurrence
  `j_{k+1}(x) = ((2k + 1)/x) * j_k(x) - j_{k-1}(x)` (DLMF 10.51.1) forward
  for `|x| >= n` and Miller's downward recurrence for `|x| < n`, normalizing
  against whichever of `(j_0, j_1)` has larger magnitude so zeros of `j_0`
  (such as `x = pi`) never divide by zero.
- `y_0(x) = -cos(x)/x`, `y_1(x) = -cos(x)/x^2 - sin(x)/x`, and upward
  recurrence for `n >= 2` (always stable because `y_n` is the dominant
  solution).

References
----------
- NIST DLMF (https://dlmf.nist.gov/), 10.47, 10.49.2, 10.51.1, 10.53.1.
- Abramowitz & Stegun (1964), "Handbook of Mathematical Functions", 10.1.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.utils.numerics import nan

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.special.bessel_n import _from_nonneg_int, _integer_sqrt
from scijo.types import (
    Numeric,
    mask_ge,
    nonzero_or,
    select,
)

comptime _SPH_BESSEL_ACC: Int = 40
comptime _RESCALE_THRESHOLD: Float64 = 1e10
comptime _RESCALE_FACTOR: Float64 = 1e-10


def _spherical_j0[T: Numeric](x: T) -> T:
    """`j_0(x) = sin(x) / x`, with 4-term Taylor series for `|x| < 1e-3`."""
    var one = T.one()
    var ax = x.abs()
    var use_taylor = one - mask_ge(ax, T.constant(1e-3))
    var x2 = x * x
    # DLMF 10.53.1: 1 - x^2/6 + x^4/120 - x^6/5040.
    var taylor = one - x2 * (
        T.constant(1.0 / 6.0)
        - x2 * (T.constant(1.0 / 120.0) - x2 * T.constant(1.0 / 5040.0))
    )
    var safe_x = select(use_taylor, one, x)
    var direct = safe_x.sin() / safe_x
    return select(use_taylor, taylor, direct)


def _spherical_j1[T: Numeric](x: T) -> T:
    """`j_1(x) = sin(x)/x^2 - cos(x)/x`, with 5-term Taylor series for
    `|x| < 0.05` to avoid catastrophic cancellation near `x = 0`.
    """
    var one = T.one()
    var ax = x.abs()
    var use_taylor = one - mask_ge(ax, T.constant(0.05))
    var x2 = x * x
    # DLMF 10.53.1: (x/3) * (1 - x^2/10 + x^4/280 - x^6/15120 + x^8/1330560).
    var taylor = (
        x
        * T.constant(1.0 / 3.0)
        * (
            one
            - x2
            * (
                T.constant(1.0 / 10.0)
                - x2
                * (
                    T.constant(1.0 / 280.0)
                    - x2
                    * (
                        T.constant(1.0 / 15120.0)
                        - x2 * T.constant(1.0 / 1330560.0)
                    )
                )
            )
        )
    )
    var safe_x = select(use_taylor, one, x)
    var inv_x = one / safe_x
    var direct = (safe_x.sin() * inv_x - safe_x.cos()) * inv_x
    return select(use_taylor, taylor, direct)


def spherical_jn[T: Numeric](n: Int, x: T) -> T:
    """Spherical Bessel function of the first kind, `j_n(x)` (DLMF 10.47).

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        n: Non-negative integer order.
        x: Argument.

    Returns:
        `j_n(x)`, or `NaN` if `n < 0`.

    Examples:
        ```mojo
        from scijo.special import spherical_jn

        var y = spherical_jn(2, Float64(1.5))
        ```
    """
    if n < 0:
        return T.constant(nan[DType.float64]())
    if n == 0:
        return _spherical_j0(x)
    if n == 1:
        return _spherical_j1(x)

    var zero = T.constant(0.0)
    var one = T.one()
    var two = T.constant(2.0)

    var abs_x = x.abs()
    # DLMF 10.47.14: j_n(-x) = (-1)^n * j_n(x).
    var parity_sign = one.copysign(x) if n % 2 == 1 else one
    # 1 where x == 0 (for n >= 2, j_n(0) = 0), 0 otherwise.
    var is_zero = mask_ge(zero, abs_x)
    var positive_x = select(is_zero, one, abs_x)

    # 1 where |x| >= n (forward recurrence is stable), 0 where |x| < n (Miller).
    var order_as_t = _from_nonneg_int[T](n)
    var use_forward = mask_ge(positive_x, order_as_t)

    # Forward recurrence (DLMF 10.51.1): j_{k+1} = ((2k + 1)/x)*j_k - j_{k-1}.
    var forward_x = select(use_forward, positive_x, order_as_t + one)
    var inv_fx = one / forward_x
    var prev_val = _spherical_j0(forward_x)
    var curr_val = _spherical_j1(forward_x)
    var two_k_plus_1 = T.constant(3.0)
    for _ in range(1, n):
        var next_val = (two_k_plus_1 * inv_fx) * curr_val - prev_val
        prev_val = curr_val
        curr_val = next_val
        two_k_plus_1 = two_k_plus_1 + two

    # Miller's downward recurrence: j_{k-1} = ((2k + 1)/x)*j_k - j_{k+1}.
    var miller_x = select(use_forward, one, positive_x)
    var inv_mx = one / miller_x
    var extra = 20 if _integer_sqrt(
        _SPH_BESSEL_ACC * n
    ) < 20 else _integer_sqrt(_SPH_BESSEL_ACC * n)
    var start_order = n + extra
    var rescale_threshold = T.constant(_RESCALE_THRESHOLD)
    var rescale_factor = T.constant(_RESCALE_FACTOR)

    var higher_val = zero  # j_{k+1}
    var current_val = one  # j_k
    var target_val = zero
    var coeff = _from_nonneg_int[T](2 * start_order + 1)
    for k in range(start_order, 0, -1):
        # At loop entry, current_val ~ j_k and higher_val ~ j_{k+1}.
        if k == n:
            target_val = current_val
        var lower_val = (coeff * inv_mx) * current_val - higher_val
        higher_val = current_val
        current_val = lower_val
        # Rescale to prevent overflow without changing normalized ratios.
        var needs_rescale = mask_ge(current_val.abs(), rescale_threshold)
        var scale = select(needs_rescale, rescale_factor, one)
        current_val = current_val * scale
        higher_val = higher_val * scale
        target_val = target_val * scale
        coeff = coeff - two

    # After the loop, current_val ~ j_0 and higher_val ~ j_1.
    # Normalize against whichever of (j_0, j_1) has larger magnitude so zeros
    # of j_0 (e.g. x = pi) never divide by zero.
    var j0_ref = _spherical_j0(miller_x)
    var j1_ref = _spherical_j1(miller_x)
    var use_j0_norm = mask_ge(current_val.abs(), higher_val.abs())
    var norm = select(
        use_j0_norm,
        j0_ref / nonzero_or(current_val),
        j1_ref / nonzero_or(higher_val),
    )
    var miller_val = target_val * norm

    var result = select(use_forward, curr_val, miller_val)
    result = select(is_zero, zero, result)
    return parity_sign * result


def spherical_yn[T: Numeric](n: Int, x: T) -> T:
    """Spherical Bessel function of the second kind, `y_n(x)` (DLMF 10.47).

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        n: Non-negative integer order.
        x: Argument (diverges as `x -> 0`).

    Returns:
        `y_n(x)`, or `NaN` if `n < 0`.

    Examples:
        ```mojo
        from scijo.special import spherical_yn

        var y = spherical_yn(2, Float64(1.5))
        ```
    """
    if n < 0:
        return T.constant(nan[DType.float64]())

    var one = T.one()
    var inv_x = one / x
    var y0 = -x.cos() * inv_x
    if n == 0:
        return y0

    var y1 = (-x.cos() * inv_x - x.sin()) * inv_x
    if n == 1:
        return y1

    # Upward recurrence (DLMF 10.51.1): y_{k+1} = ((2k + 1)/x)*y_k - y_{k-1}.
    var two = T.constant(2.0)
    var prev_val = y0
    var curr_val = y1
    var two_k_plus_1 = T.constant(3.0)
    for _ in range(1, n):
        var next_val = (two_k_plus_1 * inv_x) * curr_val - prev_val
        prev_val = curr_val
        curr_val = next_val
        two_k_plus_1 = two_k_plus_1 + two
    return curr_val
