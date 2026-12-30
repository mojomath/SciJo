# ===----------------------------------------------------------------------=== #
# SciJo: Digamma function for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Digamma Function (`scijo.special.psi`)
=========================================
`digamma(x) = d/dx[ln(Gamma(x))]`, via the recurrence
`psi(x) = psi(x+1) - 1/x` to shift into the asymptotic-series region
(`x >= 10`), with the reflection formula
`psi(1-x) - psi(x) = pi*cot(pi*x)` for `x <= 0`.

References
----------
- Abramowitz & Stegun, "Handbook of Mathematical Functions", 6.3.5, 6.3.18.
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
    select,
    mask_ge,
    nonzero_or,
)

# ===----------------------------------------------------------------------=== #
# Digamma
# ===----------------------------------------------------------------------=== #


def digamma[T: Numeric](x: T) -> T:
    """The digamma function, `psi(x) = d/dx[ln(Gamma(x))]`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: The point at which to evaluate `psi`.

    Returns:
        `psi(x)`. Returns `nan` at the poles (non-positive integers).

    Examples:
        ```mojo
        from scijo.special import digamma

        var y = digamma(Float64(1.0))  # -0.5772156649... (-gamma_EM)
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()

    # Branchless domain and pole masks (each in {0, 1}).
    var is_nonpositive = mask_ge(zero, x)  # 1 if x <= 0
    var is_positive = one - is_nonpositive  # 1 if x > 0
    var is_integer = mask_ge(zero, (x - x.floor()).abs())  # 1 if x is int
    var is_pole = is_nonpositive * is_integer  # 1 at 0, -1, -2, ...

    # Reflect x <= 0 to 1 - x >= 1 so shifted starts strictly positive.
    var shifted = select(is_positive, x, one - x)
    var shift_correction = zero

    # Fixed 10-step upward recurrence: any shifted > 0 reaches >= 10 in <= 10 steps.
    var shift_threshold = T.constant(10.0)
    comptime for _ in range(10):
        # 1 while shifted < 10, 0 once shifted >= 10.
        var needs_shift = one - mask_ge(shifted, shift_threshold)
        shift_correction = shift_correction - needs_shift / shifted
        shifted = shifted + needs_shift

    # Asymptotic series (A&S 6.3.18) in powers of 1/shifted, Bernoulli-number
    # coefficients B2=1/6, B4=-1/30, B6=1/42, B8=-1/30, B10=5/66, B12=-691/2730.
    var inv_shifted = one / shifted
    var inv_shifted_sq = inv_shifted * inv_shifted
    var positive_result = (
        shift_correction
        + shifted.log()
        - T.constant(0.5) * inv_shifted
        - inv_shifted_sq
        * (
            T.constant(1.0 / 12.0)
            - inv_shifted_sq
            * (
                T.constant(1.0 / 120.0)
                - inv_shifted_sq
                * (
                    T.constant(1.0 / 252.0)
                    - inv_shifted_sq
                    * (
                        T.constant(1.0 / 240.0)
                        - inv_shifted_sq
                        * (
                            T.constant(1.0 / 132.0)
                            - inv_shifted_sq * T.constant(691.0 / 32760.0)
                        )
                    )
                )
            )
        )
    )

    # Guard cot(pi*x) so positive lanes and poles evaluate safely at x = 0.5.
    var skip_reflection = is_positive + is_pole
    var reflection_arg = select(skip_reflection, T.constant(0.5), x)
    var pi_x = T.constant(pi) * reflection_arg
    var cotangent_term = T.constant(pi) * pi_x.cos() / nonzero_or(pi_x.sin())
    var reflected_result = positive_result - cotangent_term

    # Select direct result for x > 0, reflected result for x <= 0.
    var result = select(is_positive, positive_result, reflected_result)
    # Additive NaN injection at non-positive integers (0/1=0 off poles, 0/0=NaN on poles).
    return result + zero / (one - is_pole)
