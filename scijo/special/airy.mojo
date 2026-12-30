# ===----------------------------------------------------------------------=== #
# SciJo: Airy functions for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Airy Functions (`scijo.special.airy`)
========================================
`airy_ai(x) = Ai(x)` and `airy_bi(x) = Bi(x)`, the two independent
solutions of `y'' = x*y`. Uses the fixed-iteration convergent power series
(A&S 10.4.2-10.4.3) for `-9 <= x < 6`, and an asymptotic expansion
(A&S 10.4.59, 10.4.63-10.4.66, in the decaying/growing-exponential form for
`x >= 6` and the oscillatory form for `x < -9`) elsewhere - the series itself
converges everywhere, but for `x >= 6` resolving `Ai`'s exponential decay out
of `f` and `g`'s exponentially large individual terms loses too much precision
to cancellation, and for `x <= -9` it needs more terms than stay numerically
stable at `f64`.

References
----------
- Abramowitz & Stegun, "Handbook of Mathematical Functions", 10.4.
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

# Precomputed mathematical constants (compile-time literals so GPU targets
# without Float64 sqrt never emit runtime Float64 math).
comptime _SQRT_PI: Float64 = 1.772453850905516  # sqrt(pi)
comptime _TWO_SQRT_PI: Float64 = 3.5449077018110318  # 2 * sqrt(pi)
comptime _INV_SQRT_PI: Float64 = 0.5641895835477563  # 1 / sqrt(pi)
comptime _SQRT_THREE: Float64 = 1.7320508075688772  # sqrt(3)
comptime _QUARTER_PI: Float64 = pi / 4.0

comptime _AIRY_C1: Float64 = 0.35502805388781733
comptime _AIRY_C2: Float64 = 0.25881940379280677
comptime _AIRY_POS_THRESHOLD: Float64 = 6.0
comptime _AIRY_NEG_THRESHOLD: Float64 = -9.0
comptime _AIRY_SERIES_TERMS: Int = 50

# ===----------------------------------------------------------------------=== #
# Asymptotic-series coefficients (A&S 10.4.59): `u_0 = 1`,
# `u_k = (2k+1)(2k+3)...(6k-1) / (216^k * k!)`, shared by every branch.
# ===----------------------------------------------------------------------=== #
comptime _AIRY_U0: Float64 = 1.0
comptime _AIRY_U1: Float64 = 0.06944444444444445
comptime _AIRY_U2: Float64 = 0.037133487654320986
comptime _AIRY_U3: Float64 = 0.03799305912780064
comptime _AIRY_U4: Float64 = 0.05764919041266972
comptime _AIRY_U5: Float64 = 0.11609906402551541
comptime _AIRY_U6: Float64 = 0.2915913992307505
comptime _AIRY_U7: Float64 = 0.8776669695100169


def _airy_power_series_fg[T: Numeric](x: T) -> Tuple[T, T]:
    """The two power-series solutions of `y'' = x*y`: `even_series` (`f(0)=1,
    f'(0)=0`) and `odd_series` (`g(0)=0, g'(0)=1`), via the recurrence
    `a_n = a_{n-3} / (n*(n-1))` for `-9 <= x < 6`.
    """
    var x_cubed = x * x * x
    var one = T.one()
    var three = T.constant(3.0)
    var even_series = one
    var even_term = one
    var odd_series = x
    var odd_term = x
    var degree_f = three
    for _ in range(1, _AIRY_SERIES_TERMS):
        even_term = even_term * (x_cubed / (degree_f * (degree_f - one)))
        even_series = even_series + even_term
        var degree_g = degree_f + one
        odd_term = odd_term * (x_cubed / (degree_g * degree_f))
        odd_series = odd_series + odd_term
        degree_f = degree_f + three
    return (even_series^, odd_series^)


def _airy_asymptotic_pos_ai[T: Numeric](x: T) -> T:
    """`Ai(x)` for `x >= 6`, via A&S 10.4.59 (Horner form in `1/zeta`)."""
    var zeta = T.constant(2.0 / 3.0) * x * x.sqrt()
    var inv_zeta = T.one() / zeta
    var series_sum = T.constant(_AIRY_U0) + inv_zeta * (
        T.constant(-_AIRY_U1)
        + inv_zeta
        * (
            T.constant(_AIRY_U2)
            + inv_zeta
            * (
                T.constant(-_AIRY_U3)
                + inv_zeta
                * (
                    T.constant(_AIRY_U4)
                    + inv_zeta
                    * (
                        T.constant(-_AIRY_U5)
                        + inv_zeta
                        * (
                            T.constant(_AIRY_U6)
                            + inv_zeta * T.constant(-_AIRY_U7)
                        )
                    )
                )
            )
        )
    )
    var x_quarter_root = x.sqrt().sqrt()
    return (
        (-zeta).exp() / (T.constant(_TWO_SQRT_PI) * x_quarter_root) * series_sum
    )


def _airy_asymptotic_pos_bi[T: Numeric](x: T) -> T:
    """`Bi(x)` for `x >= 6`, via A&S 10.4.59 (Horner form in `1/zeta`)."""
    var zeta = T.constant(2.0 / 3.0) * x * x.sqrt()
    var inv_zeta = T.one() / zeta
    var series_sum = T.constant(_AIRY_U0) + inv_zeta * (
        T.constant(_AIRY_U1)
        + inv_zeta
        * (
            T.constant(_AIRY_U2)
            + inv_zeta
            * (
                T.constant(_AIRY_U3)
                + inv_zeta
                * (
                    T.constant(_AIRY_U4)
                    + inv_zeta
                    * (
                        T.constant(_AIRY_U5)
                        + inv_zeta
                        * (
                            T.constant(_AIRY_U6)
                            + inv_zeta * T.constant(_AIRY_U7)
                        )
                    )
                )
            )
        )
    )
    var x_quarter_root = x.sqrt().sqrt()
    return zeta.exp() / (T.constant(_SQRT_PI) * x_quarter_root) * series_sum


def _airy_asymptotic_neg[T: Numeric](x: T) -> Tuple[T, T]:
    """`(Ai(x), Bi(x))` for `x <= -9`, via A&S 10.4.63-10.4.66."""
    var neg_x = -x
    var zeta = T.constant(2.0 / 3.0) * neg_x * neg_x.sqrt()
    var inv_zeta = T.one() / zeta
    var inv_zeta_sq = inv_zeta * inv_zeta

    var even_sum = T.constant(_AIRY_U0) + inv_zeta_sq * (
        T.constant(-_AIRY_U2)
        + inv_zeta_sq
        * (T.constant(_AIRY_U4) + inv_zeta_sq * T.constant(-_AIRY_U6))
    )
    var odd_sum = inv_zeta * (
        T.constant(_AIRY_U1)
        + inv_zeta_sq
        * (
            T.constant(-_AIRY_U3)
            + inv_zeta_sq
            * (T.constant(_AIRY_U5) + inv_zeta_sq * T.constant(-_AIRY_U7))
        )
    )

    var neg_x_quarter_root = neg_x.sqrt().sqrt()
    var phase = zeta - T.constant(_QUARTER_PI)
    var norm = T.constant(_INV_SQRT_PI) / neg_x_quarter_root
    var cos_phase = phase.cos()
    var sin_phase = phase.sin()
    var ai = (cos_phase * even_sum + sin_phase * odd_sum) * norm
    var bi = (-(sin_phase * even_sum) + cos_phase * odd_sum) * norm
    return (ai^, bi^)


def airy_ai[T: Numeric](x: T) -> T:
    """The Airy function of the first kind, `Ai(x)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: The point at which to evaluate `Ai`.

    Returns:
        `Ai(x)`.

    Examples:
        ```mojo
        from scijo.special import airy_ai

        var y = airy_ai(Float64(0.0))  # 0.3550280538878172...
        ```
    """
    var one = T.one()
    var neg_threshold = T.constant(_AIRY_NEG_THRESHOLD)
    var pos_threshold = T.constant(_AIRY_POS_THRESHOLD)

    # Three mutually exclusive regime masks in {0, 1}:
    # x < -9 (oscillatory), -9 <= x < 6 (power series), x >= 6 (exponential).
    var is_oscillatory = one - ge_indicator(x, neg_threshold)
    var is_exponential = ge_indicator(x, pos_threshold)
    var is_series = (one - is_oscillatory) * (one - is_exponential)

    # Guard each branch's input into its own valid domain so inactive lanes
    # never take sqrt of negative numbers or overflow the power series.
    var oscillatory_x = blend(is_oscillatory, x, neg_threshold)
    var series_x = blend(is_series, x, T.constant(0.0))
    var exponential_x = blend(is_exponential, x, pos_threshold)

    var ai_oscillatory: T
    ai_oscillatory, _ = _airy_asymptotic_neg(oscillatory_x)
    var even_series: T
    var odd_series: T
    even_series, odd_series = _airy_power_series_fg(series_x)
    var ai_series = (
        T.constant(_AIRY_C1) * even_series - T.constant(_AIRY_C2) * odd_series
    )
    var ai_exponential = _airy_asymptotic_pos_ai(exponential_x)

    return (
        is_oscillatory * ai_oscillatory
        + is_series * ai_series
        + is_exponential * ai_exponential
    )


def airy_bi[T: Numeric](x: T) -> T:
    """The Airy function of the second kind, `Bi(x)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: The point at which to evaluate `Bi`.

    Returns:
        `Bi(x)`.

    Examples:
        ```mojo
        from scijo.special import airy_bi

        var y = airy_bi(Float64(0.0))  # 0.6149266274460007...
        ```
    """
    var one = T.one()
    var neg_threshold = T.constant(_AIRY_NEG_THRESHOLD)
    var pos_threshold = T.constant(_AIRY_POS_THRESHOLD)

    # Three mutually exclusive regime masks in {0, 1}:
    # x < -9 (oscillatory), -9 <= x < 6 (power series), x >= 6 (exponential).
    var is_oscillatory = one - ge_indicator(x, neg_threshold)
    var is_exponential = ge_indicator(x, pos_threshold)
    var is_series = (one - is_oscillatory) * (one - is_exponential)

    # Guard each branch's input into its own valid domain so inactive lanes
    # never take sqrt of negative numbers or overflow the power series.
    var oscillatory_x = blend(is_oscillatory, x, neg_threshold)
    var series_x = blend(is_series, x, T.constant(0.0))
    var exponential_x = blend(is_exponential, x, pos_threshold)

    var bi_oscillatory: T
    _, bi_oscillatory = _airy_asymptotic_neg(oscillatory_x)
    var even_series: T
    var odd_series: T
    even_series, odd_series = _airy_power_series_fg(series_x)
    var bi_series = T.constant(_SQRT_THREE) * (
        T.constant(_AIRY_C1) * even_series + T.constant(_AIRY_C2) * odd_series
    )
    var bi_exponential = _airy_asymptotic_pos_bi(exponential_x)

    return (
        is_oscillatory * bi_oscillatory
        + is_series * bi_series
        + is_exponential * bi_exponential
    )
