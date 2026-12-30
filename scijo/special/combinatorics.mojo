# ===----------------------------------------------------------------------=== #
# SciJo: Combinatorial and Pochhammer functions for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Combinatorics & Gamma Helpers (`scijo.special.combinatorics`)
================================================================
Continuous generalizations of combinatorial functions built on `gamma`,
`lngamma`, and `gammasgn`.

- `factorial(x) = Gamma(x + 1)`
- `comb(n, k) = Gamma(n + 1) / (Gamma(k + 1) * Gamma(n - k + 1))`
- `perm(n, k) = Gamma(n + 1) / Gamma(n - k + 1)`
- `poch(z, m) = Gamma(z + m) / Gamma(z)` (Pochhammer rising factorial)

All functions are generic over `scijo.types.Numeric` and branchless.

References
----------
- NIST DLMF (https://dlmf.nist.gov/), 5.2.5 (Pochhammer symbol), 5.4.1
  (factorial), 1.2 (binomial coefficients).
- Abramowitz & Stegun (1964), "Handbook of Mathematical Functions", 6.1.22.
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.special.gamma import gamma, gammasgn, lngamma
from scijo.types import (
    Numeric,
    mask_ge,
    select,
)

# ===----------------------------------------------------------------------=== #
# Factorial, combinations, permutations, and Pochhammer symbol
# ===----------------------------------------------------------------------=== #


def factorial[T: Numeric](x: T) -> T:
    """Continuous generalized factorial `x! = Gamma(x + 1)` (DLMF 5.4.1).

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        x: Argument.

    Returns:
        `Gamma(x + 1)`.

    Examples:
        ```mojo
        from scijo.special import factorial

        var y = factorial(Float64(5.0))  # 120.0
        ```
    """
    return gamma(x + T.one())


def comb[T: Numeric](n: T, k: T) -> T:
    """Generalized binomial coefficient
    `C(n, k) = Gamma(n + 1) / (Gamma(k + 1) * Gamma(n - k + 1))`.

    Computed in log-space via `lngamma` to avoid intermediate overflow.
    Returns `0` when `k < 0` or `k > n`, and `NaN` when `n < 0`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        n: Total count (must satisfy `n >= 0` for finite non-NaN output).
        k: Selection count.

    Returns:
        `C(n, k)`, `0` if `k < 0` or `k > n`, or `NaN` if `n < 0`.

    Examples:
        ```mojo
        from scijo.special import comb

        var c = comb(Float64(5.0), Float64(2.0))  # 10.0
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()

    var is_n_neg = one - mask_ge(n, zero)  # 1 where n < 0
    var is_k_neg = one - mask_ge(k, zero)  # 1 where k < 0
    var is_k_gt_n = one - mask_ge(n, k)  # 1 where k > n
    var is_valid = (one - is_n_neg) * (one - is_k_neg) * (one - is_k_gt_n)

    # Guard lngamma inputs so invalid lanes evaluate lngamma(1) = 0.
    var safe_n = select(is_valid, n, zero)
    var safe_k = select(is_valid, k, zero)
    var safe_nk = select(is_valid, n - k, zero)

    var interior = (
        lngamma(safe_n + one) - lngamma(safe_k + one) - lngamma(safe_nk + one)
    ).exp()
    var result = select(is_valid, interior, zero)
    # Additive NaN injection where n < 0.
    return result + zero / (one - is_n_neg)


def perm[T: Numeric](n: T, k: T) -> T:
    """Generalized permutations `P(n, k) = Gamma(n + 1) / Gamma(n - k + 1)`.

    Computed in log-space via `lngamma` to avoid intermediate overflow.
    Returns `0` when `k < 0` or `k > n`, and `NaN` when `n < 0`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        n: Total count (must satisfy `n >= 0` for finite non-NaN output).
        k: Selection count.

    Returns:
        `P(n, k)`, `0` if `k < 0` or `k > n`, or `NaN` if `n < 0`.

    Examples:
        ```mojo
        from scijo.special import perm

        var p = perm(Float64(5.0), Float64(2.0))  # 20.0
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()

    var is_n_neg = one - mask_ge(n, zero)  # 1 where n < 0
    var is_k_neg = one - mask_ge(k, zero)  # 1 where k < 0
    var is_k_gt_n = one - mask_ge(n, k)  # 1 where k > n
    var is_valid = (one - is_n_neg) * (one - is_k_neg) * (one - is_k_gt_n)

    # Guard lngamma inputs so invalid lanes evaluate lngamma(1) = 0.
    var safe_n = select(is_valid, n, zero)
    var safe_nk = select(is_valid, n - k, zero)

    var interior = (lngamma(safe_n + one) - lngamma(safe_nk + one)).exp()
    var result = select(is_valid, interior, zero)
    # Additive NaN injection where n < 0.
    return result + zero / (one - is_n_neg)


def poch[T: Numeric](z: T, m: T) -> T:
    """Pochhammer symbol (rising factorial) `(z)_m = Gamma(z + m) / Gamma(z)`
    (DLMF 5.2.5, A&S 6.1.22).

    Handles `m == 0` (`1.0` for all `z`), negative non-integer `z` via
    `gammasgn`, and non-positive integer poles via the reflection identity
    `Gamma(z + m) / Gamma(z) = (-1)^m * Gamma(1 - z) / Gamma(1 - z - m)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        z: Base argument.
        m: Rising-factorial order.

    Returns:
        `(z)_m = Gamma(z + m) / Gamma(z)`.

    Examples:
        ```mojo
        from scijo.special import poch

        var y = poch(Float64(2.0), Float64(3.0))  # 2 * 3 * 4 = 24.0
        ```
    """
    var zero = T.constant(0.0)
    var one = T.one()
    var two = T.constant(2.0)

    var z_plus_m = z + m
    var is_m_zero = mask_ge(zero, m.abs())

    # Pole masks: 1 at non-positive integers (0, -1, -2, ...).
    var is_z_pole = mask_ge(zero, z) * mask_ge(zero, (z - z.floor()).abs())
    var is_zm_pole = mask_ge(zero, z_plus_m) * mask_ge(
        zero, (z_plus_m - z_plus_m.floor()).abs()
    )

    var is_both_poles = is_z_pole * is_zm_pole * (one - is_m_zero)
    var is_z_only_pole = is_z_pole * (one - is_zm_pole) * (one - is_m_zero)
    var is_zm_only_pole = (one - is_z_pole) * is_zm_pole * (one - is_m_zero)
    var is_special = is_m_zero + is_z_pole + is_zm_pole - is_z_pole * is_zm_pole

    # Regular case (neither z nor z + m is a non-positive integer):
    # (z)_m = gammasgn(z + m) * gammasgn(z) * exp(lngamma(z + m) - lngamma(z)).
    var safe_z = select(is_special, one, z)
    var safe_zm = select(is_special, one, z_plus_m)
    var regular_val = (
        gammasgn(safe_zm)
        * gammasgn(safe_z)
        * (lngamma(safe_zm) - lngamma(safe_z)).exp()
    )

    # Both poles (z = -n, z + m = -k with integer m):
    # Gamma(z + m) / Gamma(z) = (-1)^m * Gamma(1 - z) / Gamma(1 - z - m).
    var safe_1mz = select(is_both_poles, one - z, one)
    var safe_1mzm = select(is_both_poles, one - z_plus_m, one)
    var half_m = m.floor() * T.constant(0.5)
    var is_m_even = mask_ge(zero, (half_m - half_m.floor()).abs())
    var parity_m = two * is_m_even - one
    var both_poles_val = (
        parity_m * (lngamma(safe_1mz) - lngamma(safe_1mzm)).exp()
    )

    var result = select(is_both_poles, both_poles_val, regular_val)
    result = select(is_z_only_pole, zero, result)
    result = select(is_m_zero, one, result)
    # Additive +Inf injection when z + m is a pole and z is not.
    return result + is_zm_only_pole / (one - is_zm_only_pole)
