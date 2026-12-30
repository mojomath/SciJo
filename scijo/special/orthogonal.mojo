# ===----------------------------------------------------------------------=== #
# SciJo: Classical orthogonal polynomials
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Orthogonal Polynomials (`scijo.special.orthogonal`)
=====================================================
Classical orthogonal polynomials evaluated via their standard three-term
recurrence relations (DLMF 18.9, Table 18.9.1).

- `eval_chebyt`: Chebyshev polynomials of the first kind `T_n(x)`
- `eval_chebyu`: Chebyshev polynomials of the second kind `U_n(x)`
- `eval_hermite`: Physicists' Hermite polynomials `H_n(x)`
- `eval_hermitenorm`: Probabilists' Hermite polynomials `He_n(x)`
- `eval_laguerre`: Laguerre polynomials `L_n(x)`
- `eval_genlaguerre`: Generalized Laguerre polynomials `L_n^(alpha)(x)`
- `eval_jacobi`: Jacobi polynomials `P_n^(alpha, beta)(x)`
- `eval_gegenbauer`: Gegenbauer (ultraspherical) polynomials `C_n^(alpha)(x)`

All functions are generic over `scijo.types.Numeric`, branchless on `T`,
SIMD-wide, GPU-safe, and `Dual`-differentiable. Negative degrees return `NaN`.

References
----------
- NIST Digital Library of Mathematical Functions (https://dlmf.nist.gov/),
  Section 18.9, Table 18.9.1 and Eq. 18.9.2.
- Abramowitz & Stegun (1964), "Handbook of Mathematical Functions",
  Chapter 22, Section 22.7.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.utils.numerics import nan

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.types import Numeric


# ===----------------------------------------------------------------------=== #
# Chebyshev polynomials
# ===----------------------------------------------------------------------=== #


def eval_chebyt[T: Numeric](n: Int, x: T) -> T:
    """Chebyshev polynomial of the first kind `T_n(x)`.

    Evaluated via `T_{k+1}(x) = 2*x*T_k(x) - T_{k-1}(x)` starting from
    `T_0(x) = 1`, `T_1(x) = x` (DLMF Table 18.9.1).

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        n: Non-negative integer degree.
        x: Evaluation point.

    Returns:
        `T_n(x)`, or `NaN` if `n < 0`.

    Examples:
        ```mojo
        from scijo.special import eval_chebyt

        var y = eval_chebyt(3, Float64(0.5))  # 4*0.5^3 - 3*0.5 == -1.0
        ```
    """
    if n < 0:
        return T.constant(nan[DType.float64]())
    if n == 0:
        return T.one()
    if n == 1:
        return x

    var two_x = T.constant(2.0) * x
    var prev = T.one()
    var curr = x
    for _ in range(1, n):
        var nxt = two_x * curr - prev
        prev = curr
        curr = nxt
    return curr


def eval_chebyu[T: Numeric](n: Int, x: T) -> T:
    """Chebyshev polynomial of the second kind `U_n(x)`.

    Evaluated via `U_{k+1}(x) = 2*x*U_k(x) - U_{k-1}(x)` starting from
    `U_0(x) = 1`, `U_1(x) = 2*x` (DLMF Table 18.9.1).

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        n: Non-negative integer degree.
        x: Evaluation point.

    Returns:
        `U_n(x)`, or `NaN` if `n < 0`.

    Examples:
        ```mojo
        from scijo.special import eval_chebyu

        var y = eval_chebyu(2, Float64(0.5))  # 4*0.5^2 - 1 == 0.0
        ```
    """
    if n < 0:
        return T.constant(nan[DType.float64]())
    if n == 0:
        return T.one()

    var two_x = T.constant(2.0) * x
    if n == 1:
        return two_x

    var prev = T.one()
    var curr = two_x
    for _ in range(1, n):
        var nxt = two_x * curr - prev
        prev = curr
        curr = nxt
    return curr


# ===----------------------------------------------------------------------=== #
# Hermite polynomials
# ===----------------------------------------------------------------------=== #


def eval_hermite[T: Numeric](n: Int, x: T) -> T:
    """Physicists' Hermite polynomial `H_n(x)`.

    Evaluated via `H_{k+1}(x) = 2*x*H_k(x) - 2*k*H_{k-1}(x)` starting from
    `H_0(x) = 1`, `H_1(x) = 2*x` (DLMF Table 18.9.1).

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        n: Non-negative integer degree.
        x: Evaluation point.

    Returns:
        `H_n(x)`, or `NaN` if `n < 0`.

    Examples:
        ```mojo
        from scijo.special import eval_hermite

        var y = eval_hermite(2, Float64(1.0))  # 4*1^2 - 2 == 2.0
        ```
    """
    if n < 0:
        return T.constant(nan[DType.float64]())
    if n == 0:
        return T.one()

    var two = T.constant(2.0)
    var two_x = two * x
    if n == 1:
        return two_x

    var prev = T.one()
    var curr = two_x
    var two_k = two
    for _ in range(1, n):
        var nxt = two_x * curr - two_k * prev
        prev = curr
        curr = nxt
        two_k = two_k + two
    return curr


def eval_hermitenorm[T: Numeric](n: Int, x: T) -> T:
    """Probabilists' Hermite polynomial `He_n(x)`.

    Evaluated via `He_{k+1}(x) = x*He_k(x) - k*He_{k-1}(x)` starting from
    `He_0(x) = 1`, `He_1(x) = x` (DLMF Table 18.9.1).

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        n: Non-negative integer degree.
        x: Evaluation point.

    Returns:
        `He_n(x)`, or `NaN` if `n < 0`.

    Examples:
        ```mojo
        from scijo.special import eval_hermitenorm

        var y = eval_hermitenorm(2, Float64(1.0))  # 1^2 - 1 == 0.0
        ```
    """
    if n < 0:
        return T.constant(nan[DType.float64]())
    if n == 0:
        return T.one()
    if n == 1:
        return x

    var one = T.one()
    var prev = one
    var curr = x
    var step = one
    for _ in range(1, n):
        var nxt = x * curr - step * prev
        prev = curr
        curr = nxt
        step = step + one
    return curr


# ===----------------------------------------------------------------------=== #
# Laguerre polynomials
# ===----------------------------------------------------------------------=== #


def eval_laguerre[T: Numeric](n: Int, x: T) -> T:
    """Laguerre polynomial `L_n(x)`.

    Evaluated via `(k+1)*L_{k+1}(x) = (2k + 1 - x)*L_k(x) - k*L_{k-1}(x)`
    starting from `L_0(x) = 1`, `L_1(x) = 1 - x` (DLMF Table 18.9.1).

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        n: Non-negative integer degree.
        x: Evaluation point.

    Returns:
        `L_n(x)`, or `NaN` if `n < 0`.

    Examples:
        ```mojo
        from scijo.special import eval_laguerre

        var y = eval_laguerre(2, Float64(1.0))  # 0.5*(1 - 4 + 2) == -0.5
        ```
    """
    if n < 0:
        return T.constant(nan[DType.float64]())
    if n == 0:
        return T.one()

    var one = T.one()
    var l1 = one - x
    if n == 1:
        return l1

    var prev = one
    var curr = l1
    var step = one
    for _ in range(1, n):
        var next_step = step + one
        var nxt = ((step + next_step - x) * curr - step * prev) / next_step
        prev = curr
        curr = nxt
        step = next_step
    return curr


def eval_genlaguerre[T: Numeric](n: Int, alpha: T, x: T) -> T:
    """Generalized (associated) Laguerre polynomial `L_n^(alpha)(x)`.

    Evaluated via
    `(k+1)*L_{k+1}^(alpha)(x) = (2k + 1 + alpha - x)*L_k^(alpha)(x)
    - (k + alpha)*L_{k-1}^(alpha)(x)` starting from `L_0^(alpha)(x) = 1`,
    `L_1^(alpha)(x) = 1 + alpha - x` (DLMF Table 18.9.1).

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        n: Non-negative integer degree.
        alpha: Parameter `alpha`.
        x: Evaluation point.

    Returns:
        `L_n^(alpha)(x)`, or `NaN` if `n < 0`.

    Examples:
        ```mojo
        from scijo.special import eval_genlaguerre

        var y = eval_genlaguerre(2, Float64(1.0), Float64(0.5))
        ```
    """
    if n < 0:
        return T.constant(nan[DType.float64]())
    if n == 0:
        return T.one()

    var one = T.one()
    var l1 = one + alpha - x
    if n == 1:
        return l1

    var prev = one
    var curr = l1
    var step = one
    for _ in range(1, n):
        var next_step = step + one
        var nxt = (
            (step + next_step + alpha - x) * curr - (step + alpha) * prev
        ) / next_step
        prev = curr
        curr = nxt
        step = next_step
    return curr


# ===----------------------------------------------------------------------=== #
# Jacobi and Gegenbauer polynomials
# ===----------------------------------------------------------------------=== #


def eval_jacobi[T: Numeric](n: Int, alpha: T, beta: T, x: T) -> T:
    """Jacobi polynomial `P_n^(alpha, beta)(x)`.

    Evaluated via the standard three-term recurrence (DLMF 18.9.2) starting
    from `P_0 = 1`, `P_1 = 0.5*(alpha - beta) + (1 + 0.5*(alpha + beta))*x`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        n: Non-negative integer degree.
        alpha: First parameter (`alpha > -1`).
        beta: Second parameter (`beta > -1`).
        x: Evaluation point.

    Returns:
        `P_n^(alpha, beta)(x)`, or `NaN` if `n < 0`.

    Examples:
        ```mojo
        from scijo.special import eval_jacobi

        var y = eval_jacobi(2, Float64(0.5), Float64(1.0), Float64(0.25))
        ```
    """
    if n < 0:
        return T.constant(nan[DType.float64]())
    if n == 0:
        return T.one()

    var half = T.constant(0.5)
    var one = T.one()
    var two = T.constant(2.0)
    var ab = alpha + beta
    var p1 = half * (alpha - beta) + (one + half * ab) * x
    if n == 1:
        return p1

    var a2_minus_b2 = alpha * alpha - beta * beta
    var prev = one
    var curr = p1
    var step = one
    for _ in range(1, n):
        var next_step = step + one
        var two_k_ab = two * step + ab
        var two_k_ab_p1 = two_k_ab + one
        var two_k_ab_p2 = two_k_ab + two
        var denom = two * next_step * (next_step + ab) * two_k_ab
        var c1 = two_k_ab_p1 * (two_k_ab * two_k_ab_p2 * x + a2_minus_b2)
        var c2 = two * (step + alpha) * (step + beta) * two_k_ab_p2
        var nxt = (c1 * curr - c2 * prev) / denom
        prev = curr
        curr = nxt
        step = next_step
    return curr


def eval_gegenbauer[T: Numeric](n: Int, alpha: T, x: T) -> T:
    """Gegenbauer (ultraspherical) polynomial `C_n^(alpha)(x)`.

    Evaluated via
    `(k+1)*C_{k+1}^(alpha)(x) = 2*(k + alpha)*x*C_k^(alpha)(x)
    - (k + 2*alpha - 1)*C_{k-1}^(alpha)(x)` starting from `C_0^(alpha)(x) = 1`,
    `C_1^(alpha)(x) = 2*alpha*x` (DLMF Table 18.9.1).

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        n: Non-negative integer degree.
        alpha: Parameter `alpha`.
        x: Evaluation point.

    Returns:
        `C_n^(alpha)(x)`, or `NaN` if `n < 0`.

    Examples:
        ```mojo
        from scijo.special import eval_gegenbauer

        var y = eval_gegenbauer(2, Float64(1.0), Float64(0.5))
        ```
    """
    if n < 0:
        return T.constant(nan[DType.float64]())
    if n == 0:
        return T.one()

    var one = T.one()
    var two = T.constant(2.0)
    var c1 = two * alpha * x
    if n == 1:
        return c1

    var two_alpha_m1 = two * alpha - one
    var prev = one
    var curr = c1
    var step = one
    for _ in range(1, n):
        var next_step = step + one
        var nxt = (
            two * (step + alpha) * x * curr - (step + two_alpha_m1) * prev
        ) / next_step
        prev = curr
        curr = nxt
        step = next_step
    return curr
