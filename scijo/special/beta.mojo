# ===----------------------------------------------------------------------=== #
# SciJo: Beta function for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Beta Function (`scijo.special.beta`)
=======================================
`beta(a, b) = Gamma(a)*Gamma(b)/Gamma(a+b)`, built on `lngamma` so it stays
accurate (and finite) for arguments where `Gamma` itself would overflow.
Domain: `a > 0` and `b > 0`.
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.special.gamma import lngamma
from scijo.types import Numeric

# ===----------------------------------------------------------------------=== #
# Beta function
# ===----------------------------------------------------------------------=== #


def lnbeta[T: Numeric](a: T, b: T) -> T:
    """The log of the beta function, `ln(B(a, b))`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        a: The first shape parameter. Must be positive.
        b: The second shape parameter. Must be positive.

    Returns:
        `ln(B(a, b))`.

    Examples:
        ```mojo
        from scijo.special import lnbeta

        var y = lnbeta(Float64(2.0), Float64(3.0))
        ```
    """
    return lngamma(a) + lngamma(b) - lngamma(a + b)


def beta[T: Numeric](a: T, b: T) -> T:
    """The beta function, `B(a, b) = Gamma(a)*Gamma(b)/Gamma(a+b)`.

    Parameters:
        T: A `Numeric` conformer (`Float64`, `Float32`, `SIMD`, `Dual`, ...).

    Args:
        a: The first shape parameter. Must be positive.
        b: The second shape parameter. Must be positive.

    Returns:
        `B(a, b)`.

    Examples:
        ```mojo
        from scijo.special import beta

        var y = beta(Float64(2.0), Float64(3.0))  # 1/12
        ```
    """
    return lnbeta(a, b).exp()
