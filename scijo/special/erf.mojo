# ===----------------------------------------------------------------------=== #
# SciJo: Error function for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Error Function (`scijo.special.erf`)
=======================================
`erf(x)` and `erfc(x) = 1 - erf(x)`, delegating directly to `Numeric.erf` and
`Numeric.erfc` (which use 1-ULP `fdlibm` for `Float64`, `std.math` for other
floating-point SIMD types, and exact chain-rule derivatives for `Dual`).

References
----------
- Abramowitz & Stegun, "Handbook of Mathematical Functions", 7.1.
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.types import Numeric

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
