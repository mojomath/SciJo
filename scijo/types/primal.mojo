# ===----------------------------------------------------------------------=== #
# SciJo: Primal conformer for scijo.types
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Primal (`scijo.types.primal`)
================================
A thin, zero-cost wrapper over `SIMD[dtype, width]` conforming to
`Numeric`.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import (
    ceil,
    copysign,
    cos,
    floor,
    sin,
    sqrt,
    trunc,
)

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
import scijo.types._libm as _libm
from scijo.types.comparable import NumericComparable
from scijo.types.numeric import Numeric


@fieldwise_init
struct Primal[dtype: DType, width: Int = 1](
    Copyable,
    Deinitable,
    ImplicitlyCopyable,
    Movable,
    Numeric where dtype.is_floating_point(),
    NumericComparable where dtype.is_floating_point() and width == 1,
):
    """A `SIMD[dtype, width]` value, exposed through `Numeric`."""

    var v: SIMD[Self.dtype, Self.width]

    @implicit
    def __init__(out self, v: Scalar[Self.dtype]):
        """Builds a `Primal` scalar directly from a `Scalar[dtype]` literal.

        Args:
            v: The scalar value to wrap.
        """
        self.v = SIMD[Self.dtype, Self.width](v)

    @staticmethod
    @inline(.always)
    def one() -> Self:
        """The multiplicative identity, `1`.

        Returns:
            `Self` equal to one.
        """
        return Self(SIMD[Self.dtype, Self.width](1))

    @staticmethod
    @inline(.always)
    def constant(v: Float64) -> Self:
        """Wraps a literal `Float64` as a `Primal`.

        Args:
            v: The literal value.

        Returns:
            `Self` representing `v`.
        """
        return Self(SIMD[Self.dtype, Self.width](v))

    def __add__(self, rhs: Self) -> Self:
        """`self + rhs`.

        Args:
            rhs: The value to add.

        Returns:
            The sum.
        """
        return Self(self.v + rhs.v)

    def __mul__(self, rhs: Self) -> Self:
        """`self * rhs`.

        Args:
            rhs: The value to multiply by.

        Returns:
            The product.
        """
        return Self(self.v * rhs.v)

    def __neg__(self) -> Self:
        """`-self`.

        Returns:
            The negation.
        """
        return Self(-self.v)

    def __truediv__(self, rhs: Self) -> Self:
        """`self / rhs`.

        Args:
            rhs: The value to divide by.

        Returns:
            The quotient.
        """
        return Self(self.v / rhs.v)

    def exp(self) -> Self where Self.dtype.is_floating_point():
        """`e^self`.

        Returns:
            The exponential of `self`.
        """
        return Self(_libm.exp(self.v))

    def log(self) -> Self where Self.dtype.is_floating_point():
        """The natural logarithm of `self`.

        Returns:
            The natural log of `self`.
        """
        return Self(_libm.log(self.v))

    def sqrt(self) -> Self where Self.dtype.is_floating_point():
        """The non-negative square root of `self`.

        Returns:
            The square root of `self`.
        """
        return Self(sqrt(self.v))

    def sin(self) -> Self where Self.dtype.is_floating_point():
        """`sin(self)`, in radians.

        Returns:
            The sine of `self`.
        """
        return Self(sin(self.v))

    def cos(self) -> Self where Self.dtype.is_floating_point():
        """`cos(self)`, in radians.

        Returns:
            The cosine of `self`.
        """
        return Self(cos(self.v))

    def abs(self) -> Self where Self.dtype.is_floating_point():
        """The absolute value `|self|`.

        Returns:
            Element-wise `|self|`.
        """
        return Self(self.v.__abs__())

    def copysign(self, sign: Self) -> Self where Self.dtype.is_floating_point():
        """Magnitude of `self` with the sign of `sign`.

        Args:
            sign: Value whose sign is copied.

        Returns:
            Element-wise `copysign(self, sign)`.
        """
        return Self(copysign(self.v, sign.v))

    def floor(self) -> Self where Self.dtype.is_floating_point():
        """The largest integer value not greater than `self`.

        Returns:
            Element-wise `floor(self)`.
        """
        return Self(floor(self.v))

    def ceil(self) -> Self where Self.dtype.is_floating_point():
        """The smallest integer value not less than `self`.

        Returns:
            Element-wise `ceil(self)`.
        """
        return Self(ceil(self.v))

    def trunc(self) -> Self where Self.dtype.is_floating_point():
        """`self` rounded toward zero to an integer value.

        Returns:
            Element-wise `trunc(self)`.
        """
        return Self(trunc(self.v))

    def erf(self) -> Self where Self.dtype.is_floating_point():
        """The error function `erf(self)`.

        Returns:
            Element-wise `erf(self)`.
        """
        return Self(_libm.erf(self.v))

    def erfc(self) -> Self where Self.dtype.is_floating_point():
        """The complementary error function `erfc(self)`.

        Returns:
            Element-wise `erfc(self)`.
        """
        return Self(_libm.erfc(self.v))

    def __lt__(
        self, other: Self
    ) -> Bool where Self.dtype.is_floating_point() and Self.width == 1:
        """`self < other`.

        Args:
            other: The value to compare against.

        Returns:
            Whether `self` is less than `other`.
        """
        return self.v[0] < other.v[0]

    def __lt__(
        self, other: Float64
    ) -> Bool where Self.dtype.is_floating_point() and Self.width == 1:
        """`self < other`, against a literal.

        Args:
            other: The literal to compare against.

        Returns:
            Whether `self` is less than `other`.
        """
        return self.v[0] < Scalar[Self.dtype](other)

    def __le__(
        self, other: Float64
    ) -> Bool where Self.dtype.is_floating_point() and Self.width == 1:
        """`self <= other`, against a literal.

        Args:
            other: The literal to compare against.

        Returns:
            Whether `self` is at most `other`.
        """
        return self.v[0] <= Scalar[Self.dtype](other)

    def __gt__(
        self, other: Self
    ) -> Bool where Self.dtype.is_floating_point() and Self.width == 1:
        """`self > other`.

        Args:
            other: The value to compare against.

        Returns:
            Whether `self` is greater than `other`.
        """
        return self.v[0] > other.v[0]

    def __eq__(
        self, other: Self
    ) -> Bool where Self.dtype.is_floating_point() and Self.width == 1:
        """`self == other`.

        Args:
            other: The value to compare against.

        Returns:
            Whether `self` equals `other`.
        """
        return self.v[0] == other.v[0]
