# ===----------------------------------------------------------------------=== #
# SciJo: NumericComparable trait for scijo.types
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""NumericComparable Trait (`scijo.types.comparable`)
=====================================================
`Numeric` plus scalar ordering and `Float64` mixed-literal arithmetic
(`2.0 * x + 1.0`) for branchy scalar algorithms that pick a series vs. an
asymptotic expansion, a reflection formula, or a convergence cutoff - without
ever looking at a conformer's derivative. For `Dual`, every comparison here
compares the primal `value` only: branch selection must not depend on `deriv`,
or the chain rule stops applying to whichever branch runs.
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.types.numeric import Numeric


trait NumericComparable(Numeric):
    """`Numeric` plus scalar comparisons and `Float64` literal arithmetic."""

    @inline(.always)
    def __add__(self, rhs: Float64) -> Self:
        """`self + rhs`, treating the literal `rhs` as `Self.constant(rhs)`.

        Args:
            rhs: The literal to add.

        Returns:
            The sum.
        """
        return self + Self.constant(rhs)

    @inline(.always)
    def __radd__(self, lhs: Float64) -> Self:
        """`lhs + self`, for a literal written on the left.

        Args:
            lhs: The literal to add.

        Returns:
            The sum.
        """
        return Self.constant(lhs) + self

    @inline(.always)
    def __mul__(self, rhs: Float64) -> Self:
        """`self * rhs`, treating the literal `rhs` as `Self.constant(rhs)`.

        Args:
            rhs: The literal to multiply by.

        Returns:
            The product.
        """
        return self * Self.constant(rhs)

    @inline(.always)
    def __rmul__(self, lhs: Float64) -> Self:
        """`lhs * self`, for a literal written on the left.

        Args:
            lhs: The literal to multiply by.

        Returns:
            The product.
        """
        return Self.constant(lhs) * self

    @inline(.always)
    def __sub__(self, rhs: Float64) -> Self:
        """`self - rhs`, treating the literal `rhs` as `Self.constant(rhs)`.

        Args:
            rhs: The literal to subtract.

        Returns:
            The difference.
        """
        return self - Self.constant(rhs)

    @inline(.always)
    def __rsub__(self, lhs: Float64) -> Self:
        """`lhs - self`, for a literal written on the left.

        Args:
            lhs: The literal to subtract from.

        Returns:
            The difference.
        """
        return Self.constant(lhs) - self

    @inline(.always)
    def __truediv__(self, rhs: Float64) -> Self:
        """`self / rhs`, treating the literal `rhs` as `Self.constant(rhs)`.

        Args:
            rhs: The literal to divide by.

        Returns:
            The quotient.
        """
        return self / Self.constant(rhs)

    @inline(.always)
    def __rtruediv__(self, lhs: Float64) -> Self:
        """`lhs / self`, for a literal written on the left.

        Args:
            lhs: The literal to divide.

        Returns:
            The quotient.
        """
        return Self.constant(lhs) / self

    def __lt__(self, other: Self) -> Bool:
        """`self < other`.

        Args:
            other: The value to compare against.

        Returns:
            Whether `self` is less than `other`.
        """
        ...

    def __lt__(self, other: Float64) -> Bool:
        """`self < other`, against a literal.

        Args:
            other: The literal to compare against.

        Returns:
            Whether `self` is less than `other`.
        """
        ...

    def __le__(self, other: Float64) -> Bool:
        """`self <= other`, against a literal.

        Args:
            other: The literal to compare against.

        Returns:
            Whether `self` is at most `other`.
        """
        ...

    def __gt__(self, other: Self) -> Bool:
        """`self > other`.

        Args:
            other: The value to compare against.

        Returns:
            Whether `self` is greater than `other`.
        """
        ...

    def __eq__(self, other: Self) -> Bool:
        """`self == other`.

        Args:
            other: The value to compare against.

        Returns:
            Whether `self` equals `other`.
        """
        ...
