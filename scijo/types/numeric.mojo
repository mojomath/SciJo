# ===----------------------------------------------------------------------=== #
# SciJo: Numeric trait and branchless helpers for scijo.types
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Numeric Trait (`scijo.types.numeric`)
========================================
The minimal `Self`-only arithmetic, transcendental, and branchless selection
operations a differentiable, SIMD-wide, GPU-safe kernel needs, independent of
any concrete dtype or representation.

`SIMD` conforms retroactively to `Numeric`, so floating-point scalars and
SIMD vectors (`Float64`, `Float32`, `SIMD[DType.float64, 4]`, etc.) can be
passed directly to any `Numeric`-generic function without a wrapper.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import ceil as _std_ceil
from std.math import copysign as _std_copysign
from std.math import cos as _std_cos
from std.math import floor as _std_floor
from std.math import sin as _std_sin
from std.math import sqrt as _std_sqrt
from std.math import trunc as _std_trunc

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
import scijo.types._libm as _libm


trait Numeric(Copyable, Deinitable, ImplicitlyCopyable, Movable):
    """The minimal `Self`-only arithmetic a differentiable, GPU-safe kernel needs.
    """

    @staticmethod
    def one() -> Self:
        """The multiplicative identity, with any auxiliary component zero.

        Returns:
            `Self` equal to one.
        """
        ...

    @staticmethod
    def constant(v: Float64) -> Self:
        """Embeds a literal coefficient as `Self`.

        Args:
            v: The literal value to embed.

        Returns:
            `Self` representing `v`.
        """
        ...

    def __add__(self, rhs: Self) -> Self:
        """`self + rhs`.

        Args:
            rhs: The value to add.

        Returns:
            The sum.
        """
        ...

    def __mul__(self, rhs: Self) -> Self:
        """`self * rhs`.

        Args:
            rhs: The value to multiply by.

        Returns:
            The product.
        """
        ...

    def __neg__(self) -> Self:
        """`-self`.

        Returns:
            The negation.
        """
        ...

    def __sub__(self, rhs: Self) -> Self:
        """`self - rhs`, implemented as `self + (-rhs)` so no conformer has
        to implement subtraction separately.

        Args:
            rhs: The value to subtract.

        Returns:
            The difference.
        """
        return self + (-rhs)

    def __truediv__(self, rhs: Self) -> Self:
        """`self / rhs`.

        Args:
            rhs: The value to divide by.

        Returns:
            The quotient.
        """
        ...

    def exp(self) -> Self:
        """`e^self`.

        Returns:
            The exponential of `self`.
        """
        ...

    def log(self) -> Self:
        """The natural logarithm. Only meaningful for `self > 0`.

        Returns:
            The natural log of `self`.
        """
        ...

    def sqrt(self) -> Self:
        """The non-negative square root. Only meaningful for `self >= 0`.

        Returns:
            The square root of `self`.
        """
        ...

    def sin(self) -> Self:
        """`sin(self)`, in radians.

        Returns:
            The sine of `self`.
        """
        ...

    def cos(self) -> Self:
        """`cos(self)`, in radians.

        Returns:
            The cosine of `self`.
        """
        ...

    def abs(self) -> Self:
        """The absolute value (magnitude) of `self`.

        Returns:
            `|self|`.
        """
        ...

    def copysign(self, sign: Self) -> Self:
        """Magnitude of `self` with the sign of `sign` (IEEE-754 `copysign`).

        Args:
            sign: Value whose sign is copied.

        Returns:
            Value with magnitude of `self` and sign of `sign`.
        """
        ...

    def floor(self) -> Self:
        """The largest integer value not greater than `self`.

        Returns:
            `floor(self)`.
        """
        ...

    def ceil(self) -> Self:
        """The smallest integer value not less than `self`.

        Returns:
            `ceil(self)`.
        """
        ...

    def trunc(self) -> Self:
        """`self` rounded toward zero to an integer value.

        Returns:
            `trunc(self)`.
        """
        ...

    def erf(self) -> Self:
        """The error function `erf(self) = (2/sqrt(pi)) * int_0^self e^(-t^2) dt`.

        Returns:
            `erf(self)`.
        """
        ...

    def erfc(self) -> Self:
        """The complementary error function `erfc(self) = 1 - erf(self)`.

        Returns:
            `erfc(self)`.
        """
        ...


# ===----------------------------------------------------------------------=== #
# Retroactive conformance: SIMD -> Numeric
# ===----------------------------------------------------------------------=== #


__extension SIMD(Numeric):
    @staticmethod
    @inline(.always)
    def one() -> Self:
        """The multiplicative identity, `1`.

        Returns:
            `Self` equal to one.
        """
        return Self(1)

    @staticmethod
    @inline(.always)
    def constant(v: Float64) -> Self:
        """Broadcasts a literal `Float64` as `Self`.

        Args:
            v: The literal value to embed.

        Returns:
            `Self` representing `v`.
        """
        return Self(v)

    @inline(.always)
    def exp(self) -> Self:
        """`e^self`, using 1-ULP `fdlibm` for Float64 and `std.math` otherwise.

        Returns:
            Element-wise `exp(self)`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "Numeric.exp requires floating-point SIMD"
        return _libm.exp(self)

    @inline(.always)
    def log(self) -> Self:
        """`ln(self)`, using 1-ULP `fdlibm` for Float64 and `std.math` otherwise.

        Returns:
            Element-wise `log(self)`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "Numeric.log requires floating-point SIMD"
        return _libm.log(self)

    @inline(.always)
    def sqrt(self) -> Self:
        """The non-negative square root of `self`.

        Returns:
            Element-wise `sqrt(self)`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "Numeric.sqrt requires floating-point SIMD"
        return _std_sqrt(self)

    @inline(.always)
    def sin(self) -> Self:
        """`sin(self)`, in radians.

        Returns:
            Element-wise `sin(self)`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "Numeric.sin requires floating-point SIMD"
        return _std_sin(self)

    @inline(.always)
    def cos(self) -> Self:
        """`cos(self)`, in radians.

        Returns:
            Element-wise `cos(self)`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "Numeric.cos requires floating-point SIMD"
        return _std_cos(self)

    @inline(.always)
    def abs(self) -> Self:
        """Element-wise absolute value `|self|`.

        Returns:
            Element-wise `|self|`.
        """
        return self.__abs__()

    @inline(.always)
    def copysign(self, sign: Self) -> Self:
        """Element-wise IEEE-754 `copysign(self, sign)`.

        Args:
            sign: Value whose sign is copied.

        Returns:
            Element-wise `copysign(self, sign)`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "Numeric.copysign requires floating-point SIMD"
        return _std_copysign(self, sign)

    @inline(.always)
    def floor(self) -> Self:
        """Element-wise `floor(self)`.

        Returns:
            Element-wise `floor(self)`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "Numeric.floor requires floating-point SIMD"
        return _std_floor(self)

    @inline(.always)
    def ceil(self) -> Self:
        """Element-wise `ceil(self)`.

        Returns:
            Element-wise `ceil(self)`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "Numeric.ceil requires floating-point SIMD"
        return _std_ceil(self)

    @inline(.always)
    def trunc(self) -> Self:
        """Element-wise `trunc(self)`.

        Returns:
            Element-wise `trunc(self)`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "Numeric.trunc requires floating-point SIMD"
        return _std_trunc(self)

    @inline(.always)
    def erf(self) -> Self:
        """Element-wise `erf(self)`, using 1-ULP `fdlibm` for Float64 and
        `std.math` otherwise.

        Returns:
            Element-wise `erf(self)`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "Numeric.erf requires floating-point SIMD"
        return _libm.erf(self)

    @inline(.always)
    def erfc(self) -> Self:
        """Element-wise `erfc(self)`, using 1-ULP `fdlibm` for Float64 and
        `std.math` otherwise.

        Returns:
            Element-wise `erfc(self)`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "Numeric.erfc requires floating-point SIMD"
        return _libm.erfc(self)


# ===----------------------------------------------------------------------=== #
# Branchless, SIMD-safe, GPU-safe selection helpers
# ===----------------------------------------------------------------------=== #


@inline(.always)
def ge_indicator[T: Numeric](a: T, b: T) -> T:
    """Branchless indicator returning `1` where `a >= b` and `0` where `a < b`.

    Uses IEEE-754 `copysign` on `(a - b) + 0.0` (the `+ 0.0` normalizes
    `-0.0` to `+0.0` so `ge_indicator(-0.0, +0.0) == 1`). For `Dual`, the
    derivative of the indicator is identically zero.

    Parameters:
        T: Any `Numeric` conformer (including multi-lane `SIMD` and `Dual`).

    Args:
        a: Left operand.
        b: Right operand.

    Returns:
        `T.one()` where `a >= b`, `T.constant(0.0)` where `a < b`.
    """
    var diff = (a - b) + T.constant(0.0)
    return T.constant(0.5) * (T.one() + T.one().copysign(diff))


@inline(.always)
def blend[T: Numeric](cond: T, when_true: T, when_false: T) -> T:
    """Branchless convex selection `cond * when_true + (1 - cond) * when_false`.

    Designed for `cond` in `{0, 1}` (such as from `ge_indicator`). Both
    branches are evaluated, so callers should guard singular operands (e.g.
    zero denominators or non-positive `log` inputs) with `guard_nonzero`
    before blending.

    Parameters:
        T: Any `Numeric` conformer.

    Args:
        cond: Indicator in `{0, 1}`.
        when_true: Value selected where `cond == 1`.
        when_false: Value selected where `cond == 0`.

    Returns:
        Blended result, preserving exact `Dual` derivatives of the active branch.
    """
    return cond * when_true + (T.one() - cond) * when_false


@inline(.always)
def max_of[T: Numeric](a: T, b: T) -> T:
    """Branchless element-wise maximum of `a` and `b`.

    Parameters:
        T: Any `Numeric` conformer.

    Args:
        a: First operand.
        b: Second operand.

    Returns:
        `a` where `a >= b`, else `b`.
    """
    return blend(ge_indicator(a, b), a, b)


@inline(.always)
def min_of[T: Numeric](a: T, b: T) -> T:
    """Branchless element-wise minimum of `a` and `b`.

    Parameters:
        T: Any `Numeric` conformer.

    Args:
        a: First operand.
        b: Second operand.

    Returns:
        `b` where `a >= b`, else `a`.
    """
    return blend(ge_indicator(a, b), b, a)


@inline(.always)
def guard_nonzero[T: Numeric](x: T, fallback: T) -> T:
    """Branchlessly replaces zero lanes of `x` with `fallback`.

    Useful before division or `log` inside branchless `blend` expressions so
    inactive lanes never produce `Inf` or `NaN`.

    Parameters:
        T: Any `Numeric` conformer.

    Args:
        x: Value to guard.
        fallback: Nonzero replacement used where `x == 0`.

    Returns:
        `fallback` where `x == 0`, else `x`.
    """
    var is_zero = ge_indicator(T.constant(0.0), x.abs())
    return blend(is_zero, fallback, x)


@inline(.always)
def guard_nonzero[T: Numeric](x: T) -> T:
    """Branchlessly replaces zero lanes of `x` with `T.one()`.

    Parameters:
        T: Any `Numeric` conformer.

    Args:
        x: Value to guard.

    Returns:
        `T.one()` where `x == 0`, else `x`.
    """
    return guard_nonzero(x, T.one())
