# ===----------------------------------------------------------------------=== #
# SciJo: Dual conformer for scijo.types
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Dual (`scijo.types.dual`)
============================
Forward-mode automatic differentiation: `Dual[Inner]` pairs a value with
its derivative, both of type `Inner: Numeric`. Nesting `Dual[Dual[Float64]]`
tracks a second derivative using the same chain rule applied twice.

`Dual` is a pure register struct with zero heap allocations and runs
directly inside GPU threads (e.g., `Dual[SIMD[DType.float32, 1]]`).
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from .numeric import Numeric


@fieldwise_init
struct Dual[Inner: Numeric](
    Copyable,
    Deinitable,
    ImplicitlyCopyable,
    Movable,
    Numeric,
):
    """`value` is `f(x)`; `deriv` is `df/dx` at the same point."""

    var value: Self.Inner
    var deriv: Self.Inner

    @staticmethod
    @inline(.always)
    def one() -> Self:
        """The constant `1`, with a zero derivative.

        Returns:
            `Self` equal to one, with derivative zero.
        """
        return Self(Self.Inner.one(), Self.Inner.constant(0.0))

    @staticmethod
    @inline(.always)
    def constant(v: Float64) -> Self:
        """A literal, with a zero derivative.

        Args:
            v: The literal value.

        Returns:
            `Self` representing `v`, with derivative zero.
        """
        return Self(Self.Inner.constant(v), Self.Inner.constant(0.0))

    @staticmethod
    @inline(.always)
    def variable(x: Float64) -> Self:
        """`x`, with its derivative seeded to `1` - the variable being
        differentiated with respect to. A constant should use
        `Dual[...].constant(c)` instead, which keeps a zero derivative.

        Args:
            x: The point at which to seed the derivative.

        Returns:
            `Self` with value `x` and derivative `1`.
        """
        return Self(Self.Inner.constant(x), Self.Inner.one())

    @inline(.always)
    def __add__(self, rhs: Self) -> Self:
        """Sum rule: `(f + g, f' + g')`.

        Args:
            rhs: The value to add.

        Returns:
            The sum, with derivative computed via the sum rule.
        """
        return Self(self.value + rhs.value, self.deriv + rhs.deriv)

    @inline(.always)
    def __mul__(self, rhs: Self) -> Self:
        """Product rule: `(f*g, f'*g + f*g')`.

        Args:
            rhs: The value to multiply by.

        Returns:
            The product, with derivative computed via the product rule.
        """
        return Self(
            self.value * rhs.value,
            self.deriv * rhs.value + self.value * rhs.deriv,
        )

    @inline(.always)
    def __neg__(self) -> Self:
        """`-self`.

        Returns:
            The negation, negating both value and derivative.
        """
        return Self(-self.value, -self.deriv)

    @inline(.always)
    def __truediv__(self, rhs: Self) -> Self:
        """Quotient rule: `(f/g, (f'*g - f*g') / g^2)`.

        Args:
            rhs: The value to divide by.

        Returns:
            The quotient, with derivative computed via the quotient rule.
        """
        var value = self.value / rhs.value
        var deriv = (self.deriv * rhs.value - self.value * rhs.deriv) / (
            rhs.value * rhs.value
        )
        return Self(value^, deriv^)

    @inline(.always)
    def exp(self) -> Self:
        """Chain rule: `d/dx[exp(f)] = f' * exp(f)`.

        Returns:
            `exp(self)`, with derivative via the chain rule.
        """
        var e = self.value.exp()
        var d = self.deriv * e.copy()
        return Self(e^, d^)

    @inline(.always)
    def log(self) -> Self:
        """Chain rule: `d/dx[log(f)] = f' / f`.

        Returns:
            `log(self)`, with derivative via the chain rule.
        """
        return Self(self.value.log(), self.deriv / self.value)

    @inline(.always)
    def sqrt(self) -> Self:
        """Chain rule: `d/dx[sqrt(f)] = f' / (2*sqrt(f))`.

        Returns:
            `sqrt(self)`, with derivative via the chain rule.
        """
        var v = self.value.sqrt()
        var two = Self.Inner.constant(2.0)
        var d = self.deriv / (two * v.copy())
        return Self(v^, d^)

    @inline(.always)
    def sin(self) -> Self:
        """Chain rule: `d/dx[sin(f)] = cos(f) * f'`.

        Returns:
            `sin(self)`, with derivative via the chain rule.
        """
        return Self(self.value.sin(), self.value.cos() * self.deriv)

    @inline(.always)
    def cos(self) -> Self:
        """Chain rule: `d/dx[cos(f)] = -sin(f) * f'`.

        Returns:
            `cos(self)`, with derivative via the chain rule.
        """
        return Self(self.value.cos(), -(self.value.sin() * self.deriv))

    @inline(.always)
    def abs(self) -> Self:
        """Branchless chain rule: `d/dx[|f|] = copysign(1, f) * f'`.

        Returns:
            `|self|`, with sign-adjusted derivative.
        """
        var s = Self.Inner.one().copysign(self.value)
        return Self(self.value.abs(), self.deriv * s)

    @inline(.always)
    def copysign(self, sign: Self) -> Self:
        """Branchless `copysign`: `copysign(f, g) = f * sgn(f) * sgn(g)`.

        Args:
            sign: Value whose sign is copied.

        Returns:
            `copysign(self, sign)`, flipping `deriv` iff the sign flips.
        """
        var flip = Self.Inner.one().copysign(
            self.value
        ) * Self.Inner.one().copysign(sign.value)
        return Self(self.value.copysign(sign.value), self.deriv * flip)

    @inline(.always)
    def floor(self) -> Self:
        """The largest integer value not greater than `self.value`, with zero
        derivative (piecewise constant).

        Returns:
            `floor(self.value)`, with derivative zero.
        """
        return Self(self.value.floor(), Self.Inner.constant(0.0))

    @inline(.always)
    def ceil(self) -> Self:
        """The smallest integer value not less than `self.value`, with zero
        derivative (piecewise constant).

        Returns:
            `ceil(self.value)`, with derivative zero.
        """
        return Self(self.value.ceil(), Self.Inner.constant(0.0))

    @inline(.always)
    def trunc(self) -> Self:
        """`self.value` rounded toward zero, with zero derivative (piecewise
        constant).

        Returns:
            `trunc(self.value)`, with derivative zero.
        """
        return Self(self.value.trunc(), Self.Inner.constant(0.0))

    @inline(.always)
    def erf(self) -> Self:
        """Chain rule: `d/dx[erf(f)] = (2 / sqrt(pi)) * exp(-f^2) * f'`.

        Returns:
            `erf(self)`, with derivative via the chain rule.
        """
        # 2 / sqrt(pi), Abramowitz & Stegun 7.1.1
        comptime TWO_OVER_SQRT_PI = 1.12837916709551257390
        var val = self.value.erf()
        var d = (
            Self.Inner.constant(TWO_OVER_SQRT_PI)
            * (-(self.value * self.value)).exp()
            * self.deriv
        )
        return Self(val^, d^)

    @inline(.always)
    def erfc(self) -> Self:
        """Chain rule: `d/dx[erfc(f)] = -(2 / sqrt(pi)) * exp(-f^2) * f'`.

        Returns:
            `erfc(self)`, with derivative via the chain rule.
        """
        comptime NEG_TWO_OVER_SQRT_PI = -1.12837916709551257390
        var val = self.value.erfc()
        var d = (
            Self.Inner.constant(NEG_TWO_OVER_SQRT_PI)
            * (-(self.value * self.value)).exp()
            * self.deriv
        )
        return Self(val^, d^)


# ===----------------------------------------------------------------------=== #
# Free functions
# ===----------------------------------------------------------------------=== #


def variable[
    dtype: DType = DType.float64
](x: Scalar[dtype]) -> Dual[Scalar[dtype]] where dtype.is_floating_point():
    """`x`, ready to track a first derivative.

    Shorthand for `Dual[Scalar[dtype]](x, 1)`.

    Parameters:
        dtype: Floating-point scalar dtype (defaults to `DType.float64`).

    Args:
        x: The point at which to seed the derivative.

    Returns:
        `x` wrapped as a `Dual[Scalar[dtype]]` with derivative `1`.
    """
    return Dual[Scalar[dtype]](x, Scalar[dtype](1.0))


def variable2[
    dtype: DType = DType.float64
](x: Scalar[dtype]) -> Dual[
    Dual[Scalar[dtype]]
] where dtype.is_floating_point():
    """`x`, ready to track both the first and second derivative in one call.

    Shorthand for `Dual[Dual[Scalar[dtype]]]`: seeds the inner `Dual` at `x`
    and the outer `Dual` at `1`, so `f(variable2(x)).deriv.deriv` is
    `f''(x)` with no manual wiring.

    Parameters:
        dtype: Floating-point scalar dtype (defaults to `DType.float64`).

    Args:
        x: The point at which to seed the derivatives.

    Returns:
        `x` wrapped as a nested `Dual[Dual[Scalar[dtype]]]`.
    """
    var inner = Dual[Scalar[dtype]](x, Scalar[dtype](1.0))
    var outer_deriv = Dual[Scalar[dtype]].one()
    return Dual[Dual[Scalar[dtype]]](inner^, outer_deriv^)


@inline(.always)
def deriv[
    func: def[T: Numeric](T) thin -> T,
    dtype: DType = DType.float64,
](x: Scalar[dtype]) -> Scalar[dtype] where dtype.is_floating_point():
    """Computes the exact first derivative `func'(x)` via forward-mode AD.

    Parameters:
        func: A `Numeric`-generic scalar function `def[T: Numeric](T) -> T`.
        dtype: Floating-point scalar dtype (defaults to `DType.float64`).

    Args:
        x: The point at which to differentiate `func`.

    Returns:
        `func'(x)`.
    """
    return func(Dual[Scalar[dtype]](x, Scalar[dtype](1.0))).deriv


@inline(.always)
def value_and_deriv[
    func: def[T: Numeric](T) thin -> T,
    dtype: DType = DType.float64,
](x: Scalar[dtype]) -> Tuple[
    Scalar[dtype], Scalar[dtype]
] where dtype.is_floating_point():
    """Computes `(func(x), func'(x))` in a single forward-mode AD pass.

    Parameters:
        func: A `Numeric`-generic scalar function `def[T: Numeric](T) -> T`.
        dtype: Floating-point scalar dtype (defaults to `DType.float64`).

    Args:
        x: The point at which to evaluate and differentiate `func`.

    Returns:
        A tuple `(func(x), func'(x))`.
    """
    var res = func(Dual[Scalar[dtype]](x, Scalar[dtype](1.0)))
    return (res.value, res.deriv)


@inline(.always)
def deriv2[
    func: def[T: Numeric](T) thin -> T,
    dtype: DType = DType.float64,
](x: Scalar[dtype]) -> Scalar[dtype] where dtype.is_floating_point():
    """Computes the exact second derivative `func''(x)` via nested forward-mode
    AD.

    Parameters:
        func: A `Numeric`-generic scalar function `def[T: Numeric](T) -> T`.
        dtype: Floating-point scalar dtype (defaults to `DType.float64`).

    Args:
        x: The point at which to differentiate `func` twice.

    Returns:
        `func''(x)`.
    """
    var inner = Dual[Scalar[dtype]](x, Scalar[dtype](1.0))
    var outer_deriv = Dual[Scalar[dtype]].one()
    return func(Dual[Dual[Scalar[dtype]]](inner^, outer_deriv^)).deriv.deriv


@inline(.always)
def value_deriv_deriv2[
    func: def[T: Numeric](T) thin -> T,
    dtype: DType = DType.float64,
](x: Scalar[dtype]) -> Tuple[
    Scalar[dtype], Scalar[dtype], Scalar[dtype]
] where dtype.is_floating_point():
    """Computes `(func(x), func'(x), func''(x))` in a single nested
    forward-mode AD pass.

    Parameters:
        func: A `Numeric`-generic scalar function `def[T: Numeric](T) -> T`.
        dtype: Floating-point scalar dtype (defaults to `DType.float64`).

    Args:
        x: The point at which to evaluate and differentiate `func`.

    Returns:
        A tuple `(func(x), func'(x), func''(x))`.
    """
    var inner = Dual[Scalar[dtype]](x, Scalar[dtype](1.0))
    var outer_deriv = Dual[Scalar[dtype]].one()
    var res = func(Dual[Dual[Scalar[dtype]]](inner^, outer_deriv^))
    return (res.value.value, res.deriv.value, res.deriv.deriv)
