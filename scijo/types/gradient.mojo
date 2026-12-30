# ===----------------------------------------------------------------------=== #
# SciJo: Gradient conformer for scijo.types
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Gradient (`scijo.types.gradient`)
====================================
Vector forward-mode automatic differentiation: `Gradient[N, Inner]` pairs a
primal value with an `N`-component tangent vector (partial derivatives with
respect to `N` independent inputs), computing both `f(x)` and the full
gradient `∇f(x)` in a single forward pass.

Based on vector forward-mode algorithmic differentiation as presented in
Griewank & Walther (2008), *Evaluating Derivatives: Principles and Techniques
of Algorithmic Differentiation* (2nd ed., SIAM), Ch. 3.

`Gradient` stores its tangent vector in a fixed-size `Array[Inner, N]`
with zero heap allocations and runs directly inside GPU threads (e.g.,
`Gradient[3, SIMD[DType.float32, 1]]`) with no `Float64` runtime operations
when instantiated with `Float32`.
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from .numeric import Numeric


@fieldwise_init
struct Gradient[N: Int, Inner: Numeric](
    Copyable,
    Deinitable,
    ImplicitlyCopyable,
    Movable,
    Numeric,
):
    """Primal value `f(x)` paired with its `N`-component gradient vector
    `[df/dx_0, ..., df/dx_{N-1}]` (Griewank & Walther 2008, Ch. 3).

    Parameters:
        N: Number of independent variables (tangent vector dimension).
        Inner: Scalar or nested `Numeric` type for the value and each partial
            derivative.
    """

    var value: Self.Inner
    var derivs: Array[Self.Inner, Self.N]

    @inline(.always)
    def __init__(out self, *, copy: Self):
        """Copies both the primal value and all `N` tangent components.

        Args:
            copy: The `Gradient` instance to copy.
        """
        self.value = copy.value
        self.derivs = copy.derivs.copy()

    @inline(.always)
    def _scale_derivs(self, factor: Self.Inner) -> Array[Self.Inner, Self.N]:
        """Scales all `N` tangent components by a single chain-rule factor."""
        var derivs = Array[Self.Inner, Self.N](fill=Self.Inner.constant(0.0))
        comptime for i in range(Self.N):
            derivs[i] = self.derivs[i] * factor
        return derivs^

    @staticmethod
    @inline(.always)
    def one() -> Self:
        """The constant `1`, with an all-zero gradient.

        Returns:
            `Self` equal to one, with all partial derivatives zero.
        """
        return Self(
            Self.Inner.one(),
            Array[Self.Inner, Self.N](fill=Self.Inner.constant(0.0)),
        )

    @staticmethod
    @inline(.always)
    def constant(v: Float64) -> Self:
        """A literal constant, with an all-zero gradient.

        Args:
            v: The literal value.

        Returns:
            `Self` representing `v`, with all partial derivatives zero.
        """
        return Self(
            Self.Inner.constant(v),
            Array[Self.Inner, Self.N](fill=Self.Inner.constant(0.0)),
        )

    @staticmethod
    @inline(.always)
    def variable(idx: Int, x: Self.Inner) -> Self:
        """Constructs the `idx`-th independent variable at value `x`, seeding
        `derivs[idx] = 1` and all other tangent components to `0`.

        Args:
            idx: Zero-based index of the independent variable (`0 <= idx < N`).
            x: The primal value of the variable.

        Returns:
            `Self` with value `x` and the `idx`-th standard basis vector as
            `derivs`.
        """
        var derivs = Array[Self.Inner, Self.N](fill=Self.Inner.constant(0.0))
        derivs[idx] = Self.Inner.one()
        return Self(x, derivs^)

    @inline(.always)
    def __add__(self, rhs: Self) -> Self:
        """Sum rule: `(f + g, ∇f + ∇g)`.

        Args:
            rhs: The value to add.

        Returns:
            The sum, with gradient computed via the sum rule.
        """
        var derivs = Array[Self.Inner, Self.N](fill=Self.Inner.constant(0.0))
        comptime for i in range(Self.N):
            derivs[i] = self.derivs[i] + rhs.derivs[i]
        return Self(self.value + rhs.value, derivs^)

    @inline(.always)
    def __mul__(self, rhs: Self) -> Self:
        """Product rule: `(f * g, g * ∇f + f * ∇g)`.

        Args:
            rhs: The value to multiply by.

        Returns:
            The product, with gradient computed via the product rule.
        """
        var derivs = Array[Self.Inner, Self.N](fill=Self.Inner.constant(0.0))
        comptime for i in range(Self.N):
            derivs[i] = self.derivs[i] * rhs.value + self.value * rhs.derivs[i]
        return Self(self.value * rhs.value, derivs^)

    @inline(.always)
    def __neg__(self) -> Self:
        """`-self`.

        Returns:
            The negation, negating both value and all tangent components.
        """
        var derivs = Array[Self.Inner, Self.N](fill=Self.Inner.constant(0.0))
        comptime for i in range(Self.N):
            derivs[i] = -self.derivs[i]
        return Self(-self.value, derivs^)

    @inline(.always)
    def __truediv__(self, rhs: Self) -> Self:
        """Quotient rule: `(f / g, (∇f - (f / g) * ∇g) / g)`.

        Computes `1 / g` once to avoid `g^2` overflow.

        Args:
            rhs: The value to divide by.

        Returns:
            The quotient, with gradient computed via the quotient rule.
        """
        var val = self.value / rhs.value
        var inv_g = Self.Inner.one() / rhs.value
        var derivs = Array[Self.Inner, Self.N](fill=Self.Inner.constant(0.0))
        comptime for i in range(Self.N):
            derivs[i] = (self.derivs[i] - val * rhs.derivs[i]) * inv_g
        return Self(val^, derivs^)

    @inline(.always)
    def exp(self) -> Self:
        """Chain rule: `∇[exp(f)] = exp(f) * ∇f`.

        Returns:
            `exp(self)`, with gradient via the chain rule.
        """
        var e = self.value.exp()
        var derivs = self._scale_derivs(e)
        return Self(e^, derivs^)

    @inline(.always)
    def log(self) -> Self:
        """Chain rule: `∇[log(f)] = (1 / f) * ∇f`.

        Returns:
            `log(self)`, with gradient via the chain rule.
        """
        var val = self.value.log()
        var inv = Self.Inner.one() / self.value
        var derivs = self._scale_derivs(inv)
        return Self(val^, derivs^)

    @inline(.always)
    def sqrt(self) -> Self:
        """Chain rule: `∇[sqrt(f)] = (1 / (2 * sqrt(f))) * ∇f`.

        Returns:
            `sqrt(self)`, with gradient via the chain rule.
        """
        var v = self.value.sqrt()
        var factor = Self.Inner.one() / (Self.Inner.constant(2.0) * v)
        var derivs = self._scale_derivs(factor)
        return Self(v^, derivs^)

    @inline(.always)
    def sin(self) -> Self:
        """Chain rule: `∇[sin(f)] = cos(f) * ∇f`.

        Returns:
            `sin(self)`, with gradient via the chain rule.
        """
        var val = self.value.sin()
        var factor = self.value.cos()
        var derivs = self._scale_derivs(factor)
        return Self(val^, derivs^)

    @inline(.always)
    def cos(self) -> Self:
        """Chain rule: `∇[cos(f)] = -sin(f) * ∇f`.

        Returns:
            `cos(self)`, with gradient via the chain rule.
        """
        var val = self.value.cos()
        var factor = -self.value.sin()
        var derivs = self._scale_derivs(factor)
        return Self(val^, derivs^)

    @inline(.always)
    def abs(self) -> Self:
        """Branchless chain rule: `∇[|f|] = copysign(1, f) * ∇f`.

        Returns:
            `|self|`, with sign-adjusted gradient.
        """
        var factor = Self.Inner.one().copysign(self.value)
        var derivs = self._scale_derivs(factor)
        return Self(self.value.abs(), derivs^)

    @inline(.always)
    def copysign(self, sign: Self) -> Self:
        """Branchless `copysign`: `copysign(f, g) = f * sgn(f) * sgn(g)`.

        Args:
            sign: Value whose sign is copied.

        Returns:
            `copysign(self, sign)`, flipping `derivs` iff the sign flips.
        """
        var flip = Self.Inner.one().copysign(
            self.value
        ) * Self.Inner.one().copysign(sign.value)
        var derivs = self._scale_derivs(flip)
        return Self(self.value.copysign(sign.value), derivs^)

    @inline(.always)
    def floor(self) -> Self:
        """The largest integer value not greater than `self.value`, with
        all-zero gradient (piecewise constant).

        Returns:
            `floor(self.value)`, with gradient zero.
        """
        return Self(
            self.value.floor(),
            Array[Self.Inner, Self.N](fill=Self.Inner.constant(0.0)),
        )

    @inline(.always)
    def ceil(self) -> Self:
        """The smallest integer value not less than `self.value`, with
        all-zero gradient (piecewise constant).

        Returns:
            `ceil(self.value)`, with gradient zero.
        """
        return Self(
            self.value.ceil(),
            Array[Self.Inner, Self.N](fill=Self.Inner.constant(0.0)),
        )

    @inline(.always)
    def trunc(self) -> Self:
        """`self.value` rounded toward zero, with all-zero gradient
        (piecewise constant).

        Returns:
            `trunc(self.value)`, with gradient zero.
        """
        return Self(
            self.value.trunc(),
            Array[Self.Inner, Self.N](fill=Self.Inner.constant(0.0)),
        )

    @inline(.always)
    def erf(self) -> Self:
        """Chain rule: `∇[erf(f)] = (2 / sqrt(pi)) * exp(-f^2) * ∇f`.

        Returns:
            `erf(self)`, with gradient via the chain rule.
        """
        # 2 / sqrt(pi), Abramowitz & Stegun (1964), Eq. 7.1.1
        comptime TWO_OVER_SQRT_PI = 1.12837916709551257390
        var val = self.value.erf()
        var factor = (
            Self.Inner.constant(TWO_OVER_SQRT_PI)
            * (-(self.value * self.value)).exp()
        )
        var derivs = self._scale_derivs(factor)
        return Self(val^, derivs^)

    @inline(.always)
    def erfc(self) -> Self:
        """Chain rule: `∇[erfc(f)] = -(2 / sqrt(pi)) * exp(-f^2) * ∇f`.

        Returns:
            `erfc(self)`, with gradient via the chain rule.
        """
        # 2 / sqrt(pi), Abramowitz & Stegun (1964), Eq. 7.1.1
        comptime TWO_OVER_SQRT_PI = 1.12837916709551257390
        var val = self.value.erfc()
        var factor = (
            Self.Inner.constant(-TWO_OVER_SQRT_PI)
            * (-(self.value * self.value)).exp()
        )
        var derivs = self._scale_derivs(factor)
        return Self(val^, derivs^)


# ===----------------------------------------------------------------------=== #
# Free functions
# ===----------------------------------------------------------------------=== #


@inline(.always)
def seed_gradient[
    N: Int,
    dtype: DType = DType.float64,
](x: Array[Scalar[dtype], N]) -> Array[
    Gradient[N, Scalar[dtype]], N
] where dtype.is_floating_point():
    """Seeds an `N`-element input vector `x` as `N` independent `Gradient`
    variables with identity tangent matrix.

    Parameters:
        N: Number of independent variables.
        dtype: Floating-point scalar dtype (defaults to `DType.float64`).

    Args:
        x: Input point `[x_0, ..., x_{N-1}]`.

    Returns:
        An `Array` where element `i` has value `x[i]` and tangent
        vector `e_i` (1 at index `i`, 0 elsewhere).
    """
    var seeded = Array[Gradient[N, Scalar[dtype]], N](
        fill=Gradient[N, Scalar[dtype]].constant(0.0)
    )
    comptime for i in range(N):
        seeded[i] = Gradient[N, Scalar[dtype]].variable(i, x[i])
    return seeded^


@inline(.always)
def grad[
    N: Int,
    func: def[T: Numeric](Array[T, N]) thin -> T,
    dtype: DType = DType.float64,
](x: Array[Scalar[dtype], N]) -> Array[
    Scalar[dtype], N
] where dtype.is_floating_point():
    """Computes the exact gradient `∇func(x)` in a single vector forward-mode
    AD pass.

    Parameters:
        N: Number of independent variables.
        func: A `Numeric`-generic function
            `def[T: Numeric](Array[T, N]) -> T`.
        dtype: Floating-point scalar dtype (defaults to `DType.float64`).

    Args:
        x: The point at which to differentiate `func`.

    Returns:
        `[df/dx_0, ..., df/dx_{N-1}]` evaluated at `x`.
    """
    return func(seed_gradient(x)).derivs.copy()


@inline(.always)
def value_and_grad[
    N: Int,
    func: def[T: Numeric](Array[T, N]) thin -> T,
    dtype: DType = DType.float64,
](x: Array[Scalar[dtype], N]) -> Tuple[
    Scalar[dtype], Array[Scalar[dtype], N]
] where dtype.is_floating_point():
    """Computes `(func(x), ∇func(x))` in a single vector forward-mode AD pass.

    Parameters:
        N: Number of independent variables.
        func: A `Numeric`-generic function
            `def[T: Numeric](Array[T, N]) -> T`.
        dtype: Floating-point scalar dtype (defaults to `DType.float64`).

    Args:
        x: The point at which to evaluate and differentiate `func`.

    Returns:
        A tuple `(func(x), [df/dx_0, ..., df/dx_{N-1}])`.
    """
    var res = func(seed_gradient(x))
    return (res.value, res.derivs.copy())
