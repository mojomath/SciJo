# ===----------------------------------------------------------------------=== #
# SciJo: Complex conformer for scijo.types
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Complex (`scijo.types.complex`)
==================================
`Complex[dtype, width]` pairs a real and an imaginary `SIMD[dtype, width]`
component and conforms to `Numeric`, so any function written once against
`Numeric` can be called with a complex argument with no change.

NOTES:
`log` and `sqrt` use the principal branch (the same convention as
`numpy`/`std.math`): `log`'s imaginary part is `atan2(im, re)`, in
`[-pi, pi]`, with the sign of zero selecting a side of the branch cut.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import (
    atan2,
    copysign,
    cos,
    cosh,
    exp,
    fma,
    frexp,
    isfinite,
    ldexp,
    log,
    log1p,
    max,
    min,
    sin,
    sinh,
    sqrt,
)

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.types.numeric import Numeric


@fieldwise_init
struct Complex[dtype: DType, width: Int = 1](
    Copyable,
    Deinitable,
    ImplicitlyCopyable,
    Movable,
    Numeric where dtype.is_floating_point(),
):
    """`re + im*i`, exposed through `Numeric`."""

    var re: SIMD[Self.dtype, Self.width]
    var im: SIMD[Self.dtype, Self.width]

    @implicit
    def __init__(out self, re: Scalar[Self.dtype]):
        """Builds a purely-real `Complex` from a `Scalar[dtype]` literal.

        Args:
            re: The real part; the imaginary part is zero.
        """
        self.re = SIMD[Self.dtype, Self.width](re)
        self.im = SIMD[Self.dtype, Self.width](0)

    @staticmethod
    def one() -> Self:
        """The multiplicative identity, `1 + 0i`.

        Returns:
            `Self` equal to one.
        """
        return Self(
            SIMD[Self.dtype, Self.width](1), SIMD[Self.dtype, Self.width](0)
        )

    @staticmethod
    def constant(v: Float64) -> Self:
        """Wraps a literal `Float64` as a purely-real `Complex`.

        Args:
            v: The literal value.

        Returns:
            `Self` representing `v + 0i`.
        """
        return Self(
            SIMD[Self.dtype, Self.width](v), SIMD[Self.dtype, Self.width](0)
        )

    def __add__(self, rhs: Self) -> Self:
        """`self + rhs`, added component-wise.

        Args:
            rhs: The value to add.

        Returns:
            The sum.
        """
        return Self(self.re + rhs.re, self.im + rhs.im)

    def __mul__(self, rhs: Self) -> Self:
        """`self * rhs`, via `(a+bi)(c+di) = (ac-bd) + (ad+bc)i`.

        Args:
            rhs: The value to multiply by.

        Returns:
            The product.
        """
        return Self(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )

    def __neg__(self) -> Self:
        """`-self`.

        Returns:
            The negation, negating both components.
        """
        return Self(-self.re, -self.im)

    def __truediv__(self, rhs: Self) -> Self:
        """Divides lane-wise with scaling for extreme finite operands."""
        comptime if Self.dtype.is_floating_point():
            var a = self.re.cast[DType.float64]()
            var b = self.im.cast[DType.float64]()
            var c = rhs.re.cast[DType.float64]()
            var d = rhs.im.cast[DType.float64]()
            var denom = c * c + d * d
            var re = (a * c + b * d) / denom
            var im = (b * c - a * d) / denom

            # Float32 and narrower formats have sufficient headroom in Float64.
            comptime if Self.dtype == DType.float64:
                for lane in range(Self.width):
                    if (
                        _needs_division_scaling(a[lane])
                        or _needs_division_scaling(b[lane])
                        or _needs_division_scaling(c[lane])
                        or _needs_division_scaling(d[lane])
                    ) and (
                        isfinite(a[lane])
                        and isfinite(b[lane])
                        and isfinite(c[lane])
                        and isfinite(d[lane])
                        and (c[lane] != 0 or d[lane] != 0)
                    ):
                        var (real, imag) = _scaled_division(
                            a[lane], b[lane], c[lane], d[lane]
                        )
                        re[lane] = real
                        im[lane] = imag

            return Self(re.cast[Self.dtype](), im.cast[Self.dtype]())
        else:
            var denom = rhs.re * rhs.re + rhs.im * rhs.im
            return Self(
                (self.re * rhs.re + self.im * rhs.im) / denom,
                (self.im * rhs.re - self.re * rhs.im) / denom,
            )

    def exp(self) -> Self where Self.dtype.is_floating_point():
        """`e^self`, via `e^a * (cos(b) + i*sin(b))`.

        Returns:
            The exponential of `self`.
        """
        var r = exp(self.re)
        return Self(r * cos(self.im), r * sin(self.im))

    def log(self) -> Self where Self.dtype.is_floating_point():
        """The principal natural logarithm of `self`.

        Returns:
            `log(|self|) + i*atan2(im, re)`.
        """
        var a = abs(self.re.cast[DType.float64]())
        var b = abs(self.im.cast[DType.float64]())
        var major = max(a, b)
        var minor = min(a, b)
        var use_ratio = major.gt(0) & (major - major).eq(0)
        var divisor = use_ratio.select(major, 1)
        var ratio = use_ratio.select(minor, 0) / divisor
        var magnitude_log = log(major) + 0.5 * log1p(ratio * ratio)

        # Close to the unit circle, compute |z|² - 1 directly to avoid
        # subtracting nearly equal logarithms and losing the small result.
        var near_unit = major.ge(0.75) & major.le(1.25)
        var near_major = near_unit.select(major, 1)
        var near_minor = near_unit.select(minor, 0)
        var delta = near_major - 1
        var minor_sq = near_minor * near_minor
        var sum = near_major + 1
        var radius_sq_delta = fma(delta, sum, minor_sq)
        # Recover the roundoff of minor² and of near_major + 1.
        var sum_error = near_major.lt(1).select(
            near_major - (sum - 1), 1 - (sum - near_major)
        )
        radius_sq_delta += (
            fma(near_minor, near_minor, -minor_sq) + delta * sum_error
        )
        magnitude_log = near_unit.select(
            0.5 * log1p(radius_sq_delta), magnitude_log
        )
        magnitude_log = (a.eq(a) & b.eq(b)).select(
            magnitude_log, (a - a) + (b - b)
        )
        return Self(magnitude_log.cast[Self.dtype](), atan2(self.im, self.re))

    def sqrt(self) -> Self where Self.dtype.is_floating_point():
        """The principal square root of `self`.

        Returns:
            `w` such that `w * w == self` and `w.re >= 0`.
        """
        var x = self.re.cast[DType.float64]()
        var y = self.im.cast[DType.float64]()
        var a = abs(x)
        var b = abs(y)
        var major = max(a, b)
        var minor = min(a, b)
        var zero = major.eq(0)
        var divisor = zero.select(1.0, major)
        var ratio = minor / divisor
        # Evaluate the larger result directly and recover the smaller from
        # 2 * re * im = y, avoiding a subtraction of nearly equal values.
        var dominant = sqrt(major) * sqrt(
            0.5 * (sqrt(1 + ratio * ratio) + a / divisor)
        )
        var smaller = b / zero.select(1.0, 2 * dominant)
        var re = x.lt(0).select(smaller, dominant)
        var im = x.lt(0).select(dominant, smaller)

        # Keep the original nonfinite behavior without squaring the inputs.
        var nonfinite = (major - major).ne(0)
        var nan = a.ne(a) | b.ne(b)
        var radius = nan.select((a - a) + (b - b), major)
        re = (nonfinite | nan).select(sqrt(0.5 * radius + 0.5 * x), re)
        im = (nonfinite | nan).select(sqrt(0.5 * radius - 0.5 * x), im)
        return Self(re.cast[Self.dtype](), copysign(im, y).cast[Self.dtype]())

    def sin(self) -> Self where Self.dtype.is_floating_point():
        """`sin(self)`, via `sin(a)*cosh(b) + i*cos(a)*sinh(b)`.

        Returns:
            The sine of `self`.
        """
        return Self(sin(self.re) * cosh(self.im), cos(self.re) * sinh(self.im))

    def cos(self) -> Self where Self.dtype.is_floating_point():
        """`cos(self)`, via `cos(a)*cosh(b) - i*sin(a)*sinh(b)`.

        Returns:
            The cosine of `self`.
        """
        return Self(cos(self.re) * cosh(self.im), -sin(self.re) * sinh(self.im))


def _needs_division_scaling(value: Float64) -> Bool:
    var magnitude = abs(value)
    return magnitude > 1e100 or (magnitude != 0 and magnitude < 1e-100)


def _scale_by_power_of_two(var value: Float64, var exponent: Int32) -> Float64:
    # Mojo 1.3.0 ldexp can wrap exponents outside the normal range.
    # Apply normal powers of two and let multiplication round subnormals.
    if value == 0:
        return value
    while exponent < -1022:
        value *= ldexp(Float64(1), Int32(-512))
        exponent += 512
    while exponent > 1023:
        value *= ldexp(Float64(1), Int32(512))
        exponent -= 512
    return value * ldexp(Float64(1), exponent)


def _decompose(value: Float64) -> Tuple[Float64, Int32]:
    # A zero term must never set the shared exponent of a nonzero sum.
    if value == 0:
        return (value, -4096)

    var parts = frexp(value)
    return (parts[0], Int32(parts[1]))


def _sum_products(
    a: Float64,
    ae: Int32,
    b: Float64,
    be: Int32,
    c: Float64,
    ce: Int32,
    d: Float64,
    de: Int32,
) -> Tuple[Float64, Int32]:
    var first = ae + be
    var second = ce + de
    var exponent = first if first > second else second
    var first_product = a * b
    var second_product = c * d
    var sum = _scale_by_power_of_two(
        first_product, first - exponent
    ) + _scale_by_power_of_two(second_product, second - exponent)
    if first_product * second_product < 0:
        # Recover product rounding errors if the terms can cancel.
        sum += _scale_by_power_of_two(
            fma(a, b, -first_product), first - exponent
        ) + _scale_by_power_of_two(
            fma(c, d, -second_product), second - exponent
        )
    return (sum, exponent)


def _scaled_division(
    a: Float64, b: Float64, c: Float64, d: Float64
) -> Tuple[Float64, Float64]:
    var (an, ae) = _decompose(a)
    var (bn, be) = _decompose(b)
    var (cn, ce) = _decompose(c)
    var (dn, de) = _decompose(d)
    # Scale each product independently: scaling both components of an
    # operand together can erase a tiny component of the final quotient.
    var (denom, denom_exp) = _sum_products(cn, ce, cn, ce, dn, de, dn, de)
    var (re, re_exp) = _sum_products(an, ae, cn, ce, bn, be, dn, de)
    var (im, im_exp) = _sum_products(bn, be, cn, ce, -an, ae, dn, de)
    return (
        _scale_by_power_of_two(re / denom, re_exp - denom_exp),
        _scale_by_power_of_two(im / denom, im_exp - denom_exp),
    )
