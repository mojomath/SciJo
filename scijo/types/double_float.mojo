# ===----------------------------------------------------------------------=== #
# SciJo: DoubleFloat conformer for scijo.types
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""DoubleFloat (`scijo.types.double_float`)
==========================================
Unevaluated-sum double-precision floating-point arithmetic:
`DoubleFloat[dtype, width]` represents a real number as the non-overlapping
sum `hi + lo` of two `SIMD[dtype, width]` values with `|lo| <= 0.5 * ulp(hi)`,
roughly doubling the significand precision (~106 bits for `DType.float64`,
~48 bits for `DType.float32`) while keeping the exponent range of `dtype`.

`DoubleFloat` is a pure register struct with zero heap allocations,
completely branchless, SIMD-wide, and GPU-safe (instantiations at
`DType.float32` emit zero `Float64` runtime instructions, so they compile
and execute natively on Apple Silicon Metal and other `Float32`-only GPUs).

Primary References
------------------
- Dekker, T. J. (1971). "A floating-point technique for extending the
  available precision." *Numerische Mathematik* 18(3), 224-242
  (`quick_two_sum`).
- Knuth, D. E. (1997). *The Art of Computer Programming, Vol. 2:
  Seminumerical Algorithms* (3rd ed.), Section 4.2.2, Theorem B (`two_sum`).
- Hida, Y., Li, X. S., & Bailey, D. H. (2001). "Algorithms for Quad-Double
  Precision Floating Point Arithmetic." *Proc. 15th IEEE Symposium on
  Computer Arithmetic (ARITH-15)*, pp. 155-162 (double-double arithmetic,
  division, rounding, and elementary functions).
- Abramowitz, M., & Stegun, I. A. (1964). *Handbook of Mathematical
  Functions*, Eqs. 7.1.6 and 7.1.14 (and NIST DLMF §§7.6, 7.9) for `erf`
  and `erfc`.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import (
    ceil as _std_ceil,
    copysign as _std_copysign,
    floor as _std_floor,
    fma as _std_fma,
    frexp as _std_frexp,
    isfinite as _std_isfinite,
    isnan as _std_isnan,
    sqrt as _std_sqrt,
    trunc as _std_trunc,
)

from std.memory import bitcast as _std_bitcast

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from .numeric import Numeric


# ===----------------------------------------------------------------------=== #
# Error-Free Transformations (EFTs)
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _quick_two_sum[
    dtype: DType, width: Int
](a: SIMD[dtype, width], b: SIMD[dtype, width]) -> Tuple[
    SIMD[dtype, width], SIMD[dtype, width]
]:
    """Computes `s = fl(a + b)` and exact error `e = (a + b) - s` assuming
    `|a| >= |b|`.

    Reference: Dekker (1971), *Numerische Mathematik* 18, 224-242;
    Hida, Li, & Bailey (2001), *ARITH-15*, pp. 155-162.

    Parameters:
        dtype: Floating-point element dtype.
        width: SIMD vector width.

    Args:
        a: Larger-magnitude addend (`|a| >= |b|`).
        b: Smaller-magnitude addend.

    Returns:
        A tuple `(s, e)` with `s + e = a + b` exactly.
    """
    var s = a + b
    var e = b - (s - a)
    return (s, e)


@inline(.always)
def _two_sum[
    dtype: DType, width: Int
](a: SIMD[dtype, width], b: SIMD[dtype, width]) -> Tuple[
    SIMD[dtype, width], SIMD[dtype, width]
]:
    """Computes `s = fl(a + b)` and exact error `e = (a + b) - s` with no
    magnitude ordering requirement.

    Reference: Knuth (1997), *TAOCP Vol. 2* (3rd ed.), Section 4.2.2,
    Theorem B; Hida, Li, & Bailey (2001), *ARITH-15*, pp. 155-162.

    Parameters:
        dtype: Floating-point element dtype.
        width: SIMD vector width.

    Args:
        a: First addend.
        b: Second addend.

    Returns:
        A tuple `(s, e)` with `s + e = a + b` exactly.
    """
    var s = a + b
    var bb = s - a
    var e = (a - (s - bb)) + (b - bb)
    return (s, e)


@inline(.always)
def _two_prod[
    dtype: DType, width: Int
](a: SIMD[dtype, width], b: SIMD[dtype, width]) -> Tuple[
    SIMD[dtype, width], SIMD[dtype, width]
]:
    """Computes `p = fl(a * b)` and exact error `e = a * b - p` using hardware
    fused multiply-add.

    Reference: Hida, Li, & Bailey (2001), *ARITH-15*, pp. 155-162 (FMA variant).

    Parameters:
        dtype: Floating-point element dtype.
        width: SIMD vector width.

    Args:
        a: First factor.
        b: Second factor.

    Returns:
        A tuple `(p, e)` with `p + e = a * b` exactly.
    """
    var p = a * b
    var e = _std_fma(a, b, -p)
    return (p, e)


# ===----------------------------------------------------------------------=== #
# DoubleFloat struct
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct DoubleFloat[dtype: DType = DType.float64, width: Int = 1](
    Copyable,
    Deinitable,
    ImplicitlyCopyable,
    Movable,
    Numeric,
):
    """Unevaluated sum `hi + lo` doubling the significand precision of `dtype`.

    Parameters:
        dtype: Underlying floating-point `DType` (defaults to `DType.float64`).
        width: SIMD vector width (defaults to `1`).
    """

    var hi: SIMD[Self.dtype, Self.width]
    var lo: SIMD[Self.dtype, Self.width]

    # ===------------------------------------------------------------------=== #
    # Constructors & Conversions
    # ===------------------------------------------------------------------=== #

    @staticmethod
    @inline(.always)
    def one() -> Self:
        """The multiplicative identity, `(1, 0)`.

        Returns:
            `Self` equal to one.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "DoubleFloat requires a floating-point dtype"
        return Self(
            SIMD[Self.dtype, Self.width](1.0),
            SIMD[Self.dtype, Self.width](0.0),
        )

    @staticmethod
    @inline(.always)
    def constant(v: Float64) -> Self:
        """Embeds a literal `Float64` as `DoubleFloat(v, 0)`.

        Cast to `SIMD[Self.dtype, Self.width]` directly so `Float32`
        instantiations emit zero `Float64` runtime operations.

        Args:
            v: The literal value to embed.

        Returns:
            `Self` representing `(v, 0)`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "DoubleFloat requires a floating-point dtype"
        return Self(
            SIMD[Self.dtype, Self.width](v),
            SIMD[Self.dtype, Self.width](0.0),
        )

    @staticmethod
    @inline(.always)
    def from_parts(
        hi: SIMD[Self.dtype, Self.width],
        lo: SIMD[Self.dtype, Self.width],
    ) -> Self:
        """Constructs a normalized `DoubleFloat` from `(hi, lo)` via `two_sum`.

        Args:
            hi: High-order component.
            lo: Low-order component.

        Returns:
            Normalized `DoubleFloat` representing `hi + lo`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "DoubleFloat requires a floating-point dtype"
        var s, e = _two_sum(hi, lo)
        return Self(s, e)

    @inline(.always)
    def to_float(self) -> SIMD[Self.dtype, Self.width]:
        """Rounds `self` back to a single `SIMD[Self.dtype, Self.width]`.

        Returns:
            `self.hi + self.lo`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "DoubleFloat requires a floating-point dtype"
        return self.hi + self.lo

    # ===------------------------------------------------------------------=== #
    # Internal compile-time constant splitting & branchless helpers
    # ===------------------------------------------------------------------=== #

    @staticmethod
    @inline(.always)
    def _const_pair[hi_f64: Float64, lo_f64: Float64]() -> Self:
        """Splits a 106-bit compile-time constant `(hi_f64, lo_f64)` into a
        `DoubleFloat` of `Self.dtype` entirely at compile time, emitting zero
        `Float64` runtime operations when `Self.dtype == DType.float32`.
        """
        comptime hi = Scalar[Self.dtype](hi_f64)
        comptime lo = Scalar[Self.dtype]((hi_f64 - Float64(hi)) + lo_f64)
        return Self(
            SIMD[Self.dtype, Self.width](hi),
            SIMD[Self.dtype, Self.width](lo),
        )

    @staticmethod
    @inline(.always)
    def _select_mask(
        cond: SIMD[DType.bool, Self.width],
        when_true: Self,
        when_false: Self,
    ) -> Self:
        """Branchless lane-wise selection using a boolean SIMD mask."""
        return Self(
            cond.select(when_true.hi, when_false.hi),
            cond.select(when_true.lo, when_false.lo),
        )

    @staticmethod
    @inline(.always)
    def _scale_pow2(
        x: Self,
        k: SIMD[DType.int32, Self.width],
    ) -> Self:
        """Exact branchless scaling `x * 2^k` via IEEE-754 exponent bitcast.

        Splits `k = k1 + k2` so both `2^k1` and `2^k2` stay normal across the
        full subnormal-to-overflow range, with zero `Float64` runtime ops in
        `Float32` mode.
        """
        var zero = SIMD[Self.dtype, Self.width](0.0)
        comptime if Self.dtype == DType.float64:
            var k_lo = SIMD[DType.int32, Self.width](-1500)
            var k_hi = SIMD[DType.int32, Self.width](1500)
            var kc = k.lt(k_lo).select(k_lo, k.gt(k_hi).select(k_hi, k))
            var k1 = kc >> 1
            var k2 = kc - k1
            var bias = SIMD[DType.int64, Self.width](1023)
            var s1 = rebind[SIMD[Self.dtype, Self.width]](
                _std_bitcast[DType.float64, Self.width](
                    (k1.cast[DType.int64]() + bias) << 52
                )
            )
            var s2 = rebind[SIMD[Self.dtype, Self.width]](
                _std_bitcast[DType.float64, Self.width](
                    (k2.cast[DType.int64]() + bias) << 52
                )
            )
            var r_hi = (x.hi * s1) * s2
            var r_lo = (x.lo * s1) * s2
            r_lo = _std_isfinite(r_hi).select(r_lo, zero)
            return Self(r_hi, r_lo)
        elif Self.dtype == DType.float32:
            var k_lo = SIMD[DType.int32, Self.width](-200)
            var k_hi = SIMD[DType.int32, Self.width](200)
            var kc = k.lt(k_lo).select(k_lo, k.gt(k_hi).select(k_hi, k))
            var k1 = kc >> 1
            var k2 = kc - k1
            var bias = SIMD[DType.int32, Self.width](127)
            var s1 = rebind[SIMD[Self.dtype, Self.width]](
                _std_bitcast[DType.float32, Self.width]((k1 + bias) << 23)
            )
            var s2 = rebind[SIMD[Self.dtype, Self.width]](
                _std_bitcast[DType.float32, Self.width]((k2 + bias) << 23)
            )
            var r_hi = (x.hi * s1) * s2
            var r_lo = (x.lo * s1) * s2
            r_lo = _std_isfinite(r_hi).select(r_lo, zero)
            return Self(r_hi, r_lo)
        elif Self.dtype == DType.float16:
            var k_lo = SIMD[DType.int32, Self.width](-28)
            var k_hi = SIMD[DType.int32, Self.width](28)
            var kc = k.lt(k_lo).select(k_lo, k.gt(k_hi).select(k_hi, k))
            var k1 = kc >> 1
            var k2 = kc - k1
            var bias = SIMD[DType.int16, Self.width](15)
            var s1 = rebind[SIMD[Self.dtype, Self.width]](
                _std_bitcast[DType.float16, Self.width](
                    (k1.cast[DType.int16]() + bias) << 10
                )
            )
            var s2 = rebind[SIMD[Self.dtype, Self.width]](
                _std_bitcast[DType.float16, Self.width](
                    (k2.cast[DType.int16]() + bias) << 10
                )
            )
            var r_hi = (x.hi * s1) * s2
            var r_lo = (x.lo * s1) * s2
            r_lo = _std_isfinite(r_hi).select(r_lo, zero)
            return Self(r_hi, r_lo)
        else:
            # bfloat16 and other IEEE-like 8-bit exponent formats
            var k_lo = SIMD[DType.int32, Self.width](-200)
            var k_hi = SIMD[DType.int32, Self.width](200)
            var kc = k.lt(k_lo).select(k_lo, k.gt(k_hi).select(k_hi, k))
            var k1 = kc >> 1
            var k2 = kc - k1
            var bias = SIMD[DType.int32, Self.width](127)
            var s1 = _std_bitcast[DType.float32, Self.width](
                (k1 + bias) << 23
            ).cast[Self.dtype]()
            var s2 = _std_bitcast[DType.float32, Self.width](
                (k2 + bias) << 23
            ).cast[Self.dtype]()
            var r_hi = (x.hi * s1) * s2
            var r_lo = (x.lo * s1) * s2
            r_lo = _std_isfinite(r_hi).select(r_lo, zero)
            return Self(r_hi, r_lo)

    @inline(.always)
    def _mul_pow2[scale: Float64](self) -> Self:
        """Exact scaling by a compile-time power of two (zero rounding error).
        """
        comptime s = Scalar[Self.dtype](scale)
        var sv = SIMD[Self.dtype, Self.width](s)
        return Self(self.hi * sv, self.lo * sv)

    # ===------------------------------------------------------------------=== #
    # Basic Arithmetic (Dekker 1971; Knuth 1997; Hida, Li, & Bailey 2001)
    # ===------------------------------------------------------------------=== #

    @inline(.always)
    def __add__(self, rhs: Self) -> Self:
        """IEEE-accurate double-float addition `self + rhs`.

        Uses two-sum on both high and low parts followed by two-stage
        renormalization so cancellation in `hi` preserves full low-part
        accuracy (Hida, Li, & Bailey 2001, *ARITH-15*, pp. 155-162).

        Args:
            rhs: The value to add.

        Returns:
            The sum `self + rhs`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "DoubleFloat requires a floating-point dtype"
        var s1, s2 = _two_sum(self.hi, rhs.hi)
        var t1, t2 = _two_sum(self.lo, rhs.lo)
        var c = s2 + t1
        var v1, v2 = _quick_two_sum(s1, c)
        var w = t2 + v2
        var r_hi, r_lo = _quick_two_sum(v1, w)
        return Self(r_hi, r_lo)

    @inline(.always)
    def __neg__(self) -> Self:
        """Exact negation `-self`.

        Returns:
            `DoubleFloat(-self.hi, -self.lo)`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "DoubleFloat requires a floating-point dtype"
        return Self(-self.hi, -self.lo)

    @inline(.always)
    def __mul__(self, rhs: Self) -> Self:
        """Double-float multiplication `self * rhs` via FMA `two_prod`.

        Reference: Hida, Li, & Bailey (2001), *ARITH-15*, pp. 155-162.

        Args:
            rhs: The value to multiply by.

        Returns:
            The product `self * rhs`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "DoubleFloat requires a floating-point dtype"
        var p1, p2 = _two_prod(self.hi, rhs.hi)
        p2 = _std_fma(self.hi, rhs.lo, p2)
        p2 = _std_fma(self.lo, rhs.hi, p2)
        var r_hi, r_lo = _quick_two_sum(p1, p2)
        return Self(r_hi, r_lo)

    @inline(.always)
    def __truediv__(self, rhs: Self) -> Self:
        """Accurate 3-term double-float division `self / rhs`.

        Reference: Hida, Li, & Bailey (2001), *ARITH-15*, pp. 155-162.

        Args:
            rhs: The value to divide by.

        Returns:
            The quotient `self / rhs`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "DoubleFloat requires a floating-point dtype"
        var zero = SIMD[Self.dtype, Self.width](0.0)
        var q1 = self.hi / rhs.hi
        var r = self - rhs * Self(q1, zero)
        var q2 = r.hi / rhs.hi
        r = r - rhs * Self(q2, zero)
        var q3 = r.hi / rhs.hi
        var s, e = _quick_two_sum(q1, q2)
        return Self(s, e) + Self(q3, zero)

    # ===------------------------------------------------------------------=== #
    # Magnitude, Sign, and Rounding (branchless)
    # ===------------------------------------------------------------------=== #

    @inline(.always)
    def abs(self) -> Self:
        """Branchless double-float absolute value `|self|`.

        Returns:
            `|self|`, normalizing `-0.0` to `+0.0`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "DoubleFloat requires a floating-point dtype"
        var zero = SIMD[Self.dtype, Self.width](0.0)
        var is_neg = self.hi.lt(zero) | (self.hi.eq(zero) & self.lo.lt(zero))
        var r_hi = self.hi.__abs__()
        var r_lo = is_neg.select(-self.lo, self.lo)
        r_lo = r_hi.eq(zero).select(r_lo.__abs__(), r_lo)
        return Self(r_hi, r_lo)

    @inline(.always)
    def copysign(self, sign: Self) -> Self:
        """Branchless IEEE-754 `copysign(self, sign)`.

        Args:
            sign: Value whose sign is copied.

        Returns:
            Value with magnitude of `self` and sign of `sign`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "DoubleFloat requires a floating-point dtype"
        var mag = self.abs()
        var zero = SIMD[Self.dtype, Self.width](0.0)
        var one = SIMD[Self.dtype, Self.width](1.0)
        var use_lo = sign.hi.eq(zero) & sign.lo.ne(zero)
        var s_src = use_lo.select(sign.lo, sign.hi)
        var s = _std_copysign(one, s_src)
        return Self(mag.hi * s, mag.lo * s)

    @inline(.always)
    def floor(self) -> Self:
        """Branchless double-float `floor(self)`.

        Reference: Hida, Li, & Bailey (2001), *ARITH-15*, pp. 155-162.

        Returns:
            The largest integer value not greater than `self`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "DoubleFloat requires a floating-point dtype"
        var zero = SIMD[Self.dtype, Self.width](0.0)
        var fhi = _std_floor(self.hi)
        var hi_is_int = fhi.eq(self.hi)
        var flo = hi_is_int.select(_std_floor(self.lo), zero)
        var r_hi, r_lo = _quick_two_sum(fhi, flo)
        return Self(r_hi, r_lo)

    @inline(.always)
    def ceil(self) -> Self:
        """Branchless double-float `ceil(self)`.

        Reference: Hida, Li, & Bailey (2001), *ARITH-15*, pp. 155-162.

        Returns:
            The smallest integer value not less than `self`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "DoubleFloat requires a floating-point dtype"
        var zero = SIMD[Self.dtype, Self.width](0.0)
        var chi = _std_ceil(self.hi)
        var hi_is_int = chi.eq(self.hi)
        var clo = hi_is_int.select(_std_ceil(self.lo), zero)
        var r_hi, r_lo = _quick_two_sum(chi, clo)
        return Self(r_hi, r_lo)

    @inline(.always)
    def trunc(self) -> Self:
        """Branchless double-float `trunc(self)` (round toward zero).

        Returns:
            `self` rounded toward zero to an integer value.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "DoubleFloat requires a floating-point dtype"
        var zero = SIMD[Self.dtype, Self.width](0.0)
        var is_neg = self.hi.lt(zero) | (self.hi.eq(zero) & self.lo.lt(zero))
        var f = self.floor()
        var c = self.ceil()
        return Self._select_mask(is_neg, c, f)

    # ===------------------------------------------------------------------=== #
    # Elementary Functions (Hida, Li, & Bailey 2001)
    # ===------------------------------------------------------------------=== #

    @inline(.always)
    def sqrt(self) -> Self:
        """Branchless double-float square root via one Newton-Raphson step.

        Computes `y0 = sqrt(hi)` and refines via `y0 + (self - y0^2) / (2*y0)`
        using exact `two_prod(y0, y0)`, doubling precision to ~106 bits
        (`float64`) or ~48 bits (`float32`). Branchlessly guards `self <= 0`
        and non-finite inputs.

        Reference: Hida, Li, & Bailey (2001), *ARITH-15*, pp. 155-162.

        Returns:
            The non-negative square root of `self`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "DoubleFloat requires a floating-point dtype"
        var zero = SIMD[Self.dtype, Self.width](0.0)
        var one = SIMD[Self.dtype, Self.width](1.0)
        var is_zero = self.hi.eq(zero) & self.lo.eq(zero)
        var special = is_zero | ~_std_isfinite(self.hi) | self.hi.lt(zero)
        var safe_hi = special.select(one, self.hi)
        var y0 = _std_sqrt(safe_hi)
        var sq_hi, sq_lo = _two_prod(y0, y0)
        var diff = self - Self(sq_hi, sq_lo)
        var corr = diff.hi / (y0 + y0)
        var r_hi, r_lo = _quick_two_sum(y0, corr)
        var fallback_hi = _std_sqrt(self.hi)
        return Self(
            special.select(fallback_hi, r_hi),
            special.select(zero, r_lo),
        )

    def exp(self) -> Self:
        """Branchless double-float exponential `e^self`.

        Uses double-float range reduction by `ln(2)`, argument halving by
        `2^6`, Taylor series for `exp(s) - 1`, cancellation-free repeated
        squaring `p <- 2*p + p^2`, and exact IEEE-754 power-of-2 scaling.

        Reference: Hida, Li, & Bailey (2001), *ARITH-15*, pp. 155-162.

        Returns:
            `e^self` accurate to full double-float precision.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "DoubleFloat requires a floating-point dtype"
        var zero = SIMD[Self.dtype, Self.width](0.0)
        var half = SIMD[Self.dtype, Self.width](0.5)

        # Overflow / underflow thresholds in Self.dtype (no Float64 in f32 mode)
        comptime OVERFLOW_X = Scalar[Self.dtype](
            710.0
        ) if Self.dtype == DType.float64 else Scalar[Self.dtype](89.0)
        comptime UNDERFLOW_X = Scalar[Self.dtype](
            -746.0
        ) if Self.dtype == DType.float64 else Scalar[Self.dtype](-104.0)

        var over_v = SIMD[Self.dtype, Self.width](OVERFLOW_X)
        var under_v = SIMD[Self.dtype, Self.width](UNDERFLOW_X)
        var is_nan = _std_isnan(self.hi)
        var is_over = self.hi.gt(over_v)
        var is_under = self.hi.lt(under_v)
        var clamped_hi = is_over.select(
            over_v, is_under.select(under_v, is_nan.select(zero, self.hi))
        )
        var clamped_lo = (is_over | is_under | is_nan).select(zero, self.lo)
        var xc = Self(clamped_hi, clamped_lo)

        # ln(2) to 106 bits (split at comptime for Self.dtype)
        var ln2 = Self._const_pair[0.6931471805599453, 2.3190468138462996e-17]()
        comptime INV_LN2 = Scalar[Self.dtype](1.4426950408889634)

        var kf = _std_floor(
            xc.hi * SIMD[Self.dtype, Self.width](INV_LN2) + half
        )
        var r = xc - Self(kf, zero) * ln2

        # Halve argument by 2^6 = 64 so |s| <= ln(2)/128 ~= 0.00542
        var s = r._mul_pow2[0.015625]()

        # Horner evaluation of (exp(s) - 1) / s = sum_{k=0}^{N-1} s^k / (k+1)!
        var p: Self
        comptime if Self.dtype == DType.float32:
            # Degree 6 in s: |s|^7 / 7! < 2.8e-20 << 2^-49
            p = Self._const_pair[
                0.001388888888888889, -5.300543954373577e-20
            ]()  # 1/6!
            p = (
                p * s
                + Self._const_pair[
                    0.008333333333333333, 1.1564823173178714e-19
                ]()
            )  # 1/5!
            p = (
                p * s
                + Self._const_pair[
                    0.041666666666666664, 2.3129646346357427e-18
                ]()
            )  # 1/4!
            p = (
                p * s
                + Self._const_pair[0.16666666666666666, 9.25185853854297e-18]()
            )  # 1/3!
            p = p * s + Self._const_pair[0.5, 0.0]()  # 1/2!
            p = p * s + Self.one()
        else:
            # Degree 12 in s: |s|^13 / 13! < 6.0e-40 << 2^-107
            p = Self._const_pair[
                2.08767569878681e-09, -1.20734505911326e-25
            ]()  # 1/12!
            p = (
                p * s
                + Self._const_pair[
                    2.505210838544172e-08, -1.448814070935912e-24
                ]()
            )  # 1/11!
            p = (
                p * s
                + Self._const_pair[
                    2.755731922398589e-07, 2.3767714622250297e-23
                ]()
            )  # 1/10!
            p = (
                p * s
                + Self._const_pair[
                    2.7557319223985893e-06, -1.858393274046472e-22
                ]()
            )  # 1/9!
            p = (
                p * s
                + Self._const_pair[
                    2.48015873015873e-05, 2.1511947866775882e-23
                ]()
            )  # 1/8!
            p = (
                p * s
                + Self._const_pair[
                    0.0001984126984126984, 1.7209558293420705e-22
                ]()
            )  # 1/7!
            p = (
                p * s
                + Self._const_pair[
                    0.001388888888888889, -5.300543954373577e-20
                ]()
            )  # 1/6!
            p = (
                p * s
                + Self._const_pair[
                    0.008333333333333333, 1.1564823173178714e-19
                ]()
            )  # 1/5!
            p = (
                p * s
                + Self._const_pair[
                    0.041666666666666664, 2.3129646346357427e-18
                ]()
            )  # 1/4!
            p = (
                p * s
                + Self._const_pair[0.16666666666666666, 9.25185853854297e-18]()
            )  # 1/3!
            p = p * s + Self._const_pair[0.5, 0.0]()  # 1/2!
            p = p * s + Self.one()
        p = p * s

        # Repeated squaring without 1+p cancellation: (1+p)^2 - 1 = 2*p + p^2
        for _ in range(6):
            p = p._mul_pow2[2.0]() + p * p

        var e_r = Self.one() + p
        var res = Self._scale_pow2(e_r, kf.cast[DType.int32]())

        # Branchless special-case selection (overflow -> +inf, underflow -> 0, NaN -> NaN)
        var pos_inf = SIMD[Self.dtype, Self.width](1.0) / zero
        var nan_v = zero / zero
        res = Self._select_mask(is_over, Self(pos_inf, zero), res)
        res = Self._select_mask(is_under, Self(zero, zero), res)
        res = Self._select_mask(is_nan, Self(nan_v, nan_v), res)
        return res

    def log(self) -> Self:
        """Branchless double-float natural logarithm `ln(self)`.

        Normalizes `self = m * 2^k` with `m in [sqrt(0.5), sqrt(2)]` (so
        `k == 0` near `self == 1`, avoiding cancellation and subnormal
        underflow), seeds `y0 = log(m.hi)`, and applies one Newton-Raphson
        step `y1 = y0 + (m * exp(-y0) - 1)` in `DoubleFloat`.

        Reference: Hida, Li, & Bailey (2001), *ARITH-15*, pp. 155-162.

        Returns:
            `ln(self)` accurate to full double-float precision.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "DoubleFloat requires a floating-point dtype"
        var zero = SIMD[Self.dtype, Self.width](0.0)
        var one = SIMD[Self.dtype, Self.width](1.0)
        var special = self.hi.le(zero) | ~_std_isfinite(self.hi)
        var safe = Self(
            special.select(one, self.hi),
            special.select(zero, self.lo),
        )

        # Extract exponent via frexp and center mantissa in [sqrt(0.5), sqrt(2)]
        var fx = _std_frexp(safe.hi)
        var frac = fx[0]
        var exp_f = fx[1]
        var k = exp_f.cast[DType.int32]()
        comptime SQRT_HALF = Scalar[Self.dtype](0.7071067811865476)
        var below = frac.lt(SIMD[Self.dtype, Self.width](SQRT_HALF))
        k = below.select(k - 1, k)
        var m = Self._scale_pow2(safe, -k)

        # Initial p-bit estimate + 2nd-order Taylor correction in DoubleFloat:
        # ln(m) = y0 + ln(1 + r) = y0 + r - r^2/2 + O(r^3), where r = m*exp(-y0) - 1.
        # The -r^2/2 term preserves full 2p-bit relative accuracy even when m ~= 1 (y0 == 0).
        var y0 = Self(m.hi.log(), zero)
        var r = m * (-y0).exp() - Self.one()
        var y1 = y0 + (r - (r * r)._mul_pow2[0.5]())

        var ln2 = Self._const_pair[0.6931471805599453, 2.3190468138462996e-17]()
        var res = y1 + Self(k.cast[Self.dtype](), zero) * ln2

        # Fallback for self <= 0, +inf, NaN matches IEEE-754 log(hi)
        var fallback_hi = self.hi.log()
        return Self(
            special.select(fallback_hi, res.hi),
            special.select(zero, res.lo),
        )

    def _sincos(self) -> Tuple[Self, Self]:
        """Simultaneously computes `(sin(self), cos(self))` branchlessly.

        Uses 3-word range reduction by `pi/2`, argument halving by `2^5`,
        Taylor series for `sin(s)` and `cos(s) - 1`, cancellation-free
        double-angle reconstruction (`cos(2t) - 1 = -2*sin^2(t)`), and
        branchless quadrant selection.

        Reference: Hida, Li, & Bailey (2001), *ARITH-15*, pp. 155-162.

        Returns:
            A tuple `(sin(self), cos(self))`.
        """
        var zero = SIMD[Self.dtype, Self.width](0.0)
        var half = SIMD[Self.dtype, Self.width](0.5)
        var is_bad = ~_std_isfinite(self.hi)
        var safe = Self(
            is_bad.select(zero, self.hi),
            is_bad.select(zero, self.lo),
        )

        # 3-word pi/2 reduction for accuracy on large arguments
        comptime TWO_OVER_PI = Scalar[Self.dtype](0.6366197723675814)
        var kf = _std_floor(
            safe.hi * SIMD[Self.dtype, Self.width](TWO_OVER_PI) + half
        )
        var k_df = Self(kf, zero)

        var pi2_hi_lo = Self._const_pair[
            1.5707963267948966, 6.123233995736766e-17
        ]()
        # Third word of pi/2 for extra reduction precision
        comptime PI2_TAIL_F64 = -1.4973849048591698e-33
        comptime PI2_HI_S = Scalar[Self.dtype](1.5707963267948966)
        comptime PI2_REM1 = (
            1.5707963267948966 - Float64(PI2_HI_S)
        ) + 6.123233995736766e-17
        comptime PI2_LO_S = Scalar[Self.dtype](PI2_REM1)
        comptime PI2_TAIL_S = Scalar[Self.dtype](
            (PI2_REM1 - Float64(PI2_LO_S)) + PI2_TAIL_F64
        )
        var pi2_tail = Self(SIMD[Self.dtype, Self.width](PI2_TAIL_S), zero)

        var r = (safe - k_df * pi2_hi_lo) - k_df * pi2_tail

        # Halve argument by 2^5 = 32 so |s| <= pi/128 ~= 0.02454
        var s = r._mul_pow2[0.03125]()
        var s2 = s * s

        # Taylor series for sin(s)/s and (cos(s) - 1)/s^2
        var sn_poly: Self
        var cm1_poly: Self
        comptime if Self.dtype == DType.float32:
            # sin(s)/s: terms through s^8/9! (err < 1e-20 << 2^-49)
            sn_poly = Self._const_pair[
                2.7557319223985893e-06, -1.858393274046472e-22
            ]()  # +1/9!
            sn_poly = (
                sn_poly * s2
                - Self._const_pair[
                    0.0001984126984126984, 1.7209558293420705e-22
                ]()
            )  # -1/7!
            sn_poly = (
                sn_poly * s2
                + Self._const_pair[
                    0.008333333333333333, 1.1564823173178714e-19
                ]()
            )  # +1/5!
            sn_poly = (
                sn_poly * s2
                - Self._const_pair[0.16666666666666666, 9.25185853854297e-18]()
            )  # -1/3!
            sn_poly = sn_poly * s2 + Self.one()

            # (cos(s)-1)/s^2: terms through s^6/8! (err < 3.3e-18 << 2^-49)
            cm1_poly = Self._const_pair[
                2.48015873015873e-05, 2.1511947866775882e-23
            ]()  # +1/8!
            cm1_poly = (
                cm1_poly * s2
                - Self._const_pair[
                    0.001388888888888889, -5.300543954373577e-20
                ]()
            )  # -1/6!
            cm1_poly = (
                cm1_poly * s2
                + Self._const_pair[
                    0.041666666666666664, 2.3129646346357427e-18
                ]()
            )  # +1/4!
            cm1_poly = cm1_poly * s2 - Self._const_pair[0.5, 0.0]()  # -1/2!
        else:
            # sin(s)/s: terms through s^14/15! (err < 5.6e-37 << 2^-107)
            sn_poly = -Self._const_pair[
                7.647163731819816e-13, 7.03872877733453e-30
            ]()  # -1/15!
            sn_poly = (
                sn_poly * s2
                + Self._const_pair[
                    1.6059043836821613e-10, 1.2585294588752098e-26
                ]()
            )  # +1/13!
            sn_poly = (
                sn_poly * s2
                - Self._const_pair[
                    2.505210838544172e-08, -1.448814070935912e-24
                ]()
            )  # -1/11!
            sn_poly = (
                sn_poly * s2
                + Self._const_pair[
                    2.7557319223985893e-06, -1.858393274046472e-22
                ]()
            )  # +1/9!
            sn_poly = (
                sn_poly * s2
                - Self._const_pair[
                    0.0001984126984126984, 1.7209558293420705e-22
                ]()
            )  # -1/7!
            sn_poly = (
                sn_poly * s2
                + Self._const_pair[
                    0.008333333333333333, 1.1564823173178714e-19
                ]()
            )  # +1/5!
            sn_poly = (
                sn_poly * s2
                - Self._const_pair[0.16666666666666666, 9.25185853854297e-18]()
            )  # -1/3!
            sn_poly = sn_poly * s2 + Self.one()

            # (cos(s)-1)/s^2: terms through s^12/14! (err < 3.4e-34 < 2^-111)
            cm1_poly = -Self._const_pair[
                1.1470745597729725e-11, 2.0655512752830745e-28
            ]()  # -1/14!
            cm1_poly = (
                cm1_poly * s2
                + Self._const_pair[
                    2.08767569878681e-09, -1.20734505911326e-25
                ]()
            )  # +1/12!
            cm1_poly = (
                cm1_poly * s2
                - Self._const_pair[
                    2.755731922398589e-07, 2.3767714622250297e-23
                ]()
            )  # -1/10!
            cm1_poly = (
                cm1_poly * s2
                + Self._const_pair[
                    2.48015873015873e-05, 2.1511947866775882e-23
                ]()
            )  # +1/8!
            cm1_poly = (
                cm1_poly * s2
                - Self._const_pair[
                    0.001388888888888889, -5.300543954373577e-20
                ]()
            )  # -1/6!
            cm1_poly = (
                cm1_poly * s2
                + Self._const_pair[
                    0.041666666666666664, 2.3129646346357427e-18
                ]()
            )  # +1/4!
            cm1_poly = cm1_poly * s2 - Self._const_pair[0.5, 0.0]()  # -1/2!

        var sn = s * sn_poly
        var cm1 = s2 * cm1_poly

        # Double-angle reconstruction (5 doublings) without cancellation:
        # sin(2t) = 2 * sin(t) * (1 + (cos(t) - 1))
        # cos(2t) - 1 = -2 * sin(t)^2
        for _ in range(5):
            var sn_next = sn._mul_pow2[2.0]() * (Self.one() + cm1)
            var cm1_next = -(sn * sn)._mul_pow2[2.0]()
            sn = sn_next
            cm1 = cm1_next

        var sin_r = sn
        var cos_r = Self.one() + cm1

        # Quadrant q = k mod 4 in {0, 1, 2, 3}
        var q = kf - SIMD[Self.dtype, Self.width](4.0) * _std_floor(
            kf * SIMD[Self.dtype, Self.width](0.25)
        )
        var q1 = q.eq(SIMD[Self.dtype, Self.width](1.0))
        var q2 = q.eq(SIMD[Self.dtype, Self.width](2.0))
        var q3 = q.eq(SIMD[Self.dtype, Self.width](3.0))

        var sin_val = Self._select_mask(q1 | q3, cos_r, sin_r)
        var sin_out = Self._select_mask(q2 | q3, -sin_val, sin_val)

        var cos_val = Self._select_mask(q1 | q3, sin_r, cos_r)
        var cos_out = Self._select_mask(q1 | q2, -cos_val, cos_val)

        var nan_v = zero / zero
        var nan_df = Self(nan_v, nan_v)
        sin_out = Self._select_mask(is_bad, nan_df, sin_out)
        cos_out = Self._select_mask(is_bad, nan_df, cos_out)
        return (sin_out, cos_out)

    @inline(.always)
    def sin(self) -> Self:
        """Branchless double-float sine `sin(self)` in radians.

        Returns:
            `sin(self)` accurate to full double-float precision.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "DoubleFloat requires a floating-point dtype"
        var s, _ = self._sincos()
        return s

    @inline(.always)
    def cos(self) -> Self:
        """Branchless double-float cosine `cos(self)` in radians.

        Returns:
            `cos(self)` accurate to full double-float precision.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "DoubleFloat requires a floating-point dtype"
        var _, c = self._sincos()
        return c

    # ===------------------------------------------------------------------=== #
    # Error Functions (Abramowitz & Stegun Eqs. 7.1.6 & 7.1.14 / DLMF §§7.6, 7.9)
    # ===------------------------------------------------------------------=== #

    @staticmethod
    def _erf_series(ax: Self) -> Self:
        """Non-alternating power series for `erf(ax)` with `0 <= ax <= 4.5`.

        Formula:
            `erf(x) = (2/sqrt(pi)) * x * exp(-x^2) * sum_{n=0}^{N} (2*x^2)^n / (2n+1)!!`

        Reference: Abramowitz & Stegun (1964), Eq. 7.1.6; DLMF §7.6.
        """
        var zero = SIMD[Self.dtype, Self.width](0.0)
        var two_over_sqrt_pi = Self._const_pair[
            1.1283791670955126, 1.533545961316588e-17
        ]()
        var x2 = ax * ax
        var two_x2 = x2._mul_pow2[2.0]()
        var term = Self.one()
        var acc = Self.one()

        comptime N_TERMS = 70 if Self.dtype == DType.float32 else 100
        for n in range(1, N_TERMS + 1):
            var denom = Self(
                SIMD[Self.dtype, Self.width](Scalar[Self.dtype](2 * n + 1)),
                zero,
            )
            term = (term * two_x2) / denom
            acc = acc + term

        return two_over_sqrt_pi * ax * (-x2).exp() * acc

    @staticmethod
    def _erfc_cf[n_steps: Int](ax: Self) -> Self:
        """Laplace continued fraction for `erfc(ax)` with `ax > 0`.

        Formula:
            `erfc(x) = (exp(-x^2) / sqrt(pi)) / (x + (1/2)/(x + 1/(x + (3/2)/(x + ...))))`

        Reference: Abramowitz & Stegun (1964), Eq. 7.1.14; DLMF §7.9.
        """
        var zero = SIMD[Self.dtype, Self.width](0.0)
        var inv_sqrt_pi = Self._const_pair[
            0.5641895835477563, 7.66772980658294e-18
        ]()
        var cf = Self(zero, zero)
        for i in range(n_steps):
            var k = n_steps - i
            var a_k = Self(
                SIMD[Self.dtype, Self.width](
                    Scalar[Self.dtype](k) * Scalar[Self.dtype](0.5)
                ),
                zero,
            )
            cf = a_k / (ax + cf)
        var x2 = ax * ax
        return (inv_sqrt_pi * (-x2).exp()) / (ax + cf)

    def erf(self) -> Self:
        """Branchless double-float error function `erf(self)`.

        Blends the non-alternating series (Abramowitz & Stegun 7.1.6) for
        `|self| <= 4.5` with `1 - erfc_cf(|self|)` using the Laplace continued
        fraction (Abramowitz & Stegun 7.1.14 / DLMF §7.9) for `|self| > 4.5`.

        Returns:
            `erf(self)` accurate to full double-float precision.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "DoubleFloat requires a floating-point dtype"
        var zero = SIMD[Self.dtype, Self.width](0.0)
        var one = SIMD[Self.dtype, Self.width](1.0)
        var is_nan = _std_isnan(self.hi)
        var ax = self.abs()
        ax = Self._select_mask(is_nan, Self(zero, zero), ax)

        comptime CUTOFF = Scalar[Self.dtype](4.5)
        comptime SATURATE = Scalar[Self.dtype](
            11.0
        ) if Self.dtype == DType.float32 else Scalar[Self.dtype](28.0)

        var cutoff_v = SIMD[Self.dtype, Self.width](CUTOFF)
        var sat_v = SIMD[Self.dtype, Self.width](SATURATE)
        var use_cf = ax.hi.gt(cutoff_v)
        var is_sat = ax.hi.gt(sat_v)

        var ax_ser = Self._select_mask(use_cf, Self(cutoff_v, zero), ax)
        var ax_cf = Self._select_mask(
            use_cf,
            Self._select_mask(is_sat, Self(sat_v, zero), ax),
            Self(cutoff_v, zero),
        )

        var erf_ser = Self._erf_series(ax_ser)
        comptime CF_STEPS = 20 if Self.dtype == DType.float32 else 60
        var erf_cf = Self.one() - Self._erfc_cf[CF_STEPS](ax_cf)
        erf_cf = Self._select_mask(is_sat, Self.one(), erf_cf)

        var mag = Self._select_mask(use_cf, erf_cf, erf_ser)

        # Odd symmetry: erf(-x) = -erf(x)
        var use_lo = self.hi.eq(zero) & self.lo.ne(zero)
        var s_src = use_lo.select(self.lo, self.hi)
        var s = _std_copysign(one, s_src)
        var res = Self(mag.hi * s, mag.lo * s)

        var nan_v = zero / zero
        return Self._select_mask(is_nan, Self(nan_v, nan_v), res)

    def erfc(self) -> Self:
        """Branchless double-float complementary error function `erfc(self)`.

        Uses the non-alternating series `1 - erf(|self|)` (Abramowitz & Stegun
        7.1.6) for small `|self|` and the Laplace continued fraction
        (Abramowitz & Stegun 7.1.14 / DLMF §7.9) for larger `|self|` to avoid
        subtractive cancellation in the tail, blended branchlessly. For
        negative arguments uses `erfc(-x) = 2 - erfc(x)`.

        Returns:
            `erfc(self)` accurate to full double-float precision.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "DoubleFloat requires a floating-point dtype"
        var zero = SIMD[Self.dtype, Self.width](0.0)
        var is_nan = _std_isnan(self.hi)
        var ax = self.abs()
        ax = Self._select_mask(is_nan, Self(zero, zero), ax)

        # Crossover chosen to preserve high relative accuracy in erfc:
        # for Float32: cutoff=2.0 (CF M=50 -> rel < 8e-16);
        # for Float64: cutoff=3.5 (CF M=80 -> rel < 1.4e-33).
        comptime CUTOFF = Scalar[Self.dtype](
            2.0
        ) if Self.dtype == DType.float32 else Scalar[Self.dtype](3.5)
        comptime SATURATE = Scalar[Self.dtype](
            11.0
        ) if Self.dtype == DType.float32 else Scalar[Self.dtype](28.0)

        var cutoff_v = SIMD[Self.dtype, Self.width](CUTOFF)
        var sat_v = SIMD[Self.dtype, Self.width](SATURATE)
        var use_cf = ax.hi.gt(cutoff_v)
        var is_sat = ax.hi.gt(sat_v)

        var ax_ser = Self._select_mask(use_cf, Self(cutoff_v, zero), ax)
        var ax_cf = Self._select_mask(
            use_cf,
            Self._select_mask(is_sat, Self(sat_v, zero), ax),
            Self(cutoff_v, zero),
        )

        var erfc_ser = Self.one() - Self._erf_series(ax_ser)
        comptime CF_STEPS = 50 if Self.dtype == DType.float32 else 80
        var erfc_cf = Self._erfc_cf[CF_STEPS](ax_cf)
        erfc_cf = Self._select_mask(is_sat, Self(zero, zero), erfc_cf)

        var pos_res = Self._select_mask(use_cf, erfc_cf, erfc_ser)

        # Negative symmetry: erfc(-x) = 2 - erfc(x)
        var is_neg = self.hi.lt(zero) | (self.hi.eq(zero) & self.lo.lt(zero))
        var two = Self(SIMD[Self.dtype, Self.width](2.0), zero)
        var res = Self._select_mask(is_neg, two - pos_res, pos_res)

        var nan_v = zero / zero
        return Self._select_mask(is_nan, Self(nan_v, nan_v), res)


# ===----------------------------------------------------------------------=== #
# Convenience Aliases
# ===----------------------------------------------------------------------=== #

comptime DoubleDouble = DoubleFloat[DType.float64, 1]
