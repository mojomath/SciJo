# ===----------------------------------------------------------------------=== #
# SciJo: Interval conformer for scijo.types
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Interval (`scijo.types.interval`)
====================================
Guaranteed-enclosure interval arithmetic: `Interval[dtype, width]` represents
a closed real interval `[lo, hi]` with `lo <= hi` lane-wise across
`SIMD[dtype, width]` and conforms to `Numeric`, so any `Numeric`-generic
SciJo kernel can be evaluated with rigorous range enclosures without change.

Outward Rounding Model
----------------------
Because IEEE-754 hardware directed rounding modes (`FE_DOWNWARD` /
`FE_UPWARD`) are not portably available across CPU and GPU targets (and cannot
be toggled per-operation without serializing pipelines or violating GPU
execution models), this implementation uses portable, branchless outward ULP
widening via IEEE-754 integer bit-stepping (`_step_down` and `_step_up`):

- Elementary arithmetic (`+`, `-`, `*`, `/`) widens results outward by 1 ULP
  on each endpoint.
- Transcendentals and `sqrt` (`exp`, `log`, `sqrt`, `erf`, `erfc`, `sin`,
  `cos`) widen results outward by 2 ULPs on each endpoint to cover up to
  1-2 ULP evaluation error in the underlying math library.
- Exact operations (`__neg__`, `abs`, `copysign`, `floor`, `ceil`, `trunc`,
  `hull`) perform no widening.

`Interval` is a pure register struct with zero heap allocations, completely
branchless SIMD operations, and zero `Float64` runtime operations when
instantiated at `DType.float32` (safe for Apple Silicon Metal and other
Float32-only GPU targets).

References
----------
- R. E. Moore, R. B. Kearfott, and M. J. Cloud, *Introduction to Interval
  Analysis*, SIAM, 2009, Chapters 2-5.
- IEEE Std 1788-2015, *IEEE Standard for Interval Arithmetic*, 2015.
- IEEE Std 754-2008, *IEEE Standard for Floating-Point Arithmetic*, 2008.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import ceil as _std_ceil
from std.math import copysign as _std_copysign
from std.math import floor as _std_floor
from std.math import max as _std_max
from std.math import min as _std_min
from std.math import pi as _PI
from std.memory import bitcast

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from .numeric import Numeric


# ===----------------------------------------------------------------------=== #
# Portable branchless IEEE-754 outward ULP bit-stepping helpers
# ===----------------------------------------------------------------------=== #


@inline(.always)
def _pos_inf[dtype: DType, width: Int]() -> SIMD[dtype, width]:
    """Returns `+inf` as `SIMD[dtype, width]` with zero `Float64` runtime ops
    for `DType.float32`.

    Parameters:
        dtype: Floating-point dtype (`DType.float64` or `DType.float32`).
        width: SIMD lane width.

    Returns:
        `SIMD[dtype, width]` filled with `+inf`.
    """
    comptime assert (
        dtype == DType.float64 or dtype == DType.float32
    ), "Interval requires DType.float64 or DType.float32"
    comptime if dtype == DType.float64:
        return bitcast[dtype](SIMD[DType.uint64, width](0x7FF0_0000_0000_0000))
    else:
        return bitcast[dtype](SIMD[DType.uint32, width](0x7F80_0000))


@inline(.always)
def _step_up[
    dtype: DType, width: Int
](x: SIMD[dtype, width]) -> SIMD[dtype, width]:
    """Branchless IEEE-754 next-up (1 ULP toward `+inf`), preserving `±inf`
    and `NaN` and mapping `±0.0` to `+min_subnormal`.

    Parameters:
        dtype: Floating-point dtype (`DType.float64` or `DType.float32`).
        width: SIMD lane width.

    Args:
        x: Input SIMD vector.

    Returns:
        Next representable floating-point value toward `+inf` per lane,
        with `±inf` and `NaN` preserved unchanged.
    """
    comptime assert (
        dtype == DType.float64 or dtype == DType.float32
    ), "Interval requires DType.float64 or DType.float32"
    comptime if dtype == DType.float64:
        comptime U = SIMD[DType.uint64, width]
        comptime SIGN_MASK = U(0x8000_0000_0000_0000)
        comptime ABS_MASK = U(0x7FFF_FFFF_FFFF_FFFF)
        comptime EXP_INF = U(0x7FF0_0000_0000_0000)

        var bits = bitcast[DType.uint64](x)
        var abs_bits = bits & ABS_MASK
        var is_neg = (bits & SIGN_MASK).ne(0)
        var is_zero = abs_bits.eq(0)
        var is_nonfinite = abs_bits.ge(EXP_INF)

        var stepped = is_neg.select(bits - U(1), bits + U(1))
        stepped = is_zero.select(U(1), stepped)
        stepped = is_nonfinite.select(bits, stepped)
        return bitcast[dtype](stepped)
    else:
        comptime U = SIMD[DType.uint32, width]
        comptime SIGN_MASK = U(0x8000_0000)
        comptime ABS_MASK = U(0x7FFF_FFFF)
        comptime EXP_INF = U(0x7F80_0000)

        var bits = bitcast[DType.uint32](x)
        var abs_bits = bits & ABS_MASK
        var is_neg = (bits & SIGN_MASK).ne(0)
        var is_zero = abs_bits.eq(0)
        var is_nonfinite = abs_bits.ge(EXP_INF)

        var stepped = is_neg.select(bits - U(1), bits + U(1))
        stepped = is_zero.select(U(1), stepped)
        stepped = is_nonfinite.select(bits, stepped)
        return bitcast[dtype](stepped)


@inline(.always)
def _step_down[
    dtype: DType, width: Int
](x: SIMD[dtype, width]) -> SIMD[dtype, width]:
    """Branchless IEEE-754 next-down (1 ULP toward `-inf`), preserving `±inf`
    and `NaN` and mapping `±0.0` to `-min_subnormal`.

    Parameters:
        dtype: Floating-point dtype (`DType.float64` or `DType.float32`).
        width: SIMD lane width.

    Args:
        x: Input SIMD vector.

    Returns:
        Next representable floating-point value toward `-inf` per lane,
        with `±inf` and `NaN` preserved unchanged.
    """
    comptime assert (
        dtype == DType.float64 or dtype == DType.float32
    ), "Interval requires DType.float64 or DType.float32"
    comptime if dtype == DType.float64:
        comptime U = SIMD[DType.uint64, width]
        comptime SIGN_MASK = U(0x8000_0000_0000_0000)
        comptime ABS_MASK = U(0x7FFF_FFFF_FFFF_FFFF)
        comptime EXP_INF = U(0x7FF0_0000_0000_0000)
        comptime NEG_MIN_SUBNORMAL = U(0x8000_0000_0000_0001)

        var bits = bitcast[DType.uint64](x)
        var abs_bits = bits & ABS_MASK
        var is_neg = (bits & SIGN_MASK).ne(0)
        var is_zero = abs_bits.eq(0)
        var is_nonfinite = abs_bits.ge(EXP_INF)

        var stepped = is_neg.select(bits + U(1), bits - U(1))
        stepped = is_zero.select(NEG_MIN_SUBNORMAL, stepped)
        stepped = is_nonfinite.select(bits, stepped)
        return bitcast[dtype](stepped)
    else:
        comptime U = SIMD[DType.uint32, width]
        comptime SIGN_MASK = U(0x8000_0000)
        comptime ABS_MASK = U(0x7FFF_FFFF)
        comptime EXP_INF = U(0x7F80_0000)
        comptime NEG_MIN_SUBNORMAL = U(0x8000_0001)

        var bits = bitcast[DType.uint32](x)
        var abs_bits = bits & ABS_MASK
        var is_neg = (bits & SIGN_MASK).ne(0)
        var is_zero = abs_bits.eq(0)
        var is_nonfinite = abs_bits.ge(EXP_INF)

        var stepped = is_neg.select(bits + U(1), bits - U(1))
        stepped = is_zero.select(NEG_MIN_SUBNORMAL, stepped)
        stepped = is_nonfinite.select(bits, stepped)
        return bitcast[dtype](stepped)


@inline(.always)
def _step_up2[
    dtype: DType, width: Int
](x: SIMD[dtype, width]) -> SIMD[dtype, width]:
    """Steps `x` upward by 2 ULPs toward `+inf` (crossing zero safely)."""
    return _step_up(_step_up(x))


@inline(.always)
def _step_down2[
    dtype: DType, width: Int
](x: SIMD[dtype, width]) -> SIMD[dtype, width]:
    """Steps `x` downward by 2 ULPs toward `-inf` (crossing zero safely)."""
    return _step_down(_step_down(x))


# ===----------------------------------------------------------------------=== #
# Interval struct
# ===----------------------------------------------------------------------=== #


@fieldwise_init
struct Interval[dtype: DType = DType.float64, width: Int = 1](
    Copyable,
    Deinitable,
    ImplicitlyCopyable,
    Movable,
    Numeric,
):
    """Closed real interval `[lo, hi]` with invariant `lo <= hi`.

    Implements outward-rounded interval arithmetic following Moore, Kearfott,
    & Cloud (2009) and IEEE Std 1788-2015. Because hardware
    IEEE-754 directed rounding (`FE_DOWNWARD`/`FE_UPWARD`) is not portably
    available across CPU and GPU targets, outward rounding is achieved via
    portable branchless ULP bit-stepping (`_step_down`/`_step_up`: 1 ULP for
    elementary arithmetic, 2 ULPs for transcendentals and `sqrt`).

    Parameters:
        dtype: Floating-point element type (`DType.float64` or
            `DType.float32`; defaults to `DType.float64`).
        width: SIMD lane width (defaults to `1`).
    """

    var lo: SIMD[Self.dtype, Self.width]
    """Lower endpoint of the interval (`lo <= hi`)."""
    var hi: SIMD[Self.dtype, Self.width]
    """Upper endpoint of the interval (`lo <= hi`)."""

    # ===------------------------------------------------------------------=== #
    # Constructors and interval utilities
    # ===------------------------------------------------------------------=== #

    @staticmethod
    @inline(.always)
    def one() -> Self:
        """The point interval `[1, 1]`.

        Returns:
            `Interval(1, 1)`.
        """
        comptime V = SIMD[Self.dtype, Self.width]
        return Self(V(1), V(1))

    @staticmethod
    @inline(.always)
    def constant(v: Float64) -> Self:
        """Embeds a literal `Float64` as the point interval `[v, v]`.

        Exact for dyadic floating-point literals; use `Interval(lo, hi)`
        explicitly when enclosing a non-representable real constant.

        Args:
            v: The literal value to embed.

        Returns:
            `Interval(v, v)`.
        """
        comptime V = SIMD[Self.dtype, Self.width]
        var val = V(v)
        return Self(val, val)

    @staticmethod
    @inline(.always)
    def point(x: SIMD[Self.dtype, Self.width]) -> Self:
        """Constructs a degenerate point interval `[x, x]`.

        Args:
            x: Endpoint value.

        Returns:
            `Interval(x, x)`.
        """
        return Self(x, x)

    @inline(.always)
    def midpoint(self) -> SIMD[Self.dtype, Self.width]:
        """Returns the midpoint `0.5 * lo + 0.5 * hi` (overflow-safe).

        Returns:
            The lane-wise midpoint of `[lo, hi]`.
        """
        comptime HALF = SIMD[Self.dtype, Self.width](0.5)
        return HALF * self.lo + HALF * self.hi

    @inline(.always)
    def diameter(self) -> SIMD[Self.dtype, Self.width]:
        """Returns the interval diameter `hi - lo`.

        Returns:
            The lane-wise diameter of `[lo, hi]`.
        """
        return self.hi - self.lo

    @inline(.always)
    def radius(self) -> SIMD[Self.dtype, Self.width]:
        """Returns the interval half-width `0.5 * hi - 0.5 * lo`
        (overflow-safe).

        Returns:
            The lane-wise radius of `[lo, hi]`.
        """
        comptime HALF = SIMD[Self.dtype, Self.width](0.5)
        return HALF * self.hi - HALF * self.lo

    @inline(.always)
    def contains(
        self, x: SIMD[Self.dtype, Self.width]
    ) -> SIMD[DType.bool, Self.width]:
        """Tests whether `lo <= x <= hi` lane-wise.

        Args:
            x: Value(s) to test for membership.

        Returns:
            Lane-wise boolean mask, `True` where `lo <= x <= hi`.
        """
        return self.lo.le(x) & x.le(self.hi)

    @inline(.always)
    def hull(self, other: Self) -> Self:
        """Returns the interval hull `[min(lo, other.lo), max(hi, other.hi)]`.

        Args:
            other: The interval to unite with `self`.

        Returns:
            The smallest interval enclosing both `self` and `other`.
        """
        return Self(_std_min(self.lo, other.lo), _std_max(self.hi, other.hi))

    # ===------------------------------------------------------------------=== #
    # Elementary arithmetic (Moore, Kearfott, & Cloud 2009)
    # ===------------------------------------------------------------------=== #

    @inline(.always)
    def __add__(self, rhs: Self) -> Self:
        """Interval addition `[lo + rhs.lo, hi + rhs.hi]` with 1-ULP outward
        widening (Moore, Kearfott, & Cloud 2009).

        Args:
            rhs: Interval to add.

        Returns:
            Outward-rounded enclosure of `self + rhs`.
        """
        return Self(_step_down(self.lo + rhs.lo), _step_up(self.hi + rhs.hi))

    @inline(.always)
    def __neg__(self) -> Self:
        """Exact interval negation `[-hi, -lo]` (Moore, Kearfott, & Cloud 2009).

        Returns:
            Exact negation of `self`.
        """
        return Self(-self.hi, -self.lo)

    @inline(.always)
    def __mul__(self, rhs: Self) -> Self:
        """Interval multiplication via the four endpoint products with 1-ULP
        outward widening (Moore, Kearfott, & Cloud 2009).

        Args:
            rhs: Interval to multiply by.

        Returns:
            Outward-rounded enclosure of `self * rhs`.
        """
        var p1 = self.lo * rhs.lo
        var p2 = self.lo * rhs.hi
        var p3 = self.hi * rhs.lo
        var p4 = self.hi * rhs.hi
        var lo = _std_min(_std_min(p1, p2), _std_min(p3, p4))
        var hi = _std_max(_std_max(p1, p2), _std_max(p3, p4))
        return Self(_step_down(lo), _step_up(hi))

    @inline(.always)
    def __truediv__(self, rhs: Self) -> Self:
        """Interval division with 1-ULP outward widening (Moore, Kearfott, &
        Cloud 2009; IEEE Std 1788-2015).

        When `rhs` straddles zero (`rhs.lo <= 0 <= rhs.hi`), returns
        `[-inf, +inf]` branchlessly. Otherwise evaluates the four endpoint
        quotients and widens outward by 1 ULP.

        Args:
            rhs: Divisor interval.

        Returns:
            Outward-rounded enclosure of `self / rhs`, or `[-inf, +inf]`
            where `rhs` contains zero.
        """
        comptime V = SIMD[Self.dtype, Self.width]
        var zero = V(0)
        var one = V(1)
        var straddles_zero = rhs.lo.le(zero) & rhs.hi.ge(zero)

        # Guard divisor lanes that straddle zero so inactive lanes never divide
        # by 0.0 and generate NaNs.
        var safe_lo = straddles_zero.select(one, rhs.lo)
        var safe_hi = straddles_zero.select(one, rhs.hi)

        var q1 = self.lo / safe_lo
        var q2 = self.lo / safe_hi
        var q3 = self.hi / safe_lo
        var q4 = self.hi / safe_hi
        var lo = _step_down(_std_min(_std_min(q1, q2), _std_min(q3, q4)))
        var hi = _step_up(_std_max(_std_max(q1, q2), _std_max(q3, q4)))

        var pinf = _pos_inf[Self.dtype, Self.width]()
        return Self(
            straddles_zero.select(-pinf, lo),
            straddles_zero.select(pinf, hi),
        )

    # ===------------------------------------------------------------------=== #
    # Monotone functions (Moore, Kearfott, & Cloud 2009)
    # ===------------------------------------------------------------------=== #

    @inline(.always)
    def exp(self) -> Self:
        """Interval exponential `exp([lo, hi])` (strictly increasing), with
        2-ULP outward widening and lower bound clamped to `>= 0`.

        Returns:
            Outward-rounded enclosure of `exp(self)`.
        """
        comptime V = SIMD[Self.dtype, Self.width]
        var zero = V(0)
        var lo = _step_down2(self.lo.exp())
        lo = lo.lt(zero).select(zero, lo)
        var hi = _step_up2(self.hi.exp())
        return Self(lo, hi)

    @inline(.always)
    def log(self) -> Self:
        """Interval natural logarithm `log([lo, hi])` (strictly increasing on
        `(0, +inf)`), with 2-ULP outward widening.

        Returns:
            Outward-rounded enclosure of `log(self)`.
        """
        return Self(_step_down2(self.lo.log()), _step_up2(self.hi.log()))

    @inline(.always)
    def sqrt(self) -> Self:
        """Interval square root `sqrt([lo, hi])` (strictly increasing on
        `[0, +inf)`), with 2-ULP outward widening and lower bound clamped to
        `>= 0`.

        Returns:
            Outward-rounded enclosure of `sqrt(self)`.
        """
        comptime V = SIMD[Self.dtype, Self.width]
        var zero = V(0)
        var lo = _step_down2(self.lo.sqrt())
        lo = lo.lt(zero).select(zero, lo)
        var hi = _step_up2(self.hi.sqrt())
        return Self(lo, hi)

    @inline(.always)
    def erf(self) -> Self:
        """Interval error function `erf([lo, hi])` (strictly increasing,
        bounded in `[-1, 1]`), with 2-ULP outward widening.

        Returns:
            Outward-rounded enclosure of `erf(self)`.
        """
        comptime V = SIMD[Self.dtype, Self.width]
        var neg_one = V(-1)
        var pos_one = V(1)
        var lo = _step_down2(self.lo.erf())
        var hi = _step_up2(self.hi.erf())
        lo = lo.lt(neg_one).select(neg_one, lo)
        hi = hi.gt(pos_one).select(pos_one, hi)
        return Self(lo, hi)

    @inline(.always)
    def erfc(self) -> Self:
        """Interval complementary error function `erfc([lo, hi])` (strictly
        decreasing, bounded in `[0, 2]`), with 2-ULP outward widening.

        Returns:
            Outward-rounded enclosure of `erfc(self)`.
        """
        comptime V = SIMD[Self.dtype, Self.width]
        var zero = V(0)
        var two = V(2)
        var lo = _step_down2(self.hi.erfc())
        var hi = _step_up2(self.lo.erfc())
        lo = lo.lt(zero).select(zero, lo)
        hi = hi.gt(two).select(two, hi)
        return Self(lo, hi)

    @inline(.always)
    def floor(self) -> Self:
        """Exact interval floor `[floor(lo), floor(hi)]` (monotonically
        non-decreasing, no widening).

        Returns:
            `Interval(floor(lo), floor(hi))`.
        """
        return Self(self.lo.floor(), self.hi.floor())

    @inline(.always)
    def ceil(self) -> Self:
        """Exact interval ceiling `[ceil(lo), ceil(hi)]` (monotonically
        non-decreasing, no widening).

        Returns:
            `Interval(ceil(lo), ceil(hi))`.
        """
        return Self(self.lo.ceil(), self.hi.ceil())

    @inline(.always)
    def trunc(self) -> Self:
        """Exact interval truncation `[trunc(lo), trunc(hi)]` (monotonically
        non-decreasing, no widening).

        Returns:
            `Interval(trunc(lo), trunc(hi))`.
        """
        return Self(self.lo.trunc(), self.hi.trunc())

    # ===------------------------------------------------------------------=== #
    # Magnitude and sign operations
    # ===------------------------------------------------------------------=== #

    @inline(.always)
    def abs(self) -> Self:
        """Exact branchless interval absolute value (Moore, Kearfott, & Cloud
        2009; IEEE Std 1788-2015).

        Returns `[lo, hi]` if `lo >= 0`, `[-hi, -lo]` if `hi <= 0`, and
        `[0, max(-lo, hi)]` when `self` straddles zero.

        Returns:
            Exact enclosure of `|self|`.
        """
        comptime V = SIMD[Self.dtype, Self.width]
        var zero = V(0)
        var pos = self.lo.ge(zero)
        var neg = self.hi.le(zero)
        var lo = pos.select(self.lo, neg.select(-self.hi, zero))
        var hi = pos.select(
            self.hi, neg.select(-self.lo, _std_max(-self.lo, self.hi))
        )
        return Self(lo, hi)

    @inline(.always)
    def copysign(self, sign: Self) -> Self:
        """Branchless interval `copysign(self, sign)`.

        Uses the IEEE-754 sign bits of `sign.lo` and `sign.hi`:
        - If `sign` is non-negative (both sign bits `+`): `[|x|.lo, |x|.hi]`.
        - If `sign` is non-positive (both sign bits `-`): `[-|x|.hi, -|x|.lo]`.
        - If `sign` straddles zero (mixed sign bits): `[-|x|.hi, |x|.hi]`.

        Args:
            sign: Interval whose sign(s) are applied to `|self|`.

        Returns:
            Exact enclosure of `copysign(self, sign)`.
        """
        comptime V = SIMD[Self.dtype, Self.width]
        var m = self.abs()
        var zero = V(0)
        var one = V(1)
        var lo_neg = _std_copysign(one, sign.lo).lt(zero)
        var hi_neg = _std_copysign(one, sign.hi).lt(zero)
        var out_lo = lo_neg.select(-m.hi, m.lo)
        var out_hi = hi_neg.select(-m.lo, m.hi)
        return Self(out_lo, out_hi)

    # ===------------------------------------------------------------------=== #
    # Trigonometric functions (range-aware, branchless)
    # ===------------------------------------------------------------------=== #

    @inline(.always)
    def sin(self) -> Self:
        """Range-aware branchless interval sine with 2-ULP outward widening
        (Moore, Kearfott, & Cloud 2009; IEEE Std 1788-2015).

        If `hi - lo >= 2*pi`, returns `[-1, 1]`. Otherwise evaluates `sin` at
        both endpoints, widens outward by 2 ULPs, checks branchlessly whether
        any extremum at `pi/2 + 2*pi*k` (`+1`) or `-pi/2 + 2*pi*k` (`-1`)
        falls inside `[lo, hi]`, and clamps to `[-1, 1]`.

        Returns:
            Outward-rounded enclosure of `sin(self)`.
        """
        comptime V = SIMD[Self.dtype, Self.width]
        comptime TWO_PI = V(2.0 * _PI)
        comptime HALF_PI = V(0.5 * _PI)
        comptime INV_TWO_PI = V(1.0 / (2.0 * _PI))

        var neg_one = V(-1)
        var pos_one = V(1)
        var is_full = (self.hi - self.lo).ge(TWO_PI)

        var s_lo = self.lo.sin()
        var s_hi = self.hi.sin()
        var raw_lo = _step_down2(_std_min(s_lo, s_hi))
        var raw_hi = _step_up2(_std_max(s_lo, s_hi))

        # Extremum at c + 2*pi*k lies in [lo, hi] iff
        # ceil((lo - c) / (2*pi)) <= floor((hi - c) / (2*pi)).
        var has_max = _std_ceil((self.lo - HALF_PI) * INV_TWO_PI).le(
            _std_floor((self.hi - HALF_PI) * INV_TWO_PI)
        )
        var has_min = _std_ceil((self.lo + HALF_PI) * INV_TWO_PI).le(
            _std_floor((self.hi + HALF_PI) * INV_TWO_PI)
        )

        var out_lo = (is_full | has_min).select(neg_one, raw_lo)
        var out_hi = (is_full | has_max).select(pos_one, raw_hi)
        out_lo = out_lo.lt(neg_one).select(neg_one, out_lo)
        out_hi = out_hi.gt(pos_one).select(pos_one, out_hi)

        # Preserve NaN when either endpoint is NaN (min/max drop NaN on IEEE
        # minnum/maxnum).
        var is_nan = self.lo.ne(self.lo) | self.hi.ne(self.hi)
        var nan_val = self.lo + self.hi
        return Self(
            is_nan.select(nan_val, out_lo),
            is_nan.select(nan_val, out_hi),
        )

    @inline(.always)
    def cos(self) -> Self:
        """Range-aware branchless interval cosine with 2-ULP outward widening
        (Moore, Kearfott, & Cloud 2009; IEEE Std 1788-2015).

        If `hi - lo >= 2*pi`, returns `[-1, 1]`. Otherwise evaluates `cos` at
        both endpoints, widens outward by 2 ULPs, checks branchlessly whether
        any extremum at `2*pi*k` (`+1`) or `pi + 2*pi*k` (`-1`) falls inside
        `[lo, hi]`, and clamps to `[-1, 1]`.

        Returns:
            Outward-rounded enclosure of `cos(self)`.
        """
        comptime V = SIMD[Self.dtype, Self.width]
        comptime PI_V = V(_PI)
        comptime TWO_PI = V(2.0 * _PI)
        comptime INV_TWO_PI = V(1.0 / (2.0 * _PI))

        var neg_one = V(-1)
        var pos_one = V(1)
        var is_full = (self.hi - self.lo).ge(TWO_PI)

        var c_lo = self.lo.cos()
        var c_hi = self.hi.cos()
        var raw_lo = _step_down2(_std_min(c_lo, c_hi))
        var raw_hi = _step_up2(_std_max(c_lo, c_hi))

        # Extremum at 2*pi*k (+1) or pi + 2*pi*k (-1) lies in [lo, hi] iff
        # ceil((lo - c) / (2*pi)) <= floor((hi - c) / (2*pi)).
        var has_max = _std_ceil(self.lo * INV_TWO_PI).le(
            _std_floor(self.hi * INV_TWO_PI)
        )
        var has_min = _std_ceil((self.lo - PI_V) * INV_TWO_PI).le(
            _std_floor((self.hi - PI_V) * INV_TWO_PI)
        )

        var out_lo = (is_full | has_min).select(neg_one, raw_lo)
        var out_hi = (is_full | has_max).select(pos_one, raw_hi)
        out_lo = out_lo.lt(neg_one).select(neg_one, out_lo)
        out_hi = out_hi.gt(pos_one).select(pos_one, out_hi)

        var is_nan = self.lo.ne(self.lo) | self.hi.ne(self.hi)
        var nan_val = self.lo + self.hi
        return Self(
            is_nan.select(nan_val, out_lo),
            is_nan.select(nan_val, out_hi),
        )
