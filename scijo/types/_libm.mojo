# ===----------------------------------------------------------------------=== #
# SciJo: Pure-Mojo 1-ULP float64 math primitives for scijo.types
# Distributed under the Apache 2.0 License.
#
# Derived from Sun Microsystems' FDLIBM 5.3 (e_exp.c, e_log.c, s_erf.c).
# Original FDLIBM copyright and permission notice:
#
#   Copyright (C) 1993-2004 by Sun Microsystems, Inc. All rights reserved.
#
#   Developed at SunPro, a Sun Microsystems, Inc. business.
#   Permission to use, copy, modify, and distribute this software is freely
#   granted, provided that this notice is preserved.
# ===----------------------------------------------------------------------=== #
"""Float64 Math Primitives (`scijo.types._libm`)
================================================
Branchless, SIMD-wide, GPU-thread-safe float64 implementations of `exp`,
`log`, `erf`, and `erfc`, derived from Sun Microsystems' `fdlibm` 5.3
(`e_exp.c`, `e_log.c`, `s_erf.c`) and IEEE-754 double-precision arithmetic.

Generic `exp`, `log`, `erf`, and `erfc` dispatch `DType.float64` to these
implementations and all narrower floating-point dtypes directly to `std.math`
at compile time, ensuring Float32 device kernels emit zero Float64
instructions (required for Metal GPUs).

References
----------
- Sun Microsystems, *FDLIBM 5.3* (`e_exp.c`, `e_log.c`, `s_erf.c`),
  Netlib, 1993-2004.
- W. J. Cody, "Rational Chebyshev Approximations for the Error Function",
  *Mathematics of Computation*, 23(107):631-637, 1969.
- IEEE Std 754-2008, *IEEE Standard for Floating-Point Arithmetic*.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import copysign
from std.math import erf as _std_erf
from std.math import erfc as _std_erfc
from std.math import exp as _std_exp
from std.math import log as _std_log
from std.memory import bitcast


# ===----------------------------------------------------------------------=== #
# Float64 branchless SIMD implementations (fdlibm 5.3)
# ===----------------------------------------------------------------------=== #


def exp_f64[
    width: SIMDLength
](x: SIMD[DType.float64, width]) -> SIMD[DType.float64, width]:
    """Branchless SIMD float64 exponential `e^x` (~1 ULP).

    Derived from Sun Microsystems `fdlibm` 5.3 `e_exp.c` (`__ieee754_exp`).
    Splits the final power-of-two scaling `2^k = 2^k1 * 2^k2` so both
    subnormal underflow (`k < -1022`) and near-max exponent (`k == 1024`)
    are handled without branches or double rounding.

    Parameters:
        width: SIMD lane width.

    Args:
        x: Input SIMD vector.

    Returns:
        Element-wise `exp(x)`.
    """
    comptime F64 = SIMD[DType.float64, width]
    comptime U64 = SIMD[DType.uint64, width]

    # fdlibm 5.3 e_exp.c constants
    comptime O_THRESHOLD = F64(7.09782712893383973096e02)
    comptime U_THRESHOLD = F64(-7.45133219101941108420e02)
    comptime INVLN2 = F64(1.44269504088896338700e00)  # 0x3FF71547652B82FE
    comptime LN2_HI = F64(6.93147180369123816490e-01)  # 0x3FE62E42FEE00000
    comptime LN2_LO = F64(1.90821492927058770002e-10)  # 0x3DEA39EF35793C76
    comptime P1 = F64(1.66666666666666019037e-01)  # 0x3FC555555555553E
    comptime P2 = F64(-2.77777777770155933842e-03)  # 0xBF66C16C16BEBD93
    comptime P3 = F64(6.61375632143793436117e-05)  # 0x3F11566AAF25DE2C
    comptime P4 = F64(-1.65339022054652515390e-06)  # 0xBEBBBD41C5D26BF1
    comptime P5 = F64(4.13813679705723846039e-08)  # 0x3E66376972BEA4D0

    var is_nan = x.ne(x)
    var is_ovf = x.gt(O_THRESHOLD)
    var is_udf = x.lt(U_THRESHOLD)
    var xc = (is_nan | is_ovf | is_udf).select(F64(0.0), x)

    # Argument reduction: x = k * ln(2) + (hi - lo), |r| <= 0.5 * ln(2)
    var half = xc.lt(0.0).select(F64(-0.5), F64(0.5))
    var k = (xc * INVLN2 + half).cast[DType.int64]()
    var kf = k.cast[DType.float64]()
    var hi = xc - kf * LN2_HI
    var lo = kf * LN2_LO
    var r = hi - lo

    # Remez degree-5 approximation of R(r^2) from fdlibm e_exp.c
    var t = r * r
    var c = r - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))))
    var y = F64(1.0) - ((lo - (r * c) / (F64(2.0) - c)) - hi)

    # Split 2^k = 2^k1 * 2^k2 so both factors have strictly normal exponents.
    var k1 = k >> 1
    var k2 = k - k1
    var scale1 = bitcast[DType.float64](
        ((k1 + 1023) << 52).cast[DType.uint64]()
    )
    var scale2 = bitcast[DType.float64](
        ((k2 + 1023) << 52).cast[DType.uint64]()
    )
    var res = (y * scale1) * scale2

    var pos_inf = bitcast[DType.float64](U64(0x7FF0000000000000))
    res = is_ovf.select(pos_inf, res)
    res = is_udf.select(F64(0.0), res)
    res = is_nan.select(x, res)
    return res


def log_f64[
    width: SIMDLength
](x: SIMD[DType.float64, width]) -> SIMD[DType.float64, width]:
    """Branchless SIMD float64 natural logarithm `ln(x)` (~1 ULP).

    Derived from Sun Microsystems `fdlibm` 5.3 `e_log.c` (`__ieee754_log`).
    Normalizes subnormals by `2^54` and reduces the significand into
    `[sqrt(2)/2, sqrt(2)]` using IEEE-754 bit manipulation.

    Parameters:
        width: SIMD lane width.

    Args:
        x: Input SIMD vector.

    Returns:
        Element-wise `log(x)`.
    """
    comptime F64 = SIMD[DType.float64, width]
    comptime U64 = SIMD[DType.uint64, width]
    comptime I64 = SIMD[DType.int64, width]

    # fdlibm 5.3 e_log.c constants
    comptime LN2_HI = F64(6.93147180369123816490e-01)  # 0x3FE62E42FEE00000
    comptime LN2_LO = F64(1.90821492927058770002e-10)  # 0x3DEA39EF35793C76
    comptime TWO54 = F64(1.80143985094819840000e16)  # 2^54
    comptime LG1 = F64(6.666666666666735130e-01)  # 0x3FE5555555555593
    comptime LG2 = F64(3.999999999940941908e-01)  # 0x3FD999999997FA04
    comptime LG3 = F64(2.857142874366239149e-01)  # 0x3FD2492494229359
    comptime LG4 = F64(2.222219843214978396e-01)  # 0x3FCC71C51D8E78AF
    comptime LG5 = F64(1.818357216161805012e-01)  # 0x3FC7466496CB03DE
    comptime LG6 = F64(1.531383769920937332e-01)  # 0x3FC39A09D078C69F
    comptime LG7 = F64(1.479819860511658591e-01)  # 0x3FC2F112DF3E5244

    var pos_inf = bitcast[DType.float64](U64(0x7FF0000000000000))
    var neg_inf = bitcast[DType.float64](U64(0xFFF0000000000000))
    var qnan = bitcast[DType.float64](U64(0x7FF8000000000000))

    var is_nan = x.ne(x)
    var is_neg = x.lt(0.0)
    var is_zero = x.eq(0.0)
    var is_pos_inf = x.eq(pos_inf)
    var is_special = is_nan | is_neg | is_zero | is_pos_inf
    var xc = is_special.select(F64(1.0), x)

    # Normalize subnormals into normal range by scaling by 2^54.
    var bits_raw = bitcast[DType.uint64](xc)
    var is_sub = bits_raw.lt(U64(0x0010000000000000))
    var x_norm = is_sub.select(xc * TWO54, xc)
    var sub_adj = is_sub.select(I64(-54), I64(0))

    var bits = bitcast[DType.uint64](x_norm)
    var k = ((bits >> 52).cast[DType.int64]() - 1023) + sub_adj
    var frac = bits & U64(0x000FFFFFFFFFFFFF)

    # Reduce significand into [sqrt(2)/2, sqrt(2)]:
    # 0x0006A09E667F3BCD is the 52-bit mantissa of sqrt(2) - 1.
    var above = frac.ge(U64(0x0006A09E667F3BCD))
    k = above.select(k + 1, k)
    var exp_bits = above.select(
        U64(0x3FE0000000000000), U64(0x3FF0000000000000)
    )
    var f = bitcast[DType.float64](frac | exp_bits) - F64(1.0)

    # fdlibm e_log.c rational/polynomial evaluation of log(1 + f)
    var s = f / (F64(2.0) + f)
    var z = s * s
    var w = z * z
    var t1 = w * (LG2 + w * (LG4 + w * LG6))
    var t2 = z * (LG1 + w * (LG3 + w * (LG5 + w * LG7)))
    var r_poly = t2 + t1
    var hfsq = F64(0.5) * f * f
    var dk = k.cast[DType.float64]()
    var res = dk * LN2_HI - ((hfsq - (s * (hfsq + r_poly) + dk * LN2_LO)) - f)

    res = is_pos_inf.select(pos_inf, res)
    res = is_zero.select(neg_inf, res)
    res = is_neg.select(qnan, res)
    res = is_nan.select(x, res)
    return res


def _erf_eval_pieces[
    width: SIMDLength
](x: SIMD[DType.float64, width]) -> Tuple[
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
    SIMD[DType.float64, width],
]:
    """Evaluates the four branchless rational regions of Sun `fdlibm` 5.3
    `s_erf.c` (Cody 1969) for `ax = |x|`.

    Returns `(y1, pq2, erfc_tail, ax)` where:
    - `y1`: rational correction `r/s` for `|x| < 0.84375`, so `erf(x) = x + x*y1`.
    - `pq2`: rational correction `P(s)/Q(s)` for `0.84375 <= |x| < 1.25` with
      `s = |x| - 1`, so `erf(|x|) = ERX + pq2`.
    - `erfc_tail`: `erfc(|x|)` for `1.25 <= |x| < 28.0`.
    - `ax`: `|x|`.
    """
    comptime F64 = SIMD[DType.float64, width]
    comptime U64 = SIMD[DType.uint64, width]

    # fdlibm 5.3 s_erf.c: region 1 (|x| < 0.84375)
    comptime PP0 = F64(1.28379167095512558561e-01)  # 0x3FC06EBA8214DB68
    comptime PP1 = F64(-3.25042107247001499370e-01)  # 0xBFD4CD7D691CB913
    comptime PP2 = F64(-2.84817495755985104766e-02)  # 0xBF9D2A51DBD7194F
    comptime PP3 = F64(-5.77027029648944159157e-03)  # 0xBF77A291236668E4
    comptime PP4 = F64(-2.37630166566501626084e-05)  # 0xBEF8EAD6120016AC
    comptime QQ1 = F64(3.97917223959155352819e-01)  # 0x3FD97779CDDADC09
    comptime QQ2 = F64(6.50222499887672944485e-02)  # 0x3FB0A54C5536CEBA
    comptime QQ3 = F64(5.08130628187576562776e-03)  # 0x3F74D022C4D36B0F
    comptime QQ4 = F64(1.32494738004321644526e-04)  # 0x3F215DC9221C1A10
    comptime QQ5 = F64(-3.96022827877536812320e-06)  # 0xBED09C4342A26120

    # fdlibm 5.3 s_erf.c: region 2 (0.84375 <= |x| < 1.25)
    comptime PA0 = F64(-2.36211856075265944077e-03)  # 0xBF6359B8BEF77538
    comptime PA1 = F64(4.14856118683748331666e-01)  # 0x3FDA8D00AD92B34D
    comptime PA2 = F64(-3.72207876035701323847e-01)  # 0xBFD7D240FBB8C3F1
    comptime PA3 = F64(3.18346619901161753674e-01)  # 0x3FD45FCA805120E4
    comptime PA4 = F64(-1.10894694282396677476e-01)  # 0xBFBC63983D3E28EC
    comptime PA5 = F64(3.54783043256182359371e-02)  # 0x3FA22A36599795EB
    comptime PA6 = F64(-2.16637559486879084300e-03)  # 0xBF61BF380A96073F
    comptime QA1 = F64(1.06420880400844228286e-01)  # 0x3FBB3E6618EEE323
    comptime QA2 = F64(5.40397917702171048937e-01)  # 0x3FE14AF092EB6F33
    comptime QA3 = F64(7.18286544141962662868e-02)  # 0x3FB2635CD99FE9A7
    comptime QA4 = F64(1.26171219808761642112e-01)  # 0x3FC02660E763351F
    comptime QA5 = F64(1.36370839120290507362e-02)  # 0x3F8BEDC26B51DD1C
    comptime QA6 = F64(1.19844998467991074170e-02)  # 0x3F888B545735151D

    # fdlibm 5.3 s_erf.c: region 3 (1.25 <= |x| < 1/0.35)
    comptime RA0 = F64(-9.86494403484714822705e-03)  # 0xBF843412600D6435
    comptime RA1 = F64(-6.93858572707181764372e-01)  # 0xBFE63416E4BA7360
    comptime RA2 = F64(-1.05586262253232909814e01)  # 0xC0251E0441B0E726
    comptime RA3 = F64(-6.23753324503260060396e01)  # 0xC04F300AE4CBA38D
    comptime RA4 = F64(-1.62396669462573470355e02)  # 0xC0644CB184282266
    comptime RA5 = F64(-1.84605092906711035994e02)  # 0xC067135CEBCCABB2
    comptime RA6 = F64(-8.12874355063065934246e01)  # 0xC054526557E4D2F2
    comptime RA7 = F64(-9.81432934416914548592e00)  # 0xC023A0EFC69AC25C
    comptime SA1 = F64(1.96512716674392571292e01)  # 0x4033A6B9BD707687
    comptime SA2 = F64(1.37657754143519042600e02)  # 0x4061350C526AE721
    comptime SA3 = F64(4.34565877475229228821e02)  # 0x407B290DD58A1A71
    comptime SA4 = F64(6.45387271733267880336e02)  # 0x40842B1921EC2868
    comptime SA5 = F64(4.29008140027567833386e02)  # 0x407AD02157700314
    comptime SA6 = F64(1.08635005541779435134e02)  # 0x405B28A3EE48AE2C
    comptime SA7 = F64(6.57024977031928170135e00)  # 0x401A47EF8E484A93
    comptime SA8 = F64(-6.04244152148580987438e-02)  # 0xBFAEEFF2EE749A62

    # fdlibm 5.3 s_erf.c: region 4 (|x| >= 1/0.35)
    comptime RB0 = F64(-9.86494292470009928597e-03)  # 0xBF84341239E86F4A
    comptime RB1 = F64(-7.99283237680523006574e-01)  # 0xBFE993BA70C285DE
    comptime RB2 = F64(-1.77579549177547519889e01)  # 0xC031C209555F995A
    comptime RB3 = F64(-1.60636384855821916062e02)  # 0xC064145D43C5ED98
    comptime RB4 = F64(-6.37566443368389627722e02)  # 0xC083EC881375F228
    comptime RB5 = F64(-1.02509513161107724954e03)  # 0xC09004616A2E5992
    comptime RB6 = F64(-4.83519191608651397019e02)  # 0xC07E384E9BDC383F
    comptime SB1 = F64(3.03380607434824582924e01)  # 0x403E568B261D5190
    comptime SB2 = F64(3.25792512996573918826e02)  # 0x40745CAE221B9F0A
    comptime SB3 = F64(1.53672958608443695994e03)  # 0x409802EB189D5118
    comptime SB4 = F64(3.19985821950859553908e03)  # 0x40A8FFB7688C246A
    comptime SB5 = F64(2.55305040643316442583e03)  # 0x40A3F219CEDF3BE6
    comptime SB6 = F64(4.74528541206955367215e02)  # 0x407DA874E79FE763
    comptime SB7 = F64(-2.24409524465858183362e01)  # 0xC03670E242712D62

    var ax = abs(x)

    # Region 1: |x| < 0.84375
    var ax1 = ax.lt(0.84375).select(ax, F64(0.0))
    var z1 = ax1 * ax1
    var r1 = PP0 + z1 * (PP1 + z1 * (PP2 + z1 * (PP3 + z1 * PP4)))
    var s1 = F64(1.0) + z1 * (
        QQ1 + z1 * (QQ2 + z1 * (QQ3 + z1 * (QQ4 + z1 * QQ5)))
    )
    var y1 = r1 / s1

    # Region 2: 0.84375 <= |x| < 1.25
    var s2 = (ax.ge(0.84375) & ax.lt(1.25)).select(ax - F64(1.0), F64(0.0))
    var p2 = PA0 + s2 * (
        PA1 + s2 * (PA2 + s2 * (PA3 + s2 * (PA4 + s2 * (PA5 + s2 * PA6))))
    )
    var q2 = F64(1.0) + s2 * (
        QA1 + s2 * (QA2 + s2 * (QA3 + s2 * (QA4 + s2 * (QA5 + s2 * QA6))))
    )
    var pq2 = p2 / q2

    # Regions 3 & 4: 1.25 <= |x| < 28.0
    var ax_tail = ax.lt(1.25).select(
        F64(1.25), ax.gt(28.0).select(F64(28.0), ax)
    )
    var st = F64(1.0) / (ax_tail * ax_tail)
    var pa = RA0 + st * (
        RA1
        + st
        * (RA2 + st * (RA3 + st * (RA4 + st * (RA5 + st * (RA6 + st * RA7)))))
    )
    var qa = F64(1.0) + st * (
        SA1
        + st
        * (
            SA2
            + st
            * (
                SA3
                + st * (SA4 + st * (SA5 + st * (SA6 + st * (SA7 + st * SA8))))
            )
        )
    )
    var pb = RB0 + st * (
        RB1 + st * (RB2 + st * (RB3 + st * (RB4 + st * (RB5 + st * RB6))))
    )
    var qb = F64(1.0) + st * (
        SB1
        + st
        * (SB2 + st * (SB3 + st * (SB4 + st * (SB5 + st * (SB6 + st * SB7)))))
    )
    var use_ra = ax_tail.lt(F64(1.0 / 0.35))
    var rt = use_ra.select(pa / qa, pb / qb)

    # Exact high-part split (low 32 bits cleared) so zt * zt is exact in f64.
    var zt = bitcast[DType.float64](
        bitcast[DType.uint64](ax_tail) & U64(0xFFFFFFFF00000000)
    )
    var erfc_tail = (
        exp_f64(-zt * zt - F64(0.5625))
        * exp_f64((zt - ax_tail) * (zt + ax_tail) + rt)
    ) / ax_tail

    return (y1, pq2, erfc_tail, ax)


def erf_f64[
    width: SIMDLength
](x: SIMD[DType.float64, width]) -> SIMD[DType.float64, width]:
    """Branchless SIMD float64 error function `erf(x)` (~1 ULP).

    Derived from Sun Microsystems `fdlibm` 5.3 `s_erf.c` (Cody 1969).
    Preserves odd symmetry (`erf(-x) == -erf(x)`, including `-0.0`) and
    IEEE-754 special values (`NaN`, `±Inf`).

    Parameters:
        width: SIMD lane width.

    Args:
        x: Input SIMD vector.

    Returns:
        Element-wise `erf(x)`.
    """
    comptime F64 = SIMD[DType.float64, width]
    comptime ERX = F64(8.45062911510467529297e-01)  # 0x3FEB0AC160000000

    var is_nan = x.ne(x)
    var (y1, pq2, erfc_tail, ax) = _erf_eval_pieces(x)

    var erf1 = ax + ax * y1
    var erf2 = ERX + pq2
    var erf3 = F64(1.0) - erfc_tail

    var mag = ax.lt(0.84375).select(
        erf1,
        ax.lt(1.25).select(
            erf2,
            ax.lt(6.0).select(erf3, F64(1.0)),
        ),
    )
    var res = copysign(mag, x)
    return is_nan.select(x, res)


def erfc_f64[
    width: SIMDLength
](x: SIMD[DType.float64, width]) -> SIMD[DType.float64, width]:
    """Branchless SIMD float64 complementary error function `erfc(x)` (~1 ULP).

    Derived from Sun Microsystems `fdlibm` 5.3 `s_erf.c` (Cody 1969).
    Evaluates the tail directly rather than as `1 - erf(x)` so relative
    accuracy is preserved out to underflow (`x ~ 27.3`).

    Parameters:
        width: SIMD lane width.

    Args:
        x: Input SIMD vector.

    Returns:
        Element-wise `erfc(x)`.
    """
    comptime F64 = SIMD[DType.float64, width]
    comptime ERX = F64(8.45062911510467529297e-01)  # 0x3FEB0AC160000000

    var is_nan = x.ne(x)
    var (y1, pq2, erfc_tail, ax) = _erf_eval_pieces(x)

    # Region 1: |x| < 0.84375
    var x1 = ax.lt(0.84375).select(x, F64(0.0))
    var xy1 = x1 * y1
    var erfc1 = x1.lt(0.25).select(
        F64(1.0) - (x1 + xy1),
        F64(0.5) - (xy1 + (x1 - F64(0.5))),
    )

    # Region 2: 0.84375 <= |x| < 1.25 (1 - ERX is exact)
    var erfc2 = x.lt(0.0).select(
        F64(1.0) + (ERX + pq2),
        (F64(1.0) - ERX) - pq2,
    )

    # Regions 3 & 4: 1.25 <= |x| < 28.0
    var erfc3 = x.lt(0.0).select(F64(2.0) - erfc_tail, erfc_tail)

    # Region 5: |x| >= 28.0 (including ±Inf)
    var erfc4 = x.lt(0.0).select(F64(2.0), F64(0.0))

    var res = ax.lt(0.84375).select(
        erfc1,
        ax.lt(1.25).select(
            erfc2,
            ax.lt(28.0).select(erfc3, erfc4),
        ),
    )
    return is_nan.select(x, res)


# ===----------------------------------------------------------------------=== #
# Generic dtype-dispatched wrappers (zero Float64 ops in Float32 codegen)
# ===----------------------------------------------------------------------=== #


def exp[
    dtype: DType, width: SIMDLength
](x: SIMD[dtype, width]) -> SIMD[dtype, width] where dtype.is_floating_point():
    """Element-wise `e^x`, using 1-ULP `exp_f64` for Float64 and `std.math.exp`
    for narrower floating-point types.

    Parameters:
        dtype: Floating-point data type.
        width: SIMD lane width.

    Args:
        x: Input SIMD vector.

    Returns:
        Element-wise `exp(x)`.
    """
    comptime if dtype == DType.float64:
        return rebind[SIMD[dtype, width]](
            exp_f64(rebind[SIMD[DType.float64, width]](x))
        )
    else:
        return _std_exp(x)


def log[
    dtype: DType, width: SIMDLength
](x: SIMD[dtype, width]) -> SIMD[dtype, width] where dtype.is_floating_point():
    """Element-wise `ln(x)`, using 1-ULP `log_f64` for Float64 and
    `std.math.log` for narrower floating-point types.

    Parameters:
        dtype: Floating-point data type.
        width: SIMD lane width.

    Args:
        x: Input SIMD vector.

    Returns:
        Element-wise `log(x)`.
    """
    comptime if dtype == DType.float64:
        return rebind[SIMD[dtype, width]](
            log_f64(rebind[SIMD[DType.float64, width]](x))
        )
    else:
        return _std_log(x)


def erf[
    dtype: DType, width: SIMDLength
](x: SIMD[dtype, width]) -> SIMD[dtype, width] where dtype.is_floating_point():
    """Element-wise `erf(x)`, using 1-ULP `erf_f64` for Float64 and
    `std.math.erf` for narrower floating-point types.

    Parameters:
        dtype: Floating-point data type.
        width: SIMD lane width.

    Args:
        x: Input SIMD vector.

    Returns:
        Element-wise `erf(x)`.
    """
    comptime if dtype == DType.float64:
        return rebind[SIMD[dtype, width]](
            erf_f64(rebind[SIMD[DType.float64, width]](x))
        )
    else:
        return _std_erf(x)


def erfc[
    dtype: DType, width: SIMDLength
](x: SIMD[dtype, width]) -> SIMD[dtype, width] where dtype.is_floating_point():
    """Element-wise `erfc(x)`, using 1-ULP `erfc_f64` for Float64 and
    `std.math.erfc` for narrower floating-point types.

    Parameters:
        dtype: Floating-point data type.
        width: SIMD lane width.

    Args:
        x: Input SIMD vector.

    Returns:
        Element-wise `erfc(x)`.
    """
    comptime if dtype == DType.float64:
        return rebind[SIMD[dtype, width]](
            erfc_f64(rebind[SIMD[DType.float64, width]](x))
        )
    else:
        return _std_erfc(x)
