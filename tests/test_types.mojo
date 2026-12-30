# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import copysign, cos, exp, isinf, isnan, log, pi, sin, sqrt
from std.memory import bitcast
from std.python import Python
from std.testing import (
    assert_almost_equal,
    assert_equal,
    assert_true,
    TestSuite,
)

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo import f32, f64
import scijo.types._libm as _libm
from scijo.types import (
    Complex,
    Dual,
    Numeric,
    deriv,
    deriv2,
    mask_ge,
    max_of,
    min_of,
    nonzero_or,
    select,
    value_and_deriv,
    value_deriv_deriv2,
    variable,
    variable2,
)


# ===----------------------------------------------------------------------=== #
# Functions written once against `Numeric`, reused for value, SIMD, Complex,
# and derivative checks below.
# ===----------------------------------------------------------------------=== #


def constant_function[T: Numeric](x: T) -> T:
    """F(x) = 5, f'(x) = 0."""
    return T.constant(5.0)


def linear_function[T: Numeric](x: T) -> T:
    """F(x) = 3x + 2, f'(x) = 3."""
    return T.constant(3.0) * x + T.constant(2.0)


def quadratic_function[T: Numeric](x: T) -> T:
    """F(x) = 2x^2 + 3x + 1, f'(x) = 4x + 3."""
    return T.constant(2.0) * x * x + T.constant(3.0) * x + T.one()


def cubic_function[T: Numeric](x: T) -> T:
    """F(x) = x^3 - 2x^2 + x - 5, f'(x) = 3x^2 - 4x + 1."""
    return x * x * x - T.constant(2.0) * x * x + x - T.constant(5.0)


def sin_function[T: Numeric](x: T) -> T:
    """F(x) = sin(x), f'(x) = cos(x)."""
    return x.sin()


def cos_function[T: Numeric](x: T) -> T:
    """F(x) = cos(x), f'(x) = -sin(x)."""
    return x.cos()


def exp_function[T: Numeric](x: T) -> T:
    """F(x) = e^x, f'(x) = e^x."""
    return x.exp()


def _ulp_diff(a: Float64, b: Float64) -> UInt64:
    """IEEE-754 ULP distance between two finite floats of the same sign."""
    var ua = bitcast[DType.uint64](a)
    var ub = bitcast[DType.uint64](b)
    return ua - ub if ua >= ub else ub - ua


# ===----------------------------------------------------------------------=== #
# Direct SIMD conformance to `Numeric`
# ===----------------------------------------------------------------------=== #


def test_simd_direct_numeric_conformance() raises:
    var x64 = Float64(2.0)
    assert_almost_equal(
        quadratic_function(x64), 15.0, msg="Float64 direct Numeric"
    )

    var x32 = Float32(2.0)
    assert_almost_equal(
        Float64(quadratic_function(x32)),
        15.0,
        atol=1e-5,
        msg="Float32 direct Numeric",
    )

    var v = SIMD[f64, 4](-1.5, 0.0, 1.0, 2.0)
    var qv = quadratic_function(v)
    assert_almost_equal(qv[0], 2.0 * 2.25 - 4.5 + 1.0, msg="SIMD lane 0")
    assert_almost_equal(qv[1], 1.0, msg="SIMD lane 1")
    assert_almost_equal(qv[2], 6.0, msg="SIMD lane 2")
    assert_almost_equal(qv[3], 15.0, msg="SIMD lane 3")

    # Direct Dual[Float64] and Dual[SIMD[f32, 4]]
    var d64 = Dual[Float64](Float64(2.0), Float64(1.0))
    var dr64 = quadratic_function(d64)
    assert_almost_equal(dr64.value, 15.0, msg="Dual[Float64] value")
    assert_almost_equal(dr64.deriv, 11.0, msg="Dual[Float64] deriv")

    var d32 = Dual[SIMD[f32, 4]](
        SIMD[f32, 4](0.0, 1.0, 2.0, -1.0), SIMD[f32, 4](1.0)
    )
    var dr32 = quadratic_function(d32)
    assert_almost_equal(Float64(dr32.deriv[0]), 3.0, atol=1e-5)
    assert_almost_equal(Float64(dr32.deriv[1]), 7.0, atol=1e-5)
    assert_almost_equal(Float64(dr32.deriv[2]), 11.0, atol=1e-5)
    assert_almost_equal(Float64(dr32.deriv[3]), -1.0, atol=1e-5)


# ===----------------------------------------------------------------------=== #
# `_libm` float64 accuracy (fdlibm 5.3) vs Python math
# ===----------------------------------------------------------------------=== #


def test_libm_exp_f64_accuracy() raises:
    var py_math = Python.import_module("math")
    var xs: List[Float64] = [
        -744.0,
        -720.0,
        -708.0,
        -500.0,
        -100.0,
        -10.0,
        -1.0,
        -0.34657359027997264,
        -1e-10,
        -0.0,
        0.0,
        1e-10,
        0.34657359027997264,
        1.0,
        10.0,
        100.0,
        500.0,
        709.0,
        709.78,
    ]
    for i in range(len(xs)):
        var x = xs[i]
        var got = _libm.exp_f64(x)
        var ref_val = Float64(py=py_math.exp(x))
        assert_true(
            _ulp_diff(got, ref_val) <= 2,
            msg="exp_f64 ULP mismatch at x="
            + String(x)
            + " got="
            + String(got)
            + " ref="
            + String(ref_val),
        )

    # Edge cases: overflow, underflow, +/-Inf, NaN
    var pos_inf = Float64(py=py_math.inf)
    var neg_inf = -pos_inf
    var nan_val = Float64(py=py_math.nan)
    assert_true(isinf(_libm.exp_f64(Float64(710.0))))
    assert_true(isinf(_libm.exp_f64(pos_inf)))
    assert_equal(_libm.exp_f64(Float64(-750.0)), Float64(0.0))
    assert_equal(_libm.exp_f64(neg_inf), Float64(0.0))
    assert_true(isnan(_libm.exp_f64(nan_val)))

    # Multi-lane SIMD check
    var v = SIMD[f64, 4](-2.5, 0.0, 1.0, 5.0)
    var ev = _libm.exp(v)
    for lane in range(4):
        var r = Float64(py=py_math.exp(v[lane]))
        assert_true(_ulp_diff(ev[lane], r) <= 2)


def test_libm_log_f64_accuracy() raises:
    var py_math = Python.import_module("math")
    var xs: List[Float64] = [
        1e-320,
        1e-310,
        1e-300,
        1e-100,
        1e-10,
        0.5,
        0.7071067811865475,
        0.99999999,
        1.0,
        1.00000001,
        1.4142135623730951,
        2.0,
        10.0,
        1e100,
        1e300,
    ]
    for i in range(len(xs)):
        var x = xs[i]
        var got = _libm.log_f64(x)
        var ref_val = Float64(py=py_math.log(x))
        assert_true(
            _ulp_diff(got, ref_val) <= 2,
            msg="log_f64 ULP mismatch at x="
            + String(x)
            + " got="
            + String(got)
            + " ref="
            + String(ref_val),
        )

    # Edge cases: 0 -> -Inf, negative -> NaN, +Inf -> +Inf, NaN -> NaN
    var pos_inf = Float64(py=py_math.inf)
    var nan_val = Float64(py=py_math.nan)
    var log_zero = _libm.log_f64(Float64(0.0))
    assert_true(isinf(log_zero) and log_zero < 0.0)
    assert_true(isnan(_libm.log_f64(Float64(-1.0))))
    var log_inf = _libm.log_f64(pos_inf)
    assert_true(isinf(log_inf) and log_inf > 0.0)
    assert_true(isnan(_libm.log_f64(nan_val)))


def test_libm_erf_and_erfc_f64_accuracy() raises:
    var py_math = Python.import_module("math")
    var xs: List[Float64] = [
        -10.0,
        -5.0,
        -3.0,
        -2.0,
        -1.25,
        -1.0,
        -0.84375,
        -0.5,
        -1e-6,
        -0.0,
        0.0,
        1e-6,
        0.24,
        0.25,
        0.5,
        0.84375,
        1.0,
        1.25,
        2.0,
        2.85,
        3.0,
        5.0,
        6.0,
        10.0,
    ]
    for i in range(len(xs)):
        var x = xs[i]
        var got_erf = _libm.erf_f64(x)
        var ref_erf = Float64(py=py_math.erf(x))
        assert_true(
            _ulp_diff(got_erf, ref_erf) <= 2,
            msg="erf_f64 ULP mismatch at x="
            + String(x)
            + " got="
            + String(got_erf)
            + " ref="
            + String(ref_erf),
        )
        # Odd symmetry
        assert_equal(_libm.erf_f64(-x), -got_erf)

        var got_erfc = _libm.erfc_f64(x)
        var ref_erfc = Float64(py=py_math.erfc(x))
        assert_true(
            _ulp_diff(got_erfc, ref_erfc) <= 2,
            msg="erfc_f64 ULP mismatch at x="
            + String(x)
            + " got="
            + String(got_erfc)
            + " ref="
            + String(ref_erfc),
        )

    # Far tail erfc
    for tail_x in [Float64(15.0), Float64(20.0), Float64(26.0)]:
        var got_erfc = _libm.erfc_f64(tail_x)
        var ref_erfc = Float64(py=py_math.erfc(tail_x))
        assert_true(
            _ulp_diff(got_erfc, ref_erfc) <= 2,
            msg="erfc_f64 tail ULP mismatch at x=" + String(tail_x),
        )

    # Edge cases: +/-Inf, NaN, signed zero
    var pos_inf = Float64(py=py_math.inf)
    var neg_inf = -pos_inf
    var nan_val = Float64(py=py_math.nan)
    assert_equal(_libm.erf_f64(pos_inf), Float64(1.0))
    assert_equal(_libm.erf_f64(neg_inf), Float64(-1.0))
    assert_true(isnan(_libm.erf_f64(nan_val)))
    assert_equal(_libm.erfc_f64(pos_inf), Float64(0.0))
    assert_equal(_libm.erfc_f64(neg_inf), Float64(2.0))
    assert_true(isnan(_libm.erfc_f64(nan_val)))
    assert_equal(copysign(Float64(1.0), _libm.erf_f64(Float64(-0.0))), -1.0)


# ===----------------------------------------------------------------------=== #
# Branchless helpers on scalar, multi-lane SIMD, and Dual
# ===----------------------------------------------------------------------=== #


def test_branchless_helpers_scalar_and_simd() raises:
    # Scalar mask_ge including signed zero
    assert_equal(mask_ge(Float64(2.0), Float64(1.0)), Float64(1.0))
    assert_equal(mask_ge(Float64(1.0), Float64(1.0)), Float64(1.0))
    assert_equal(mask_ge(Float64(-0.0), Float64(0.0)), Float64(1.0))
    assert_equal(mask_ge(Float64(0.5), Float64(1.0)), Float64(0.0))

    # Multi-lane SIMD[f64, 4]
    var a = SIMD[f64, 4](-2.0, 0.0, 3.0, 5.0)
    var b = SIMD[f64, 4](-1.0, 0.0, 2.0, 6.0)
    var ind = mask_ge(a, b)
    assert_equal(ind[0], 0.0)
    assert_equal(ind[1], 1.0)
    assert_equal(ind[2], 1.0)
    assert_equal(ind[3], 0.0)

    var mx = max_of(a, b)
    var mn = min_of(a, b)
    assert_equal(mx[0], -1.0)
    assert_equal(mx[1], 0.0)
    assert_equal(mx[2], 3.0)
    assert_equal(mx[3], 6.0)
    assert_equal(mn[0], -2.0)
    assert_equal(mn[1], 0.0)
    assert_equal(mn[2], 2.0)
    assert_equal(mn[3], 5.0)

    var bl = select(ind, SIMD[f64, 4](10.0), SIMD[f64, 4](-10.0))
    assert_equal(bl[0], -10.0)
    assert_equal(bl[1], 10.0)
    assert_equal(bl[2], 10.0)
    assert_equal(bl[3], -10.0)

    var gz = nonzero_or(SIMD[f64, 4](0.0, -0.0, 2.5, -3.5))
    assert_equal(gz[0], 1.0)
    assert_equal(gz[1], 1.0)
    assert_equal(gz[2], 2.5)
    assert_equal(gz[3], -3.5)

    var gz2 = nonzero_or(SIMD[f64, 4](0.0, 4.0, -0.0, -2.0), SIMD[f64, 4](9.0))
    assert_equal(gz2[0], 9.0)
    assert_equal(gz2[1], 4.0)
    assert_equal(gz2[2], 9.0)
    assert_equal(gz2[3], -2.0)


def test_branchless_helpers_dual() raises:
    # f(x) = max(x^2, 3x) at x = 4 -> x^2 = 16, f'(4) = 8
    var x_hi = Dual[Float64](Float64(4.0), Float64(1.0))
    var res_hi = max_of(x_hi * x_hi, Dual[Float64].constant(3.0) * x_hi)
    assert_almost_equal(res_hi.value, 16.0)
    assert_almost_equal(res_hi.deriv, 8.0)

    # At x = 1 -> 3x = 3, f'(1) = 3
    var x_lo = Dual[Float64](Float64(1.0), Float64(1.0))
    var res_lo = max_of(x_lo * x_lo, Dual[Float64].constant(3.0) * x_lo)
    assert_almost_equal(res_lo.value, 3.0)
    assert_almost_equal(res_lo.deriv, 3.0)

    # mask_ge has zero derivative
    var g = mask_ge(x_hi, Dual[Float64].constant(2.0))
    assert_equal(g.value, 1.0)
    assert_equal(g.deriv, 0.0)


# ===----------------------------------------------------------------------=== #
# Scalar Float64 transcendentals and rounding via `Numeric`
# ===----------------------------------------------------------------------=== #


def test_scalar_matches_transcendentals() raises:
    var x = Float64(0.5)
    assert_almost_equal(sin_function(x), sin(0.5), msg="Float64 sin")
    assert_almost_equal(cos_function(x), cos(0.5), msg="Float64 cos")
    assert_almost_equal(exp_function(x), exp(0.5), msg="Float64 exp")
    assert_equal(Float64(-2.3).abs(), 2.3)
    assert_equal(Float64(2.3).copysign(Float64(-1.0)), -2.3)
    assert_equal(Float64(2.7).floor(), 2.0)
    assert_equal(Float64(2.2).ceil(), 3.0)
    assert_equal(Float64(-2.7).trunc(), -2.0)


# ===----------------------------------------------------------------------=== #
# Complex: arithmetic, transcendentals, and new Numeric methods
# ===----------------------------------------------------------------------=== #


def test_complex_arithmetic() raises:
    var a = Complex[f64](3.0, 4.0)
    var b = Complex[f64](1.0, 2.0)

    var sum = a + b
    assert_almost_equal(sum.re, 4.0, msg="(3+4i)+(1+2i) re")
    assert_almost_equal(sum.im, 6.0, msg="(3+4i)+(1+2i) im")

    var product = a * b
    assert_almost_equal(product.re, -5.0, msg="(3+4i)(1+2i) re = 3-8")
    assert_almost_equal(product.im, 10.0, msg="(3+4i)(1+2i) im = 6+4")

    var quotient = a / b
    assert_almost_equal(quotient.re, 2.2, msg="(3+4i)/(1+2i) re")
    assert_almost_equal(quotient.im, -0.4, msg="(3+4i)/(1+2i) im")


def test_complex_matches_quadratic() raises:
    var x = Complex[f64](2.0, -1.0)
    var result = quadratic_function(x)
    assert_almost_equal(result.re, 13.0, msg="Complex quadratic re")
    assert_almost_equal(result.im, -11.0, msg="Complex quadratic im")


def test_complex_exp_euler_identity() raises:
    var pi_c = Complex[f64](0.0, 3.141592653589793)
    var result = pi_c.exp()
    assert_almost_equal(result.re, -1.0, msg="e^(i*pi) re")
    assert_almost_equal(result.im, 0.0, msg="e^(i*pi) im")


def test_complex_sqrt_matches_square() raises:
    var z = Complex[f64](3.0, 4.0)
    var root = z.sqrt()
    var squared = root * root
    assert_almost_equal(squared.re, z.re, msg="sqrt(z)^2 re == z")
    assert_almost_equal(squared.im, z.im, msg="sqrt(z)^2 im == z")


def test_complex_log_matches_exp() raises:
    var z = Complex[f64](3.0, 4.0)
    var roundtrip = z.log().exp()
    assert_almost_equal(roundtrip.re, z.re, msg="exp(log(z)) re == z")
    assert_almost_equal(roundtrip.im, z.im, msg="exp(log(z)) im == z")


def test_complex_numeric_extensions() raises:
    var z = Complex[f64](3.0, 4.0)
    var mag = z.abs()
    assert_almost_equal(mag.re, 5.0)
    assert_equal(mag.im, 0.0)

    var r = Complex[f64](2.7, -1.3)
    assert_equal(r.floor().re, 2.0)
    assert_equal(r.floor().im, -2.0)
    assert_equal(r.ceil().re, 3.0)
    assert_equal(r.ceil().im, -1.0)
    assert_equal(r.trunc().re, 2.0)
    assert_equal(r.trunc().im, -1.0)

    var cs = Complex[f64](3.0, 4.0).copysign(Complex[f64](-1.0, 1.0))
    assert_equal(cs.re, -3.0)
    assert_equal(cs.im, 4.0)

    # Complex erf/erfc against scipy.special
    var sp = Python.import_module("scipy.special")
    var builtins = Python.import_module("builtins")
    var z_test = Complex[f64](1.0, 0.5)
    var py_z = builtins.complex(1.0, 0.5)
    var py_erf = sp.erf(py_z)
    var got_erf = z_test.erf()
    assert_almost_equal(
        got_erf.re, Float64(py=py_erf.real), atol=1e-13, msg="Complex erf re"
    )
    assert_almost_equal(
        got_erf.im, Float64(py=py_erf.imag), atol=1e-13, msg="Complex erf im"
    )
    var got_erfc = z_test.erfc()
    assert_almost_equal(got_erfc.re, 1.0 - Float64(py=py_erf.real), atol=1e-13)
    assert_almost_equal(got_erfc.im, -Float64(py=py_erf.imag), atol=1e-13)


def test_complex_division_extremes() raises:
    var huge = Complex[f64](1.6e308, 1.6e308)
    var tiny = Complex[f64](1e-310, -1e-310)
    var large_quotient = huge / huge
    var tiny_quotient = tiny / tiny
    assert_almost_equal(large_quotient.re, 1.0)
    assert_almost_equal(large_quotient.im, 0.0)
    assert_almost_equal(tiny_quotient.re, 1.0)
    assert_almost_equal(tiny_quotient.im, 0.0)

    var mixed = Complex[f64](1e-310, 1e308) / Complex[f64](0.5, 0.0)
    assert_true(mixed.re == 2e-310)


def test_complex_log_and_sqrt_extreme_lanes() raises:
    var z = Complex[f64, 4](
        SIMD[f64, 4](1.6e308, 1e-310, -4.0, 1.0),
        SIMD[f64, 4](1.6e308, 1e-310, -0.0, 1e-20),
    )
    var logarithm = z.log()
    assert_almost_equal(
        logarithm.re[0], log(Float64(1.6e308)) + 0.5 * log(Float64(2))
    )
    assert_almost_equal(
        logarithm.re[1], log(Float64(1e-310)) + 0.5 * log(Float64(2))
    )
    assert_almost_equal(logarithm.im[2], -3.141592653589793)
    assert_almost_equal(logarithm.re[3] / 5e-41, 1.0)

    var quotient = z / z
    assert_almost_equal(quotient.re[0], 1.0)
    assert_almost_equal(quotient.re[1], 1.0)
    assert_almost_equal(quotient.re[2], 1.0)
    assert_almost_equal(quotient.re[3], 1.0)

    var root = z.sqrt()
    assert_almost_equal(root.re[0] / sqrt(Float64(1.6e308)), 1.09868411346781)
    assert_almost_equal(root.im[1] / sqrt(Float64(1e-310)), 0.455089860562227)
    assert_true(copysign(Float64(1), root.re[2]) == 1)
    assert_almost_equal(root.im[2], -2.0)
    assert_almost_equal(root.im[3] / 5e-21, 1.0)


def test_complex_float32_extremes() raises:
    var z = Complex[DType.float32, 2](
        SIMD[DType.float32, 2](3e38, 1e-40),
        SIMD[DType.float32, 2](-3e38, 1e-40),
    )
    var quotient = z / z
    assert_almost_equal(Float64(quotient.re[0]), 1.0)
    assert_almost_equal(Float64(quotient.re[1]), 1.0)
    var root = z.sqrt()
    assert_true(root.re[0] > 1e19 and root.re[0] < 2e19)
    assert_true(root.im[1] > 4e-21 and root.im[1] < 5e-21)
    var logarithm = z.log()
    assert_true(logarithm.re[0] > 88 and logarithm.re[0] < 90)
    assert_true(logarithm.re[1] > -93 and logarithm.re[1] < -91)


# ===----------------------------------------------------------------------=== #
# Dual: derivatives including erf, erfc, abs, copysign, floor/ceil/trunc
# ===----------------------------------------------------------------------=== #


def test_dual_constant_derivative() raises:
    var x = variable(2.0)
    var result = constant_function(x)
    assert_almost_equal(result.value, 5.0, msg="F(2) = 5")
    assert_almost_equal(result.deriv, 0.0, msg="f'(x) = 0")


def test_dual_linear_derivative() raises:
    var x = variable(1.5)
    var result = linear_function(x)
    assert_almost_equal(result.value, 3.0 * 1.5 + 2.0, msg="F(1.5)")
    assert_almost_equal(result.deriv, 3.0, msg="f'(x) = 3")


def test_dual_quadratic_derivative() raises:
    var x0 = 2.0
    var x = variable(x0)
    var result = quadratic_function(x)
    assert_almost_equal(
        result.value, 2.0 * x0 * x0 + 3.0 * x0 + 1.0, msg="F(2)"
    )
    assert_almost_equal(result.deriv, 4.0 * x0 + 3.0, msg="f'(x) = 4x + 3")


def test_dual_cubic_derivative() raises:
    for x0 in [0.0, 1.0, -1.0, 2.5]:
        var x = variable(x0)
        var result = cubic_function(x)
        var expected_df = 3.0 * x0 * x0 - 4.0 * x0 + 1.0
        assert_almost_equal(
            result.deriv, expected_df, msg="cubic derivative at " + String(x0)
        )


def test_dual_trigonometric_derivatives() raises:
    var x_sin = variable(0.5)
    var result_sin = sin_function(x_sin)
    assert_almost_equal(result_sin.value, sin(0.5), msg="sin(0.5)")
    assert_almost_equal(result_sin.deriv, cos(0.5), msg="d/dx sin(x) = cos(x)")

    var x_cos = variable(1.0)
    var result_cos = cos_function(x_cos)
    assert_almost_equal(result_cos.value, cos(1.0), msg="cos(1.0)")
    assert_almost_equal(
        result_cos.deriv, -sin(1.0), msg="d/dx cos(x) = -sin(x)"
    )


def test_dual_exponential_derivative() raises:
    var x = variable(1.0)
    var result = exp_function(x)
    assert_almost_equal(result.value, exp(1.0), msg="exp(1)")
    assert_almost_equal(result.deriv, exp(1.0), msg="d/dx exp(x) = exp(x)")


def test_dual_erf_erfc_abs_derivatives() raises:
    var two_over_sqrt_pi = 2.0 / sqrt(pi)
    for x0 in [-1.5, -0.5, 0.0, 0.75, 2.0]:
        var x = variable(x0)
        var r_erf = x.erf()
        var expected_d = two_over_sqrt_pi * _libm.exp_f64(-x0 * x0)
        assert_almost_equal(
            r_erf.value, _libm.erf_f64(x0), atol=1e-15, msg="Dual erf value"
        )
        assert_almost_equal(
            r_erf.deriv, expected_d, atol=1e-14, msg="Dual erf deriv"
        )

        var r_erfc = x.erfc()
        assert_almost_equal(
            r_erfc.value,
            _libm.erfc_f64(x0),
            atol=1e-15,
            msg="Dual erfc value",
        )
        assert_almost_equal(
            r_erfc.deriv, -expected_d, atol=1e-14, msg="Dual erfc deriv"
        )

    # abs derivative
    var pos = variable(3.0).abs()
    assert_equal(pos.value, 3.0)
    assert_equal(pos.deriv, 1.0)

    var neg = variable(-3.0).abs()
    assert_equal(neg.value, 3.0)
    assert_equal(neg.deriv, -1.0)

    # copysign derivative
    var cs_flip = variable(3.0).copysign(Dual[Float64].constant(-1.0))
    assert_equal(cs_flip.value, -3.0)
    assert_equal(cs_flip.deriv, -1.0)

    var cs_same = variable(-3.0).copysign(Dual[Float64].constant(-1.0))
    assert_equal(cs_same.value, -3.0)
    assert_equal(cs_same.deriv, 1.0)

    # floor/ceil/trunc have zero derivative
    var x = variable(2.7)
    assert_equal(x.floor().value, 2.0)
    assert_equal(x.floor().deriv, 0.0)
    assert_equal(x.ceil().value, 3.0)
    assert_equal(x.ceil().deriv, 0.0)
    assert_equal(x.trunc().value, 2.0)
    assert_equal(x.trunc().deriv, 0.0)


# ===----------------------------------------------------------------------=== #
# Nesting: `variable2` should produce both the first and second derivative
# from one call, with no new code written for the second order.
# ===----------------------------------------------------------------------=== #


def test_nested_dual_second_derivative() raises:
    """F(x) = x^3: f'(x) = 3x^2, f''(x) = 6x."""

    def cube[T: Numeric](x: T) -> T:
        return x * x * x

    var x0 = 2.0
    var x = variable2(x0)
    var result = cube(x)

    assert_almost_equal(result.value.value, x0 * x0 * x0, msg="F(2) = 8")
    assert_almost_equal(
        result.value.deriv, 3.0 * x0 * x0, msg="f'(2) = 12, via inner Dual"
    )
    assert_almost_equal(
        result.deriv.value, 3.0 * x0 * x0, msg="f'(2) = 12, via outer Dual"
    )
    assert_almost_equal(result.deriv.deriv, 6.0 * x0, msg="f''(2) = 12")


# ===----------------------------------------------------------------------=== #
# Ergonomic functional AD wrappers: deriv, value_and_deriv, deriv2,
# value_deriv_deriv2
# ===----------------------------------------------------------------------=== #


def test_functional_ad_wrappers() raises:
    # cubic_function(x) = x^3 - 2x^2 + x - 5
    # f(3) = 7, f'(3) = 16, f''(3) = 14
    assert_almost_equal(deriv[cubic_function](Float64(3.0)), 16.0)
    assert_almost_equal(deriv[cubic_function](3.0), 16.0)
    assert_almost_equal(
        Float64(deriv[cubic_function](Float32(3.0))), 16.0, atol=1e-5
    )

    var v64: Float64
    var d64: Float64
    v64, d64 = value_and_deriv[cubic_function](Float64(3.0))
    assert_almost_equal(v64, 7.0)
    assert_almost_equal(d64, 16.0)

    var v32: Float32
    var d32: Float32
    v32, d32 = value_and_deriv[cubic_function](Float32(3.0))
    assert_almost_equal(Float64(v32), 7.0, atol=1e-5)
    assert_almost_equal(Float64(d32), 16.0, atol=1e-5)

    assert_almost_equal(deriv2[cubic_function](Float64(3.0)), 14.0)
    assert_almost_equal(deriv2[cubic_function](3.0), 14.0)
    assert_almost_equal(
        Float64(deriv2[cubic_function](Float32(3.0))), 14.0, atol=1e-5
    )

    var val64: Float64
    var df64: Float64
    var d2f64: Float64
    val64, df64, d2f64 = value_deriv_deriv2[cubic_function](Float64(3.0))
    assert_almost_equal(val64, 7.0)
    assert_almost_equal(df64, 16.0)
    assert_almost_equal(d2f64, 14.0)

    var val32: Float32
    var df32: Float32
    var d2f32: Float32
    val32, df32, d2f32 = value_deriv_deriv2[cubic_function](Float32(3.0))
    assert_almost_equal(Float64(val32), 7.0, atol=1e-5)
    assert_almost_equal(Float64(df32), 16.0, atol=1e-5)
    assert_almost_equal(Float64(d2f32), 14.0, atol=1e-5)

    # Transcendental check: d/dx sin(x) = cos(x), d^2/dx^2 sin(x) = -sin(x)
    var s: Float64
    var ds: Float64
    var d2s: Float64
    s, ds, d2s = value_deriv_deriv2[sin_function](0.7)
    assert_almost_equal(s, sin(0.7))
    assert_almost_equal(ds, cos(0.7))
    assert_almost_equal(d2s, -sin(0.7))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
