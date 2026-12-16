"""
Comprehensive tests for the quad (adaptive quadrature) function.

This test suite validates the quad function implementation against known analytical
solutions and edge cases, similar to SciPy's quad function tests.

To run: `mojo test tests/test_quad.mojo -I .` from the project root directory.
"""

from std.testing import (
    assert_almost_equal,
    assert_equal,
    assert_true,
    assert_false,
)
from std.testing import TestSuite
from std.utils.numerics import nan
from std.math import sin, cos, exp, log, pi, sqrt

from scijo.integrate import (
    quad,
    QAG_GK15,
    QAG_GK21,
    QAG_GK31,
    QAG_GK41,
    QAG_GK51,
    QAG_GK61,
)
import scijo as sj


def test_quad_captured_integrand() raises:
    var scale = Float64(3.0)

    def polynomial(x: Float64) {scale} -> Float64:
        return scale * x * x

    var result = quad[sj.f64, method="qag"](polynomial, 0.0, 2.0)
    assert_true(result.success())
    assert_almost_equal(result.integral, 8.0, atol=1e-10)


def test_quad_basic_polynomials() raises:
    """Test quad with simple polynomial functions that have analytical solutions.
    """

    # Test ∫x dx from 0 to 1 = 1/2
    def linear[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
        return x

    var result = quad[sj.f64](linear[sj.f64], 0.0, 1.0)
    assert_almost_equal(result.integral, 0.5, atol=1e-10)
    assert_true(result.ier == 0)  # Success

    # Test ∫x² dx from 0 to 2 = 8/3
    def quadratic[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
        return x * x

    var result2 = quad[sj.f64](quadratic[sj.f64], 0.0, 2.0)
    assert_almost_equal(result2.integral, 8.0 / 3.0, atol=1e-10)
    assert_true(result2.ier == 0)

    # Test ∫x³ dx from 0 to 3 = 81/4
    def cubic[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
        return x * x * x

    var result3 = quad[sj.f64](cubic[sj.f64], 0.0, 3.0)
    assert_almost_equal(result3.integral, 81.0 / 4.0, atol=1e-10)
    assert_true(result3.ier == 0)


def test_quad_trigonometric() raises:
    """Test quad with trigonometric functions."""

    # Test ∫sin(x) dx from 0 to π = 2
    def sine[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[
        dtype
    ] where dtype.is_floating_point():
        return sin(x)

    var result = quad[sj.f64](sine[sj.f64], 0.0, pi)
    assert_almost_equal(result.integral, 2.0, atol=1e-10)
    assert_true(result.ier == 0)

    # Test ∫cos(x) dx from 0 to π/2 = 1
    def cosine[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[
        dtype
    ] where dtype.is_floating_point():
        return cos(x)

    var result2 = quad[sj.f64](cosine[sj.f64], 0.0, pi / 2.0)
    assert_almost_equal(result2.integral, 1.0, atol=1e-10)
    assert_true(result2.ier == 0)

    # Test ∫sin²(x) dx from 0 to π = π/2
    def sin_squared[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[
        dtype
    ] where dtype.is_floating_point():
        var s = sin(x)
        return s * s

    var result3 = quad[sj.f64](sin_squared[sj.f64], 0.0, pi)
    assert_almost_equal(result3.integral, pi / 2.0, atol=1e-9)
    assert_true(result3.ier == 0)


def test_quad_exponential() raises:
    """Test quad with exponential functions."""

    # Test ∫e^x dx from 0 to 1 = e - 1
    def exponential[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[
        dtype
    ] where dtype.is_floating_point():
        return exp(x)

    var result = quad[sj.f64](exponential[sj.f64], 0.0, 1.0)
    var expected = exp(1.0) - 1.0
    assert_almost_equal(result.integral, expected, atol=1e-10)
    assert_true(result.ier == 0)

    # Test ∫e^(-x) dx from 0 to ∞ ≈ 1 (using large upper bound)
    def exp_decay[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[
        dtype
    ] where dtype.is_floating_point():
        return exp(-x)

    var result2 = quad[sj.f64](
        exp_decay[sj.f64], 0.0, 10.0, rtol=1e-8
    )  # 10 is "large enough"
    assert_almost_equal(result2.integral, 1.0, atol=1e-3)
    assert_true(result2.ier == 0)


def test_quad_edge_cases() raises:
    """Test quad with edge cases and boundary conditions."""

    # Test with identical limits (should return 0)
    def constant_func[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
        return 5.0

    var result = quad[sj.f64](constant_func[sj.f64], 2.0, 2.0)
    assert_equal(result.integral, 0.0)
    assert_true(result.ier == 0)
    assert_equal(result.nfev, 0)

    # Test with reversed limits (should negate result)
    var result_normal = quad[sj.f64](constant_func[sj.f64], 0.0, 1.0)
    var result_reversed = quad[sj.f64](constant_func[sj.f64], 1.0, 0.0)
    assert_almost_equal(
        result_normal.integral, -result_reversed.integral, atol=1e-15
    )

    # Test constant function ∫5 dx from 0 to 3 = 15
    var result_const = quad[sj.f64](constant_func[sj.f64], 0.0, 3.0)
    assert_almost_equal(result_const.integral, 15.0, atol=1e-15)


def test_quad_with_parameters() raises:
    """Test quad with parameterized functions using args."""

    # Test ∫a*x dx with parameter a
    def linear_param[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
        if args:
            var a = args.value()[0]
            return a * x
        return x  # fallback

    var args = List[Float64]()
    args.append(3.0)  # a = 3

    # ∫3x dx from 0 to 2 = 3 * (2²/2) = 6
    var result = quad[sj.f64](linear_param[sj.f64], 0.0, 2.0, args^)
    assert_almost_equal(result.integral, 6.0, atol=1e-10)
    assert_true(result.ier == 0)


def test_quad_method_dispatch() raises:
    """Test compile-time method dispatch for qng/qag/qags."""

    def cubic[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[dtype]:
        return x * x * x

    var qng_res = quad[sj.f64, method="qng"](cubic[sj.f64], 0.0, 1.0)
    var qag_res = quad[sj.f64, method="qag"](cubic[sj.f64], 0.0, 1.0, limit=100)
    var qags_res = quad[sj.f64, method="qags"](
        cubic[sj.f64], 0.0, 1.0, limit=100
    )

    assert_almost_equal(qng_res.integral, 0.25, atol=1e-10)
    assert_almost_equal(qag_res.integral, 0.25, atol=1e-10)
    assert_almost_equal(qags_res.integral, 0.25, atol=1e-10)


def test_quad_difficult_integrands() raises:
    """Test quad with more challenging integrands."""

    # Test Gaussian integral ∫e^(-x²) dx from -∞ to ∞ ≈ √π
    # Using finite bounds that approximate infinity
    def gaussian[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[
        dtype
    ] where dtype.is_floating_point():
        return exp(-x * x)

    var result = quad[sj.f64](gaussian[sj.f64], -5.0, 5.0, rtol=1e-8)
    assert_almost_equal(result.integral, sqrt(pi), atol=1e-6)
    assert_true(result.ier == 0)

    # Test oscillatory function sin(x)/x near origin (needs careful handling)
    def sinc_like[
        dtype: DType
    ](x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]) -> Scalar[
        dtype
    ] where dtype.is_floating_point():
        if abs(x) < 1e-10:
            return 1.0  # limit as x→0 of sin(x)/x = 1
        return sin(x) / x

    var result2 = quad[sj.f64](sinc_like[sj.f64], 0.0, pi)
    # This integral is known to be approximately 1.8519
    assert_almost_equal(result2.integral, 1.8519, atol=1e-3)


def _check_rule[rule: Int, points: Int]() raises:
    var calls = 0
    var degree = 0

    def monomial(x: Float64) {mut calls, degree} -> Float64:
        calls += 1
        return x**degree

    # Check every even moment through the rule's exactness degree.
    for k in range(0, 3 * (points // 2) + 2, 2):
        degree = k
        calls = 0
        var r = quad[sj.f64, method="qag", qag_rule=rule](
            monomial, -1.0, 1.0, limit=1
        )
        assert_equal(calls, points)
        assert_equal(r.nfev, calls)
        assert_almost_equal(r.integral, 2.0 / Float64(k + 1), atol=1e-14)
        if k < points - 1:
            assert_true(r.success())


def test_qag_rule_constants() raises:
    _check_rule[QAG_GK15, 15]()
    _check_rule[QAG_GK21, 21]()
    _check_rule[QAG_GK31, 31]()
    _check_rule[QAG_GK41, 41]()
    _check_rule[QAG_GK51, 51]()
    _check_rule[QAG_GK61, 61]()


def _check_adaptive[method: String]() raises:
    var calls = 0

    def kink(x: Float64) {mut calls} -> Float64:
        calls += 1
        return abs(x)

    var limited = quad[sj.f64, method=method, qag_rule=QAG_GK31](
        kink, -1.0, 1.0, limit=1
    )
    assert_equal(limited.ier, 1)
    assert_true("subdivisions" in limited.message())
    assert_equal(limited.nfev, 31)
    assert_equal(calls, limited.nfev)

    calls = 0
    var reversed = quad[sj.f64, method=method, qag_rule=QAG_GK31](
        kink, 1.0, -1.0, limit=2
    )
    assert_almost_equal(reversed.integral, -1.0, atol=1e-14)
    assert_true(reversed.success())
    assert_equal(reversed.nfev, 93)
    assert_equal(calls, reversed.nfev)

    calls = 0
    var empty = quad[sj.f64, method=method](kink, 1.0, 1.0)
    assert_equal(empty.nfev, 0)
    assert_equal(calls, 0)
    assert_true(empty.success())
    assert_equal(empty.integral, Float64(0))


def test_adaptive_limits_and_bounds() raises:
    _check_adaptive["qag"]()
    _check_adaptive["qags"]()


def test_qng_exhaustion() raises:
    var calls = 0

    def square(x: Float64) {mut calls} -> Float64:
        calls += 1
        return x * x

    var r = quad[sj.f64](square, -1.0, 1.0, atol=1e-25, rtol=0)
    assert_equal(r.ier, 7)
    assert_true("QNG" in r.message())
    assert_equal(r.nfev, 21 + 43 + 87)
    assert_equal(calls, r.nfev)
    assert_almost_equal(r.integral, 2.0 / 3.0, atol=1e-14)


def test_qags_endpoint_singularity() raises:
    def inverse_sqrt(x: Float64) -> Float64:
        return 1.0 / sqrt(x)

    var r = quad[sj.f64, method="qags"](inverse_sqrt, 0.0, 1.0, limit=10)
    assert_true(r.success())
    assert_true(r.abserr >= 0)
    assert_almost_equal(r.integral, 2.0, atol=1e-10)


def test_quad_invalid_input_precedes_callback() raises:
    var calls = 0

    def f(x: Float64) {mut calls} -> Float64:
        calls += 1
        return x

    for i in range(3):
        try:
            if i == 0:
                _ = quad[sj.f64, method="qag"](f, 1.0, 1.0, limit=0)
            elif i == 1:
                _ = quad[sj.f64, method="qags"](f, 0.0, 1.0, atol=-1.0)
            else:
                _ = quad[sj.f64](f, 0.0, 1.0, rtol=-1.0)
        except e:
            assert_true("InvalidArgumentError" in String(e))
            continue
        raise Error("Expected invalid integration options")
    assert_equal(calls, 0)


def test_float32_adaptive_rule() raises:
    def square(x: Float32) -> Float32:
        return x * x

    var r = quad[sj.f32, method="qags", qag_rule=QAG_GK61](
        square, Float32(-1), Float32(1), atol=1e-5, rtol=1e-5
    )
    assert_true(r.success())
    assert_equal(r.nfev, 61)
    assert_almost_equal(r.integral, Float32(2) / 3, atol=1e-6)


def test_nonfinite_integrand() raises:
    def invalid(x: Float64) -> Float64:
        return nan[sj.f64]()

    var fixed = quad[sj.f64](invalid, 0.0, 1.0)
    var adaptive = quad[sj.f64, method="qags"](invalid, 0.0, 1.0)
    assert_equal(fixed.ier, 3)
    assert_equal(adaptive.ier, 3)
    assert_equal(fixed.nfev, 21)
    assert_equal(adaptive.nfev, 21)


def test_qag_rule_values() raises:
    """QAG_GK* constants have the correct integer values matching MSL_INTEG_GAUSS*.
    """
    assert_equal(QAG_GK15, 1)
    assert_equal(QAG_GK21, 2)
    assert_equal(QAG_GK31, 3)
    assert_equal(QAG_GK41, 4)
    assert_equal(QAG_GK51, 5)
    assert_equal(QAG_GK61, 6)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
