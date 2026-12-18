"""
Tests for Interpolation Module.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import isnan, sin
from std.python import (
    Python,
    PythonObject,
)
from std.testing import (
    assert_almost_equal,
    assert_true,
    assert_raises,
    TestSuite,
)
from std.utils.numerics import nan

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
import numojo as nm

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.interpolate import (
    Akima1DInterpolator,
    CubicSpline,
    interp,
    interp1d,
    interpn,
    LinearInterpolator,
    pchip_interpolate,
    PchipInterpolator,
    RegularGridInterpolator,
)


# TODO: Instead of checking element by element, we could use nm.all for array comparisons similar to NuMojo tests.
def test_input_validation() raises:
    """Test input validation."""
    var x1 = nm.arange[nm.f64](0, 3, 1)
    var y1 = nm.arange[nm.f64](0, 4, 1)

    var caught_error = False
    try:
        var _ = LinearInterpolator(x1, y1)
    except:
        caught_error = True
    assert_true(caught_error, "Should raise error for different array lengths")

    var a1: List[Float64] = [1.0]
    var a2: List[Float64] = [1.0]
    var x2 = nm.array[nm.f64](a1, shape=[1])
    var y2 = nm.array[nm.f64](a2, shape=[1])

    caught_error = False
    try:
        var _ = LinearInterpolator(x2, y2)
    except:
        caught_error = True
    assert_true(caught_error, "Should raise error for arrays with < 2 points")

    # Test non-increasing x array
    var x3 = nm.array[nm.f64](
        [Float64(1.0), 3.0, 2.0, 4.0], [4]
    )  # Not increasing
    var y3 = nm.array[nm.f64]([Float64(1.0), 9.0, 4.0, 16.0], [4])

    caught_error = False
    try:
        var _ = LinearInterpolator(x3, y3)
    except:
        caught_error = True
    assert_true(caught_error, "Should raise error for non-increasing x array")

    # Test duplicate values in x array
    var x4 = nm.array[nm.f64]([1.0, 2.0, 2.0, 3.0], [4])
    var y4 = nm.array[nm.f64]([1.0, 4.0, 4.0, 9.0], [4])

    caught_error = False
    try:
        var _ = LinearInterpolator(x4, y4)
    except:
        caught_error = True
    assert_true(caught_error, "Should raise error for duplicate x values")


def test_one_dimensional_interpolation_rejects_invalid_coordinates() raises:
    var x = nm.array[nm.f64]([0.0, 1.0, 2.0, 3.0], [2, 2])
    var y = nm.array[nm.f64]([0.0, 1.0, 2.0, 3.0], [4])
    var caught_error = False
    try:
        var _ = LinearInterpolator(x, y)
    except:
        caught_error = True
    assert_true(caught_error, "Should reject 2-D sample coordinates")

    var x_nan = y.copy()
    x_nan.store(1, val=nan[nm.f64]())
    caught_error = False
    try:
        var _ = LinearInterpolator(x_nan, y)
    except:
        caught_error = True
    assert_true(caught_error, "Should reject NaN sample coordinates")

    var x_inf = y.copy()
    var large = Float64(1e308)
    x_inf.store(3, val=large * large)
    caught_error = False
    try:
        var _ = LinearInterpolator(x_inf, y)
    except:
        caught_error = True
    assert_true(caught_error, "Should reject infinite sample coordinates")


def test_regular_grid_rejects_multidimensional_axis() raises:
    var axis = nm.array[nm.f64]([0.0, 1.0, 2.0, 3.0], [2, 2])
    var values = nm.array[nm.f64]([0.0, 1.0, 2.0, 3.0], [4])
    var points: List[nm.NDArray[nm.f64]] = [axis^]
    var caught_error = False
    try:
        var _ = RegularGridInterpolator[nm.f64](points, values)
    except:
        caught_error = True
    assert_true(caught_error, "Should reject a 2-D grid axis")


def test_regular_grid_rejects_nonfinite_singleton_axis() raises:
    var large = Float64(1e308)
    var invalid_coordinates: List[Float64] = [nan[nm.f64](), large * large]
    var values = nm.array[nm.f64]([0.0], [1])
    for coordinate in invalid_coordinates:
        var axis = values.copy()
        axis.store(0, val=coordinate)
        var points: List[nm.NDArray[nm.f64]] = [axis^]
        var caught_error = False
        try:
            var _ = RegularGridInterpolator[nm.f64](points, values)
        except:
            caught_error = True
        assert_true(caught_error, "Should reject a nonfinite singleton axis")


def test_bounds_handling() raises:
    """Test bounds error and fill value handling against SciPy."""
    var np: PythonObject
    var scipy_interpolate: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_interpolate = Python.import_module("scipy.interpolate")
    except:
        print("SciPy not available, skipping bounds handling test")
        return

    var x = nm.arange[nm.f64](1, 5, 1)
    var y = x * x

    var interp_strict = LinearInterpolator(x, y, bounds_error=True)

    var py_x = np.array(Python.list(1.0, 2.0, 3.0, 4.0))
    var py_y = np.array(Python.list(1.0, 4.0, 9.0, 16.0))
    var py_interp_strict = scipy_interpolate.interp1d(
        py_x, py_y, kind="linear", bounds_error=True
    )

    var test_point = 2.5
    var mojo_result = interp_strict(test_point)
    var scipy_result = Float64(py=py_interp_strict(test_point))
    assert_almost_equal(
        mojo_result,
        scipy_result,
        atol=1e-10,
        msg="Within bounds interpolation should match SciPy",
    )

    # Test bounds_error=True raises error for out of bounds
    var caught_error = False
    try:
        var _ = interp_strict(0.5)
    except:
        caught_error = True
    assert_true(caught_error, "Should raise error for point below range")

    caught_error = False
    try:
        var _ = interp_strict(5.0)
    except:
        caught_error = True
    assert_true(caught_error, "Should raise error for point above range")

    # Test fill_value handling
    var fill_val = Scalar[nm.f64](-999.0)
    var interp_fill = LinearInterpolator(
        x, y, bounds_error=False, fill_value=fill_val
    )

    var py_interp_fill = scipy_interpolate.interp1d(
        py_x, py_y, kind="linear", bounds_error=False, fill_value=-999.0
    )

    var result_below = interp_fill(0.5)
    var scipy_below = Float64(py=py_interp_fill(0.5))
    assert_almost_equal(
        result_below,
        scipy_below,
        atol=1e-10,
        msg="Fill value below range should match SciPy",
    )

    var result_above = interp_fill(5.0)
    var scipy_above = Float64(py=py_interp_fill(5.0))
    assert_almost_equal(
        result_above,
        scipy_above,
        atol=1e-10,
        msg="Fill value above range should match SciPy",
    )


def test_memory_access_consistency() raises:
    """Test that memory access is consistent and matches SciPy results."""

    var np: PythonObject
    var scipy_interpolate: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_interpolate = Python.import_module("scipy.interpolate")
    except:
        print("SciPy not available, skipping memory access consistency test")
        return

    var x = nm.linspace[nm.f64](0.0, 10.0, 11)
    var y = x * x

    var interp = LinearInterpolator(x, y)

    var py_x = np.linspace(0.0, 10.0, 11)
    var py_y = py_x**2
    var py_interp = scipy_interpolate.interp1d(py_x, py_y, kind="linear")

    # Test single value interpolation
    var single_point = 5.5
    var single_result = interp(single_point)
    var scipy_single = Float64(py=py_interp(PythonObject(single_point)))
    assert_almost_equal(
        single_result,
        scipy_single,
        atol=1e-10,
        msg="Single value interpolation should match SciPy",
    )

    # Test array interpolation with same point
    var xi_array = nm.array[nm.f64]([5.5], [1])
    var array_result = interp(xi_array)
    assert_almost_equal(
        array_result.item(0),
        scipy_single,
        atol=1e-10,
        msg="Array interpolation with single point should match SciPy",
    )

    # Test that single and array methods give same results for multiple points
    var test_points = nm.linspace[nm.f64](1.5, 8.5, 8)
    var array_results = interp(test_points)

    var py_test_points = np.linspace(1.5, 8.5, 8)
    var py_array_results = py_interp(py_test_points)

    for i in range(test_points.size):
        var single_res = interp(test_points.item(i))
        var array_res = array_results.item(i)
        var scipy_res = Float64(py=py_array_results[i])

        assert_almost_equal(
            single_res,
            array_res,
            atol=1e-15,
            msg="Single and array interpolation results should match exactly",
        )
        assert_almost_equal(
            array_res,
            scipy_res,
            atol=1e-10,
            msg="Array interpolation should match SciPy",
        )


def test_functional_interface() raises:
    """Test the functional interp interface against NumPy."""
    var np: PythonObject
    try:
        np = Python.import_module("numpy")
    except:
        print("NumPy not available, skipping functional interface test")
        return

    var x = nm.arange[nm.f64](0, 5, 1)
    var y = x * x
    var xi = nm.linspace[nm.f64](0.5, 3.5, 4)

    var yi_interp = interp[nm.f64, type="linear", fill_method="interpolate"](
        xi, x, y
    )

    var py_x = np.array(Python.list(0.0, 1.0, 2.0, 3.0, 4.0))
    var py_y = np.array(Python.list(0.0, 1.0, 4.0, 9.0, 16.0))
    var py_xi = np.array(Python.list(0.5, 1.5, 2.5, 3.5))
    var py_yi = np.interp(py_xi, py_x, py_y)

    for i in range(yi_interp.size):
        var mojo_val = yi_interp.item(i)
        var numpy_val = Float64(py=py_yi[i])
        assert_almost_equal(
            mojo_val,
            numpy_val,
            atol=1e-10,
            msg="Functional interface should match NumPy",
        )

    # Test extrapolation behavior
    var xi_extrap = nm.linspace[nm.f64](-0.5, 4.5, 6)
    var yi_extrap = interp[nm.f64, type="linear", fill_method="extrapolate"](
        xi_extrap, x, y
    )

    var slope_below = (1.0 - 0.0) / (1.0 - 0.0)
    var expected_below = 0.0 + slope_below * (-0.5 - 0.0)
    assert_almost_equal(
        yi_extrap.item(0),
        expected_below,
        atol=1e-10,
        msg="Extrapolation below range should use correct slope",
    )

    # Test invalid parameters
    var caught_error = False
    try:
        var _ = interp[nm.f64, type="invalid", fill_method="interpolate"](
            xi, x, y
        )
    except:
        caught_error = True
    assert_true(
        caught_error, "Should raise error for invalid interpolation type"
    )


def test_cubic_functional_interface() raises:
    """Test cubic functional interpolation against SciPy natural cubic spline.
    """
    var np: PythonObject
    var scipy_interpolate: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_interpolate = Python.import_module("scipy.interpolate")
    except:
        print("SciPy not available, skipping cubic interpolation test")
        return

    var x = nm.linspace[nm.f64](0.0, 10.0, 11)
    var y = nm.zeros[nm.f64](x.shape)
    for i in range(x.size):
        y.itemset(i, sin(x.item(i)))
    var xi = nm.linspace[nm.f64](0.5, 9.5, 18)

    var yi_cubic = interp[nm.f64, type="cubic", fill_method="interpolate"](
        xi, x, y
    )

    var py_x = np.linspace(0.0, 10.0, 11)
    var py_y = np.sin(py_x)
    var py_xi = np.linspace(0.5, 9.5, 18)
    var py_cs = scipy_interpolate.CubicSpline(py_x, py_y, bc_type="natural")
    var py_yi = py_cs(py_xi)

    for i in range(yi_cubic.size):
        assert_almost_equal(
            yi_cubic.item(i),
            Float64(py=py_yi[i]),
            atol=1e-6,
            msg="Cubic interpolation should match SciPy natural cubic spline",
        )


def test_akima_functional_interface() raises:
    """Test akima functional interpolation against SciPy Akima1DInterpolator."""
    var np: PythonObject
    var scipy_interpolate: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_interpolate = Python.import_module("scipy.interpolate")
    except:
        print("SciPy not available, skipping akima interpolation test")
        return

    var x = nm.linspace[nm.f64](0.0, 10.0, 11)
    var y = nm.zeros[nm.f64](x.shape)
    for i in range(x.size):
        y.itemset(i, sin(x.item(i)))
    var xi = nm.linspace[nm.f64](0.5, 9.5, 18)

    var yi_akima = interp[nm.f64, type="akima", fill_method="interpolate"](
        xi, x, y
    )

    var py_x = np.linspace(0.0, 10.0, 11)
    var py_y = np.sin(py_x)
    var py_xi = np.linspace(0.5, 9.5, 18)
    var py_akima = scipy_interpolate.Akima1DInterpolator(py_x, py_y)
    var py_yi = py_akima(py_xi)

    for i in range(yi_akima.size):
        assert_almost_equal(
            yi_akima.item(i),
            Float64(py=py_yi[i]),
            atol=2e-2,
            msg="Akima interpolation should be close to SciPy Akima",
        )


def test_edge_cases() raises:
    """Test edge cases against SciPy."""
    print("Testing edge cases...")

    var np = Python.import_module("numpy")
    var scipy_interpolate = Python.import_module("scipy.interpolate")

    # Test with exactly 2 points
    var x_min = nm.array[nm.f64]([1.0, 3.0], [2])
    var y_min = nm.array[nm.f64]([2.0, 6.0], [2])
    var interp_min = LinearInterpolator(x_min, y_min)

    var py_x_min = np.array(Python.list(1.0, 3.0))
    var py_y_min = np.array(Python.list(2.0, 6.0))
    var py_interp_min = scipy_interpolate.interp1d(
        py_x_min, py_y_min, kind="linear"
    )

    var test_point = 2.0
    var result_min = interp_min(test_point)
    var scipy_min = Float64(py=py_interp_min(PythonObject(test_point)))
    assert_almost_equal(
        result_min,
        scipy_min,
        atol=1e-10,
        msg="Two-point interpolation should match SciPy",
    )

    var x_exact = nm.arange[nm.f64](0, 4, 1)
    var y_exact = x_exact * 2
    var interp_exact = LinearInterpolator(x_exact, y_exact)

    var py_x_exact = np.array(Python.list(0.0, 1.0, 2.0, 3.0))
    var py_y_exact = np.array(Python.list(0.0, 2.0, 4.0, 6.0))
    var py_interp_exact = scipy_interpolate.interp1d(
        py_x_exact, py_y_exact, kind="linear"
    )

    for i in range(x_exact.size):
        var xi = x_exact.item(i)
        var result_exact = interp_exact(xi)
        var scipy_exact = Float64(py=py_interp_exact(PythonObject(xi)))
        assert_almost_equal(
            result_exact,
            scipy_exact,
            atol=1e-15,
            msg="Interpolation at exact data points should match SciPy exactly",
        )

    # Test with very small intervals
    var x_small = nm.array[nm.f64]([0.0, 1e-10, 2e-10], [3])
    var y_small = nm.array[nm.f64]([0.0, 1.0, 2.0], [3])
    var interp_small = LinearInterpolator(x_small, y_small)

    var py_x_small = np.array(Python.list(0.0, 1e-10, 2e-10))
    var py_y_small = np.array(Python.list(0.0, 1.0, 2.0))
    var py_interp_small = scipy_interpolate.interp1d(
        py_x_small, py_y_small, kind="linear"
    )

    var small_test_point = 1.5e-10
    var result_small = interp_small(small_test_point)
    var scipy_small = Float64(
        py=py_interp_small(PythonObject(small_test_point))
    )
    assert_almost_equal(
        result_small,
        scipy_small,
        atol=1e-10,
        msg="Small scale interpolation should match SciPy",
    )


def test_accuracy_against_known_functions() raises:
    """Test interpolation accuracy against SciPy for known mathematical functions.
    """
    var np = Python.import_module("numpy")
    var scipy_interpolate = Python.import_module("scipy.interpolate")

    # Test linear function (should be exact)
    var x_lin = nm.linspace[nm.f64](0.0, 10.0, 11)
    var y_lin = 2.0 * x_lin + 3.0  # y = 2x + 3
    var interp_lin = LinearInterpolator(x_lin, y_lin)

    var py_x_lin = np.linspace(0.0, 10.0, 11)
    var py_y_lin = 2.0 * py_x_lin + 3.0
    var py_interp_lin = scipy_interpolate.interp1d(
        py_x_lin, py_y_lin, kind="linear"
    )

    var xi_lin = nm.linspace[nm.f64](0.5, 9.5, 10)
    var yi_lin = interp_lin(xi_lin)

    var py_xi_lin = np.linspace(0.5, 9.5, 10)
    var py_yi_lin = py_interp_lin(py_xi_lin)

    for i in range(xi_lin.size):
        var mojo_val = yi_lin.item(i)
        var scipy_val = Float64(py=py_yi_lin[i])
        assert_almost_equal(
            mojo_val,
            scipy_val,
            atol=1e-15,
            msg="Linear function interpolation should match SciPy exactly",
        )

    # Test quadratic function with dense sampling
    var x_quad = nm.linspace[nm.f64](0.0, 4.0, 41)
    var y_quad = nm.zeros[nm.f64](x_quad.shape)
    for i in range(x_quad.size):
        y_quad.itemset(i, x_quad.item(i) * x_quad.item(i))

    var interp_quad = LinearInterpolator(x_quad, y_quad)

    var py_x_quad = np.linspace(0.0, 4.0, 41)
    var py_y_quad = py_x_quad**2
    var py_interp_quad = scipy_interpolate.interp1d(
        py_x_quad, py_y_quad, kind="linear"
    )

    var xi_quad = nm.linspace[nm.f64](0.5, 3.5, 10)
    var yi_quad = interp_quad(xi_quad)

    var py_xi_quad = np.linspace(0.5, 3.5, 10)
    var py_yi_quad = py_interp_quad(py_xi_quad)

    for i in range(xi_quad.size):
        var mojo_val = yi_quad.item(i)
        var scipy_val = Float64(py=py_yi_quad[i])
        assert_almost_equal(
            mojo_val,
            scipy_val,
            atol=1e-10,
            msg="Quadratic interpolation should match SciPy",
        )


def test_scipy_comprehensive_compatibility() raises:
    """Comprehensive SciPy compatibility test covering all major features."""
    var np = Python.import_module("numpy")
    var scipy_interpolate = Python.import_module("scipy.interpolate")

    # Test 1: Basic linear interpolation
    var x_data = nm.fromstring[nm.f64]("[0.0, 1.0, 2.0, 3.0, 4.0]")
    var y_data = nm.fromstring[nm.f64]("[0.0, 1.0, 4.0, 9.0, 16.0]")  # y = x^2
    var xi_test = nm.fromstring[nm.f64]("[0.5, 1.5, 2.5, 3.5]")

    var mojo_interp = LinearInterpolator(x_data, y_data)
    var mojo_result = mojo_interp(xi_test)

    var py_x = np.array(Python.list(0.0, 1.0, 2.0, 3.0, 4.0))
    var py_y = np.array(Python.list(0.0, 1.0, 4.0, 9.0, 16.0))
    var py_xi = np.array(Python.list(0.5, 1.5, 2.5, 3.5))
    var py_interp = scipy_interpolate.interp1d(py_x, py_y, kind="linear")
    var py_result = py_interp(py_xi)

    for i in range(xi_test.size):
        var mojo_val = mojo_result.item(i)
        var scipy_val = Float64(py=py_result[i])
        assert_almost_equal(
            mojo_val,
            scipy_val,
            atol=1e-10,
            msg="Basic interpolation should match SciPy for point " + String(i),
        )

    # Test 2: Fill value handling
    var xi_extrap = nm.fromstring[nm.f64]("[-1.0, 5.0]")
    var mojo_fill = LinearInterpolator(
        x_data, y_data, bounds_error=False, fill_value=-999.0
    )
    var mojo_fill_result = mojo_fill(xi_extrap)

    var py_xi_extrap = np.array(Python.list(-1.0, 5.0))
    var py_fill_interp = scipy_interpolate.interp1d(
        py_x, py_y, kind="linear", bounds_error=False, fill_value=-999.0
    )
    var py_fill_result = py_fill_interp(py_xi_extrap)

    for i in range(xi_extrap.size):
        var mojo_val = mojo_fill_result.item(i)
        var scipy_val = Float64(py=py_fill_result[i])
        assert_almost_equal(
            mojo_val,
            scipy_val,
            atol=1e-10,
            msg="Fill value handling should match SciPy",
        )

    # Test 3: Single point interpolation
    var single_point = 2.7
    var mojo_single = mojo_interp(single_point)
    var py_single = Float64(py=py_interp(single_point))
    assert_almost_equal(
        mojo_single,
        py_single,
        atol=1e-10,
        msg="Single point interpolation should match SciPy",
    )

    # Test 4: Functional interface vs NumPy interp
    var mojo_func_result = interp[
        nm.f64, type="linear", fill_method="interpolate"
    ](xi_test, x_data, y_data)
    var py_numpy_result = np.interp(py_xi, py_x, py_y)

    for i in range(xi_test.size):
        var mojo_val = mojo_func_result.item(i)
        var numpy_val = Float64(py=py_numpy_result[i])
        assert_almost_equal(
            mojo_val,
            numpy_val,
            atol=1e-10,
            msg="Functional interface should match NumPy interp",
        )


def test_fill_value_none_clamps_to_boundary() raises:
    """Clamp to boundary when bounds_error=False and fill_value=None."""
    var x = nm.array[nm.f64]([1.0, 2.0, 3.0], [3])
    var y = nm.array[nm.f64]([10.0, 20.0, 30.0], [3])
    var interp = LinearInterpolator(x, y, bounds_error=False)

    # Below range → clamp to y[0]
    assert_almost_equal(
        interp(Scalar[nm.f64](0.0)),
        10.0,
        atol=1e-15,
        msg="Below range with fill_value=None should return y[0]",
    )
    # Above range → clamp to y[-1]
    assert_almost_equal(
        interp(Scalar[nm.f64](5.0)),
        30.0,
        atol=1e-15,
        msg="Above range with fill_value=None should return y[-1]",
    )

    # Array overload
    var xi = nm.array[nm.f64]([0.0, 1.5, 5.0], [3])
    var yi = interp(xi)
    assert_almost_equal(yi.item(0), 10.0, atol=1e-15, msg="Array: below clamp")
    assert_almost_equal(yi.item(1), 15.0, atol=1e-15, msg="Array: in range")
    assert_almost_equal(yi.item(2), 30.0, atol=1e-15, msg="Array: above clamp")


def test_performance_comparison() raises:
    var np = Python.import_module("numpy")
    var scipy_interpolate = Python.import_module("scipy.interpolate")

    var n_large = 1000
    var x_large = nm.linspace[nm.f64](0.0, 1000.0, n_large)
    var y_large = nm.zeros[nm.f64](x_large.shape)

    for i in range(x_large.size):
        var xi = x_large.item(i)
        y_large.itemset(i, sin(xi / 100.0) + 0.1 * xi)

    var interp_large = LinearInterpolator(x_large, y_large)

    var py_x_large = np.linspace(0.0, 1000.0, n_large)
    var py_y_large = np.sin(py_x_large / 100.0) + 0.1 * py_x_large
    var py_interp_large = scipy_interpolate.interp1d(
        py_x_large, py_y_large, kind="linear"
    )

    var xi_many = nm.linspace[nm.f64](50.0, 950.0, 100)
    var yi_many = interp_large(xi_many)

    var py_xi_many = np.linspace(50.0, 950.0, 100)
    var py_yi_many = py_interp_large(py_xi_many)

    for i in range(yi_many.size):
        var mojo_val = yi_many.item(i)
        var scipy_val = Float64(py=py_yi_many[i])
        assert_almost_equal(
            mojo_val,
            scipy_val,
            atol=1e-10,
            msg="Large dataset interpolation should match SciPy",
        )


def test_cubic_spline_struct() raises:
    """Test CubicSpline callable struct against scipy.interpolate.CubicSpline.
    """
    var np: PythonObject
    var scipy_interpolate: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_interpolate = Python.import_module("scipy.interpolate")
    except:
        print("SciPy not available, skipping CubicSpline struct test")
        return

    var x = nm.linspace[nm.f64](0.0, 10.0, 11)
    var y = nm.zeros[nm.f64](x.shape)
    for i in range(x.size):
        y.itemset(i, sin(x.item(i)))

    var cs = CubicSpline(x, y)

    var py_x = np.linspace(0.0, 10.0, 11)
    var py_y = np.sin(py_x)
    var py_cs = scipy_interpolate.CubicSpline(py_x, py_y, bc_type="natural")

    # Test array call
    var xi = nm.linspace[nm.f64](0.5, 9.5, 18)
    var yi = cs(xi)
    var py_xi = np.linspace(0.5, 9.5, 18)
    var py_yi = py_cs(py_xi)

    for i in range(yi.size):
        assert_almost_equal(
            yi.item(i),
            Float64(py=py_yi[i]),
            atol=1e-6,
            msg="CubicSpline array call should match SciPy",
        )

    # Test scalar call
    var xi_s = Scalar[nm.f64](3.7)
    var yi_s = cs(xi_s)
    var py_yi_s = Float64(py=py_cs(3.7))
    assert_almost_equal(
        yi_s,
        py_yi_s,
        atol=1e-6,
        msg="CubicSpline scalar call should match SciPy",
    )

    # Test boundary clamping
    assert_almost_equal(
        cs(Scalar[nm.f64](0.0)),
        sin(0.0),
        atol=1e-12,
        msg="CubicSpline at left boundary",
    )
    assert_almost_equal(
        cs(Scalar[nm.f64](10.0)),
        sin(10.0),
        atol=1e-12,
        msg="CubicSpline at right boundary",
    )


def test_akima1d_interpolator_struct() raises:
    """Test Akima1DInterpolator callable struct against scipy.interpolate.Akima1DInterpolator.
    """
    var np: PythonObject
    var scipy_interpolate: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_interpolate = Python.import_module("scipy.interpolate")
    except:
        print("SciPy not available, skipping Akima1DInterpolator struct test")
        return

    var x = nm.linspace[nm.f64](0.0, 10.0, 11)
    var y = nm.zeros[nm.f64](x.shape)
    for i in range(x.size):
        y.itemset(i, sin(x.item(i)))

    var ak = Akima1DInterpolator(x, y)

    var py_x = np.linspace(0.0, 10.0, 11)
    var py_y = np.sin(py_x)
    var py_ak = scipy_interpolate.Akima1DInterpolator(py_x, py_y)

    # Test array call
    var xi = nm.linspace[nm.f64](0.5, 9.5, 18)
    var yi = ak(xi)
    var py_xi = np.linspace(0.5, 9.5, 18)
    var py_yi = py_ak(py_xi)

    for i in range(yi.size):
        assert_almost_equal(
            yi.item(i),
            Float64(py=py_yi[i]),
            atol=2e-2,
            msg="Akima1DInterpolator array call should be close to SciPy",
        )

    # Test scalar call
    var xi_s = Scalar[nm.f64](3.7)
    var yi_s = ak(xi_s)
    var py_yi_s = Float64(py=py_ak(3.7))
    assert_almost_equal(
        yi_s,
        py_yi_s,
        atol=2e-2,
        msg="Akima1DInterpolator scalar call should be close to SciPy",
    )

    # Test boundary clamping
    assert_almost_equal(
        ak(Scalar[nm.f64](0.0)),
        sin(0.0),
        atol=1e-12,
        msg="Akima1DInterpolator at left boundary",
    )
    assert_almost_equal(
        ak(Scalar[nm.f64](10.0)),
        sin(10.0),
        atol=1e-12,
        msg="Akima1DInterpolator at right boundary",
    )


def test_cubic_spline_at_knots() raises:
    """CubicSpline must reproduce exact data values at the knot points."""
    var x = nm.array[nm.f64]([0.0, 1.0, 2.0, 3.0], [4])
    var y = nm.array[nm.f64]([0.0, 1.0, 4.0, 9.0], [4])
    var cs = CubicSpline(x, y)

    for i in range(x.size):
        assert_almost_equal(
            cs(x.item(i)),
            y.item(i),
            atol=1e-12,
            msg="CubicSpline must interpolate exactly at knots",
        )


def test_cubic_spline_n2() raises:
    """CubicSpline degenerates to linear interpolation for n=2 points."""
    var x = nm.array[nm.f64]([0.0, 1.0], [2])
    var y = nm.array[nm.f64]([0.0, 1.0], [2])
    var cs = CubicSpline(x, y)
    assert_almost_equal(
        cs(Scalar[nm.f64](0.5)),
        0.5,
        atol=1e-12,
        msg="CubicSpline n=2 should be linear",
    )


def test_akima_monotone_linear() raises:
    """Akima on perfectly linear data should reproduce the line exactly."""
    var np: PythonObject
    var scipy_interpolate: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_interpolate = Python.import_module("scipy.interpolate")
    except:
        print("SciPy not available, skipping akima monotone linear test")
        return

    var x = nm.array[nm.f64]([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [6])
    var y = nm.array[nm.f64]([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [6])
    var ak = Akima1DInterpolator(x, y)

    var py_x = np.array(Python.list(0.0, 1.0, 2.0, 3.0, 4.0, 5.0))
    var py_y = np.array(Python.list(0.0, 1.0, 2.0, 3.0, 4.0, 5.0))
    var py_ak = scipy_interpolate.Akima1DInterpolator(py_x, py_y)

    var xi = nm.linspace[nm.f64](0.1, 4.9, 10)
    var yi = ak(xi)
    var py_xi = np.linspace(0.1, 4.9, 10)
    var py_yi = py_ak(py_xi)

    for i in range(yi.size):
        assert_almost_equal(
            yi.item(i),
            Float64(py=py_yi[i]),
            atol=1e-10,
            msg="Akima on linear data should match SciPy",
        )


def test_akima_outlier_isolation() raises:
    """Akima should localise the effect of an outlier spike."""
    var np: PythonObject
    var scipy_interpolate: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_interpolate = Python.import_module("scipy.interpolate")
    except:
        print("SciPy not available, skipping akima outlier isolation test")
        return

    var x = nm.array[nm.f64]([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], [6])
    var y = nm.array[nm.f64]([0.0, 1.0, 2.0, 100.0, 4.0, 5.0], [6])
    var ak = Akima1DInterpolator(x, y)

    var py_x = np.array(Python.list(0.0, 1.0, 2.0, 3.0, 4.0, 5.0))
    var py_y = np.array(Python.list(0.0, 1.0, 2.0, 100.0, 4.0, 5.0))
    var py_ak = scipy_interpolate.Akima1DInterpolator(py_x, py_y)

    # Point far from outlier should be unaffected (near x=1.5)
    var xi_far = nm.array[nm.f64]([1.5], [1])
    var yi_far = ak(xi_far)
    var py_yi_far = Float64(py=py_ak(np.array(Python.list(1.5)))[0])
    assert_almost_equal(
        yi_far.item(0),
        py_yi_far,
        atol=1e-10,
        msg="Akima: region far from outlier should match SciPy",
    )

    # Point near the outlier (x=2.5) — just match SciPy's value
    var xi_near = nm.array[nm.f64]([2.5], [1])
    var yi_near = ak(xi_near)
    var py_yi_near = Float64(py=py_ak(np.array(Python.list(2.5)))[0])
    assert_almost_equal(
        yi_near.item(0),
        py_yi_near,
        atol=1.0,
        msg="Akima: near-outlier region should be within 1.0 of SciPy",
    )


def test_akima_no_overshoot_step() raises:
    """Akima on step-like data should not produce values outside [0, 1]."""
    var x = nm.array[nm.f64]([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [9])
    var y = nm.array[nm.f64]([0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], [9])
    var ak = Akima1DInterpolator(x, y)

    var xi = nm.linspace[nm.f64](0.0, 8.0, 17)
    var yi = ak(xi)

    for i in range(yi.size):
        var v = yi.item(i)
        assert_true(
            v >= -0.05 and v <= 1.05,
            "Akima step data: value " + String(v) + " overshoots [0,1]",
        )


def test_akima_n4_fallback() raises:
    """Akima with n=4 falls back gracefully (cubic spline path)."""
    var np: PythonObject
    var scipy_interpolate: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_interpolate = Python.import_module("scipy.interpolate")
    except:
        print("SciPy not available, skipping akima n=4 fallback test")
        return

    var x = nm.array[nm.f64]([0.0, 1.0, 2.0, 3.0], [4])
    var y = nm.array[nm.f64]([0.0, 1.0, 4.0, 9.0], [4])
    var ak = Akima1DInterpolator(x, y)

    var py_x = np.array(Python.list(0.0, 1.0, 2.0, 3.0))
    var py_y = np.array(Python.list(0.0, 1.0, 4.0, 9.0))
    var py_ak = scipy_interpolate.Akima1DInterpolator(py_x, py_y)

    var xi = nm.array[nm.f64]([0.5, 1.5, 2.5], [3])
    var yi = ak(xi)
    var py_xi = np.array(Python.list(0.5, 1.5, 2.5))
    var py_yi = py_ak(py_xi)

    for i in range(yi.size):
        assert_almost_equal(
            yi.item(i),
            Float64(py=py_yi[i]),
            atol=5e-2,
            msg="Akima n=4 fallback should be close to SciPy",
        )


def test_akima_sparse_knots() raises:
    """Akima with sparse knots: values should be reasonable (not wildly wrong).
    """
    var np: PythonObject
    var scipy_interpolate: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_interpolate = Python.import_module("scipy.interpolate")
    except:
        print("SciPy not available, skipping akima sparse knots test")
        return

    var x = nm.array[nm.f64]([0.0, 5.0, 10.0, 15.0, 20.0], [5])
    var y = nm.zeros[nm.f64](x.shape)
    for i in range(x.size):
        y.itemset(i, sin(x.item(i)))

    var ak = Akima1DInterpolator(x, y)

    var py_x = np.array(Python.list(0.0, 5.0, 10.0, 15.0, 20.0))
    var py_y = np.sin(py_x)
    var py_ak = scipy_interpolate.Akima1DInterpolator(py_x, py_y)

    var xi = nm.array[nm.f64]([2.5, 7.5, 12.5, 17.5], [4])
    var yi = ak(xi)
    var py_xi = np.array(Python.list(2.5, 7.5, 12.5, 17.5))
    var py_yi = py_ak(py_xi)

    for i in range(yi.size):
        assert_almost_equal(
            yi.item(i),
            Float64(py=py_yi[i]),
            atol=2e-2,
            msg="Akima sparse knots should match SciPy",
        )


def test_pchip_interpolator_struct() raises:
    """Test PchipInterpolator callable struct against scipy.interpolate.PchipInterpolator.
    """
    var np: PythonObject
    var scipy_interpolate: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_interpolate = Python.import_module("scipy.interpolate")
    except:
        print("SciPy not available, skipping PchipInterpolator struct test")
        return

    var x = nm.linspace[nm.f64](0.0, 10.0, 11)
    var y = nm.zeros[nm.f64](x.shape)
    for i in range(x.size):
        y.itemset(i, sin(x.item(i)))

    var pc = PchipInterpolator(x, y)

    var py_x = np.linspace(0.0, 10.0, 11)
    var py_y = np.sin(py_x)
    var py_pc = scipy_interpolate.PchipInterpolator(py_x, py_y)

    # Test array call
    var xi = nm.linspace[nm.f64](0.5, 9.5, 18)
    var yi = pc(xi)
    var py_xi = np.linspace(0.5, 9.5, 18)
    var py_yi = py_pc(py_xi)

    for i in range(yi.size):
        assert_almost_equal(
            yi.item(i),
            Float64(py=py_yi[i]),
            atol=2e-2,
            msg="PchipInterpolator array call should be close to SciPy",
        )

    # Test scalar call
    var xi_s = Scalar[nm.f64](3.7)
    var yi_s = pc(xi_s)
    var py_yi_s = Float64(py=py_pc(3.7))
    assert_almost_equal(
        yi_s,
        py_yi_s,
        atol=2e-2,
        msg="PchipInterpolator scalar call should be close to SciPy",
    )

    # Test boundary clamping
    assert_almost_equal(
        pc(Scalar[nm.f64](0.0)),
        sin(0.0),
        atol=1e-12,
        msg="PchipInterpolator at left boundary",
    )
    assert_almost_equal(
        pc(Scalar[nm.f64](10.0)),
        sin(10.0),
        atol=1e-12,
        msg="PchipInterpolator at right boundary",
    )


def test_pchip_functional_interface() raises:
    """Test pchip_interpolate functional interface against SciPy."""
    var np: PythonObject
    var scipy_interpolate: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_interpolate = Python.import_module("scipy.interpolate")
    except:
        print("SciPy not available, skipping pchip functional interface test")
        return

    var x = nm.linspace[nm.f64](0.0, 10.0, 11)
    var y = nm.zeros[nm.f64](x.shape)
    for i in range(x.size):
        y.itemset(i, sin(x.item(i)))

    var xi = nm.linspace[nm.f64](0.5, 9.5, 18)
    var yi = pchip_interpolate(x, y, xi)
    var yi_via_interp = interp[nm.f64, type="pchip"](xi, x, y)

    var py_x = np.linspace(0.0, 10.0, 11)
    var py_y = np.sin(py_x)
    var py_xi = np.linspace(0.5, 9.5, 18)
    var py_yi = scipy_interpolate.pchip_interpolate(py_x, py_y, py_xi)

    for i in range(yi.size):
        assert_almost_equal(
            yi.item(i),
            Float64(py=py_yi[i]),
            atol=2e-2,
            msg="pchip_interpolate should be close to SciPy",
        )
        assert_almost_equal(
            yi_via_interp.item(i),
            yi.item(i),
            atol=1e-12,
            msg="interp[type='pchip'] should match pchip_interpolate exactly",
        )


def test_pchip_monotone_data_stays_monotone() raises:
    """PCHIP's defining property: monotonic data stays monotonic between
    knots, unlike a cubic spline, which can overshoot and introduce a
    local extremum that isn't in the data."""
    var x = nm.array[nm.f64]([0.0, 1.0, 2.0, 3.0, 4.0], [5])
    var y = nm.array[nm.f64]([0.0, 0.0, 0.0, 10.0, 10.0], [5])
    var pc = PchipInterpolator(x, y)

    var xi = nm.linspace[nm.f64](0.0, 4.0, 81)
    var yi = pc(xi)

    var prev = yi.item(0)
    for i in range(1, yi.size):
        var cur = yi.item(i)
        assert_true(
            cur >= prev - 1e-10,
            "PCHIP interpolant decreased between knots of non-decreasing"
            " data at index "
            + String(i)
            + ": "
            + String(cur)
            + " < "
            + String(prev),
        )
        prev = cur


def test_pchip_linear_data_reproduces_line() raises:
    """PCHIP on perfectly linear data should reproduce the line exactly."""
    var x = nm.array[nm.f64]([0.0, 1.0, 2.0, 3.0, 4.0], [5])
    var y = nm.array[nm.f64]([1.0, 3.0, 5.0, 7.0, 9.0], [5])  # y = 2x + 1
    var pc = PchipInterpolator(x, y)

    var xi = nm.linspace[nm.f64](0.0, 4.0, 17)
    var yi = pc(xi)
    for i in range(yi.size):
        var expected = 2.0 * xi.item(i) + 1.0
        assert_almost_equal(
            yi.item(i),
            expected,
            atol=1e-10,
            msg="PCHIP on linear data should reproduce the line exactly",
        )


def test_pchip_n2_linear() raises:
    """PchipInterpolator with exactly 2 points is just the connecting line."""
    var x = nm.array[nm.f64]([0.0, 2.0], [2])
    var y = nm.array[nm.f64]([1.0, 5.0], [2])
    var pc = PchipInterpolator(x, y)

    assert_almost_equal(pc(Scalar[nm.f64](1.0)), 3.0, atol=1e-10)
    assert_almost_equal(pc(Scalar[nm.f64](0.5)), 2.0, atol=1e-10)


def test_regular_grid_interpolator_2d_linear() raises:
    """Bilinear interpolation on a 2-D grid: values[i, j] = x[i] + 2*y[j]."""
    var x = nm.fromstring[nm.f64]("[0.0, 1.0, 2.0]")
    var y = nm.fromstring[nm.f64]("[0.0, 1.0, 2.0, 3.0]")
    var values = nm.zeros[nm.f64](nm.Shape(3, 4))
    for i in range(3):
        for j in range(4):
            values.store(i, j, val=x.item(i) + 2.0 * y.item(j))

    var points: List[nm.NDArray[nm.f64]] = [x^, y^]
    var rgi = RegularGridInterpolator[nm.f64](points, values)

    var pt: List[Scalar[nm.f64]] = [Scalar[nm.f64](0.5), Scalar[nm.f64](1.5)]
    var result = rgi(pt)
    assert_almost_equal(
        result,
        0.5 + 2.0 * 1.5,
        atol=1e-10,
        msg="Bilinear interpolation on an affine function should be exact",
    )


def test_regular_grid_interpolator_matches_scipy() raises:
    """2-D RegularGridInterpolator (linear) vs. SciPy on a non-affine function.
    """
    var np: PythonObject
    var scipy_interpolate: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_interpolate = Python.import_module("scipy.interpolate")
    except:
        print("SciPy not available, skipping RegularGridInterpolator test")
        return

    var x = nm.fromstring[nm.f64]("[0.0, 1.0, 2.0, 3.0]")
    var y = nm.fromstring[nm.f64]("[0.0, 1.0, 2.0]")
    var values = nm.zeros[nm.f64](nm.Shape(4, 3))
    for i in range(4):
        for j in range(3):
            values.store(
                i, j, val=x.item(i) * x.item(i) + y.item(j) * y.item(j)
            )

    var points: List[nm.NDArray[nm.f64]] = [x^, y^]
    var rgi = RegularGridInterpolator[nm.f64](points, values)

    var xi = nm.fromstring[nm.f64]("[[0.5, 0.5], [2.5, 1.5], [1.2, 0.3]]")
    var result = rgi(xi)

    var py_x = np.array(Python.list(0.0, 1.0, 2.0, 3.0))
    var py_y = np.array(Python.list(0.0, 1.0, 2.0))
    var py_values = np.add.outer(py_x**2, py_y**2)
    var py_rgi = scipy_interpolate.RegularGridInterpolator(
        Python.tuple(py_x, py_y), py_values, method="linear"
    )
    var py_xi = np.array(
        Python.list(
            Python.list(0.5, 0.5),
            Python.list(2.5, 1.5),
            Python.list(1.2, 0.3),
        )
    )
    var py_result = py_rgi(py_xi)

    for i in range(result.size):
        assert_almost_equal(
            result.item(i),
            Float64(py=py_result[i]),
            atol=1e-10,
            msg="RegularGridInterpolator should match SciPy for point "
            + String(i),
        )


def test_regular_grid_interpolator_nearest() raises:
    """Method="nearest" should snap to the closer grid point along each axis."""
    var x = nm.fromstring[nm.f64]("[0.0, 1.0, 2.0]")
    var y = nm.fromstring[nm.f64]("[0.0, 1.0]")
    var values = nm.zeros[nm.f64](nm.Shape(3, 2))
    for i in range(3):
        for j in range(2):
            values.store(i, j, val=Float64(10 * i + j))

    var points: List[nm.NDArray[nm.f64]] = [x^, y^]
    var rgi = RegularGridInterpolator[nm.f64](points, values, method="nearest")

    var pt: List[Scalar[nm.f64]] = [Scalar[nm.f64](0.9), Scalar[nm.f64](0.4)]
    var result = rgi(pt)
    assert_almost_equal(
        result, 10.0, atol=1e-10, msg="Nearest should snap to (1, 0) = 10"
    )


def test_interp1d_nan_queries() raises:
    var x = nm.fromstring[nm.f64]("[0.0, 1.0]")
    var y = nm.fromstring[nm.f64]("[1.0, 3.0]")
    var linear = interp1d(x, y)
    assert_true(isnan(linear(nan[nm.f64]())))
    var xi = nm.fromstring[nm.f64]("[0.5, 0.0]")
    xi.store(1, val=nan[nm.f64]())
    var filled = interp1d(x, y, bounds_error=False, fill_value=-1.0)
    var result = filled(xi)
    assert_almost_equal(result.item(0), 2.0)
    assert_true(isnan(result.item(1)))


def test_regular_grid_nan_queries() raises:
    """NaN overrides fill and extrapolation, including on singleton axes."""
    var x = nm.fromstring[nm.f64]("[1.0]")
    var y = nm.fromstring[nm.f64]("[0.0, 2.0]")
    var values = nm.fromstring[nm.f64]("[[2.0, 4.0]]")
    var points: List[nm.NDArray[nm.f64]] = [x^, y^]
    var xi = nm.fromstring[nm.f64]("[[1, 0], [1, 0], [1, 2], [5, 0], [1, 4]]")
    xi.store(1, 1, val=nan[nm.f64]())
    xi.store(2, 0, val=nan[nm.f64]())
    xi.store(3, 1, val=nan[nm.f64]())
    var methods: List[String] = ["linear", "nearest"]
    for method in methods:
        var strict = RegularGridInterpolator[nm.f64](points, values, method)
        var pt: List[Float64] = [Float64(1.0), nan[nm.f64]()]
        with assert_raises():
            _ = strict(pt)
        with assert_raises():
            _ = strict(xi)

        var filled = interpn[nm.f64](
            points, values, xi, method, bounds_error=False, fill_value=-1.0
        )
        var extrapolated = interpn[nm.f64](
            points, values, xi, method, bounds_error=False, fill_value=None
        )
        assert_almost_equal(filled.item(0), 2.0)
        for i in range(1, 4):
            assert_true(isnan(filled.item(i)))
            assert_true(isnan(extrapolated.item(i)))
        assert_almost_equal(filled.item(4), -1.0)
        assert_almost_equal(
            extrapolated.item(4), 6.0 if method == "linear" else 4.0
        )


def test_regular_grid_interpolator_bounds_error() raises:
    """Bounds_error=True should raise for an out-of-domain query point."""
    var x = nm.fromstring[nm.f64]("[0.0, 1.0, 2.0]")
    var y = nm.fromstring[nm.f64]("[0.0, 1.0]")
    var values = nm.zeros[nm.f64](nm.Shape(3, 2))

    var points: List[nm.NDArray[nm.f64]] = [x^, y^]
    var rgi = RegularGridInterpolator[nm.f64](points, values)

    var raised = False
    try:
        var pt: List[Scalar[nm.f64]] = [
            Scalar[nm.f64](5.0),
            Scalar[nm.f64](0.5),
        ]
        _ = rgi(pt)
    except:
        raised = True
    assert_true(raised, msg="Out-of-domain point should raise")


def test_regular_grid_interpolator_fill_value() raises:
    """Bounds_error=False with fill_value set returns fill_value out of domain.
    """
    var x = nm.fromstring[nm.f64]("[0.0, 1.0, 2.0]")
    var y = nm.fromstring[nm.f64]("[0.0, 1.0]")
    var values = nm.zeros[nm.f64](nm.Shape(3, 2))

    var points: List[nm.NDArray[nm.f64]] = [x^, y^]
    var rgi = RegularGridInterpolator[nm.f64](
        points, values, bounds_error=False, fill_value=-999.0
    )

    var pt: List[Scalar[nm.f64]] = [Scalar[nm.f64](5.0), Scalar[nm.f64](0.5)]
    var result = rgi(pt)
    assert_almost_equal(
        result,
        -999.0,
        atol=1e-10,
        msg="Out-of-domain point should return fill_value",
    )


def test_regular_grid_interpolator_extrapolation_matches_scipy() raises:
    """`fill_value=None` extrapolates through the boundary interval."""
    var np: PythonObject
    var scipy_interpolate: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_interpolate = Python.import_module("scipy.interpolate")
    except:
        print("SciPy not available, skipping RGI extrapolation test")
        return

    var x = nm.fromstring[nm.f64]("[0.0, 1.0, 2.0]")
    var y = nm.fromstring[nm.f64]("[0.0, 1.0]")
    var values = nm.zeros[nm.f64](nm.Shape(3, 2))
    for i in range(3):
        for j in range(2):
            values.store(i, j, val=x.item(i) + y.item(j))

    var points: List[nm.NDArray[nm.f64]] = [x^, y^]
    var rgi = RegularGridInterpolator[nm.f64](
        points, values, bounds_error=False, fill_value=None
    )

    var pt: List[Scalar[nm.f64]] = [Scalar[nm.f64](5.0), Scalar[nm.f64](0.5)]
    var result = rgi(pt)

    var py_x = np.array(Python.list(0.0, 1.0, 2.0))
    var py_y = np.array(Python.list(0.0, 1.0))
    var py_values = np.add.outer(py_x, py_y)
    var py_rgi = scipy_interpolate.RegularGridInterpolator(
        Python.tuple(py_x, py_y),
        py_values,
        bounds_error=False,
        fill_value=None,
    )
    var py_result = Float64(py=py_rgi(Python.list(5.0, 0.5))[0])

    assert_almost_equal(
        result,
        py_result,
        atol=1e-10,
        msg="RegularGridInterpolator extrapolation should match SciPy",
    )


def test_regular_grid_interpolator_default_fill_is_nan() raises:
    """The default out-of-bounds fill matches SciPy's NaN default."""
    var x = nm.fromstring[nm.f64]("[0.0, 1.0]")
    var values = nm.fromstring[nm.f64]("[0.0, 1.0]")
    var points: List[nm.NDArray[nm.f64]] = [x^]
    var rgi = RegularGridInterpolator[nm.f64](
        points, values, bounds_error=False
    )

    var result = rgi([Scalar[nm.f64](2.0)])
    assert_true(isnan(result), msg="Default out-of-bounds fill should be NaN")


def test_regular_grid_interpolator_descending_matches_scipy() raises:
    """Strictly descending grid axes are accepted and match SciPy."""
    var np: PythonObject
    var scipy_interpolate: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_interpolate = Python.import_module("scipy.interpolate")
    except:
        print("SciPy not available, skipping descending-grid test")
        return

    var x = nm.fromstring[nm.f64]("[3.0, 2.0, 0.0]")
    var y = nm.fromstring[nm.f64]("[2.0, 1.0, -1.0]")
    var values = nm.NDArray[nm.f64](nm.Shape(3, 3), order="F")
    for i in range(3):
        for j in range(3):
            values.store(i, j, val=x.item(i) * x.item(i) + 2.0 * y.item(j))

    var points: List[nm.NDArray[nm.f64]] = [x^, y^]
    var rgi = RegularGridInterpolator[nm.f64](points, values)
    var xi = nm.fromstring[nm.f64]("[[2.5, 1.5], [1.0, 0.0]]")
    var result = rgi(xi)

    var py_x = np.array(Python.list(3.0, 2.0, 0.0))
    var py_y = np.array(Python.list(2.0, 1.0, -1.0))
    var py_values = np.add.outer(py_x**2, 2.0 * py_y)
    var py_rgi = scipy_interpolate.RegularGridInterpolator(
        Python.tuple(py_x, py_y), py_values
    )
    var py_xi = np.array(
        Python.list(Python.list(2.5, 1.5), Python.list(1.0, 0.0))
    )
    var py_result = py_rgi(py_xi)

    for i in range(result.size):
        assert_almost_equal(
            result.item(i),
            Float64(py=py_result[i]),
            atol=1e-10,
            msg="Descending-grid interpolation should match SciPy",
        )


def test_regular_grid_interpolator_singleton_axis_matches_scipy() raises:
    """Singleton axes remain constant during interpolation and extrapolation."""
    var np: PythonObject
    var scipy_interpolate: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_interpolate = Python.import_module("scipy.interpolate")
    except:
        print("SciPy not available, skipping singleton-axis test")
        return

    var x = nm.fromstring[nm.f64]("[1.0]")
    var y = nm.fromstring[nm.f64]("[0.0, 2.0]")
    var values = nm.fromstring[nm.f64]("[[10.0, 14.0]]")
    var points: List[nm.NDArray[nm.f64]] = [x^, y^]
    var rgi = RegularGridInterpolator[nm.f64](
        points, values, bounds_error=False, fill_value=None
    )
    var xi = nm.fromstring[nm.f64]("[[-5.0, 1.0], [5.0, 3.0]]")
    var result = rgi(xi)

    var py_x = np.array(Python.list(1.0))
    var py_y = np.array(Python.list(0.0, 2.0))
    var py_values = np.array(Python.list(Python.list(10.0, 14.0)))
    var py_rgi = scipy_interpolate.RegularGridInterpolator(
        Python.tuple(py_x, py_y),
        py_values,
        bounds_error=False,
        fill_value=None,
    )
    var py_xi = np.array(
        Python.list(Python.list(-5.0, 1.0), Python.list(5.0, 3.0))
    )
    var py_result = py_rgi(py_xi)

    for i in range(result.size):
        assert_almost_equal(
            result.item(i),
            Float64(py=py_result[i]),
            atol=1e-10,
            msg="Singleton-axis interpolation should match SciPy",
        )


def test_interpn_functional_interface() raises:
    """`interpn` should match constructing and calling RegularGridInterpolator.
    """
    var x = nm.fromstring[nm.f64]("[0.0, 1.0, 2.0]")
    var y = nm.fromstring[nm.f64]("[0.0, 1.0, 2.0]")
    var values = nm.zeros[nm.f64](nm.Shape(3, 3))
    for i in range(3):
        for j in range(3):
            values.store(i, j, val=x.item(i) * y.item(j))

    var points: List[nm.NDArray[nm.f64]] = [x^, y^]
    var xi = nm.fromstring[nm.f64]("[[0.5, 0.5], [1.5, 1.5]]")
    var result = interpn[nm.f64](points, values, xi)

    assert_almost_equal(result.item(0), 0.25, atol=1e-10, msg="interpn point 0")
    assert_almost_equal(result.item(1), 2.25, atol=1e-10, msg="interpn point 1")


def test_regular_grid_interpolator_query_shapes_match_scipy() raises:
    """Query arrays shaped `(ndim,)` and `(..., ndim)` match SciPy."""
    var np: PythonObject
    var scipy_interpolate: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_interpolate = Python.import_module("scipy.interpolate")
    except:
        print("SciPy not available, skipping RGI query-shape test")
        return

    var x = nm.fromstring[nm.f64]("[0.0, 1.0, 2.0]")
    var y = nm.fromstring[nm.f64]("[0.0, 1.0]")
    var values = nm.zeros[nm.f64](nm.Shape(3, 2))
    for i in range(3):
        for j in range(2):
            values.store(i, j, val=x.item(i) + 2.0 * y.item(j))

    var points: List[nm.NDArray[nm.f64]] = [x^, y^]
    var rgi = RegularGridInterpolator[nm.f64](points, values)

    var single_xi = nm.fromstring[nm.f64]("[0.5, 0.25]")
    var single_result = rgi(single_xi)
    var batch_xi = nm.fromstring[nm.f64](
        "[[[0.5, 0.25], [1.5, 0.75]], [[0.25, 0.5], [1.75, 0.5]]]"
    )
    var batch_result = rgi(batch_xi)

    var py_x = np.array(Python.list(0.0, 1.0, 2.0))
    var py_y = np.array(Python.list(0.0, 1.0))
    var py_values = np.add.outer(py_x, 2.0 * py_y)
    var py_rgi = scipy_interpolate.RegularGridInterpolator(
        Python.tuple(py_x, py_y), py_values
    )
    var py_single_xi = np.array(Python.list(0.5, 0.25))
    var py_batch_xi = np.array(
        Python.list(
            Python.list(Python.list(0.5, 0.25), Python.list(1.5, 0.75)),
            Python.list(Python.list(0.25, 0.5), Python.list(1.75, 0.5)),
        )
    )
    var py_single_result = py_rgi(py_single_xi)
    var py_batch_result = py_rgi(py_batch_xi)

    assert_true(
        single_result.shape == nm.Shape(1),
        msg="A single query should produce shape (1,)",
    )
    assert_almost_equal(
        single_result.item(0),
        Float64(py=py_single_result[0]),
        atol=1e-10,
        msg="Single-query result should match SciPy",
    )
    assert_true(
        batch_result.shape == nm.Shape(2, 2),
        msg="Leading query dimensions should be preserved",
    )
    for i in range(batch_result.size):
        assert_almost_equal(
            batch_result.item(i),
            Float64(py=py_batch_result.reshape(-1)[i]),
            atol=1e-10,
            msg="Higher-rank query result should match SciPy",
        )


def test_regular_grid_interpolator_3d() raises:
    """3-D RegularGridInterpolator sanity check on an affine function."""
    var x = nm.fromstring[nm.f64]("[0.0, 1.0]")
    var y = nm.fromstring[nm.f64]("[0.0, 1.0]")
    var z = nm.fromstring[nm.f64]("[0.0, 1.0]")
    var values = nm.zeros[nm.f64](nm.Shape(2, 2, 2))
    for i in range(2):
        for j in range(2):
            for k in range(2):
                values.store(
                    i,
                    j,
                    k,
                    val=x.item(i) + 2.0 * y.item(j) + 4.0 * z.item(k),
                )

    var points: List[nm.NDArray[nm.f64]] = [x^, y^, z^]
    var rgi = RegularGridInterpolator[nm.f64](points, values)

    var pt: List[Scalar[nm.f64]] = [
        Scalar[nm.f64](0.5),
        Scalar[nm.f64](0.25),
        Scalar[nm.f64](0.75),
    ]
    var result = rgi(pt)
    assert_almost_equal(
        result,
        0.5 + 2.0 * 0.25 + 4.0 * 0.75,
        atol=1e-10,
        msg="3-D trilinear interpolation on an affine function should be exact",
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
