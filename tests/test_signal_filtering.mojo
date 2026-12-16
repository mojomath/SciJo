"""
Tests for lfilter and filtfilt.
"""

from std.python import Python, PythonObject
from std.testing import (
    assert_almost_equal,
    assert_true,
    TestSuite,
)

import numojo as nm

import scijo as sj
from scijo.signal import butter, filtfilt, lfilter


def _assert_array_almost_equal(
    a: nm.NDArray[sj.f64], b: nm.NDArray[sj.f64], atol: Float64 = 1e-8
) raises:
    assert_true(a.size == b.size, msg="length mismatch")
    for i in range(a.size):
        assert_almost_equal(a.item(i), b.item(i), atol=atol)


def test_lfilter_fir_moving_average() raises:
    var b = nm.fromstring[sj.f64]("[0.5, 0.5]")
    var a = nm.fromstring[sj.f64]("[1.0]")
    var x = nm.fromstring[sj.f64]("[1.0, 2.0, 3.0, 4.0, 5.0]")
    var expected = nm.fromstring[sj.f64]("[0.5, 1.5, 2.5, 3.5, 4.5]")
    var y = lfilter(b, a, x)
    _assert_array_almost_equal(y, expected)


def test_lfilter_iir_exponential_decay() raises:
    var b = nm.fromstring[sj.f64]("[1.0]")
    var a = nm.fromstring[sj.f64]("[1.0, -0.5]")
    var x = nm.fromstring[sj.f64]("[1.0, 0.0, 0.0, 0.0, 0.0]")
    var expected = nm.fromstring[sj.f64]("[1.0, 0.5, 0.25, 0.125, 0.0625]")
    var y = lfilter(b, a, x)
    _assert_array_almost_equal(y, expected)


def test_lfilter_a0_normalization() raises:
    """Scaling both b and a by the same factor leaves the filter unchanged."""
    var b = nm.fromstring[sj.f64]("[1.0]")
    var a = nm.fromstring[sj.f64]("[1.0, -0.5]")
    var b_scaled = nm.fromstring[sj.f64]("[2.0]")
    var a_scaled = nm.fromstring[sj.f64]("[2.0, -1.0]")
    var x = nm.fromstring[sj.f64]("[1.0, 0.0, 0.0, 0.0, 0.0]")
    var y = lfilter(b, a, x)
    var y_scaled = lfilter(b_scaled, a_scaled, x)
    _assert_array_almost_equal(y, y_scaled)


def test_lfilter_single_tap() raises:
    var b = nm.fromstring[sj.f64]("[2.0]")
    var a = nm.fromstring[sj.f64]("[1.0]")
    var x = nm.fromstring[sj.f64]("[1.0, 2.0, 3.0]")
    var expected = nm.fromstring[sj.f64]("[2.0, 4.0, 6.0]")
    var y = lfilter(b, a, x)
    _assert_array_almost_equal(y, expected)


def test_lfilter_a0_zero_raises() raises:
    var b = nm.fromstring[sj.f64]("[1.0]")
    var a = nm.fromstring[sj.f64]("[0.0, 1.0]")
    var x = nm.fromstring[sj.f64]("[1.0, 2.0]")
    var raised = False
    try:
        _ = lfilter(b, a, x)
    except:
        raised = True
    assert_true(raised, msg="a[0] == 0 should raise")


def test_lfilter_matches_scipy() raises:
    var np: PythonObject
    var scipy_signal: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_signal = Python.import_module("scipy.signal")
    except:
        print("SciPy not available, skipping lfilter SciPy test")
        return

    var coeffs = butter(3, 0.3)
    var x = nm.fromstring[sj.f64](
        "[1.0, -0.5, 0.25, 2.0, -1.5, 0.75, 0.0, -1.0, 1.25, 0.5]"
    )
    var y = lfilter(coeffs.b, coeffs.a, x)

    var b_list = Python.list()
    var a_list = Python.list()
    for i in range(coeffs.b.size):
        b_list.append(Float64(coeffs.b.item(i)))
    for i in range(coeffs.a.size):
        a_list.append(Float64(coeffs.a.item(i)))
    var x_list = Python.list()
    for i in range(x.size):
        x_list.append(Float64(x.item(i)))
    var py_b = np.array(b_list)
    var py_a = np.array(a_list)
    var py_x = np.array(x_list)
    var py_y = scipy_signal.lfilter(py_b, py_a, py_x)

    for i in range(y.size):
        assert_almost_equal(
            y.item(i), Float64(py=py_y[i]), atol=1e-8, msg="lfilter mismatch"
        )


def test_filtfilt_too_short_raises() raises:
    var b = nm.fromstring[sj.f64]("[1.0]")
    var a = nm.fromstring[sj.f64]("[1.0, -0.5]")
    var x = nm.fromstring[sj.f64]("[1.0, 2.0, 3.0]")
    var raised = False
    try:
        _ = filtfilt(b, a, x)
    except:
        raised = True
    assert_true(raised, msg="short input should raise")


def test_filtfilt_constant_signal() raises:
    var coeffs = butter(3, 0.3)
    var x = nm.NDArray[sj.f64](nm.Shape(30))
    for i in range(30):
        x.store(i, val=2.5)
    var y = filtfilt(coeffs.b, coeffs.a, x)
    for i in range(30):
        assert_almost_equal(y.item(i), 2.5, atol=1e-6)


def test_filtfilt_matches_scipy() raises:
    var np: PythonObject
    var scipy_signal: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_signal = Python.import_module("scipy.signal")
    except:
        print("SciPy not available, skipping filtfilt SciPy test")
        return

    var coeffs = butter(3, 0.3)
    var x = nm.fromstring[sj.f64](
        "[1.0, 2.0, 1.5, 0.5, -0.5, -1.0, 0.0, 1.0, 2.0, 1.0, 0.0, -1.0,"
        " -0.5, 0.5, 1.0, -1.5, 0.5, 1.5, 2.0, -0.5, -1.0, 0.0, 1.0, 1.5,"
        " 0.5, -1.0, -1.5, 0.0, 1.0, 2.0]"
    )
    var y = filtfilt(coeffs.b, coeffs.a, x)

    var b_list = Python.list()
    var a_list = Python.list()
    for i in range(coeffs.b.size):
        b_list.append(Float64(coeffs.b.item(i)))
    for i in range(coeffs.a.size):
        a_list.append(Float64(coeffs.a.item(i)))
    var x_list = Python.list()
    for i in range(x.size):
        x_list.append(Float64(x.item(i)))
    var py_b = np.array(b_list)
    var py_a = np.array(a_list)
    var py_x = np.array(x_list)
    var py_y = scipy_signal.filtfilt(py_b, py_a, py_x)

    for i in range(y.size):
        assert_almost_equal(
            y.item(i),
            Float64(py=py_y[i]),
            atol=1e-6,
            msg="filtfilt mismatch",
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
