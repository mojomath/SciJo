"""
Tests for detrend.
"""

from std.python import Python, PythonObject
from std.testing import (
    assert_almost_equal,
    assert_true,
    TestSuite,
)

import numojo as nm

import scijo as sj
from scijo.signal import detrend


def test_detrend_linear_removes_pure_trend() raises:
    """A perfectly linear signal detrends to ~0 everywhere."""
    var y = nm.fromstring[sj.f64]("[1.0, 3.0, 5.0, 7.0]")
    var result = detrend(y, type="linear")
    for i in range(result.size):
        assert_almost_equal(result.item(i), 0.0, atol=1e-8)


def test_detrend_singleton_linear() raises:
    var y = nm.fromstring[sj.f64]("[7.0]")
    var result = detrend(y, type="linear")
    assert_true(result.size == 1)
    assert_almost_equal(result.item(0), 0.0, atol=1e-8)


def test_detrend_constant_removes_mean() raises:
    var y = nm.fromstring[sj.f64]("[1.0, 3.0, 5.0, 7.0]")
    var result = detrend(y, type="constant")
    var expected = nm.fromstring[sj.f64]("[-3.0, -1.0, 1.0, 3.0]")
    for i in range(result.size):
        assert_almost_equal(result.item(i), expected.item(i), atol=1e-8)


def test_detrend_linear_matches_scipy() raises:
    var np: PythonObject
    var scipy_signal: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_signal = Python.import_module("scipy.signal")
    except:
        print("SciPy not available, skipping detrend SciPy test")
        return

    var y = nm.fromstring[sj.f64]("[2.0, 4.5, 7.0, 9.3, 12.1]")
    var result = detrend(y, type="linear")

    var py_y = np.array(Python.list(2.0, 4.5, 7.0, 9.3, 12.1))
    var py_result = scipy_signal.detrend(py_y, type="linear")

    for i in range(result.size):
        assert_almost_equal(result.item(i), Float64(py=py_result[i]), atol=1e-8)


def test_detrend_not_1d_raises() raises:
    var data = nm.zeros[sj.f64](nm.Shape(2, 2))
    var raised = False
    try:
        _ = detrend(data, type="linear")
    except:
        raised = True
    assert_true(raised, msg="2-D input should raise")


def test_detrend_empty_raises() raises:
    var data = nm.NDArray[sj.f64](nm.Shape(0))
    var raised = False
    try:
        _ = detrend(data, type="linear")
    except:
        raised = True
    assert_true(raised, msg="empty input should raise")


def test_detrend_invalid_type_raises() raises:
    var y = nm.fromstring[sj.f64]("[1.0, 2.0, 3.0]")
    var raised = False
    try:
        _ = detrend(y, type="bogus")
    except:
        raised = True
    assert_true(raised, msg="invalid type should raise")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
