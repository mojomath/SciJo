"""
Tests for convolve and correlate.
"""

from std.python import Python, PythonObject
from std.testing import (
    assert_almost_equal,
    assert_true,
    TestSuite,
)

import numojo as nm

import scijo as sj
from scijo.signal import convolve, correlate


def _assert_array_almost_equal(
    a: nm.NDArray[sj.f64], b: nm.NDArray[sj.f64], atol: Float64 = 1e-8
) raises:
    assert_true(a.size == b.size, msg="length mismatch")
    for i in range(a.size):
        assert_almost_equal(a.item(i), b.item(i), atol=atol)


def test_convolve_full_mode() raises:
    var a = nm.fromstring[sj.f64]("[1.0, 2.0, 3.0]")
    var b = nm.fromstring[sj.f64]("[0.0, 1.0, 0.5, 2.0]")
    var expected = nm.fromstring[sj.f64]("[0.0, 1.0, 2.5, 6.0, 5.5, 6.0]")
    var result = convolve(a, b, mode="full")
    _assert_array_almost_equal(result, expected)


def test_convolve_same_mode() raises:
    var a = nm.fromstring[sj.f64]("[1.0, 2.0, 3.0]")
    var b = nm.fromstring[sj.f64]("[0.0, 1.0, 0.5, 2.0]")
    var expected = nm.fromstring[sj.f64]("[1.0, 2.5, 6.0]")
    var result = convolve(a, b, mode="same")
    _assert_array_almost_equal(result, expected)


def test_convolve_valid_mode() raises:
    var a = nm.fromstring[sj.f64]("[1.0, 2.0, 3.0]")
    var b = nm.fromstring[sj.f64]("[0.0, 1.0, 0.5, 2.0]")
    var expected = nm.fromstring[sj.f64]("[2.5, 6.0]")
    var result = convolve(a, b, mode="valid")
    _assert_array_almost_equal(result, expected)


def test_correlate_full_mode() raises:
    var a = nm.fromstring[sj.f64]("[1.0, 2.0, 3.0]")
    var b = nm.fromstring[sj.f64]("[0.0, 1.0, 0.5, 2.0]")
    var expected = nm.fromstring[sj.f64]("[2.0, 4.5, 8.0, 3.5, 3.0, 0.0]")
    var result = correlate(a, b, mode="full")
    _assert_array_almost_equal(result, expected)


def test_correlate_same_mode() raises:
    var a = nm.fromstring[sj.f64]("[1.0, 2.0, 3.0]")
    var b = nm.fromstring[sj.f64]("[0.0, 1.0, 0.5, 2.0]")
    var expected = nm.fromstring[sj.f64]("[4.5, 8.0, 3.5]")
    var result = correlate(a, b, mode="same")
    _assert_array_almost_equal(result, expected)


def test_correlate_valid_mode() raises:
    var a = nm.fromstring[sj.f64]("[1.0, 2.0, 3.0]")
    var b = nm.fromstring[sj.f64]("[0.0, 1.0, 0.5, 2.0]")
    var expected = nm.fromstring[sj.f64]("[8.0, 3.5]")
    var result = correlate(a, b, mode="valid")
    _assert_array_almost_equal(result, expected)


def test_convolve_asymmetric_lengths() raises:
    """Len(a) < len(b): SciPy's convolve is commutative regardless of order."""
    var a = nm.fromstring[sj.f64]("[1.0, 2.0]")
    var b = nm.fromstring[sj.f64]("[1.0, 0.0, -1.0, 2.0]")
    var ab = convolve(a, b, mode="full")
    var ba = convolve(b, a, mode="full")
    _assert_array_almost_equal(ab, ba)


def test_convolve_empty_raises() raises:
    var a = nm.fromstring[sj.f64]("[1.0, 2.0]")
    var empty = nm.NDArray[sj.f64](nm.Shape(0))
    var raised = False
    try:
        _ = convolve(a, empty)
    except:
        raised = True
    assert_true(raised, msg="empty input should raise")


def test_convolve_invalid_mode_raises() raises:
    var a = nm.fromstring[sj.f64]("[1.0, 2.0]")
    var b = nm.fromstring[sj.f64]("[1.0, 2.0]")
    var raised = False
    try:
        _ = convolve(a, b, mode="bogus")
    except:
        raised = True
    assert_true(raised, msg="invalid mode should raise")


def test_convolve_matches_scipy() raises:
    var np: PythonObject
    var scipy_signal: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_signal = Python.import_module("scipy.signal")
    except:
        print("SciPy not available, skipping convolve SciPy test")
        return

    var a = nm.fromstring[sj.f64]("[2.0, -1.0, 0.5, 3.0, -2.5]")
    var b = nm.fromstring[sj.f64]("[1.0, 0.0, -1.5]")

    var py_a = np.array(Python.list(2.0, -1.0, 0.5, 3.0, -2.5))
    var py_b = np.array(Python.list(1.0, 0.0, -1.5))

    var modes: List[String] = ["full", "same", "valid"]
    for m in range(len(modes)):
        var mode = modes[m]
        var result = convolve(a, b, mode=mode)
        var py_result = scipy_signal.convolve(py_a, py_b, mode=mode)
        for i in range(result.size):
            assert_almost_equal(
                result.item(i),
                Float64(py=py_result[i]),
                atol=1e-8,
                msg="convolve should match SciPy for mode=" + mode,
            )


def test_correlate_matches_scipy() raises:
    var np: PythonObject
    var scipy_signal: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_signal = Python.import_module("scipy.signal")
    except:
        print("SciPy not available, skipping correlate SciPy test")
        return

    var a = nm.fromstring[sj.f64]("[2.0, -1.0, 0.5, 3.0, -2.5]")
    var b = nm.fromstring[sj.f64]("[1.0, 0.0, -1.5]")

    var py_a = np.array(Python.list(2.0, -1.0, 0.5, 3.0, -2.5))
    var py_b = np.array(Python.list(1.0, 0.0, -1.5))

    var modes: List[String] = ["full", "same", "valid"]
    for m in range(len(modes)):
        var mode = modes[m]
        var result = correlate(a, b, mode=mode)
        var py_result = scipy_signal.correlate(py_a, py_b, mode=mode)
        for i in range(result.size):
            assert_almost_equal(
                result.item(i),
                Float64(py=py_result[i]),
                atol=1e-8,
                msg="correlate should match SciPy for mode=" + mode,
            )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
