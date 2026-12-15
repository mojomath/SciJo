"""
Tests for fftconvolve.
"""

from std.python import Python, PythonObject
from std.testing import (
    assert_almost_equal,
    assert_true,
    TestSuite,
)

import numojo as nm

import scijo as sj
from scijo.signal import convolve, fftconvolve


def _assert_array_almost_equal(
    a: nm.NDArray[sj.f64], b: nm.NDArray[sj.f64], atol: Float64 = 1e-6
) raises:
    assert_true(a.size == b.size, msg="length mismatch")
    for i in range(a.size):
        assert_almost_equal(a.item(i), b.item(i), atol=atol)


def test_fftconvolve_full_mode() raises:
    var a = nm.fromstring[sj.f64]("[1.0, 2.0, 3.0, 4.0, 5.0]")
    var b = nm.fromstring[sj.f64]("[0.5, -1.0, 2.0]")
    var expected = nm.fromstring[sj.f64]("[0.5, 0.0, 1.5, 3.0, 4.5, 3.0, 10.0]")
    var result = fftconvolve(a, b, mode="full")
    _assert_array_almost_equal(result, expected)


def test_fftconvolve_same_mode() raises:
    var a = nm.fromstring[sj.f64]("[1.0, 2.0, 3.0, 4.0, 5.0]")
    var b = nm.fromstring[sj.f64]("[0.5, -1.0, 2.0]")
    var expected = nm.fromstring[sj.f64]("[0.0, 1.5, 3.0, 4.5, 3.0]")
    var result = fftconvolve(a, b, mode="same")
    _assert_array_almost_equal(result, expected)


def test_fftconvolve_valid_mode() raises:
    var a = nm.fromstring[sj.f64]("[1.0, 2.0, 3.0, 4.0, 5.0]")
    var b = nm.fromstring[sj.f64]("[0.5, -1.0, 2.0]")
    var expected = nm.fromstring[sj.f64]("[1.5, 3.0, 4.5]")
    var result = fftconvolve(a, b, mode="valid")
    _assert_array_almost_equal(result, expected)


def test_fftconvolve_matches_direct_convolve() raises:
    """`fftconvolve` and the direct `convolve` should agree on the same inputs.
    """
    var a = nm.fromstring[sj.f64]("[2.0, -1.0, 0.5, 3.0, -2.5, 1.25]")
    var b = nm.fromstring[sj.f64]("[1.0, 0.0, -1.5, 0.75]")

    var direct_full = convolve(a, b, mode="full")
    var fft_full = fftconvolve(a, b, mode="full")
    _assert_array_almost_equal(direct_full, fft_full)

    var direct_same = convolve(a, b, mode="same")
    var fft_same = fftconvolve(a, b, mode="same")
    _assert_array_almost_equal(direct_same, fft_same)

    var direct_valid = convolve(a, b, mode="valid")
    var fft_valid = fftconvolve(a, b, mode="valid")
    _assert_array_almost_equal(direct_valid, fft_valid)


def test_fftconvolve_odd_length_non_power_of_two() raises:
    """Exercises the Bluestein fallback path in the underlying FFT."""
    var a = nm.fromstring[sj.f64]("[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]")
    var b = nm.fromstring[sj.f64]("[1.0, 1.0, 1.0, 1.0, 1.0]")
    var direct = convolve(a, b, mode="full")
    var fft = fftconvolve(a, b, mode="full")
    _assert_array_almost_equal(direct, fft)


def test_fftconvolve_empty_raises() raises:
    var a = nm.fromstring[sj.f64]("[1.0, 2.0]")
    var empty = nm.NDArray[sj.f64](nm.Shape(0))
    var raised = False
    try:
        _ = fftconvolve(a, empty)
    except:
        raised = True
    assert_true(raised, msg="empty input should raise")


def test_fftconvolve_matches_scipy() raises:
    var np: PythonObject
    var scipy_signal: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_signal = Python.import_module("scipy.signal")
    except:
        print("SciPy not available, skipping fftconvolve SciPy test")
        return

    var a = nm.fromstring[sj.f64]("[2.0, -1.0, 0.5, 3.0, -2.5]")
    var b = nm.fromstring[sj.f64]("[1.0, 0.0, -1.5]")

    var py_a = np.array(Python.list(2.0, -1.0, 0.5, 3.0, -2.5))
    var py_b = np.array(Python.list(1.0, 0.0, -1.5))

    var result_full = fftconvolve(a, b, mode="full")
    var py_full = scipy_signal.fftconvolve(py_a, py_b, mode="full")
    for i in range(result_full.size):
        assert_almost_equal(
            result_full.item(i), Float64(py=py_full[i]), atol=1e-8
        )

    var result_same = fftconvolve(a, b, mode="same")
    var py_same = scipy_signal.fftconvolve(py_a, py_b, mode="same")
    for i in range(result_same.size):
        assert_almost_equal(
            result_same.item(i), Float64(py=py_same[i]), atol=1e-8
        )

    var result_valid = fftconvolve(a, b, mode="valid")
    var py_valid = scipy_signal.fftconvolve(py_a, py_b, mode="valid")
    for i in range(result_valid.size):
        assert_almost_equal(
            result_valid.item(i), Float64(py=py_valid[i]), atol=1e-8
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
