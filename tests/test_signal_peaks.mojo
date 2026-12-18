"""
Tests for find_peaks.
"""

from std.python import Python, PythonObject
from std.testing import (
    assert_almost_equal,
    assert_true,
    TestSuite,
)

import numojo as nm

import scijo as sj
from scijo.signal import find_peaks


def _assert_peaks_equal(peaks: List[Int], expected: List[Int]) raises:
    assert_true(len(peaks) == len(expected), msg="peak count mismatch")
    for i in range(len(expected)):
        assert_true(peaks[i] == expected[i], msg="peak index mismatch")


def test_find_peaks_basic() raises:
    var x = nm.fromstring[sj.f64]("[0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0]")
    var result = find_peaks(x, height=0.5)
    var expected: List[Int] = [1, 3, 5]
    _assert_peaks_equal(result.peaks, expected)
    assert_almost_equal(result.peak_heights[0], 1.0, atol=1e-10)
    assert_almost_equal(result.peak_heights[1], 2.0, atol=1e-10)
    assert_almost_equal(result.peak_heights[2], 3.0, atol=1e-10)


def test_find_peaks_no_filters() raises:
    """Without height/threshold/distance/prominence, every local max is returned.
    """
    var x = nm.fromstring[sj.f64]("[0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0]")
    var result = find_peaks(x)
    var expected: List[Int] = [1, 3, 5]
    _assert_peaks_equal(result.peaks, expected)


def test_find_peaks_plateau() raises:
    """A flat-topped peak is reported once, at the plateau's midpoint."""
    var x = nm.fromstring[sj.f64]("[0.0, 1.0, 2.0, 2.0, 2.0, 1.0, 0.0]")
    var result = find_peaks(x)
    var expected: List[Int] = [3]
    _assert_peaks_equal(result.peaks, expected)


def test_find_peaks_threshold() raises:
    var x = nm.fromstring[sj.f64]("[0.0, 2.0, 0.5, 0.0, 2.0, 1.9, 0.0]")
    var no_threshold = find_peaks(x)
    var expected_none: List[Int] = [1, 4]
    _assert_peaks_equal(no_threshold.peaks, expected_none)

    var with_threshold = find_peaks(x, threshold=1.0)
    var expected_th: List[Int] = [1]
    _assert_peaks_equal(with_threshold.peaks, expected_th)


def test_find_peaks_distance() raises:
    var x = nm.fromstring[sj.f64](
        "[0.0, 5.0, 0.0, 8.0, 0.0, 3.0, 0.0, 9.0, 0.0]"
    )

    var d1 = find_peaks(x, distance=1)
    var expected_d1: List[Int] = [1, 3, 5, 7]
    _assert_peaks_equal(d1.peaks, expected_d1)

    var d3 = find_peaks(x, distance=3)
    var expected_d3: List[Int] = [3, 7]
    _assert_peaks_equal(d3.peaks, expected_d3)


def test_find_peaks_distance_equal_heights() raises:
    var x = nm.fromstring[sj.f64]("[0, 1, 0, 1, 0, 1, 0, 1, 0]")
    var tied = find_peaks(x, distance=3)
    _assert_peaks_equal(tied.peaks, [3, 7])
    var exact = find_peaks(x, distance=2)
    _assert_peaks_equal(exact.peaks, [1, 3, 5, 7])


def test_find_peaks_distance_invalid_raises() raises:
    var x = nm.fromstring[sj.f64]("[0.0, 1.0, 0.0]")
    var raised = False
    try:
        _ = find_peaks(x, distance=0)
    except:
        raised = True
    assert_true(raised, msg="distance < 1 should raise")


def test_find_peaks_prominence() raises:
    var x = nm.fromstring[sj.f64](
        "[1.0, 2.0, 1.0, 3.0, 1.0, 1.0, 3.0, 1.0, 2.0]"
    )
    var result = find_peaks(x, prominence=0.5)
    var expected: List[Int] = [1, 3, 6]
    _assert_peaks_equal(result.peaks, expected)
    assert_almost_equal(result.prominences[0], 1.0, atol=1e-10)
    assert_almost_equal(result.prominences[1], 2.0, atol=1e-10)
    assert_almost_equal(result.prominences[2], 2.0, atol=1e-10)


def test_find_peaks_no_peaks() raises:
    var x = nm.fromstring[sj.f64]("[0.0, 1.0, 2.0, 3.0, 4.0]")
    var result = find_peaks(x)
    assert_true(len(result.peaks) == 0, msg="monotonic signal has no peaks")


def test_find_peaks_not_1d_raises() raises:
    var x = nm.zeros[sj.f64](nm.Shape(2, 2))
    var raised = False
    try:
        _ = find_peaks(x)
    except:
        raised = True
    assert_true(raised, msg="2-D input should raise")


def test_find_peaks_matches_scipy() raises:
    var np: PythonObject
    var scipy_signal: PythonObject
    try:
        np = Python.import_module("numpy")
        scipy_signal = Python.import_module("scipy.signal")
    except:
        print("SciPy not available, skipping find_peaks SciPy test")
        return

    var x = nm.fromstring[sj.f64](
        "[0.0, 2.0, 0.5, 0.0, 3.0, 1.0, 0.0, 4.0, 0.0, 1.5, 0.0]"
    )
    var result = find_peaks(x, height=0.4, prominence=0.3)

    var py_x = np.array(
        Python.list(0.0, 2.0, 0.5, 0.0, 3.0, 1.0, 0.0, 4.0, 0.0, 1.5, 0.0)
    )
    var py_result = scipy_signal.find_peaks(py_x, height=0.4, prominence=0.3)
    var py_peaks = py_result[0]

    assert_true(
        len(result.peaks) == Int(py=np.size(py_peaks)),
        msg="peak count should match SciPy",
    )
    for i in range(len(result.peaks)):
        assert_true(
            result.peaks[i] == Int(py=py_peaks[i]),
            msg="peak index should match SciPy",
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
