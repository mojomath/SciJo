# ===----------------------------------------------------------------------=== #
# SciJo: Interpolate module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Interpolation Utility Functions (`scijo.interpolate.utility`)
================================================================
Internal utility functions for interpolation, including binary search and
input validation.
"""

from std.math import isfinite

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core.ndarray import NDArray

from scijo.errors import ScijoError

# ===----------------------------------------------------------------------=== #
# Binary search
# ===----------------------------------------------------------------------=== #


def _binary_search[
    dtype: DType
](x: NDArray[dtype], value: Scalar[dtype]) raises -> Int:
    """Binary search to find the interval containing the interpolation point.

    Parameters:
        dtype: The floating-point data type.

    Args:
        x: Sorted array of x-coordinates.
        value: The value to search for.

    Returns:
        Index j such that x[j-1] <= value < x[j].
    """
    var left: Int = 0
    var right: Int = x.size - 1

    while right - left > 1:
        var mid = (left + right) // 2
        if x.unsafe_load(mid) <= value:
            left = mid
        else:
            right = mid

    return right


# ===----------------------------------------------------------------------=== #
# Input validation
# ===----------------------------------------------------------------------=== #


def _validate_interpolation_input[
    dtype: DType
](x: NDArray[dtype], y: NDArray[dtype]) raises:
    """Validates input arrays for interpolation.

    Parameters:
        dtype: The floating-point data type.

    Args:
        x: Array of x-coordinates.
        y: Array of y-coordinates.

    Raises:
        ScijoError: If either array is not 1-D, the arrays differ in length,
            there are fewer than 2 points, or x is not finite and strictly
            increasing.
    """
    if x.ndim != 1 or y.ndim != 1:
        raise ScijoError.shape(
            "x and y arrays must be 1-D", "_validate_interpolation_input"
        )

    if x.size != y.size:
        raise ScijoError.shape(
            "x and y arrays must have the same length",
            "_validate_interpolation_input",
        )

    if x.size < 2:
        raise ScijoError.shape(
            "x and y arrays must have at least 2 points",
            "_validate_interpolation_input",
        )

    for i in range(x.size):
        var current = x.item(i)
        comptime if dtype.is_floating_point():
            if not isfinite(current):
                raise ScijoError.domain(
                    "x array must contain only finite coordinates",
                    "_validate_interpolation_input",
                )
        if i > 0 and current <= x.item(i - 1):
            raise ScijoError.domain(
                "x array must be strictly increasing",
                "_validate_interpolation_input",
            )
