# ===----------------------------------------------------------------------=== #
# SciJo: Signal module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Trend Removal (`scijo.signal.detrend`)
=========================================
`detrend`, removing a constant or linear trend from 1-D data.

Scoped simplification, noted explicitly rather than left as an oversight:
1-D input only - SciPy's `bp` breakpoint segmentation and N-D `axis`
handling are not implemented here.
"""

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo import zeros
from numojo.core import Shape
from numojo.core.ndarray import NDArray

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.errors import ScijoError
from scijo.linalg.solving import lstsq

# ===----------------------------------------------------------------------=== #
# detrend
# ===----------------------------------------------------------------------=== #


def detrend[
    dtype: DType
](data: NDArray[dtype], type: String = "linear") raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Removes a constant or linear trend from a 1-D signal.

    Example: y = detrend(data, type="linear")

    `type="constant"` subtracts the mean. `type="linear"` fits
    `data ~ slope * i + intercept` by least squares (via
    `scijo.linalg.lstsq` against the design matrix `[i, 1]`) and
    subtracts the fitted line.

    Parameters:
        dtype: The floating-point data type.

    Args:
        data: Input 1-D array, non-empty.
        type: One of `"linear"` (default) or `"constant"`.

    Returns:
        The detrended data, same shape as `data`.

    Raises:
        ScijoError: If data is not 1-D, or is empty.
        ScijoError: If type is not one of `"linear"`, `"constant"`.

    Examples:
        ```mojo
        import numojo as nm
        from scijo.signal import detrend
        from scijo.prelude import *

        var y = nm.fromstring[f64]("[1.0, 3.0, 5.0, 7.0]")  # pure linear trend
        var flat = detrend(y, type="linear")  # ~= [0, 0, 0, 0]
        ```
    """
    if data.ndim != 1:
        raise ScijoError.shape("data must be a 1-D array", "detrend")
    var n = data.size
    if n == 0:
        raise ScijoError.shape("data must be non-empty", "detrend")

    var result = NDArray[dtype](Shape(n))

    if type == "constant":
        var mean: Scalar[dtype] = 0.0
        for i in range(n):
            mean += data.item(i)
        mean = mean / Scalar[dtype](n)
        for i in range(n):
            result.store(i, val=data.item(i) - mean)
        return result^
    elif type == "linear":
        if n == 1:
            result.store(0, val=data.item(0) - data.item(0))
            return result^
        var X = zeros[dtype](Shape(n, 2))
        for i in range(n):
            X.store(i, 0, val=Scalar[dtype](i))
            X.store(i, 1, val=Scalar[dtype](1.0))
        var coeffs = lstsq(X, data)
        var slope = coeffs.item(0)
        var intercept = coeffs.item(1)
        for i in range(n):
            var fitted = slope * Scalar[dtype](i) + intercept
            result.store(i, val=data.item(i) - fitted)
        return result^
    else:
        raise ScijoError.invalid_argument(
            "type must be 'linear' or 'constant', got '" + type + "'", "detrend"
        )
