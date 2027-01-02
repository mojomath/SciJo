# ===----------------------------------------------------------------------=== #
# SciJo: Signal module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Direct Convolution and Correlation (`scijo.signal.convolve`)
===============================================================
`convolve` and `correlate`, direct (`O(n*m)`) 1-D linear convolution and
cross-correlation.

Scoped simplification, noted explicitly rather than left as an oversight:
no `method="fft"`/`"auto"` dispatch here - `scijo.signal.fftconvolve` is
the FFT-based path for large inputs; `convolve`/`correlate` are always the
direct sliding-dot-product algorithm.
"""

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core import Shape
from numojo.core.ndarray import NDArray

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.errors import ScijoError
from scijo.signal.utility import _trim_to_mode

# ===----------------------------------------------------------------------=== #
# convolve
# ===----------------------------------------------------------------------=== #


def convolve[
    dtype: DType
](
    a: NDArray[dtype], b: NDArray[dtype], mode: String = "full"
) raises -> NDArray[dtype] where dtype.is_floating_point():
    """Computes the discrete, linear convolution of two 1-D sequences.

    Example: c = convolve(a, b, mode="full")

    Direct sliding-dot-product convolution: `full[k] = sum_j a[j] * b[k-j]`,
    for `k` in `0 .. n_a + n_b - 2`. `mode="same"`/`"valid"` center-trim
    that full result (see `scijo.signal.utility._trim_to_mode`).

    Parameters:
        dtype: The floating-point data type.

    Args:
        a: First input, 1-D, non-empty.
        b: Second input, 1-D, non-empty.
        mode: One of `"full"` (default, every overlap position),
            `"same"` (output the same length as `a`, centered - matching
            SciPy, this ignores `b`'s length), or `"valid"` (only
            positions where the inputs fully overlap).

    Returns:
        The convolution of `a` and `b`, trimmed to `mode`.

    Raises:
        ScijoError: If a or b is not 1-D, or either is empty.
        ScijoError: If mode is not one of `"full"`, `"same"`, `"valid"`.

    Examples:
        ```mojo
        import numojo as nm
        from scijo.signal import convolve
        from scijo.prelude import *

        var a = nm.fromstring[f64]("[1.0, 2.0, 3.0]")
        var b = nm.fromstring[f64]("[0.0, 1.0, 0.5]")
        var c = convolve(a, b)
        ```
    """
    if a.ndim != 1 or b.ndim != 1:
        raise ScijoError.shape("a and b must both be 1-D arrays", "convolve")
    if a.size == 0 or b.size == 0:
        raise ScijoError.shape("a and b must both be non-empty", "convolve")

    var n_a = a.size
    var n_b = b.size
    var n_full = n_a + n_b - 1

    var full = NDArray[dtype](Shape(n_full))
    for k in range(n_full):
        var j_lo = 0 if k - n_b + 1 < 0 else k - n_b + 1
        var j_hi = k if k < n_a - 1 else n_a - 1
        var total: Scalar[dtype] = 0.0
        for j in range(j_lo, j_hi + 1):
            total += a.item(j) * b.item(k - j)
        full.store(k, val=total)

    return _trim_to_mode(full, mode, n_a, n_b)


# ===----------------------------------------------------------------------=== #
# correlate
# ===----------------------------------------------------------------------=== #


def correlate[
    dtype: DType
](
    a: NDArray[dtype], b: NDArray[dtype], mode: String = "full"
) raises -> NDArray[dtype] where dtype.is_floating_point():
    """Computes the cross-correlation of two 1-D sequences.

    Example: c = correlate(a, b, mode="full")

    Equivalent to `convolve(a, b[::-1])`, matching SciPy's convention, but
    computed directly (`full[k] = sum_j a[j] * b[n_b - 1 - (k - j)]`)
    rather than actually reversing `b` first.

    Parameters:
        dtype: The floating-point data type.

    Args:
        a: First input, 1-D, non-empty.
        b: Second input, 1-D, non-empty.
        mode: One of `"full"`, `"same"`, or `"valid"` - see `convolve`.

    Returns:
        The cross-correlation of `a` and `b`, trimmed to `mode`.

    Raises:
        ScijoError: If a or b is not 1-D, or either is empty.
        ScijoError: If mode is not one of `"full"`, `"same"`, `"valid"`.

    Examples:
        ```mojo
        import numojo as nm
        from scijo.signal import correlate
        from scijo.prelude import *

        var a = nm.fromstring[f64]("[1.0, 2.0, 3.0]")
        var b = nm.fromstring[f64]("[0.0, 1.0, 0.5]")
        var c = correlate(a, b)
        ```
    """
    if a.ndim != 1 or b.ndim != 1:
        raise ScijoError.shape("a and b must both be 1-D arrays", "correlate")
    if a.size == 0 or b.size == 0:
        raise ScijoError.shape("a and b must both be non-empty", "correlate")

    var n_a = a.size
    var n_b = b.size
    var n_full = n_a + n_b - 1

    var full = NDArray[dtype](Shape(n_full))
    for k in range(n_full):
        var j_lo = 0 if k - n_b + 1 < 0 else k - n_b + 1
        var j_hi = k if k < n_a - 1 else n_a - 1
        var total: Scalar[dtype] = 0.0
        for j in range(j_lo, j_hi + 1):
            total += a.item(j) * b.item(n_b - 1 - (k - j))
        full.store(k, val=total)

    return _trim_to_mode(full, mode, n_a, n_b)
