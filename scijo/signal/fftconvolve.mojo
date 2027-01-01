# ===----------------------------------------------------------------------=== #
# SciJo: Signal module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""FFT-Based Convolution (`scijo.signal.fftconvolve`)
=====================================================
`fftconvolve`, linear convolution via `scijo.fft.fft`/`ifft` - `O((n_a +
n_b) log(n_a + n_b))` instead of `convolve`'s `O(n_a * n_b)`.

Scoped simplification, noted explicitly rather than left as an oversight:
real-valued inputs only (no complex-input overload). No `next_fast_len`
padding step is needed for correctness: `scijo.fft.fft`/`ifft` already
support arbitrary lengths directly via Bluestein's algorithm, so the
transform length used here is exactly `n_a + n_b - 1`, not rounded up to
a fast length (the tradeoff is the Bluestein constant factor on
non-power-of-2 lengths, not correctness).
"""

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core import Shape
from numojo.core.complex import ComplexNDArray, ComplexSIMD
from numojo.core.dtype import ComplexDType
from numojo.core.layout import NDArrayShape
from numojo.core.ndarray import NDArray

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.errors import ScijoError
from scijo.fft.fastfourier import fft, ifft
from scijo.signal.utility import _trim_to_mode

# ===----------------------------------------------------------------------=== #
# fftconvolve
# ===----------------------------------------------------------------------=== #


def fftconvolve[
    dtype: DType,
    *,
    cdtype: ComplexDType = ComplexDType(mlir_value=dtype._mlir_value),
](
    a: NDArray[dtype], b: NDArray[dtype], mode: String = "full"
) raises -> NDArray[dtype] where cdtype.dtype.is_floating_point():
    """Computes the linear convolution of two 1-D sequences via the FFT.

    Example: c = fftconvolve(a, b, mode="full")

    Zero-pads both inputs to the full linear-convolution length `n_a +
    n_b - 1`, transforms each with `fft`, multiplies elementwise, and
    inverse-transforms with `ifft`, taking the real part. `mode="same"`/
    `"valid"` center-trim that full result exactly as `convolve` does
    (see `scijo.signal.utility._trim_to_mode`), and the two should agree
    up to floating-point error on the same inputs.

    Parameters:
        dtype: The floating-point element type of the inputs.
        cdtype: The complex data type used internally for the FFT.
            Defaults to the `ComplexDType` matching `dtype`.

    Args:
        a: First input, 1-D, non-empty, real-valued.
        b: Second input, 1-D, non-empty, real-valued.
        mode: One of `"full"`, `"same"`, or `"valid"` - see `convolve`.

    Returns:
        The convolution of `a` and `b`, trimmed to `mode`.

    Raises:
        ScijoError: If a or b is not 1-D, or either is empty.
        ScijoError: If mode is not one of `"full"`, `"same"`, `"valid"`.

    Examples:
        ```mojo
        import numojo as nm
        from scijo.signal import fftconvolve
        from scijo.prelude import *

        var a = nm.fromstring[f64]("[1.0, 2.0, 3.0, 4.0]")
        var b = nm.fromstring[f64]("[0.0, 1.0, 0.5]")
        var c = fftconvolve(a, b)
        ```
    """
    if a.ndim != 1 or b.ndim != 1:
        raise ScijoError.shape("a and b must both be 1-D arrays", "fftconvolve")
    if a.size == 0 or b.size == 0:
        raise ScijoError.shape("a and b must both be non-empty", "fftconvolve")

    var n_a = a.size
    var n_b = b.size
    var n_full = n_a + n_b - 1

    var ca = ComplexNDArray[cdtype](NDArrayShape(n_full))
    for i in range(n_a):
        ca.unsafe_store(
            i,
            ComplexSIMD[cdtype](
                a.item(i).cast[cdtype.dtype](), Scalar[cdtype.dtype](0)
            ),
        )
    for i in range(n_a, n_full):
        ca.unsafe_store(i, ComplexSIMD[cdtype](0, 0))

    var cb = ComplexNDArray[cdtype](NDArrayShape(n_full))
    for i in range(n_b):
        cb.unsafe_store(
            i,
            ComplexSIMD[cdtype](
                b.item(i).cast[cdtype.dtype](), Scalar[cdtype.dtype](0)
            ),
        )
    for i in range(n_b, n_full):
        cb.unsafe_store(i, ComplexSIMD[cdtype](0, 0))

    var fa = fft[cdtype](ca)
    var fb = fft[cdtype](cb)

    var prod = ComplexNDArray[cdtype](NDArrayShape(n_full))
    for i in range(n_full):
        prod.unsafe_store(i, fa.unsafe_load(i) * fb.unsafe_load(i))

    var conv = ifft[cdtype](prod)

    var full = NDArray[dtype](Shape(n_full))
    for i in range(n_full):
        full.store(i, val=conv.unsafe_load(i).re.cast[dtype]())

    return _trim_to_mode(full, mode, n_a, n_b)
