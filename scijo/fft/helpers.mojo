# ===----------------------------------------------------------------------=== #
# SciJo: FFT module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""FFT Helper Functions (`scijo.fft.helpers`)
=============================================
Utility functions for working with FFT output arrays.

Examples
--------
    ```mojo
    from scijo.fft import fftfreq, rfftfreq, fftshift, ifftshift, next_fast_len

    var freqs = fftfreq(8, d=0.1)      # frequency bins for 8-point FFT, sample spacing 0.1
    var rfreqs = rfftfreq(8, d=0.1)    # frequency bins for rfft output
    ```
"""

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core import Shape
from numojo.core.ndarray import NDArray

from scijo.errors import ScijoError

# ===----------------------------------------------------------------------=== #
# fftfreq
# ===----------------------------------------------------------------------=== #


def fftfreq[
    dtype: DType = DType.float64
](n: Int, d: Scalar[dtype] = 1.0) raises -> NDArray[dtype]:
    """Returns the discrete Fourier transform sample frequencies.

    The returned array contains the frequency bin centres in cycles per unit
    of the sample spacing.

    The bins are ``[0, ..., (n-1)//2, -(n//2), ..., -1] / (d*n)``

    Parameters:
        dtype: Floating-point output type, checked at compile time. Defaults to DType.float64.

    Args:
        n: Window length (number of samples).
        d: Sample spacing (inverse of the sampling rate). Defaults to 1.0.

    Returns:
        NDArray of shape (n,) containing the frequency bin centres.

    Raises:
        ScijoError: If n <= 0 or d == 0.

    Examples:
        ```mojo
        from scijo.fft import fftfreq

        var freqs = fftfreq(8)
        # [0.0, 0.125, 0.25, 0.375, -0.5, -0.375, -0.25, -0.125]
        var freqs_d = fftfreq(8, d=0.5)
        # [0.0, 0.25, 0.5, 0.75, -1.0, -0.75, -0.5, -0.25]
        ```
    """
    comptime assert (
        dtype.is_floating_point()
    ), "SciJo [fftfreq]: dtype must be floating-point"
    if n <= 0:
        raise ScijoError.invalid_argument(
            "n must be positive, got " + String(n), "fftfreq"
        )
    if d == 0:
        raise ScijoError.domain("d must be non-zero", "fftfreq")

    var result = NDArray[dtype](Shape(n))
    # For odd n, the positive/zero block has (n+1)//2 entries: index n//2
    # itself is the last positive frequency, not the first negative one
    # (e.g. n=7 -> [0, 1, 2, 3, -3, -2, -1], not [0, 1, 2, -4, -3, -2, -1]).
    var half = (n + 1) // 2
    var scale = Scalar[dtype](1.0) / (Scalar[dtype](n) * d)

    for i in range(half):
        result.unsafe_store(i, Scalar[dtype](i) * scale)
    for i in range(half, n):
        result.unsafe_store(i, Scalar[dtype](i - n) * scale)

    return result^


# ===----------------------------------------------------------------------=== #
# rfftfreq
# ===----------------------------------------------------------------------=== #


def rfftfreq[
    dtype: DType = DType.float64
](n: Int, d: Scalar[dtype] = 1.0) raises -> NDArray[dtype]:
    """Returns the discrete Fourier transform sample frequencies for rfft output.

    The returned array contains the frequency bin centres for the output of
    `rfft`. Only non-negative frequencies are returned since the input is
    real.

    The bins are: ``[0, 1, ..., n//2] / (d*n)``

    Parameters:
        dtype: Floating-point output type, checked at compile time. Defaults to DType.float64.

    Args:
        n: Window length (number of samples in the *original* real signal).
        d: Sample spacing (inverse of the sampling rate). Defaults to 1.0.

    Returns:
        NDArray of shape (n//2 + 1,) containing the non-negative frequency bins.

    Raises:
        ScijoError: If n <= 0 or d == 0.

    Examples:
        ```mojo
        from scijo.fft import rfftfreq

        var freqs = rfftfreq(8)
        # [0.0, 0.125, 0.25, 0.375, 0.5]
        ```
    """
    comptime assert (
        dtype.is_floating_point()
    ), "SciJo [rfftfreq]: dtype must be floating-point"
    if n <= 0:
        raise ScijoError.invalid_argument(
            "n must be positive, got " + String(n), "rfftfreq"
        )
    if d == 0:
        raise ScijoError.domain("d must be non-zero", "rfftfreq")

    var out_len = n // 2 + 1
    var result = NDArray[dtype](Shape(out_len))
    var scale = Scalar[dtype](1.0) / (Scalar[dtype](n) * d)

    for i in range(out_len):
        result.unsafe_store(i, Scalar[dtype](i) * scale)

    return result^


# ===----------------------------------------------------------------------=== #
# fftshift
# ===----------------------------------------------------------------------=== #


def fftshift[
    dtype: DType = DType.float64
](x: NDArray[dtype]) raises -> NDArray[dtype]:
    """Shifts the zero-frequency component to the centre of the spectrum.

    Rearranges the output of `fft` by moving the zero-frequency component
    to the middle of the array.

    For a 1-D array of length n, the element at index k moves to index
    ``(k + n//2) % n``.

    Parameters:
        dtype: The floating-point data type. Defaults to DType.float64.

    Args:
        x: Input 1-D array (typically the output of `fftfreq` or magnitude
           spectrum from `fft`).

    Returns:
        Shifted array with the same shape as x.

    Raises:
        ScijoError: If x is not 1-dimensional.

    Examples:
        ```mojo
        from scijo.fft import fftfreq, fftshift

        var freqs = fftfreq(8)              # [0, 0.125, 0.25, 0.375, -0.5, ...]
        var shifted = fftshift(freqs)       # [-0.5, -0.375, ..., 0, 0.125, ...]
        ```
    """
    if x.ndim != 1:
        raise ScijoError.shape("only 1-D arrays are supported", "fftshift")

    var n = x.size
    var result = NDArray[dtype](x.shape)
    var shift = n // 2

    for i in range(n):
        result.unsafe_store((i + shift) % n, x.unsafe_load(i))

    return result^


# ===----------------------------------------------------------------------=== #
# ifftshift
# ===----------------------------------------------------------------------=== #


def ifftshift[
    dtype: DType = DType.float64
](x: NDArray[dtype]) raises -> NDArray[dtype]:
    """Inverse of `fftshift`.

    Undoes the shift performed by `fftshift`, restoring the standard FFT
    ordering with zero-frequency at index 0.

    For a 1-D array of length n, the element at index k moves to index
    ``(k - n//2) % n`` (equivalently ``(k + (n+1)//2) % n`` for odd n).

    Parameters:
        dtype: The floating-point data type. Defaults to DType.float64.

    Args:
        x: Shifted 1-D array (typically the output of `fftshift`).

    Returns:
        Array with zero-frequency component restored to index 0.

    Raises:
        ScijoError: If x is not 1-dimensional.

    Examples:
        ```mojo
        from scijo.fft import fftshift, ifftshift, fftfreq

        var freqs = fftfreq(8)
        var shifted = fftshift(freqs)
        var restored = ifftshift(shifted)  # equals freqs
        ```
    """
    if x.ndim != 1:
        raise ScijoError.shape("only 1-D arrays are supported", "ifftshift")

    var n = x.size
    var result = NDArray[dtype](x.shape)
    var shift = (n + 1) // 2

    for i in range(n):
        result.unsafe_store((i + shift) % n, x.unsafe_load(i))

    return result^


# ===----------------------------------------------------------------------=== #
# next_fast_len
# ===----------------------------------------------------------------------=== #


def next_fast_len(n: Int) raises -> Int:
    """Returns the next fast FFT input size >= n.

    Finds the smallest integer >= n that is a power of 2, as needed by the
    current Cooley-Tukey radix-2 implementation (which requires
    power-of-2 lengths).

    Args:
        n: Minimum desired length.

    Returns:
        Smallest power of 2 that is >= n.

    Raises:
        ScijoError: If n <= 0 or the result cannot be represented as an Int.

    Examples:
        ```mojo
        from scijo.fft import next_fast_len

        print(next_fast_len(9))    # 16
        print(next_fast_len(16))   # 16
        print(next_fast_len(100))  # 128
        ```
    """
    if n <= 0:
        raise ScijoError.invalid_argument(
            "n must be positive, got " + String(n), "next_fast_len"
        )
    if n == 1:
        return 1

    # Leave one sign bit and one bit for the upcoming shift.
    comptime max_before_shift = Int(~UInt(0) >> 2)
    var p = 1
    while p < n:
        if p > max_before_shift:
            raise ScijoError.numerical(
                "result exceeds Int range", "next_fast_len"
            )
        p <<= 1
    return p
