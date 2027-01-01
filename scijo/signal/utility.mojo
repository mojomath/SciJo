# ===----------------------------------------------------------------------=== #
# SciJo: Signal module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Signal Utility Functions (`scijo.signal.utility`)
====================================================
Shared result types (`PeaksResult`, `FilterCoeffs`) and the mode-trimming
helper used by `convolve`/`correlate`/`fftconvolve` to go from a
full-length linear convolution to `mode="same"`/`"valid"` output.
"""

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core import Shape
from numojo.core.ndarray import NDArray

from scijo.errors import ScijoError

# ===----------------------------------------------------------------------=== #
# Mode trimming
# ===----------------------------------------------------------------------=== #


def _trim_to_mode[
    dtype: DType
](full: NDArray[dtype], mode: String, n_a: Int, n_b: Int) raises -> NDArray[
    dtype
]:
    """Trims a full-length linear convolution/correlation to the requested mode.

    `mode="full"` returns `full` unchanged (length `n_a + n_b - 1`).
    `mode="same"` centers a length-`n_a` window on `full` - the *first*
    input's length, not `max(n_a, n_b)` (matching SciPy's actual
    behavior: `convolve(a, b, mode="same")` is the same length as `a`
    regardless of `b`'s length). `mode="valid"` centers a length-
    `max(n_a, n_b) - min(n_a, n_b) + 1` window on `full` (the region
    where the two inputs fully overlap), matching SciPy's `_centered`
    helper (`scipy/signal/_signaltools.py`).

    Args:
        full: The full-length (`n_a + n_b - 1`) convolution/correlation.
        mode: One of `"full"`, `"same"`, `"valid"`.
        n_a: Length of the first input.
        n_b: Length of the second input.

    Returns:
        The trimmed result for the requested mode.

    Raises:
        ScijoError: If mode is not one of `"full"`, `"same"`, `"valid"`.
    """
    if mode == "full":
        return full.copy()

    var target: Int
    if mode == "same":
        target = n_a
    elif mode == "valid":
        var hi = n_a if n_a > n_b else n_b
        var lo = n_a if n_a < n_b else n_b
        target = hi - lo + 1
    else:
        raise ScijoError.invalid_argument(
            "mode must be 'full', 'same', or 'valid', got '" + mode + "'",
            "_trim_to_mode",
        )

    var current = full.size
    var start = (current - target) // 2
    var result = NDArray[dtype](Shape(target))
    for i in range(target):
        result.store(i, val=full.item(start + i))
    return result^


# ===----------------------------------------------------------------------=== #
# PeaksResult
# ===----------------------------------------------------------------------=== #


struct PeaksResult[dtype: DType](Copyable, Movable, Writable):
    """Result structure for `find_peaks`.

    Parameters:
        dtype: The floating-point data type.
    """

    var peaks: List[Int]
    """Indices of the detected peaks in `x`, in ascending order."""
    var peak_heights: List[Scalar[Self.dtype]]
    """The signal value `x[peaks[i]]` at each detected peak."""
    var prominences: List[Scalar[Self.dtype]]
    """Topographic prominence of each detected peak."""

    def __init__(
        out self,
        var peaks: List[Int],
        var peak_heights: List[Scalar[Self.dtype]],
        var prominences: List[Scalar[Self.dtype]],
    ):
        """Constructs a PeaksResult from the outcome of `find_peaks`.

        Args:
            peaks: Indices of the detected peaks, in ascending order.
            peak_heights: The signal value at each detected peak.
            prominences: Topographic prominence of each detected peak.
        """
        self.peaks = peaks^
        self.peak_heights = peak_heights^
        self.prominences = prominences^

    def __str__(self) raises -> String:
        """Returns a single-line summary of the result.

        Returns:
            A compact string representation of this PeaksResult.
        """
        return String("PeaksResult(n_peaks={})").format(len(self.peaks))

    def write_to[W: Writer](self, mut writer: W):
        """Writes a formatted, multi-line report of the result.

        Parameters:
            W: The writer type.

        Args:
            writer: The writer to write the report to.
        """
        try:
            writer.write(
                String("PeaksResult: {} peak(s) found\n").format(
                    len(self.peaks)
                )
            )
            for i in range(len(self.peaks)):
                writer.write(
                    String(
                        "  peak[{}] = index {}, height = {}, prominence = {}\n"
                    ).format(
                        i,
                        self.peaks[i],
                        self.peak_heights[i],
                        self.prominences[i],
                    )
                )
        except e:
            writer.write("Error displaying PeaksResult: " + String(e) + "\n")


# ===----------------------------------------------------------------------=== #
# FilterCoeffs
# ===----------------------------------------------------------------------=== #


struct FilterCoeffs[dtype: DType](Copyable, Movable, Writable):
    """Result structure for `butter` (and future filter-design functions).

    Parameters:
        dtype: The floating-point data type.
    """

    var b: NDArray[Self.dtype]
    """Numerator (feedforward) coefficients, highest power of `z^-1` first."""
    var a: NDArray[Self.dtype]
    """Denominator (feedback) coefficients, `a[0] == 1`, highest power of
    `z^-1` first."""

    def __init__(
        out self, var b: NDArray[Self.dtype], var a: NDArray[Self.dtype]
    ):
        """Constructs a FilterCoeffs from the outcome of a filter-design function.

        Args:
            b: Numerator coefficients.
            a: Denominator coefficients.
        """
        self.b = b^
        self.a = a^

    def __str__(self) raises -> String:
        """Returns a single-line summary of the result.

        Returns:
            A compact string representation of this FilterCoeffs.
        """
        return String("FilterCoeffs(n_b={}, n_a={})").format(
            self.b.size, self.a.size
        )

    def write_to[W: Writer](self, mut writer: W):
        """Writes a formatted, multi-line report of the result.

        Parameters:
            W: The writer type.

        Args:
            writer: The writer to write the report to.
        """
        try:
            writer.write("FilterCoeffs:\n")
            writer.write(String("  b = {}\n").format(self.b))
            writer.write(String("  a = {}\n").format(self.a))
        except e:
            writer.write("Error displaying FilterCoeffs: " + String(e) + "\n")
