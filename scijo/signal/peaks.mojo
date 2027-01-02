# ===----------------------------------------------------------------------=== #
# SciJo: Signal module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Peak Finding (`scijo.signal.peaks`)
======================================
`find_peaks`, locating local maxima in a 1-D signal, with `height`,
`threshold`, `distance`, and `prominence` selectors.

Scoped simplification, noted explicitly rather than left as an oversight:
`height`/`threshold` here are single lower-bound scalars (SciPy also
accepts an upper bound via a `(min, max)` tuple). `width`, `plateau_size`,
and `wlen` are not implemented; `peak_prominences`/`peak_widths` are not
exposed as standalone functions - the minimal prominence calculation
needed for the `prominence` selector is folded directly into
`find_peaks`.
"""

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core.ndarray import NDArray

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.errors import ScijoError
from scijo.signal.utility import PeaksResult

# ===----------------------------------------------------------------------=== #
# Prominence
# ===----------------------------------------------------------------------=== #


def _peak_prominence[
    dtype: DType
](x: NDArray[dtype], peak: Int, n: Int) raises -> Scalar[
    dtype
] where dtype.is_floating_point():
    """Topographic prominence of a single peak (SciPy's `wlen=None` case).

    Extends left and right from `peak` to the lowest point reached before
    either a higher sample or a signal boundary is hit; the prominence
    base is the higher of those two bounding minima.
    """
    var peak_height = x.item(peak)

    var left_min = peak_height
    var j = peak
    while j > 0:
        j -= 1
        var v = x.item(j)
        if v > peak_height:
            break
        if v < left_min:
            left_min = v

    var right_min = peak_height
    var k = peak
    while k < n - 1:
        k += 1
        var v = x.item(k)
        if v > peak_height:
            break
        if v < right_min:
            right_min = v

    var base = left_min if left_min > right_min else right_min
    return peak_height - base


# ===----------------------------------------------------------------------=== #
# find_peaks
# ===----------------------------------------------------------------------=== #


def find_peaks[
    dtype: DType
](
    x: NDArray[dtype],
    height: Optional[Scalar[dtype]] = None,
    threshold: Optional[Scalar[dtype]] = None,
    distance: Optional[Int] = None,
    prominence: Optional[Scalar[dtype]] = None,
) raises -> PeaksResult[dtype] where dtype.is_floating_point():
    """Finds local maxima (peaks) in a 1-D signal.

    Example: result = find_peaks(x, height=0.0, distance=5)

    Local maxima are detected first (flat-topped plateaus count as one
    peak, at the plateau's midpoint - matching SciPy's own
    `_local_maxima_1d`), then `height`, `threshold`, `distance`, and
    `prominence` are applied as filters, in that order, each only if
    given:
    - `height`: keep peaks with `x[peak] >= height`.
    - `threshold`: keep peaks whose vertical distance to both immediate
      neighbors is `>= threshold` (`min(x[peak]-x[peak-1],
      x[peak]-x[peak+1])`).
    - `distance`: greedily keep peaks by descending height, discarding
      peaks fewer than `distance` samples from a retained peak. Equal
      heights are processed from right to left.
    - `prominence`: keep peaks with topographic prominence `>=
      prominence` (see `_peak_prominence`).

    Parameters:
        dtype: The floating-point data type.

    Args:
        x: Input 1-D signal.
        height: Minimum required peak height. Optional.
        threshold: Minimum required vertical distance to neighboring
            samples. Optional.
        distance: Minimum required horizontal distance (in samples)
            between neighboring peaks, >= 1. Optional.
        prominence: Minimum required topographic prominence. Optional.

    Returns:
        PeaksResult[dtype] with the surviving peaks' indices, heights,
        and prominences, all in ascending index order.

    Raises:
        ScijoError: If x is not 1-D.
        ScijoError: If distance is given and < 1.

    Examples:
        ```mojo
        import numojo as nm
        from scijo.signal import find_peaks
        from scijo.prelude import *

        var x = nm.fromstring[f64]("[0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0]")
        var result = find_peaks(x, height=0.5)
        # result.peaks == [1, 3, 5]
        ```
    """
    if x.ndim != 1:
        raise ScijoError.shape("x must be a 1-D array", "find_peaks")
    if distance and distance.value() < 1:
        raise ScijoError.invalid_argument("distance must be >= 1", "find_peaks")

    var n = x.size

    var peaks = List[Int]()
    if n >= 3:
        var i = 1
        var i_max = n - 1
        while i < i_max:
            if x.item(i - 1) < x.item(i):
                var i_ahead = i + 1
                while i_ahead < i_max and x.item(i_ahead) == x.item(i):
                    i_ahead += 1
                if x.item(i_ahead) < x.item(i):
                    var left_edge = i
                    var right_edge = i_ahead - 1
                    peaks.append((left_edge + right_edge) // 2)
                i = i_ahead
            else:
                i += 1

    if height:
        var h = height.value()
        var filtered = List[Int]()
        for k in range(len(peaks)):
            if x.item(peaks[k]) >= h:
                filtered.append(peaks[k])
        peaks = filtered^

    if threshold:
        var th = threshold.value()
        var filtered = List[Int]()
        for k in range(len(peaks)):
            var p = peaks[k]
            var left_diff = x.item(p) - x.item(p - 1)
            var right_diff = x.item(p) - x.item(p + 1)
            var min_diff = left_diff if left_diff < right_diff else right_diff
            if min_diff >= th:
                filtered.append(p)
        peaks = filtered^

    if distance:
        var d = distance.value()
        var m = len(peaks)
        var heights = List[Scalar[dtype]](capacity=m)
        for k in range(m):
            heights.append(x.item(peaks[k]))

        var order = List[Int](capacity=m)
        for k in range(m):
            order.append(k)
        for a in range(1, m):
            var key = order[a]
            var key_h = heights[key]
            var b = a - 1
            # Insert later peaks before earlier peaks of equal height.
            while b >= 0 and heights[order[b]] <= key_h:
                order[b + 1] = order[b]
                b -= 1
            order[b + 1] = key

        var keep = List[Bool](capacity=m)
        for _ in range(m):
            keep.append(True)
        for oi in range(m):
            var ci = order[oi]
            if not keep[ci]:
                continue
            for cj in range(m):
                if cj == ci or not keep[cj]:
                    continue
                if abs(peaks[ci] - peaks[cj]) < d:
                    keep[cj] = False

        var filtered = List[Int]()
        for k in range(m):
            if keep[k]:
                filtered.append(peaks[k])
        peaks = filtered^

    var prominences = List[Scalar[dtype]]()
    for k in range(len(peaks)):
        prominences.append(_peak_prominence(x, peaks[k], n))

    if prominence:
        var pm = prominence.value()
        var filtered_peaks = List[Int]()
        var filtered_prom = List[Scalar[dtype]]()
        for k in range(len(peaks)):
            if prominences[k] >= pm:
                filtered_peaks.append(peaks[k])
                filtered_prom.append(prominences[k])
        peaks = filtered_peaks^
        prominences = filtered_prom^

    var peak_heights = List[Scalar[dtype]]()
    for k in range(len(peaks)):
        peak_heights.append(x.item(peaks[k]))

    return PeaksResult[dtype](
        peaks=peaks^, peak_heights=peak_heights^, prominences=prominences^
    )
