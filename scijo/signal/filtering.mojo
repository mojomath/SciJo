# ===----------------------------------------------------------------------=== #
# SciJo: Signal module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Digital Filtering (`scijo.signal.filtering`)
===============================================
`lfilter`, Direct Form II Transposed application of an IIR/FIR digital
filter, and `filtfilt`, zero-phase forward-backward filtering built on top
of it.

Scoped simplification, noted explicitly rather than left as an oversight:
`lfilter` always starts from zero initial conditions and returns only `y`
- SciPy's explicit `zi`/`(y, zf)` tuple form is out of scope. `filtfilt`
only implements SciPy's defaults (`method="pad"`, `padtype="odd"`,
`padlen=3*max(len(a),len(b))`) - no `padlen`/`padtype`/`method` parameters.
"""

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core import Shape
from numojo.core.ndarray import NDArray

from scijo.errors import ScijoError

# ===----------------------------------------------------------------------=== #
# Shared helpers
# ===----------------------------------------------------------------------=== #


def _normalize_pad[
    dtype: DType
](b: NDArray[dtype], a: NDArray[dtype]) raises -> Tuple[
    NDArray[dtype],
    NDArray[dtype],
]:
    """Normalizes `b`/`a` by `a[0]` and zero-pads both to the same length.

    Args:
        b: Numerator coefficients, non-empty.
        a: Denominator coefficients, non-empty, `a[0] != 0`.

    Returns:
        `(b_n, a_n)`, both of length `max(len(a), len(b))`, with
        `a_n[0] == 1`.
    """
    var a0 = a.item(0)
    var n_a = a.size
    var n_b = b.size
    var n = n_a if n_a > n_b else n_b

    var b_n = NDArray[dtype](Shape(n))
    var a_n = NDArray[dtype](Shape(n))
    for i in range(n):
        var bv: Scalar[dtype] = 0
        if i < n_b:
            bv = b.item(i) / a0
        b_n.store(i, val=bv)
        var av: Scalar[dtype] = 0
        if i < n_a:
            av = a.item(i) / a0
        a_n.store(i, val=av)
    return b_n^, a_n^


def _lfilter_df2t[
    dtype: DType
](
    b: NDArray[dtype],
    a: NDArray[dtype],
    x: NDArray[dtype],
    var zi: List[Scalar[dtype]],
) raises -> NDArray[dtype]:
    """Applies a normalized, equal-length `(b, a)` filter via Direct Form II
    Transposed.

    Args:
        b: Numerator coefficients, already normalized (`a[0] == 1` implied)
            and zero-padded to the same length as `a`.
        a: Denominator coefficients, `a[0] == 1`, same length as `b`.
        x: Input signal, 1-D, non-empty.
        zi: Initial filter state, length `len(a) - 1`.

    Returns:
        The filtered signal `y`, same length as `x`.
    """
    var n = b.size
    var y = NDArray[dtype](Shape(x.size))
    for i in range(x.size):
        var xi = x.item(i)
        var yi: Scalar[dtype]
        if n > 1:
            yi = b.item(0) * xi + zi[0]
        else:
            yi = b.item(0) * xi
        for j in range(n - 2):
            zi[j] = b.item(j + 1) * xi + zi[j + 1] - a.item(j + 1) * yi
        if n > 1:
            zi[n - 2] = b.item(n - 1) * xi - a.item(n - 1) * yi
        y.store(i, val=yi)
    return y^


# ===----------------------------------------------------------------------=== #
# lfilter
# ===----------------------------------------------------------------------=== #


def lfilter[
    dtype: DType
](b: NDArray[dtype], a: NDArray[dtype], x: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Applies a digital IIR/FIR filter to a 1-D signal.

    Example: y = lfilter(b, a, x)

    Direct Form II Transposed, matching `scipy.signal.lfilter(b, a, x)`
    with `zi=None` (the default) - zero initial conditions, returning only
    `y`. `b`/`a` are normalized by `a[0]` internally if `a[0] != 1`.

    Parameters:
        dtype: The floating-point data type.

    Args:
        b: Numerator coefficients, 1-D, non-empty.
        a: Denominator coefficients, 1-D, non-empty, `a[0] != 0`.
        x: Input signal, 1-D, non-empty.

    Returns:
        The filtered signal, same length as `x`.

    Raises:
        ScijoError: If b, a, or x is not 1-D, or any is empty.
        ScijoError: If `a[0] == 0`.

    Examples:
        ```mojo
        import numojo as nm
        from scijo.signal import lfilter
        from scijo.prelude import *

        var b = nm.fromstring[f64]("[0.5, 0.5]")
        var a = nm.fromstring[f64]("[1.0]")
        var x = nm.fromstring[f64]("[1.0, 2.0, 3.0, 4.0]")
        var y = lfilter(b, a, x)
        ```
    """
    if b.ndim != 1 or a.ndim != 1 or x.ndim != 1:
        raise ScijoError.shape("b, a, and x must all be 1-D arrays", "lfilter")
    if b.size == 0 or a.size == 0 or x.size == 0:
        raise ScijoError.shape("b, a, and x must all be non-empty", "lfilter")
    if a.item(0) == 0:
        raise ScijoError.domain("a[0] must be non-zero", "lfilter")

    var norm_result = _normalize_pad(b, a)
    var b_n = norm_result[0].copy()
    var a_n = norm_result[1].copy()
    var n = b_n.size

    var zi = List[Scalar[dtype]]()
    for _ in range(n - 1):
        zi.append(Scalar[dtype](0))

    return _lfilter_df2t(b_n, a_n, x, zi^)


# ===----------------------------------------------------------------------=== #
# filtfilt
# ===----------------------------------------------------------------------=== #


def _lfilter_zi[
    dtype: DType
](b: NDArray[dtype], a: NDArray[dtype]) raises -> List[Scalar[dtype]]:
    """Computes the steady-state initial filter state for a step input.

    `b`/`a` must already be normalized (`a[0] == 1`) and zero-padded to
    the same length `n`. Matches `scipy.signal.lfilter_zi`'s closed-form
    recurrence `z_k = z_{k+1} + (b_k - y_inf * a_k)` (with `z_n = 0`),
    where `y_inf = sum(b) / sum(a)` is the steady-state gain.

    Args:
        b: Numerator coefficients, normalized, length `n`.
        a: Denominator coefficients, normalized, length `n`.

    Returns:
        The length-`n - 1` steady-state initial state.

    Raises:
        ScijoError: If `sum(a) == 0` (the filter has a pole at `z = 1`).
    """
    var n = b.size
    if n == 1:
        return List[Scalar[dtype]]()

    var sum_a: Scalar[dtype] = 0
    var sum_b: Scalar[dtype] = 0
    for i in range(n):
        sum_a += a.item(i)
        sum_b += b.item(i)
    if sum_a == 0:
        raise ScijoError.numerical(
            "filter is unstable (sum(a) == 0, pole at z = 1)", "filtfilt"
        )
    var y_inf = sum_b / sum_a

    var zi = List[Scalar[dtype]]()
    for _ in range(n - 1):
        zi.append(Scalar[dtype](0))

    var running = b.item(n - 1) - y_inf * a.item(n - 1)
    zi[n - 2] = running
    for k in range(n - 3, -1, -1):
        running += b.item(k + 1) - y_inf * a.item(k + 1)
        zi[k] = running
    return zi^


def _odd_ext[
    dtype: DType
](x: NDArray[dtype], edge: Int) raises -> NDArray[dtype]:
    """Extends `x` by `edge` samples on each side via odd reflection.

    Matches `scipy.signal._arraytools.odd_ext`: `out[edge-j] = 2*x[0] -
    x[j]` mirrored at the left edge, and the symmetric reflection at the
    right edge, so the extension is antisymmetric about each endpoint.

    Args:
        x: Input signal, 1-D, non-empty.
        edge: Number of samples to extend on each side.

    Returns:
        The extended signal, length `x.size + 2 * edge`.

    Raises:
        ScijoError: If `edge > x.size - 1`.
    """
    var L = x.size
    if edge > L - 1:
        raise ScijoError.shape(
            "x must be longer than the filter's padding length", "filtfilt"
        )

    var out = NDArray[dtype](Shape(L + 2 * edge))
    var x0 = x.item(0)
    var xend = x.item(L - 1)
    for j in range(edge):
        out.store(j, val=2 * x0 - x.item(edge - j))
    for i in range(L):
        out.store(edge + i, val=x.item(i))
    for j in range(edge):
        out.store(edge + L + j, val=2 * xend - x.item(L - 2 - j))
    return out^


def filtfilt[
    dtype: DType
](b: NDArray[dtype], a: NDArray[dtype], x: NDArray[dtype]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    """Applies a digital filter forward and backward for zero phase distortion.

    Example: y = filtfilt(b, a, x)

    Matches `scipy.signal.filtfilt(b, a, x)`'s defaults: odd-reflection
    padding by `3 * max(len(a), len(b))` samples on each side, steady-state
    initial conditions (`lfilter_zi`) scaled by each pass's first sample,
    then the padding is trimmed from the result.

    Parameters:
        dtype: The floating-point data type.

    Args:
        b: Numerator coefficients, 1-D, non-empty.
        a: Denominator coefficients, 1-D, non-empty, `a[0] != 0`.
        x: Input signal, 1-D, longer than `3 * max(len(a), len(b))`.

    Returns:
        The zero-phase filtered signal, same length as `x`.

    Raises:
        ScijoError: If b, a, or x is not 1-D, or any is empty.
        ScijoError: If `a[0] == 0`, or the filter is unstable (`sum(a) == 0`).
        ScijoError: If `x` is not longer than the required padding length.

    Examples:
        ```mojo
        import numojo as nm
        from scijo.signal import butter, filtfilt
        from scijo.prelude import *

        var coeffs = butter(3, 0.3)
        var x = nm.fromstring[f64](
            "[1.0, 2.0, 1.5, 0.5, -0.5, -1.0, 0.0, 1.0, 2.0, 1.0, 0.0, -1.0,"
            " -0.5, 0.5, 1.0]"
        )
        var y = filtfilt(coeffs.b, coeffs.a, x)
        ```
    """
    if b.ndim != 1 or a.ndim != 1 or x.ndim != 1:
        raise ScijoError.shape("b, a, and x must all be 1-D arrays", "filtfilt")
    if b.size == 0 or a.size == 0 or x.size == 0:
        raise ScijoError.shape("b, a, and x must all be non-empty", "filtfilt")
    if a.item(0) == 0:
        raise ScijoError.domain("a[0] must be non-zero", "filtfilt")

    var norm_result = _normalize_pad(b, a)
    var b_n = norm_result[0].copy()
    var a_n = norm_result[1].copy()
    var n = b_n.size
    var edge = 3 * n

    if x.size <= edge:
        raise ScijoError.shape(
            "x must be longer than 3 * max(len(a), len(b))", "filtfilt"
        )

    var ext = _odd_ext(x, edge)
    var zi = _lfilter_zi(b_n, a_n)

    var zi_fwd = List[Scalar[dtype]]()
    for v in zi:
        zi_fwd.append(v * ext.item(0))
    var y = _lfilter_df2t(b_n, a_n, ext, zi_fwd^)

    var y_rev = NDArray[dtype](Shape(y.size))
    for i in range(y.size):
        y_rev.store(i, val=y.item(y.size - 1 - i))

    var zi_bwd = List[Scalar[dtype]]()
    for v in zi:
        zi_bwd.append(v * y_rev.item(0))
    var y2 = _lfilter_df2t(b_n, a_n, y_rev, zi_bwd^)

    var out = NDArray[dtype](Shape(x.size))
    for i in range(x.size):
        out.store(i, val=y2.item(y2.size - 1 - (edge + i)))
    return out^
