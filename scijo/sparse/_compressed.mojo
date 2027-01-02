# ===----------------------------------------------------------------------=== #
# SciJo: Sparse module - shared compressed-storage kernels
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Compressed-Storage Kernels (`scijo.sparse._compressed`)
==========================================================
Internal kernels shared by `CSRArray` and `CSCArray`.

Both formats store a "major" axis (rows for CSR, columns for CSC) as a
pointer array `indptr` and the "minor" axis as `indices`. A CSC matrix of
`A` has exactly the storage of a CSR matrix of `A^T`, so every kernel here
is written once over `(indptr, indices, data)` and called by both formats.

References:
    - Saad, Y. (2003). Iterative Methods for Sparse Linear Systems, 2nd ed.
      SIAM. Chapter 3 (sparse storage formats and basic operations).
    - Davis, T. A. (2006). Direct Methods for Sparse Linear Systems. SIAM.
      Chapter 2 (compressed-column storage, transpose, and duplicate
      assembly).
    - Gustavson, F. G. (1978). Two Fast Algorithms for Sparse Matrices:
      Multiplication and Permuted Transposition. ACM Transactions on
      Mathematical Software, 4(3), 250-269. DOI: 10.1145/355791.355796.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import isinf, isnan, sqrt

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core import Shape
from numojo.core.ndarray import NDArray
from numojo.routines.creation import zeros

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.errors import ScijoError


struct _Compressed[dtype: DType](Movable):
    """Owned `(indptr, indices, data)` triple produced by the kernels.

    Parameters:
        dtype: The floating-point data type.
    """

    var indptr: List[Int]
    """Major-axis pointer array of length `n_major + 1`."""
    var indices: List[Int]
    """Minor-axis index of each stored entry."""
    var data: List[Scalar[Self.dtype]]
    """Value of each stored entry."""

    def __init__(
        out self,
        var indptr: List[Int],
        var indices: List[Int],
        var data: List[Scalar[Self.dtype]],
    ):
        """Wrap already-built compressed arrays.

        Args:
            indptr: Major-axis pointer array.
            indices: Minor-axis indices.
            data: Stored values.
        """
        self.indptr = indptr^
        self.indices = indices^
        self.data = data^

    def take(
        deinit self,
    ) -> Tuple[List[Int], List[Int], List[Scalar[Self.dtype]]]:
        """Consume the storage, returning `(indptr, indices, data)`.

        Returns:
            The three owned arrays.
        """
        return (self.indptr^, self.indices^, self.data^)


# ===----------------------------------------------------------------------=== #
# Validation
# ===----------------------------------------------------------------------=== #


def _validate_compressed[
    dtype: DType
](
    nrows: Int,
    ncols: Int,
    n_major: Int,
    n_minor: Int,
    indptr: List[Int],
    indices: List[Int],
    data: List[Scalar[dtype]],
    major_name: String,
    minor_name: String,
    fname: String,
) raises:
    """Check the structural invariants of compressed storage.

    Parameters:
        dtype: The floating-point data type.

    Args:
        nrows: Number of rows.
        ncols: Number of columns.
        n_major: Length of the major axis (`nrows` for CSR, `ncols` for CSC).
        n_minor: Length of the minor axis.
        indptr: Major-axis pointer array.
        indices: Minor-axis indices.
        data: Stored values.
        major_name: Label for the major axis in messages ("row"/"column").
        minor_name: Label for the minor axis in messages.
        fname: Function name reported as the error location.

    Raises:
        ScijoError: `shape` for negative dimensions or inconsistent lengths,
            `invalid_argument` for a malformed `indptr`, and `index` for an
            out-of-range minor index.
    """
    if nrows < 0 or ncols < 0:
        raise ScijoError.shape(
            "Dimensions must be non-negative, got ("
            + String(nrows)
            + ", "
            + String(ncols)
            + ")",
            fname,
        )
    if len(indptr) != n_major + 1:
        raise ScijoError.shape(
            "indptr must have length n_"
            + major_name
            + "s + 1 = "
            + String(n_major + 1)
            + ", got "
            + String(len(indptr)),
            fname,
        )
    if indptr[0] != 0:
        raise ScijoError.invalid_argument(
            "indptr[0] must be 0, got " + String(indptr[0]), fname
        )
    for i in range(n_major):
        if indptr[i] > indptr[i + 1]:
            raise ScijoError.invalid_argument(
                "indptr must be non-decreasing; indptr["
                + String(i)
                + "] = "
                + String(indptr[i])
                + " > indptr["
                + String(i + 1)
                + "] = "
                + String(indptr[i + 1]),
                fname,
            )
    if len(indices) != len(data):
        raise ScijoError.shape(
            "indices and data must have equal length, got "
            + String(len(indices))
            + " and "
            + String(len(data)),
            fname,
        )
    if indptr[n_major] != len(data):
        raise ScijoError.invalid_argument(
            "indptr[-1] must equal nnz = "
            + String(len(data))
            + ", got "
            + String(indptr[n_major]),
            fname,
        )
    for p in range(len(indices)):
        var j = indices[p]
        if j < 0 or j >= n_minor:
            raise ScijoError.index(
                minor_name
                + " index "
                + String(j)
                + " out of range [0, "
                + String(n_minor)
                + ")",
                fname,
            )


def _check_vector[
    dtype: DType
](x: NDArray[dtype], n: Int, fname: String) raises:
    """Validate that `x` is a 1-D vector of length `n`.

    After this check the kernels read `x` with `unsafe_load(i)` for
    `i in [0, n)`, which for a 1-D array addresses the same element as
    `x.item(i)` without the per-element bounds check.

    Parameters:
        dtype: The floating-point data type.

    Args:
        x: Input vector.
        n: Required length.
        fname: Function name reported as the error location.

    Raises:
        ScijoError: `shape` if `x` is not 1-D of length `n`.
    """
    if x.ndim != 1:
        raise ScijoError.shape(
            "Expected a 1-D vector, got ndim=" + String(x.ndim), fname
        )
    if x.shape[0] != n:
        raise ScijoError.shape(
            "Dimension mismatch: operator expects a vector of length "
            + String(n)
            + ", got "
            + String(x.shape[0]),
            fname,
        )


def _check_matmat_rhs[
    dtype: DType
](
    b: NDArray[dtype], nrows: Int, ncols: Int, n_inner: Int, fname: String
) raises:
    """Validate the dense right-hand side of a matrix-matrix product.

    Parameters:
        dtype: The floating-point data type.

    Args:
        b: The dense operand.
        nrows: Rows of the operator (for the error message).
        ncols: Columns of the operator (for the error message).
        n_inner: Required number of rows of `b`.
        fname: Function name reported as the error location.

    Raises:
        ScijoError: `shape` if `b` is not 2-D or `b.shape[0] != n_inner`.
    """
    _check_dense_2d[dtype](b, fname)
    if b.shape[0] != n_inner:
        raise ScijoError.shape(
            "Dimension mismatch: operator is ("
            + String(nrows)
            + ", "
            + String(ncols)
            + "), B has "
            + String(b.shape[0])
            + " rows, expected "
            + String(n_inner),
            fname,
        )


def _list_to_vector[
    dtype: DType
](values: List[Scalar[dtype]]) raises -> NDArray[dtype]:
    """Copy a `List` into a new 1-D `NDArray`.

    Parameters:
        dtype: The floating-point data type.

    Args:
        values: Entries of the vector.

    Returns:
        A 1-D array holding `values`.
    """
    var n = len(values)
    var y = zeros[dtype](Shape(n))
    for i in range(n):
        y.itemset(i, values[i])
    return y^


def _check_dense_2d[dtype: DType](a: NDArray[dtype], fname: String) raises:
    """Require a 2-D dense array.

    Parameters:
        dtype: The floating-point data type.

    Args:
        a: Input array.
        fname: Function name reported as the error location.

    Raises:
        ScijoError: `shape` if `a` is not 2-D.
    """
    if a.ndim != 2:
        raise ScijoError.shape(
            "Expected a 2-D array, got ndim=" + String(a.ndim), fname
        )


def _check_tol[dtype: DType](tol: Scalar[dtype], fname: String) raises:
    """Require a non-negative, non-NaN drop tolerance.

    Parameters:
        dtype: The floating-point data type.

    Args:
        tol: Drop tolerance.
        fname: Function name reported as the error location.

    Raises:
        ScijoError: `invalid_argument` if `tol` is negative or NaN.
    """
    if not (tol >= 0):
        raise ScijoError.invalid_argument(
            "tol must be non-negative, got " + String(tol), fname
        )


def _keep[dtype: DType](v: Scalar[dtype], tol: Scalar[dtype]) -> Bool:
    """Return whether a dense entry is stored by `from_dense`.

    Written as `not (|v| <= tol)` so that NaN entries are kept, matching
    SciPy, which treats NaN as a nonzero.

    Parameters:
        dtype: The floating-point data type.

    Args:
        v: Dense entry.
        tol: Drop tolerance.

    Returns:
        True if `v` should be stored.
    """
    return not (abs(v) <= tol)


def _diag_length(nrows: Int, ncols: Int, k: Int) -> Int:
    """Length of diagonal `k` of an `nrows x ncols` matrix (0 if empty).

    Args:
        nrows: Number of rows.
        ncols: Number of columns.
        k: Diagonal offset (`k > 0` above the main diagonal).

    Returns:
        The number of positions on diagonal `k`.
    """
    var length: Int
    if k >= 0:
        length = min(nrows, ncols - k)
    else:
        length = min(nrows + k, ncols)
    return max(length, 0)


# ===----------------------------------------------------------------------=== #
# Structure: compression, transpose, canonicalization
# ===----------------------------------------------------------------------=== #


def _compress[
    dtype: DType
](
    n_major: Int,
    n_minor: Int,
    major: List[Int],
    minor: List[Int],
    data: List[Scalar[dtype]],
    merge: Bool,
) -> _Compressed[dtype]:
    """Compress coordinate triplets, sorting minor indices within each major.

    Two stable counting-sort passes, first by minor and then by major index,
    leave every major slice sorted by minor index in
    `O(nnz + n_major + n_minor)` time without a comparison sort. When
    `merge` is True, adjacent entries with the same coordinates are then
    summed (explicit zeros produced by the sum are kept, as in SciPy).

    Parameters:
        dtype: The floating-point data type.

    Args:
        n_major: Length of the major axis.
        n_minor: Length of the minor axis.
        major: Major index of each entry, in `[0, n_major)`.
        minor: Minor index of each entry, in `[0, n_minor)`.
        data: Value of each entry.
        merge: Whether to sum duplicate coordinates.

    Returns:
        Compressed storage with sorted minor indices per major slice.
    """
    var nnz = len(data)

    var next_minor = List[Int](length=n_minor + 1, fill=0)
    for k in range(nnz):
        next_minor[minor[k] + 1] += 1
    for j in range(n_minor):
        next_minor[j + 1] += next_minor[j]
    var order = List[Int](length=nnz, fill=0)
    for k in range(nnz):
        var j = minor[k]
        order[next_minor[j]] = k
        next_minor[j] += 1

    var indptr = List[Int](length=n_major + 1, fill=0)
    for k in range(nnz):
        indptr[major[k] + 1] += 1
    for i in range(n_major):
        indptr[i + 1] += indptr[i]
    var next_major = indptr.copy()
    var indices = List[Int](length=nnz, fill=0)
    var values = List[Scalar[dtype]](length=nnz, fill=0)
    for t in range(nnz):
        var k = order[t]
        var i = major[k]
        var p = next_major[i]
        indices[p] = minor[k]
        values[p] = data[k]
        next_major[i] += 1

    var result = _Compressed[dtype](indptr^, indices^, values^)
    if merge:
        _merge_sorted_duplicates(n_major, result)
    return result^


def _merge_sorted_duplicates[
    dtype: DType
](n_major: Int, mut c: _Compressed[dtype]):
    """Sum adjacent equal minor indices within each (sorted) major slice.

    Parameters:
        dtype: The floating-point data type.

    Args:
        n_major: Length of the major axis.
        c: Compressed storage with sorted minor indices, updated in place.
    """
    var w = 0
    for i in range(n_major):
        var start = c.indptr[i]
        var end = c.indptr[i + 1]
        c.indptr[i] = w
        var p = start
        while p < end:
            var j = c.indices[p]
            var v = c.data[p]
            p += 1
            while p < end and c.indices[p] == j:
                v += c.data[p]
                p += 1
            c.indices[w] = j
            c.data[w] = v
            w += 1
    c.indptr[n_major] = w
    c.indices.shrink(w)
    c.data.shrink(w)


def _expand_major(n_major: Int, indptr: List[Int]) -> List[Int]:
    """Expand a pointer array into the major index of every stored entry.

    Args:
        n_major: Length of the major axis.
        indptr: Major-axis pointer array.

    Returns:
        A list of length `nnz` with the major index of each entry.
    """
    var out = List[Int](capacity=indptr[n_major])
    for i in range(n_major):
        for _ in range(indptr[i], indptr[i + 1]):
            out.append(i)
    return out^


def _is_sorted(
    n_major: Int, indptr: List[Int], indices: List[Int], strict: Bool
) -> Bool:
    """Check whether minor indices are sorted within every major slice.

    Args:
        n_major: Length of the major axis.
        indptr: Major-axis pointer array.
        indices: Minor-axis indices.
        strict: If True, require strictly increasing indices (no duplicates).

    Returns:
        True if every slice is sorted (strictly, when `strict` is set).
    """
    for i in range(n_major):
        for p in range(indptr[i] + 1, indptr[i + 1]):
            if strict:
                if indices[p - 1] >= indices[p]:
                    return False
            elif indices[p - 1] > indices[p]:
                return False
    return True


def _transpose[
    dtype: DType
](
    n_major: Int,
    n_minor: Int,
    indptr: List[Int],
    indices: List[Int],
    data: List[Scalar[dtype]],
) -> _Compressed[dtype]:
    """Swap the major and minor axes by a single counting-sort pass.

    Scanning major slices in order makes the output's minor indices (the old
    major indices) sorted within each new major slice. Duplicates in the
    input are preserved. Runs in `O(nnz + n_major + n_minor)`; this is the
    permuted-transposition scheme of Gustavson (1978).

    Parameters:
        dtype: The floating-point data type.

    Args:
        n_major: Length of the input major axis.
        n_minor: Length of the input minor axis.
        indptr: Input major-axis pointer array.
        indices: Input minor-axis indices.
        data: Input values.

    Returns:
        Compressed storage over the swapped axes.
    """
    var nnz = len(data)
    var out_ptr = List[Int](length=n_minor + 1, fill=0)
    for p in range(nnz):
        out_ptr[indices[p] + 1] += 1
    for j in range(n_minor):
        out_ptr[j + 1] += out_ptr[j]
    var next = out_ptr.copy()
    var out_idx = List[Int](length=nnz, fill=0)
    var out_data = List[Scalar[dtype]](length=nnz, fill=0)
    for i in range(n_major):
        for p in range(indptr[i], indptr[i + 1]):
            var j = indices[p]
            var q = next[j]
            out_idx[q] = i
            out_data[q] = data[p]
            next[j] += 1
    return _Compressed[dtype](out_ptr^, out_idx^, out_data^)


def _canonical[
    dtype: DType
](
    n_major: Int,
    n_minor: Int,
    indptr: List[Int],
    indices: List[Int],
    data: List[Scalar[dtype]],
) -> _Compressed[dtype]:
    """Return a canonical (sorted, duplicate-free) copy of compressed storage.

    Parameters:
        dtype: The floating-point data type.

    Args:
        n_major: Length of the major axis.
        n_minor: Length of the minor axis.
        indptr: Major-axis pointer array.
        indices: Minor-axis indices.
        data: Stored values.

    Returns:
        Canonical compressed storage of the same matrix.
    """
    if _is_sorted(n_major, indptr, indices, strict=True):
        return _Compressed[dtype](indptr.copy(), indices.copy(), data.copy())
    return _compress[dtype](
        n_major,
        n_minor,
        _expand_major(n_major, indptr),
        indices,
        data,
        merge=True,
    )


def _canonical_transpose[
    dtype: DType
](
    n_major: Int,
    n_minor: Int,
    indptr: List[Int],
    indices: List[Int],
    data: List[Scalar[dtype]],
) -> _Compressed[dtype]:
    """Return canonical storage with the major and minor axes swapped.

    Parameters:
        dtype: The floating-point data type.

    Args:
        n_major: Length of the input major axis.
        n_minor: Length of the input minor axis.
        indptr: Input major-axis pointer array.
        indices: Input minor-axis indices.
        data: Input values.

    Returns:
        Canonical compressed storage over the swapped axes.
    """
    var t = _transpose[dtype](n_major, n_minor, indptr, indices, data)
    if not _is_sorted(n_major, indptr, indices, strict=True):
        _merge_sorted_duplicates(n_minor, t)
    return t^


def _eliminate_zeros[dtype: DType](n_major: Int, mut c: _Compressed[dtype]):
    """Drop stored entries equal to zero, compacting storage in place.

    Parameters:
        dtype: The floating-point data type.

    Args:
        n_major: Length of the major axis.
        c: Compressed storage, updated in place.
    """
    var w = 0
    for i in range(n_major):
        var start = c.indptr[i]
        var end = c.indptr[i + 1]
        c.indptr[i] = w
        for p in range(start, end):
            if c.data[p] != 0:
                c.indices[w] = c.indices[p]
                c.data[w] = c.data[p]
                w += 1
    c.indptr[n_major] = w
    c.indices.shrink(w)
    c.data.shrink(w)


# ===----------------------------------------------------------------------=== #
# Element access
# ===----------------------------------------------------------------------=== #


def _get[
    dtype: DType
](
    indptr: List[Int],
    indices: List[Int],
    data: List[Scalar[dtype]],
    i: Int,
    j: Int,
) -> Scalar[dtype]:
    """Return the value at major index `i`, minor index `j`.

    Scans only the slice `indptr[i]:indptr[i + 1]`, summing any duplicates,
    so the cost is `O(nnz in slice)` whether or not the storage is sorted.

    Parameters:
        dtype: The floating-point data type.

    Args:
        indptr: Major-axis pointer array.
        indices: Minor-axis indices.
        data: Stored values.
        i: Major index (already bounds-checked).
        j: Minor index (already bounds-checked).

    Returns:
        The matrix entry, or zero if it is not stored.
    """
    var total: Scalar[dtype] = 0
    for p in range(indptr[i], indptr[i + 1]):
        if indices[p] == j:
            total += data[p]
    return total


def _diagonal[
    dtype: DType
](
    nrows: Int,
    ncols: Int,
    n_major: Int,
    indptr: List[Int],
    indices: List[Int],
    data: List[Scalar[dtype]],
    k: Int,
    row_major: Bool,
) -> List[Scalar[dtype]]:
    """Extract diagonal `k` (`col - row == k`), summing any duplicates.

    Entry `(r, c)` on diagonal `k` lands at position `min(r, c)`.

    Parameters:
        dtype: The floating-point data type.

    Args:
        nrows: Number of rows.
        ncols: Number of columns.
        n_major: Length of the major axis.
        indptr: Major-axis pointer array.
        indices: Minor-axis indices.
        data: Stored values.
        k: Diagonal offset.
        row_major: True for CSR storage, False for CSC.

    Returns:
        The diagonal values (length 0 if `k` is out of range).
    """
    var out = List[Scalar[dtype]](length=_diag_length(nrows, ncols, k), fill=0)
    if len(out) == 0:
        return out^
    for a in range(n_major):
        for p in range(indptr[a], indptr[a + 1]):
            var r = a if row_major else indices[p]
            var c = indices[p] if row_major else a
            if c - r == k:
                out[min(r, c)] += data[p]
    return out^


def _trace[
    dtype: DType
](
    n_major: Int,
    indptr: List[Int],
    indices: List[Int],
    data: List[Scalar[dtype]],
) -> Scalar[dtype]:
    """Sum the stored entries on the main diagonal.

    Parameters:
        dtype: The floating-point data type.

    Args:
        n_major: Length of the major axis.
        indptr: Major-axis pointer array.
        indices: Minor-axis indices.
        data: Stored values.

    Returns:
        The trace.
    """
    var total: Scalar[dtype] = 0
    for i in range(n_major):
        for p in range(indptr[i], indptr[i + 1]):
            if indices[p] == i:
                total += data[p]
    return total


# ===----------------------------------------------------------------------=== #
# Products
# ===----------------------------------------------------------------------=== #


def _major_dot[
    dtype: DType
](
    n_major: Int,
    indptr: List[Int],
    indices: List[Int],
    data: List[Scalar[dtype]],
    x: NDArray[dtype],
) raises -> NDArray[dtype]:
    """Compute `y[i] = sum_p data[p] * x[indices[p]]` over each major slice.

    This is `A @ x` for CSR and `A^T @ x` for CSC. `x` must already be
    validated as 1-D of length `n_minor` (see `_check_vector`); it is read
    in place and `y` is written in place, with no intermediate copies.

    Parameters:
        dtype: The floating-point data type.

    Args:
        n_major: Length of the major axis.
        indptr: Major-axis pointer array.
        indices: Minor-axis indices, each in `[0, n_minor)`.
        data: Stored values.
        x: Validated 1-D vector of length `n_minor`.

    Returns:
        Vector of length `n_major`.
    """
    var y = zeros[dtype](Shape(n_major))
    for i in range(n_major):
        var acc: Scalar[dtype] = 0
        for p in range(indptr[i], indptr[i + 1]):
            acc += data[p] * x.unsafe_load(indices[p])
        y.unsafe_store(i, acc)
    return y^


def _minor_axpy[
    dtype: DType
](
    n_major: Int,
    n_minor: Int,
    indptr: List[Int],
    indices: List[Int],
    data: List[Scalar[dtype]],
    x: NDArray[dtype],
) raises -> NDArray[dtype]:
    """Compute `y[indices[p]] += data[p] * x[i]` over each major slice `i`.

    This is `A^T @ x` for CSR and `A @ x` for CSC. `x[i]` is read once per
    slice and `y` is accumulated in place.

    Parameters:
        dtype: The floating-point data type.

    Args:
        n_major: Length of the major axis.
        n_minor: Length of the minor axis.
        indptr: Major-axis pointer array.
        indices: Minor-axis indices, each in `[0, n_minor)`.
        data: Stored values.
        x: Validated 1-D vector of length `n_major`.

    Returns:
        Vector of length `n_minor`.
    """
    var y = zeros[dtype](Shape(n_minor))
    for i in range(n_major):
        var xi = x.unsafe_load(i)
        for p in range(indptr[i], indptr[i + 1]):
            var j = indices[p]
            y.unsafe_store(j, y.unsafe_load(j) + data[p] * xi)
    return y^


def _major_gemm[
    dtype: DType
](
    n_major: Int,
    indptr: List[Int],
    indices: List[Int],
    data: List[Scalar[dtype]],
    b: NDArray[dtype],
) raises -> NDArray[dtype]:
    """Compute `C[i, :] = sum_p data[p] * B[indices[p], :]` (sparse x dense).

    This is `A @ B` for CSR and `A^T @ B` for CSC. `b` must already be
    validated as 2-D with `n_minor` rows; it is read with `item(k, j)`, so
    any memory layout is accepted. `C` is a fresh C-contiguous array,
    written in place at flat index `i * n + j`.

    Parameters:
        dtype: The floating-point data type.

    Args:
        n_major: Length of the major axis.
        indptr: Major-axis pointer array.
        indices: Minor-axis indices.
        data: Stored values.
        b: Validated dense `(n_minor, n)` operand.

    Returns:
        The dense `(n_major, n)` product.
    """
    var n = b.shape[1]
    var out = zeros[dtype](Shape(n_major, n))
    for i in range(n_major):
        var base = i * n
        for p in range(indptr[i], indptr[i + 1]):
            var k = indices[p]
            var a_ik = data[p]
            for j in range(n):
                out.unsafe_store(
                    base + j, out.unsafe_load(base + j) + a_ik * b.item(k, j)
                )
    return out^


def _minor_gemm[
    dtype: DType
](
    n_major: Int,
    n_minor: Int,
    indptr: List[Int],
    indices: List[Int],
    data: List[Scalar[dtype]],
    b: NDArray[dtype],
) raises -> NDArray[dtype]:
    """Compute `C[indices[p], :] += data[p] * B[i, :]` (sparse x dense).

    This is `A^T @ B` for CSR and `A @ B` for CSC. Row `i` of `B` is read
    once into a buffer and scattered into the rows of `C` it touches.

    Parameters:
        dtype: The floating-point data type.

    Args:
        n_major: Length of the major axis.
        n_minor: Length of the minor axis.
        indptr: Major-axis pointer array.
        indices: Minor-axis indices.
        data: Stored values.
        b: Validated dense `(n_major, n)` operand.

    Returns:
        The dense `(n_minor, n)` product.
    """
    var n = b.shape[1]
    var out = zeros[dtype](Shape(n_minor, n))
    var b_row = List[Scalar[dtype]](length=n, fill=0)
    for i in range(n_major):
        if indptr[i] == indptr[i + 1]:
            continue
        for j in range(n):
            b_row[j] = b.item(i, j)
        for p in range(indptr[i], indptr[i + 1]):
            var base = indices[p] * n
            var a = data[p]
            for j in range(n):
                out.unsafe_store(
                    base + j, out.unsafe_load(base + j) + a * b_row[j]
                )
    return out^


def _spgemm[
    dtype: DType
](
    n_major: Int,
    n_minor_out: Int,
    a_ptr: List[Int],
    a_idx: List[Int],
    a_data: List[Scalar[dtype]],
    b_ptr: List[Int],
    b_idx: List[Int],
    b_data: List[Scalar[dtype]],
) -> _Compressed[dtype]:
    """Sparse product by Gustavson's row-by-row algorithm.

    Computes slice `i` of the result as `sum_p A[i, k_p] * B[k_p, :]`, with
    `A` and `B` in the same compressed orientation: for CSR this is `A @ B`;
    passing `(B^T, A^T)` storage (i.e. two CSC matrices swapped) gives the
    CSC storage of `A @ B`.

    A dense accumulator `work` and integer `marker` array of length
    `n_minor_out` are reused across slices; only the touched positions are
    sorted and reset, so the cost is `O(flops + nnz(C) log d)` rather than
    `O(n_major * n_minor_out)` (Gustavson 1978). Exact zeros in the result,
    such as from cancellation, are not stored (matching SciPy).

    Parameters:
        dtype: The floating-point data type.

    Args:
        n_major: Major length of `A` (and of the result).
        n_minor_out: Minor length of `B` (and of the result).
        a_ptr: Pointer array of `A`.
        a_idx: Minor indices of `A` (major indices into `B`).
        a_data: Values of `A`.
        b_ptr: Pointer array of `B`.
        b_idx: Minor indices of `B`.
        b_data: Values of `B`.

    Returns:
        Canonical compressed storage of the product.
    """
    var work = List[Scalar[dtype]](length=n_minor_out, fill=0)
    var marker = List[Int](length=n_minor_out, fill=-1)
    var row_cols = List[Int]()
    var indptr = List[Int](length=n_major + 1, fill=0)
    var indices = List[Int]()
    var data = List[Scalar[dtype]]()
    for i in range(n_major):
        row_cols.clear()
        for p in range(a_ptr[i], a_ptr[i + 1]):
            var k = a_idx[p]
            var a_ik = a_data[p]
            for q in range(b_ptr[k], b_ptr[k + 1]):
                var j = b_idx[q]
                if marker[j] != i:
                    marker[j] = i
                    row_cols.append(j)
                work[j] += a_ik * b_data[q]
        sort(row_cols)
        for t in range(len(row_cols)):
            var j = row_cols[t]
            if work[j] != 0:
                indices.append(j)
                data.append(work[j])
            work[j] = 0
        indptr[i + 1] = len(indices)
    return _Compressed[dtype](indptr^, indices^, data^)


def _binop[
    dtype: DType
](
    n_major: Int,
    a: _Compressed[dtype],
    b: _Compressed[dtype],
    subtract: Bool,
) -> _Compressed[dtype]:
    """Elementwise `A + B` or `A - B` of two canonical matrices.

    Each major slice is combined with a two-pointer merge of the sorted
    minor indices, in `O(nnz_i(A) + nnz_i(B))`. Exact zeros in the result
    are not stored (matching SciPy).

    Parameters:
        dtype: The floating-point data type.

    Args:
        n_major: Length of the major axis.
        a: Canonical storage of `A`.
        b: Canonical storage of `B` (same shape as `A`).
        subtract: If True compute `A - B`, otherwise `A + B`.

    Returns:
        Canonical compressed storage of the result.
    """
    var sign: Scalar[dtype] = -1 if subtract else 1
    var indptr = List[Int](length=n_major + 1, fill=0)
    var indices = List[Int]()
    var data = List[Scalar[dtype]]()
    for i in range(n_major):
        var p = a.indptr[i]
        var p_end = a.indptr[i + 1]
        var q = b.indptr[i]
        var q_end = b.indptr[i + 1]
        while p < p_end or q < q_end:
            var j: Int
            var v: Scalar[dtype]
            if q >= q_end or (p < p_end and a.indices[p] < b.indices[q]):
                j = a.indices[p]
                v = a.data[p]
                p += 1
            elif p >= p_end or b.indices[q] < a.indices[p]:
                j = b.indices[q]
                v = sign * b.data[q]
                q += 1
            else:
                j = a.indices[p]
                v = a.data[p] + sign * b.data[q]
                p += 1
                q += 1
            if v != 0:
                indices.append(j)
                data.append(v)
        indptr[i + 1] = len(indices)
    return _Compressed[dtype](indptr^, indices^, data^)


def _scale[
    dtype: DType
](data: List[Scalar[dtype]], alpha: Scalar[dtype]) -> List[Scalar[dtype]]:
    """Return `alpha * data`, keeping the sparsity structure.

    Parameters:
        dtype: The floating-point data type.

    Args:
        data: Stored values.
        alpha: Scale factor.

    Returns:
        The scaled values.
    """
    var out = List[Scalar[dtype]](capacity=len(data))
    for p in range(len(data)):
        out.append(alpha * data[p])
    return out^


# ===----------------------------------------------------------------------=== #
# Norms
# ===----------------------------------------------------------------------=== #


def _nan_max[dtype: DType](a: Scalar[dtype], b: Scalar[dtype]) -> Scalar[dtype]:
    """Maximum of `a` and `b` that propagates NaN from either argument.

    Parameters:
        dtype: The floating-point data type.

    Args:
        a: Running maximum (may already be NaN).
        b: Candidate value.

    Returns:
        NaN if either input is NaN, otherwise `max(a, b)`.
    """
    if isnan(a) or isnan(b):
        return a + b
    return a if a >= b else b


def _norm[
    dtype: DType
](
    n_major: Int,
    n_minor: Int,
    c: _Compressed[dtype],
    ord: String,
    row_major: Bool,
    fname: String,
) raises -> Scalar[dtype]:
    """Frobenius, max-absolute-row-sum, or max-absolute-column-sum norm.

    `c` must be canonical: with duplicates, `|a| + |b|` would be summed in
    place of `|a + b|`.

    Parameters:
        dtype: The floating-point data type.

    Args:
        n_major: Length of the major axis.
        n_minor: Length of the minor axis.
        c: Canonical compressed storage.
        ord: One of `"fro"`, `"1"`, `"inf"`.
        row_major: True for CSR storage, False for CSC.
        fname: Function name reported as the error location.

    Returns:
        The requested norm (0 for an empty matrix). NaN entries give NaN
        and infinite entries give inf, as in SciPy.

    Raises:
        ScijoError: `invalid_argument` if `ord` is not supported.
    """
    if ord != "fro" and ord != "1" and ord != "inf":
        raise ScijoError.invalid_argument(
            "Unsupported ord '" + ord + "'; use 'fro', '1', or 'inf'.", fname
        )
    if ord == "fro":
        # Scale by max |a_k| before squaring so entries near the overflow
        # threshold (|a| > ~1e154 in float64) do not overflow to inf:
        # ||A||_F = s * sqrt(sum((a_k / s)^2)), with s = max |a_k|.
        var scale: Scalar[dtype] = 0
        for p in range(len(c.data)):
            var a = abs(c.data[p])
            if isnan(a):
                return a
            if a > scale:
                scale = a
        if scale == 0 or isinf(scale):
            return scale
        var total: Scalar[dtype] = 0
        for p in range(len(c.data)):
            var r = c.data[p] / scale
            total += r * r
        return scale * sqrt(total)
    var along_major = (ord == "inf") == row_major
    var best: Scalar[dtype] = 0
    if along_major:
        for i in range(n_major):
            var s: Scalar[dtype] = 0
            for p in range(c.indptr[i], c.indptr[i + 1]):
                s += abs(c.data[p])
            best = _nan_max(best, s)
    else:
        var sums = List[Scalar[dtype]](length=n_minor, fill=0)
        for p in range(len(c.data)):
            sums[c.indices[p]] += abs(c.data[p])
        for j in range(n_minor):
            best = _nan_max(best, sums[j])
    return best
