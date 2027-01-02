# ===----------------------------------------------------------------------=== #
# SciJo: Sparse module - convenience constructors
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Sparse Constructors (`scijo.sparse.constructors`)
====================================================
Build common sparse matrices directly in canonical CSR form: identity and
shifted-identity matrices, matrices from diagonals, and block-diagonal
stacks. Semantics follow `scipy.sparse.eye`, `identity`, `diags`, and
`block_diag`.
"""

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core.ndarray import NDArray

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.errors import ScijoError
from scijo.sparse._compressed import (
    _canonical,
    _compress,
)
from scijo.sparse.csr import CSRArray


def eye[
    dtype: DType = DType.float64
](m: Int, n: Int = -1, k: Int = 0) raises -> CSRArray[dtype]:
    """Return an `m x n` sparse matrix with ones on diagonal `k`.

    Parameters:
        dtype: The floating-point data type.

    Args:
        m: Number of rows, `m >= 0`.
        n: Number of columns; a negative value means `n = m`.
        k: Diagonal offset; `k > 0` above, `k < 0` below the main diagonal.
            An out-of-range `k` gives an all-zero matrix.

    Returns:
        The canonical CSR matrix.

    Raises:
        ScijoError: `shape` if `m < 0`.
    """
    comptime assert (
        dtype.is_floating_point()
    ), "SciJo [eye]: dtype must be floating-point"
    if m < 0:
        raise ScijoError.shape(
            "m must be non-negative, got " + String(m), "eye"
        )
    var ncols = m if n < 0 else n
    var indptr = List[Int](length=m + 1, fill=0)
    var indices = List[Int]()
    var data = List[Scalar[dtype]]()
    for i in range(m):
        var j = i + k
        if 0 <= j < ncols:
            indices.append(j)
            data.append(1)
        indptr[i + 1] = len(data)
    return CSRArray[dtype](m, ncols, indptr^, indices^, data^)


def identity[dtype: DType = DType.float64](n: Int) raises -> CSRArray[dtype]:
    """Return the `n x n` sparse identity matrix.

    Parameters:
        dtype: The floating-point data type.

    Args:
        n: Dimension, `n >= 0`.

    Returns:
        The canonical CSR identity.

    Raises:
        ScijoError: `shape` if `n < 0`.
    """
    return eye[dtype](n, n, 0)


def diags[
    dtype: DType = DType.float64
](
    diagonals: List[NDArray[dtype]],
    offsets: List[Int],
    nrows: Int = -1,
    ncols: Int = -1,
) raises -> CSRArray[dtype]:
    """Build a sparse matrix from diagonals placed at the given offsets.

    `diagonals[d]` is placed on diagonal `offsets[d]` (`col - row`). If
    `nrows` is omitted the matrix is square with size
    `len(diagonals[0]) + |offsets[0]|`, as in `scipy.sparse.diags`; if only
    `ncols` is omitted it defaults to `nrows`. Each diagonal must have
    exactly the length of its target diagonal (unlike SciPy, length-1
    broadcasting and truncation of longer diagonals are not performed).
    Exact zeros are not stored.

    Parameters:
        dtype: The floating-point data type.

    Args:
        diagonals: 1-D arrays holding the diagonal values.
        offsets: Distinct diagonal offsets, one per array.
        nrows: Number of rows, or negative to infer a square shape.
        ncols: Number of columns, or negative to use `nrows`.

    Returns:
        The canonical CSR matrix.

    Raises:
        ScijoError: `shape` if `len(diagonals) != len(offsets)`, a diagonal
            is not 1-D, or a diagonal length does not match its offset;
            `invalid_argument` if the shape cannot be inferred, `ncols` is
            given without `nrows`, offsets repeat, or an offset lies outside
            the matrix.
    """
    comptime assert (
        dtype.is_floating_point()
    ), "SciJo [diags]: dtype must be floating-point"
    if len(diagonals) != len(offsets):
        raise ScijoError.shape(
            "Number of diagonals ("
            + String(len(diagonals))
            + ") does not match number of offsets ("
            + String(len(offsets))
            + ")",
            "diags",
        )
    for d in range(len(diagonals)):
        if diagonals[d].ndim != 1:
            raise ScijoError.shape(
                "Diagonal "
                + String(d)
                + " must be 1-D, got ndim="
                + String(diagonals[d].ndim),
                "diags",
            )
        for e in range(d):
            if offsets[e] == offsets[d]:
                raise ScijoError.invalid_argument(
                    "Repeated diagonal offset " + String(offsets[d]), "diags"
                )

    var m = nrows
    var n = ncols
    if m < 0:
        if n >= 0:
            raise ScijoError.invalid_argument(
                "ncols was given without nrows", "diags"
            )
        if len(diagonals) == 0:
            raise ScijoError.invalid_argument(
                "Cannot infer the shape from an empty list of diagonals",
                "diags",
            )
        m = diagonals[0].shape[0] + abs(offsets[0])
        n = m
    elif n < 0:
        n = m

    var rows = List[Int]()
    var cols = List[Int]()
    var data = List[Scalar[dtype]]()
    for d in range(len(diagonals)):
        var k = offsets[d]
        var length = min(m + k, n - k, min(m, n))
        if length < 0:
            raise ScijoError.invalid_argument(
                "Offset "
                + String(k)
                + " is out of bounds for shape ("
                + String(m)
                + ", "
                + String(n)
                + ")",
                "diags",
            )
        if diagonals[d].shape[0] != length:
            raise ScijoError.shape(
                "Diagonal "
                + String(d)
                + " has length "
                + String(diagonals[d].shape[0])
                + " but offset "
                + String(k)
                + " in shape ("
                + String(m)
                + ", "
                + String(n)
                + ") needs "
                + String(length),
                "diags",
            )
        var r0 = max(0, -k)
        for t in range(length):
            var v = diagonals[d].item(t)
            if v != 0:
                rows.append(r0 + t)
                cols.append(r0 + t + k)
                data.append(v)
    var c = _compress[dtype](m, n, rows, cols, data, True)
    return CSRArray[dtype]._wrap(m, n, c^)


def block_diag[
    dtype: DType = DType.float64
](blocks: List[CSRArray[dtype]]) raises -> CSRArray[dtype]:
    """Stack sparse blocks along the diagonal into one canonical CSR matrix.

    Each block is canonicalized (sorted, duplicates summed); explicitly
    stored zeros inside the blocks are kept. An empty list gives a `0 x 0`
    matrix.

    Parameters:
        dtype: The floating-point data type.

    Args:
        blocks: The diagonal blocks, in order.

    Returns:
        The canonical CSR block-diagonal matrix.
    """
    comptime assert (
        dtype.is_floating_point()
    ), "SciJo [block_diag]: dtype must be floating-point"
    var total_rows = 0
    var total_cols = 0
    var total_nnz = 0
    for b in range(len(blocks)):
        total_rows += blocks[b].nrows
        total_cols += blocks[b].ncols
        total_nnz += blocks[b].nnz()
    var indptr = List[Int](capacity=total_rows + 1)
    indptr.append(0)
    var indices = List[Int](capacity=total_nnz)
    var data = List[Scalar[dtype]](capacity=total_nnz)
    var col_offset = 0
    for b in range(len(blocks)):
        var c = _canonical[dtype](
            blocks[b].nrows,
            blocks[b].ncols,
            blocks[b].indptr,
            blocks[b].indices,
            blocks[b].data,
        )
        for i in range(blocks[b].nrows):
            for p in range(c.indptr[i], c.indptr[i + 1]):
                indices.append(c.indices[p] + col_offset)
                data.append(c.data[p])
            indptr.append(len(data))
        col_offset += blocks[b].ncols
    return CSRArray[dtype](total_rows, total_cols, indptr^, indices^, data^)
