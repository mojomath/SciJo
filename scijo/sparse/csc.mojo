# ===----------------------------------------------------------------------=== #
# SciJo: Sparse module - CSC (compressed sparse column) format
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""CSC Format (`scijo.sparse.csc`)
==================================
Compressed Sparse Column storage: the primary format for column access and
for direct sparse factorizations.

A CSC matrix is *canonical* when the row indices of every column are
strictly increasing (sorted, no duplicates). Conversions, `transpose`,
`add`, `sub`, and `matmul` always return canonical matrices; `__init__`
accepts any structurally valid input.

The CSC storage of `A` is identical to the CSR storage of `A^T`, so this
module reuses the same compressed-storage kernels as `scijo.sparse.csr`
with the roles of rows and columns exchanged.

References:
    - Davis, T. A. (2006). Direct Methods for Sparse Linear Systems. SIAM.
      Chapter 2 (compressed-column format).
    - Gustavson, F. G. (1978). Two Fast Algorithms for Sparse Matrices:
      Multiplication and Permuted Transposition. ACM Transactions on
      Mathematical Software, 4(3), 250-269. DOI: 10.1145/355791.355796.
"""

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
from scijo.sparse._compressed import (
    _binop,
    _canonical,
    _canonical_transpose,
    _check_dense_2d,
    _check_tol,
    _compress,
    _Compressed,
    _diagonal,
    _eliminate_zeros,
    _expand_major,
    _get,
    _is_sorted,
    _keep,
    _list_to_vector,
    _major_dot,
    _minor_axpy,
    _norm,
    _scale,
    _spgemm,
    _trace,
    _validate_compressed,
    _check_vector,
    _check_matmat_rhs,
    _major_gemm,
    _minor_gemm,
)
from scijo.sparse.coo import COOArray
from scijo.sparse.csr import CSRArray
from scijo.sparse.operator import LinearOperator


struct CSCArray[dtype: DType = DType.float64](
    Copyable, LinearOperator, Movable, Writable
):
    """Sparse matrix in Compressed Sparse Column format.

    Column `j` stores rows `indices[indptr[j]:indptr[j + 1]]` with values
    `data[indptr[j]:indptr[j + 1]]`.

    Parameters:
        dtype: The floating-point data type.
    """

    comptime element_dtype: DType = Self.dtype
    """The floating-point data type (`LinearOperator` requirement)."""
    var nrows: Int
    """Number of rows (`>= 0`)."""
    var ncols: Int
    """Number of columns (`>= 0`)."""
    var indptr: List[Int]
    """Column pointer array of length `ncols + 1`."""
    var indices: List[Int]
    """Row index of each stored entry, in `[0, nrows)`."""
    var data: List[Scalar[Self.dtype]]
    """Value of each stored entry."""

    def __init__(
        out self,
        nrows: Int,
        ncols: Int,
        var indptr: List[Int],
        var indices: List[Int],
        var data: List[Scalar[Self.dtype]],
    ) raises:
        """Build a CSC matrix from its arrays, validating their structure.

        Row indices need not be sorted within a column, and duplicates are
        allowed (they represent their sum).

        Args:
            nrows: Number of rows.
            ncols: Number of columns.
            indptr: Column pointer array of length `ncols + 1`.
            indices: Row index of each entry.
            data: Value of each entry.

        Raises:
            ScijoError: `shape` for negative dimensions, a wrong `indptr`
                length, or unequal `indices`/`data` lengths;
                `invalid_argument` if `indptr[0] != 0`, `indptr` decreases,
                or `indptr[ncols] != nnz`; `index` for an out-of-range row
                index.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "SciJo [sparse]: dtype must be floating-point"
        _validate_compressed[Self.dtype](
            nrows,
            ncols,
            ncols,
            nrows,
            indptr,
            indices,
            data,
            "column",
            "row",
            "CSCArray",
        )
        self.nrows = nrows
        self.ncols = ncols
        self.indptr = indptr^
        self.indices = indices^
        self.data = data^

    @staticmethod
    def _wrap(
        nrows: Int, ncols: Int, var c: _Compressed[Self.dtype]
    ) raises -> Self:
        """Build a CSC matrix from kernel output.

        Args:
            nrows: Number of rows.
            ncols: Number of columns.
            c: Compressed column storage.

        Returns:
            The CSC matrix.
        """
        var ptr, idx, dat = c^.take()
        return Self(nrows, ncols, ptr^, idx^, dat^)

    def _canonical(self) -> _Compressed[Self.dtype]:
        """Return canonical storage of this matrix (a copy).

        Returns:
            Canonical compressed column storage.
        """
        return _canonical[Self.dtype](
            self.ncols, self.nrows, self.indptr, self.indices, self.data
        )

    @staticmethod
    def from_dense(
        a: NDArray[Self.dtype], tol: Scalar[Self.dtype] = 0.0
    ) raises -> Self:
        """Build a canonical CSC matrix from the entries with `|a_ij| > tol`.

        NaN entries are kept.

        Args:
            a: A 2-D dense array.
            tol: Non-negative drop tolerance.

        Returns:
            The sparse matrix.

        Raises:
            ScijoError: `shape` if `a` is not 2-D; `invalid_argument` if
                `tol` is negative.
        """
        _check_dense_2d[Self.dtype](a, "CSCArray.from_dense")
        _check_tol[Self.dtype](tol, "CSCArray.from_dense")
        var m = a.shape[0]
        var n = a.shape[1]
        var indptr = List[Int](length=n + 1, fill=0)
        var indices = List[Int]()
        var data = List[Scalar[Self.dtype]]()
        for j in range(n):
            for i in range(m):
                var v = a.item(i, j)
                if _keep(v, tol):
                    indices.append(i)
                    data.append(v)
            indptr[j + 1] = len(data)
        return Self(m, n, indptr^, indices^, data^)

    def shape(self) -> Tuple[Int, Int]:
        """Return `(nrows, ncols)`.

        Returns:
            The matrix shape.
        """
        return (self.nrows, self.ncols)

    def nnz(self) -> Int:
        """Return the number of stored entries (duplicates counted).

        Returns:
            `len(data)`.
        """
        return len(self.data)

    def has_sorted_indices(self) -> Bool:
        """Return whether row indices are non-decreasing within each column.

        Returns:
            True if every column is sorted (duplicates allowed).
        """
        return _is_sorted(self.ncols, self.indptr, self.indices, strict=False)

    def has_canonical_format(self) -> Bool:
        """Return whether row indices are strictly increasing in each column.

        Returns:
            True if the matrix is sorted and has no duplicate entries.
        """
        return _is_sorted(self.ncols, self.indptr, self.indices, strict=True)

    def sort_indices(mut self):
        """Sort each column's entries by row index (duplicates are kept)."""
        if self.has_sorted_indices():
            return
        var c = _compress[Self.dtype](
            self.ncols,
            self.nrows,
            _expand_major(self.ncols, self.indptr),
            self.indices,
            self.data,
            False,
        )
        var _unused_ptr, idx, dat = c^.take()
        self.indices = idx^
        self.data = dat^

    def sum_duplicates(mut self):
        """Sort each column and merge duplicate rows, updating `indptr`.

        Sums that cancel to zero remain stored, as in SciPy.
        """
        if self.has_canonical_format():
            return
        var c = self._canonical()
        var ptr, idx, dat = c^.take()
        self.indptr = ptr^
        self.indices = idx^
        self.data = dat^

    def eliminate_zeros(mut self):
        """Remove stored entries equal to zero, compacting storage."""
        var c = _Compressed[Self.dtype](self.indptr^, self.indices^, self.data^)
        _eliminate_zeros(self.ncols, c)
        var ptr, idx, dat = c^.take()
        self.indptr = ptr^
        self.indices = idx^
        self.data = dat^

    def get(self, row: Int, col: Int) raises -> Scalar[Self.dtype]:
        """Return entry `(row, col)`, or zero if it is not stored.

        Scans only column `col` (`O(nnz in column)`), summing duplicates.

        Args:
            row: Row index in `[0, nrows)`.
            col: Column index in `[0, ncols)`.

        Returns:
            The matrix entry.

        Raises:
            ScijoError: `index` if `(row, col)` is out of bounds.
        """
        if row < 0 or row >= self.nrows or col < 0 or col >= self.ncols:
            raise ScijoError.index(
                "Index ("
                + String(row)
                + ", "
                + String(col)
                + ") out of bounds for shape ("
                + String(self.nrows)
                + ", "
                + String(self.ncols)
                + ")",
                "CSCArray.get",
            )
        return _get[Self.dtype](
            self.indptr,
            self.indices,
            self.data,
            col,
            row,
        )

    def to_coo(self) raises -> COOArray[Self.dtype]:
        """Convert to COO format, in column-major entry order.

        Returns:
            The COO matrix.
        """
        return COOArray[Self.dtype](
            self.nrows,
            self.ncols,
            self.indices.copy(),
            _expand_major(self.ncols, self.indptr),
            self.data.copy(),
        )

    def to_csr(self) raises -> CSRArray[Self.dtype]:
        """Convert to canonical CSR by an `O(nnz + nrows)` counting sort.

        Returns:
            The CSR matrix.
        """
        var c = _canonical_transpose[Self.dtype](
            self.ncols, self.nrows, self.indptr, self.indices, self.data
        )
        return CSRArray[Self.dtype]._wrap(self.nrows, self.ncols, c^)

    def to_dense(self) raises -> NDArray[Self.dtype]:
        """Convert to a dense 2-D array, summing duplicates.

        Returns:
            The `(nrows, ncols)` dense matrix.
        """
        var out = zeros[Self.dtype](Shape(self.nrows, self.ncols))
        for j in range(self.ncols):
            for p in range(self.indptr[j], self.indptr[j + 1]):
                var i = self.indices[p]
                out.itemset([i, j], out.item(i, j) + self.data[p])
        return out^

    def transpose(self) raises -> CSCArray[Self.dtype]:
        """Return canonical CSC of `A^T` by an `O(nnz + nrows)` counting sort.

        Returns:
            The transposed matrix.
        """
        var c = _canonical_transpose[Self.dtype](
            self.ncols, self.nrows, self.indptr, self.indices, self.data
        )
        return CSCArray[Self.dtype]._wrap(self.ncols, self.nrows, c^)

    def diagonal(self, k: Int = 0) raises -> NDArray[Self.dtype]:
        """Return diagonal `k`, summing duplicates.

        Args:
            k: Offset; `k > 0` above, `k < 0` below the main diagonal.

        Returns:
            A 1-D array, of length 0 if `k` is out of range (as in SciPy).
        """
        return _list_to_vector[Self.dtype](
            _diagonal[Self.dtype](
                self.nrows,
                self.ncols,
                self.ncols,
                self.indptr,
                self.indices,
                self.data,
                k,
                False,
            )
        )

    def trace(self) -> Scalar[Self.dtype]:
        """Return the sum of the main diagonal.

        Returns:
            The trace.
        """
        return _trace[Self.dtype](
            self.ncols, self.indptr, self.indices, self.data
        )

    def matvec(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Compute `y = A @ x` by column axpy operations in `O(nnz + nrows)`.

        `x` is read in place and the result is written directly into the
        output array (no intermediate copies).

        Args:
            x: Input vector of length `ncols`.

        Returns:
            Output vector of length `nrows`.

        Raises:
            ScijoError: `shape` if `x` is not 1-D of length `ncols`.
        """
        _check_vector[Self.dtype](x, self.ncols, "CSCArray.matvec")
        return _minor_axpy[Self.dtype](
            self.ncols, self.nrows, self.indptr, self.indices, self.data, x
        )

    def rmatvec(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Compute `y = A^T @ x` by column dot products in `O(nnz + ncols)`.

        Args:
            x: Input vector of length `nrows`.

        Returns:
            Output vector of length `ncols`.

        Raises:
            ScijoError: `shape` if `x` is not 1-D of length `nrows`.
        """
        _check_vector[Self.dtype](x, self.nrows, "CSCArray.rmatvec")
        return _major_dot[Self.dtype](
            self.ncols, self.indptr, self.indices, self.data, x
        )

    def matmat(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Compute the sparse-dense product `C = A @ X` in `O(nnz * k)`.

        Args:
            x: A 2-D dense array of shape `(ncols, k)`.

        Returns:
            The dense `(nrows, k)` product.

        Raises:
            ScijoError: `shape` if `x` is not 2-D or `x.shape[0] != ncols`.
        """
        _check_matmat_rhs[Self.dtype](
            x, self.nrows, self.ncols, self.ncols, "CSCArray.matmat"
        )
        return _minor_gemm[Self.dtype](
            self.ncols, self.nrows, self.indptr, self.indices, self.data, x
        )

    def rmatmat(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Compute the sparse-dense product `C = A^T @ X` in `O(nnz * k)`.

        Args:
            x: A 2-D dense array of shape `(nrows, k)`.

        Returns:
            The dense `(ncols, k)` product.

        Raises:
            ScijoError: `shape` if `x` is not 2-D or `x.shape[0] != nrows`.
        """
        _check_matmat_rhs[Self.dtype](
            x, self.nrows, self.ncols, self.nrows, "CSCArray.rmatmat"
        )
        return _major_gemm[Self.dtype](
            self.ncols, self.indptr, self.indices, self.data, x
        )

    def matmul(
        self, other: CSCArray[Self.dtype]
    ) raises -> CSCArray[Self.dtype]:
        """Compute the sparse-sparse product `C = A @ B` (SpGEMM).

        Gustavson's algorithm applied to `C^T = B^T @ A^T`, whose CSR
        storage is the CSC storage of `C`. The result is canonical; exact
        zeros are not stored, matching SciPy.

        Args:
            other: The right-hand matrix `B` with `B.nrows == A.ncols`.

        Returns:
            The canonical CSC product.

        Raises:
            ScijoError: `shape` if the inner dimensions differ.
        """
        if self.ncols != other.nrows:
            raise ScijoError.shape(
                "Dimension mismatch: ("
                + String(self.nrows)
                + ", "
                + String(self.ncols)
                + ") @ ("
                + String(other.nrows)
                + ", "
                + String(other.ncols)
                + ")",
                "CSCArray.matmul",
            )
        var c = _spgemm[Self.dtype](
            other.ncols,
            self.nrows,
            other.indptr,
            other.indices,
            other.data,
            self.indptr,
            self.indices,
            self.data,
        )
        return CSCArray[Self.dtype]._wrap(self.nrows, other.ncols, c^)

    def _binop(
        self, other: CSCArray[Self.dtype], subtract: Bool, fname: String
    ) raises -> CSCArray[Self.dtype]:
        """Shared implementation of `add` and `sub`.

        Args:
            other: The right-hand matrix, of the same shape.
            subtract: Whether to compute `A - B` instead of `A + B`.
            fname: Function name reported as the error location.

        Returns:
            The canonical CSC result.

        Raises:
            ScijoError: `shape` if the shapes differ.
        """
        if self.nrows != other.nrows or self.ncols != other.ncols:
            raise ScijoError.shape(
                "Shape mismatch: ("
                + String(self.nrows)
                + ", "
                + String(self.ncols)
                + ") vs ("
                + String(other.nrows)
                + ", "
                + String(other.ncols)
                + ")",
                fname,
            )
        var c = _binop[Self.dtype](
            self.ncols, self._canonical(), other._canonical(), subtract
        )
        return CSCArray[Self.dtype]._wrap(self.nrows, self.ncols, c^)

    def add(self, other: CSCArray[Self.dtype]) raises -> CSCArray[Self.dtype]:
        """Compute the elementwise sum `A + B`.

        The result is canonical; exact zeros are not stored.

        Args:
            other: The right-hand matrix, of the same shape.

        Returns:
            The canonical CSC sum.

        Raises:
            ScijoError: `shape` if the shapes differ.
        """
        return self._binop(other, False, "CSCArray.add")

    def sub(self, other: CSCArray[Self.dtype]) raises -> CSCArray[Self.dtype]:
        """Compute the elementwise difference `A - B`.

        The result is canonical; exact zeros are not stored.

        Args:
            other: The right-hand matrix, of the same shape.

        Returns:
            The canonical CSC difference.

        Raises:
            ScijoError: `shape` if the shapes differ.
        """
        return self._binop(other, True, "CSCArray.sub")

    def scale(self, alpha: Scalar[Self.dtype]) -> CSCArray[Self.dtype]:
        """Compute `alpha * A`, keeping the sparsity structure.

        Args:
            alpha: Scale factor.

        Returns:
            The scaled matrix.
        """
        var out = self.copy()
        out.data = _scale[Self.dtype](self.data, alpha)
        return out^

    def norm(self, ord: String = "fro") raises -> Scalar[Self.dtype]:
        """Compute a matrix norm.

        Args:
            ord: `"fro"` (Frobenius), `"1"` (max absolute column sum), or
                `"inf"` (max absolute row sum).

        Returns:
            The norm; 0 for an empty matrix.

        Raises:
            ScijoError: `invalid_argument` if `ord` is not supported.
        """
        return _norm[Self.dtype](
            self.ncols,
            self.nrows,
            self._canonical(),
            ord,
            False,
            "CSCArray.norm",
        )

    # Operator overloads.

    def __matmul__(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Compute `A @ x`: `matvec` for 1-D `x`, `matmat` for 2-D `x`.

        Args:
            x: A 1-D vector of length `ncols` or a 2-D array with `ncols`
                rows.

        Returns:
            `A @ x`, with the same number of dimensions as `x`.

        Raises:
            ScijoError: `shape` if `x` is neither 1-D nor 2-D, or its leading
                dimension is not `ncols`.
        """
        if x.ndim == 1:
            return self.matvec(x)
        if x.ndim == 2:
            return self.matmat(x)
        raise ScijoError.shape(
            "A @ x expects a 1-D or 2-D array, got ndim=" + String(x.ndim),
            "CSCArray.__matmul__",
        )

    def __matmul__(self, other: Self) raises -> Self:
        """Compute the sparse-sparse product `A @ B` (see `matmul`).

        Args:
            other: The right-hand matrix `B` with `B.nrows == A.ncols`.

        Returns:
            The canonical product.

        Raises:
            ScijoError: `shape` if the inner dimensions differ.
        """
        return self.matmul(other)

    def __add__(self, other: Self) raises -> Self:
        """Compute `A + B` (see `add`).

        Args:
            other: The right-hand matrix, of the same shape.

        Returns:
            The canonical sum.

        Raises:
            ScijoError: `shape` if the shapes differ.
        """
        return self.add(other)

    def __sub__(self, other: Self) raises -> Self:
        """Compute `A - B` (see `sub`).

        Args:
            other: The right-hand matrix, of the same shape.

        Returns:
            The canonical difference.

        Raises:
            ScijoError: `shape` if the shapes differ.
        """
        return self.sub(other)

    def __neg__(self) -> Self:
        """Compute `-A`, keeping the sparsity structure.

        Returns:
            The negated matrix.
        """
        return self.scale(-1)

    def __mul__(self, alpha: Scalar[Self.dtype]) -> Self:
        """Compute `A * alpha` (see `scale`).

        Args:
            alpha: Scale factor.

        Returns:
            The scaled matrix.
        """
        return self.scale(alpha)

    def __rmul__(self, alpha: Scalar[Self.dtype]) -> Self:
        """Compute `alpha * A` (see `scale`).

        Args:
            alpha: Scale factor.

        Returns:
            The scaled matrix.
        """
        return self.scale(alpha)

    def __getitem__(self, row: Int, col: Int) raises -> Scalar[Self.dtype]:
        """Return `A[row, col]` (see `get`).

        Args:
            row: Row index in `[0, nrows)`.
            col: Column index in `[0, ncols)`.

        Returns:
            The matrix entry, or zero if it is not stored.

        Raises:
            ScijoError: `index` if `(row, col)` is out of bounds.
        """
        return self.get(row, col)

    def write_to(self, mut writer: Some[Writer]):
        """Write a concise summary, e.g. `CSCArray(shape=(3, 4), nnz=5)`.

        Args:
            writer: The writer to receive the summary.
        """
        writer.write(
            "CSCArray(shape=(",
            self.nrows,
            ", ",
            self.ncols,
            "), nnz=",
            len(self.data),
            ")",
        )
