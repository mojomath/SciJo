# ===----------------------------------------------------------------------=== #
# SciJo: Sparse module - COO (coordinate) format
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""COO Format (`scijo.sparse.coo`)
==================================
Coordinate (triplet) sparse storage, suited to incremental assembly and
conversion to the compressed formats. Unsorted entries and duplicate
coordinates are allowed; duplicates represent their sum, as in
`scipy.sparse.coo_array`.

References:
    - Saad, Y. (2003). Iterative Methods for Sparse Linear Systems, 2nd ed.
      SIAM. Section 3.4 (storage schemes).
    - Davis, T. A. (2006). Direct Methods for Sparse Linear Systems. SIAM.
      Section 2.4 (triplet to compressed-column conversion).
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
    _check_dense_2d,
    _check_tol,
    _compress,
    _diag_length,
    _keep,
    _check_matmat_rhs,
    _check_vector,
    _list_to_vector,
)
from scijo.sparse.csc import CSCArray
from scijo.sparse.csr import CSRArray
from scijo.sparse.operator import LinearOperator


struct COOArray[dtype: DType = DType.float64](
    Copyable, LinearOperator, Movable, Writable
):
    """Sparse matrix in coordinate (triplet) format.

    Entry `k` stores `data[k]` at `(rows[k], cols[k])`. Entries may be
    unsorted and coordinates may repeat; repeated coordinates are summed.

    Parameters:
        dtype: The floating-point data type.
    """

    comptime element_dtype: DType = Self.dtype
    """The floating-point data type (`LinearOperator` requirement)."""
    var nrows: Int
    """Number of rows (`>= 0`)."""
    var ncols: Int
    """Number of columns (`>= 0`)."""
    var rows: List[Int]
    """Row index of each stored entry, in `[0, nrows)`."""
    var cols: List[Int]
    """Column index of each stored entry, in `[0, ncols)`."""
    var data: List[Scalar[Self.dtype]]
    """Value of each stored entry."""

    def __init__(
        out self,
        nrows: Int,
        ncols: Int,
        var rows: List[Int],
        var cols: List[Int],
        var data: List[Scalar[Self.dtype]],
    ) raises:
        """Build a COO matrix from triplets, validating them.

        Args:
            nrows: Number of rows.
            ncols: Number of columns.
            rows: Row index of each entry.
            cols: Column index of each entry.
            data: Value of each entry.

        Raises:
            ScijoError: `shape` for negative dimensions or unequal
                `rows`/`cols`/`data` lengths; `index` for an out-of-range
                row or column index.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "SciJo [sparse]: dtype must be floating-point"
        if nrows < 0 or ncols < 0:
            raise ScijoError.shape(
                "Dimensions must be non-negative, got ("
                + String(nrows)
                + ", "
                + String(ncols)
                + ")",
                "COOArray",
            )
        if len(rows) != len(data) or len(cols) != len(data):
            raise ScijoError.shape(
                "rows, cols, and data must have equal length, got "
                + String(len(rows))
                + ", "
                + String(len(cols))
                + ", "
                + String(len(data)),
                "COOArray",
            )
        for k in range(len(data)):
            if rows[k] < 0 or rows[k] >= nrows:
                raise ScijoError.index(
                    "row index "
                    + String(rows[k])
                    + " out of range [0, "
                    + String(nrows)
                    + ")",
                    "COOArray",
                )
            if cols[k] < 0 or cols[k] >= ncols:
                raise ScijoError.index(
                    "column index "
                    + String(cols[k])
                    + " out of range [0, "
                    + String(ncols)
                    + ")",
                    "COOArray",
                )
        self.nrows = nrows
        self.ncols = ncols
        self.rows = rows^
        self.cols = cols^
        self.data = data^

    @staticmethod
    def from_dense(
        a: NDArray[Self.dtype], tol: Scalar[Self.dtype] = 0.0
    ) raises -> Self:
        """Build a COO matrix from the entries of `a` with `|a_ij| > tol`.

        Entries are emitted in row-major order. NaN entries are kept.

        Args:
            a: A 2-D dense array.
            tol: Non-negative drop tolerance.

        Returns:
            The sparse matrix.

        Raises:
            ScijoError: `shape` if `a` is not 2-D; `invalid_argument` if
                `tol` is negative.
        """
        _check_dense_2d[Self.dtype](a, "COOArray.from_dense")
        _check_tol[Self.dtype](tol, "COOArray.from_dense")
        var m = a.shape[0]
        var n = a.shape[1]
        var rows = List[Int]()
        var cols = List[Int]()
        var data = List[Scalar[Self.dtype]]()
        for i in range(m):
            for j in range(n):
                var v = a.item(i, j)
                if _keep(v, tol):
                    rows.append(i)
                    cols.append(j)
                    data.append(v)
        return Self(m, n, rows^, cols^, data^)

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

    def sum_duplicates(mut self):
        """Sort entries by `(row, col)` and sum repeated coordinates.

        Sums that cancel to zero remain stored, as in SciPy.
        """
        var c = _compress[Self.dtype](
            self.nrows, self.ncols, self.rows, self.cols, self.data, True
        )
        var rows = List[Int](capacity=len(c.data))
        for i in range(self.nrows):
            for _ in range(c.indptr[i], c.indptr[i + 1]):
                rows.append(i)
        self.rows = rows^
        var _unused_ptr, idx, dat = c^.take()
        self.cols = idx^
        self.data = dat^

    def eliminate_zeros(mut self):
        """Remove stored entries equal to zero."""
        var w = 0
        for k in range(len(self.data)):
            if self.data[k] != 0:
                self.rows[w] = self.rows[k]
                self.cols[w] = self.cols[k]
                self.data[w] = self.data[k]
                w += 1
        self.rows.shrink(w)
        self.cols.shrink(w)
        self.data.shrink(w)

    def to_csr(self) raises -> CSRArray[Self.dtype]:
        """Convert to canonical CSR (sorted column indices, duplicates summed).

        Returns:
            The CSR matrix.
        """
        var c = _compress[Self.dtype](
            self.nrows, self.ncols, self.rows, self.cols, self.data, True
        )
        return CSRArray[Self.dtype]._wrap(self.nrows, self.ncols, c^)

    def to_csc(self) raises -> CSCArray[Self.dtype]:
        """Convert to canonical CSC (sorted row indices, duplicates summed).

        Returns:
            The CSC matrix.
        """
        var c = _compress[Self.dtype](
            self.ncols, self.nrows, self.cols, self.rows, self.data, True
        )
        return CSCArray[Self.dtype]._wrap(self.nrows, self.ncols, c^)

    def to_dense(self) raises -> NDArray[Self.dtype]:
        """Convert to a dense 2-D array, summing duplicates.

        Returns:
            The `(nrows, ncols)` dense matrix.
        """
        var out = zeros[Self.dtype](Shape(self.nrows, self.ncols))
        for k in range(len(self.data)):
            var i = self.rows[k]
            var j = self.cols[k]
            out.itemset([i, j], out.item(i, j) + self.data[k])
        return out^

    def transpose(self) -> COOArray[Self.dtype]:
        """Return `A^T` by swapping the row and column indices.

        Returns:
            The transposed matrix.
        """
        var t = self.copy()
        t.nrows = self.ncols
        t.ncols = self.nrows
        t.rows = self.cols.copy()
        t.cols = self.rows.copy()
        return t^

    def diagonal(self, k: Int = 0) raises -> NDArray[Self.dtype]:
        """Return diagonal `k`, summing duplicates.

        Args:
            k: Offset; `k > 0` above, `k < 0` below the main diagonal.

        Returns:
            A 1-D array, of length 0 if `k` is out of range (as in SciPy).
        """
        var out = List[Scalar[Self.dtype]](
            length=_diag_length(self.nrows, self.ncols, k), fill=0
        )
        if len(out) > 0:
            for p in range(len(self.data)):
                var r = self.rows[p]
                var c = self.cols[p]
                if c - r == k:
                    out[min(r, c)] += self.data[p]
        return _list_to_vector[Self.dtype](out)

    def trace(self) -> Scalar[Self.dtype]:
        """Return the sum of the main diagonal.

        Returns:
            The trace.
        """
        var total: Scalar[Self.dtype] = 0
        for p in range(len(self.data)):
            if self.rows[p] == self.cols[p]:
                total += self.data[p]
        return total

    def matvec(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Compute `y = A @ x` in `O(nnz + nrows)`, summing duplicates.

        `x` is read in place and `y` is accumulated in place.

        Args:
            x: Input vector of length `ncols`.

        Returns:
            Output vector of length `nrows`.

        Raises:
            ScijoError: `shape` if `x` is not 1-D of length `ncols`.
        """
        _check_vector[Self.dtype](x, self.ncols, "COOArray.matvec")
        var y = zeros[Self.dtype](Shape(self.nrows))
        for p in range(len(self.data)):
            var i = self.rows[p]
            y.unsafe_store(
                i, y.unsafe_load(i) + self.data[p] * x.unsafe_load(self.cols[p])
            )
        return y^

    def rmatvec(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Compute `y = A^T @ x` in `O(nnz + ncols)`, summing duplicates.

        Args:
            x: Input vector of length `nrows`.

        Returns:
            Output vector of length `ncols`.

        Raises:
            ScijoError: `shape` if `x` is not 1-D of length `nrows`.
        """
        _check_vector[Self.dtype](x, self.nrows, "COOArray.rmatvec")
        var y = zeros[Self.dtype](Shape(self.ncols))
        for p in range(len(self.data)):
            var j = self.cols[p]
            y.unsafe_store(
                j, y.unsafe_load(j) + self.data[p] * x.unsafe_load(self.rows[p])
            )
        return y^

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
            x, self.nrows, self.ncols, self.ncols, "COOArray.matmat"
        )
        return self._coo_gemm(x, False)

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
            x, self.nrows, self.ncols, self.nrows, "COOArray.rmatmat"
        )
        return self._coo_gemm(x, True)

    def _coo_gemm(
        self, x: NDArray[Self.dtype], transpose: Bool
    ) raises -> NDArray[Self.dtype]:
        """Scatter each stored entry into a dense product (validated input).

        Args:
            x: Validated dense operand.
            transpose: Compute `A^T @ X` instead of `A @ X`.

        Returns:
            The dense product.
        """
        var k = x.shape[1]
        var m = self.ncols if transpose else self.nrows
        var out = zeros[Self.dtype](Shape(m, k))
        for p in range(len(self.data)):
            var dst = self.cols[p] if transpose else self.rows[p]
            var src = self.rows[p] if transpose else self.cols[p]
            var a = self.data[p]
            var base = dst * k
            for j in range(k):
                out.unsafe_store(
                    base + j, out.unsafe_load(base + j) + a * x.item(src, j)
                )
        return out^

    def scale(self, alpha: Scalar[Self.dtype]) -> COOArray[Self.dtype]:
        """Compute `alpha * A`, keeping the stored entries.

        Args:
            alpha: Scale factor.

        Returns:
            The scaled array.
        """
        var out = self.copy()
        for p in range(len(out.data)):
            out.data[p] *= alpha
        return out^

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
            "COOArray.__matmul__",
        )

    def __neg__(self) -> Self:
        """Compute `-A`, keeping the stored entries.

        Returns:
            The negated array.
        """
        return self.scale(-1)

    def __mul__(self, alpha: Scalar[Self.dtype]) -> Self:
        """Compute `A * alpha` (see `scale`).

        Args:
            alpha: Scale factor.

        Returns:
            The scaled array.
        """
        return self.scale(alpha)

    def __rmul__(self, alpha: Scalar[Self.dtype]) -> Self:
        """Compute `alpha * A` (see `scale`).

        Args:
            alpha: Scale factor.

        Returns:
            The scaled array.
        """
        return self.scale(alpha)

    def write_to(self, mut writer: Some[Writer]):
        """Write a concise summary, e.g. `COOArray(shape=(3, 4), nnz=5)`.

        Args:
            writer: The writer to receive the summary.
        """
        writer.write(
            "COOArray(shape=(",
            self.nrows,
            ", ",
            self.ncols,
            "), nnz=",
            len(self.data),
            ")",
        )
