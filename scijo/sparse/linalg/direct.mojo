# ===----------------------------------------------------------------------=== #
# SciJo: Sparse linalg module - sparse LU factorization and direct solve
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Sparse Direct Solvers (`scijo.sparse.linalg.direct`)
=======================================================
- `splu`    — Sparse LU factorization `P_r A P_c = L U` of a square CSC (or
  CSR) matrix, returned as a `SparseLU`.
- `spsolve` — Solve `A x = b` (1-D or 2-D `b`) through `splu`.

The factorization is left-looking (Gilbert & Peierls 1988): column `k` of
`L` and `U` is obtained from the sparse triangular solve `L x = A[:, k]`,
whose nonzero pattern is the set of rows reachable from `A[:, k]` in the
graph of the already computed `L` columns. A depth-first search gives that
set in topological order, so the numerical work is proportional to the
floating-point operations performed (Davis 2006, Sec. 3.2, 6.2).

Rows are pivoted by threshold partial pivoting: the diagonal row is kept
when `|x_diag| >= diag_pivot_thresh * max_i |x_i|` over the unpivoted rows,
otherwise the largest-magnitude row is chosen (`diag_pivot_thresh = 1` is
classical partial pivoting; `0` keeps the diagonal whenever nonzero), as in
SuperLU's `diag_pivot_thresh`. No fill-reducing column ordering is applied
(`perm_c` is the identity), which is adequate for the moderately sized
problems this module targets but produces more fill than
SuperLU's COLAMD ordering on large 2-D/3-D meshes.

Permutation convention (same as `scipy.sparse.linalg.SuperLU`): with
`P_r[perm_r[i], i] = 1` and `P_c[i, perm_c[i]] = 1`, `P_r A P_c = L U`,
i.e. row `i` of `A` is row `perm_r[i]` of `L U`.

References:
    - Gilbert, J. R., & Peierls, T. (1988). Sparse Partial Pivoting in Time
      Proportional to Arithmetic Operations. SIAM J. Sci. Stat. Comput.,
      9(5), 862-874. DOI: 10.1137/0909058.
    - Davis, T. A. (2006). Direct Methods for Sparse Linear Systems. SIAM.
      Ch. 3 (sparse triangular solve and reach), Ch. 6 (left-looking LU,
      `cs_lu`, threshold pivoting).
    - Li, X. S., et al. SuperLU Users' Guide (the `diag_pivot_thresh`
      option, mirrored by `scipy.sparse.linalg.splu`).
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import isfinite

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
from scijo.sparse.csc import CSCArray
from scijo.sparse.csr import CSRArray


struct SparseLU[dtype: DType = DType.float64](Copyable, Movable, Writable):
    """Sparse LU factorization `P_r A P_c = L U` returned by `splu`.

    Parameters:
        dtype: The floating-point data type.
    """

    var nrows: Int
    """Number of rows of `A`."""
    var ncols: Int
    """Number of columns of `A`."""
    var L: CSCArray[Self.dtype]
    """Unit lower-triangular factor (CSC, explicit unit diagonal, sorted
    row indices)."""
    var U: CSCArray[Self.dtype]
    """Upper-triangular factor (CSC, sorted row indices)."""
    var perm_r: List[Int]
    """Row permutation: row `i` of `A` is row `perm_r[i]` of `L U`."""
    var perm_c: List[Int]
    """Column permutation (the identity: no column ordering is applied)."""

    def __init__(
        out self,
        nrows: Int,
        ncols: Int,
        var L: CSCArray[Self.dtype],
        var U: CSCArray[Self.dtype],
        var perm_r: List[Int],
        var perm_c: List[Int],
    ):
        """Assemble a factorization.

        Args:
            nrows: Number of rows.
            ncols: Number of columns.
            L: Unit lower-triangular factor.
            U: Upper-triangular factor.
            perm_r: Row permutation.
            perm_c: Column permutation.
        """
        self.nrows = nrows
        self.ncols = ncols
        self.L = L^
        self.U = U^
        self.perm_r = perm_r^
        self.perm_c = perm_c^

    def shape(self) -> Tuple[Int, Int]:
        """Return the shape of the factorized matrix.

        Returns:
            `(nrows, ncols)`.
        """
        return (self.nrows, self.ncols)

    def nnz(self) -> Int:
        """Return the number of stored entries in `L` and `U`.

        Returns:
            `L.nnz() + U.nnz()`.
        """
        return self.L.nnz() + self.U.nnz()

    def solve(
        self, b: NDArray[Self.dtype], trans: String = "N"
    ) raises -> NDArray[Self.dtype]:
        """Solve `A x = b` (`trans="N"`) or `A^T x = b` (`trans="T"`).

        Parameters are read with `.item(...)`, so any NuMojo layout of `b`
        is accepted.

        Args:
            b: Right-hand side, 1-D of length `n` or 2-D of shape
                `(n, nrhs)`.
            trans: `"N"` for `A`, `"T"` for `A^T`.

        Returns:
            The solution, with the shape of `b`.

        Raises:
            ScijoError: `invalid_argument` for an unknown `trans`; `shape`
                for a `b` of the wrong shape; `domain` for non-finite `b`.
        """
        comptime fname = "SparseLU.solve"
        if trans != "N" and trans != "T":
            raise ScijoError.invalid_argument(
                "trans must be 'N' or 'T', got '" + trans + "'", fname
            )
        var n = self.nrows
        var transpose = trans == "T"
        if b.ndim == 1:
            if b.shape[0] != n:
                raise ScijoError.shape(
                    "b must have length "
                    + String(n)
                    + ", got "
                    + String(b.shape[0]),
                    fname,
                )
            var rhs = List[Scalar[Self.dtype]](length=n, fill=0)
            for i in range(n):
                rhs[i] = _finite(b.item(i), fname)
            var sol = self._solve_one(rhs, transpose)
            var out = zeros[Self.dtype](Shape(n))
            for i in range(n):
                out.unsafe_store(i, sol[i])
            return out^
        if b.ndim == 2:
            if b.shape[0] != n:
                raise ScijoError.shape(
                    "b must have "
                    + String(n)
                    + " rows, got "
                    + String(b.shape[0]),
                    fname,
                )
            var nrhs = b.shape[1]
            var out = zeros[Self.dtype](Shape(n, nrhs))
            var rhs = List[Scalar[Self.dtype]](length=n, fill=0)
            for j in range(nrhs):
                for i in range(n):
                    rhs[i] = _finite(b.item(i, j), fname)
                var sol = self._solve_one(rhs, transpose)
                for i in range(n):
                    out.unsafe_store(i * nrhs + j, sol[i])
            return out^
        raise ScijoError.shape(
            "b must be 1-D or 2-D, got ndim=" + String(b.ndim), fname
        )

    def _solve_one(
        self, b: List[Scalar[Self.dtype]], transpose: Bool
    ) -> List[Scalar[Self.dtype]]:
        """Solve with one dense right-hand side.

        Args:
            b: Right-hand side.
            transpose: Solve with `A^T` instead of `A`.

        Returns:
            The solution.
        """
        var n = self.nrows
        var c = List[Scalar[Self.dtype]](length=n, fill=0)
        var x = List[Scalar[Self.dtype]](length=n, fill=0)
        if not transpose:
            # A = P_r^T L U P_c^T:  c = P_r b, L U z = c, x = P_c z.
            for i in range(n):
                c[self.perm_r[i]] = b[i]
            _lsolve(self.L, c)
            _usolve(self.U, c)
            for i in range(n):
                x[i] = c[self.perm_c[i]]
        else:
            # A^T = P_c U^T L^T P_r:  c = P_c^T b, U^T L^T z = c, x = P_r^T z.
            for i in range(n):
                c[self.perm_c[i]] = b[i]
            _utsolve(self.U, c)
            _ltsolve(self.L, c)
            for i in range(n):
                x[i] = c[self.perm_r[i]]
        return x^

    def write_to(self, mut writer: Some[Writer]):
        """Write a one-line summary of the factorization.

        Args:
            writer: The writer to receive the summary.
        """
        writer.write(
            "SparseLU(shape=(",
            self.nrows,
            ", ",
            self.ncols,
            "), nnz(L)=",
            self.L.nnz(),
            ", nnz(U)=",
            self.U.nnz(),
            ")",
        )


# ===----------------------------------------------------------------------=== #
# Triangular solves on sorted CSC factors
# ===----------------------------------------------------------------------=== #


def _finite[
    dtype: DType
](v: Scalar[dtype], fname: String) raises -> Scalar[dtype]:
    """Return `v`, raising `domain` if it is not finite.

    Parameters:
        dtype: The floating-point data type.

    Args:
        v: Value.
        fname: Function name reported as the error location.

    Returns:
        `v`.
    """
    if not isfinite(v):
        raise ScijoError.domain("b entries must be finite", fname)
    return v


def _lsolve[dtype: DType](L: CSCArray[dtype], mut x: List[Scalar[dtype]]):
    """Solve `L y = x` in place for unit lower-triangular CSC `L`.

    Parameters:
        dtype: The floating-point data type.

    Args:
        L: Unit lower-triangular factor with sorted row indices.
        x: Right-hand side, overwritten by the solution.
    """
    for j in range(L.ncols):
        var xj = x[j]
        if xj == 0:
            continue
        for p in range(L.indptr[j], L.indptr[j + 1]):
            var i = L.indices[p]
            if i > j:
                x[i] -= L.data[p] * xj


def _usolve[dtype: DType](U: CSCArray[dtype], mut x: List[Scalar[dtype]]):
    """Solve `U y = x` in place for upper-triangular CSC `U`.

    The diagonal is the last entry of each sorted column.

    Parameters:
        dtype: The floating-point data type.

    Args:
        U: Upper-triangular factor with sorted row indices.
        x: Right-hand side, overwritten by the solution.
    """
    for j in range(U.ncols - 1, -1, -1):
        var last = U.indptr[j + 1] - 1
        x[j] /= U.data[last]
        var xj = x[j]
        for p in range(U.indptr[j], last):
            x[U.indices[p]] -= U.data[p] * xj


def _utsolve[dtype: DType](U: CSCArray[dtype], mut x: List[Scalar[dtype]]):
    """Solve `U^T y = x` in place for upper-triangular CSC `U`.

    Parameters:
        dtype: The floating-point data type.

    Args:
        U: Upper-triangular factor with sorted row indices.
        x: Right-hand side, overwritten by the solution.
    """
    for j in range(U.ncols):
        var last = U.indptr[j + 1] - 1
        var s = x[j]
        for p in range(U.indptr[j], last):
            s -= U.data[p] * x[U.indices[p]]
        x[j] = s / U.data[last]


def _ltsolve[dtype: DType](L: CSCArray[dtype], mut x: List[Scalar[dtype]]):
    """Solve `L^T y = x` in place for unit lower-triangular CSC `L`.

    Parameters:
        dtype: The floating-point data type.

    Args:
        L: Unit lower-triangular factor with sorted row indices.
        x: Right-hand side, overwritten by the solution.
    """
    for j in range(L.ncols - 1, -1, -1):
        var s = x[j]
        for p in range(L.indptr[j], L.indptr[j + 1]):
            var i = L.indices[p]
            if i > j:
                s -= L.data[p] * x[i]
        x[j] = s


# ===----------------------------------------------------------------------=== #
# Factorization
# ===----------------------------------------------------------------------=== #


def splu[
    dtype: DType
](A: CSCArray[dtype], diag_pivot_thresh: Float64 = 1.0) raises -> SparseLU[
    dtype
]:
    """Compute the sparse LU factorization `P_r A P_c = L U`.

    Left-looking Gilbert-Peierls LU with threshold partial pivoting (see
    the module docstring). Duplicate entries of `A` are summed.

    Parameters:
        dtype: The floating-point data type.

    Args:
        A: Square CSC matrix.
        diag_pivot_thresh: Threshold in `[0, 1]` for keeping the diagonal
            pivot (`1.0` = partial pivoting).

    Returns:
        The `SparseLU` factorization.

    Raises:
        ScijoError: `shape` if `A` is not square; `invalid_argument` if
            `diag_pivot_thresh` is outside `[0, 1]`; `domain` if `A` has a
            non-finite entry; `singular` if `A` is structurally or
            numerically singular (a column with no nonzero pivot
            candidate).
    """
    comptime fname = "splu"
    if A.nrows != A.ncols:
        raise ScijoError.shape(
            "Matrix must be square, got ("
            + String(A.nrows)
            + ", "
            + String(A.ncols)
            + ")",
            fname,
        )
    if not (diag_pivot_thresh >= 0.0 and diag_pivot_thresh <= 1.0):
        raise ScijoError.invalid_argument(
            "diag_pivot_thresh must be in [0, 1], got "
            + String(diag_pivot_thresh),
            fname,
        )
    for p in range(len(A.data)):
        if not isfinite(A.data[p]):
            raise ScijoError.domain("Matrix entries must be finite", fname)

    var n = A.ncols
    var thresh = Scalar[dtype](diag_pivot_thresh)
    # pinv[i] = pivot step of original row i, -1 while unpivoted.
    var pinv = List[Int](length=n, fill=-1)
    # L columns hold original row indices until the final remap; the pivot
    # entry (value 1) is stored first in each column.
    var Lp = List[Int](capacity=n + 1)
    var Li = List[Int]()
    var Lx = List[Scalar[dtype]]()
    var Up = List[Int](capacity=n + 1)
    var Ui = List[Int]()
    var Ux = List[Scalar[dtype]]()
    Lp.append(0)
    Up.append(0)

    var x = List[Scalar[dtype]](length=n, fill=0)
    var mark = List[Int](length=n, fill=-1)
    var post = List[Int]()
    var stack_node = List[Int]()
    var stack_pos = List[Int]()

    for k in range(n):
        # Reach of A[:, k] in the graph of L (Davis 2006, cs_reach): a DFS
        # whose postorder, reversed, is a topological order.
        post.clear()
        for pa in range(A.indptr[k], A.indptr[k + 1]):
            var root = A.indices[pa]
            if mark[root] == k:
                continue
            mark[root] = k
            stack_node.clear()
            stack_pos.clear()
            stack_node.append(root)
            stack_pos.append(Lp[pinv[root]] + 1 if pinv[root] >= 0 else 0)
            while len(stack_node) > 0:
                var top = len(stack_node) - 1
                var node = stack_node[top]
                var j = pinv[node]
                var pushed = False
                if j >= 0:
                    var end = Lp[j + 1]
                    var pos = stack_pos[top]
                    while pos < end:
                        var child = Li[pos]
                        pos += 1
                        if mark[child] != k:
                            mark[child] = k
                            stack_pos[top] = pos
                            stack_node.append(child)
                            stack_pos.append(
                                Lp[pinv[child]] + 1 if pinv[child] >= 0 else 0
                            )
                            pushed = True
                            break
                    if not pushed:
                        stack_pos[top] = pos
                if not pushed:
                    post.append(node)
                    _ = stack_node.pop()
                    _ = stack_pos.pop()

        # Sparse triangular solve L x = A[:, k] over the reach.
        for pa in range(A.indptr[k], A.indptr[k + 1]):
            x[A.indices[pa]] += A.data[pa]
        var ipiv = -1
        var amax = Scalar[dtype](-1)
        for t in range(len(post) - 1, -1, -1):
            var i = post[t]
            var j = pinv[i]
            if j < 0:
                var a = abs(x[i])
                if a > amax:
                    amax = a
                    ipiv = i
                continue
            var xi = x[i]
            Ui.append(j)
            Ux.append(xi)
            if xi != 0:
                for p in range(Lp[j] + 1, Lp[j + 1]):
                    x[Li[p]] -= Lx[p] * xi

        # Threshold partial pivoting (Davis 2006, cs_lu).
        if ipiv == -1 or amax <= 0:
            raise ScijoError.singular(
                "Matrix is structurally or numerically singular", fname
            )
        if (
            pinv[k] < 0
            and mark[k] == k
            and abs(x[k]) > 0
            and abs(x[k]) >= thresh * amax
        ):
            ipiv = k
        var piv = x[ipiv]
        pinv[ipiv] = k
        Ui.append(k)
        Ux.append(piv)
        Up.append(len(Ui))
        Li.append(ipiv)
        Lx.append(Scalar[dtype](1))
        for t in range(len(post)):
            var i = post[t]
            if pinv[i] < 0:
                Li.append(i)
                Lx.append(x[i] / piv)
        Lp.append(len(Li))
        for t in range(len(post)):
            x[post[t]] = 0

    for p in range(len(Li)):
        Li[p] = pinv[Li[p]]
    var L = CSCArray[dtype](n, n, Lp^, Li^, Lx^)
    var U = CSCArray[dtype](n, n, Up^, Ui^, Ux^)
    L.sort_indices()
    U.sort_indices()
    var perm_c = List[Int](capacity=n)
    for i in range(n):
        perm_c.append(i)
    return SparseLU[dtype](n, n, L^, U^, pinv^, perm_c^)


def splu[
    dtype: DType
](A: CSRArray[dtype], diag_pivot_thresh: Float64 = 1.0) raises -> SparseLU[
    dtype
]:
    """Compute the sparse LU factorization of a CSR matrix (converted to
    CSC first).

    Parameters:
        dtype: The floating-point data type.

    Args:
        A: Square CSR matrix.
        diag_pivot_thresh: Threshold in `[0, 1]` for keeping the diagonal
            pivot.

    Returns:
        The `SparseLU` factorization.

    Raises:
        ScijoError: As for the CSC overload.
    """
    return splu(A.to_csc(), diag_pivot_thresh)


def spsolve[
    dtype: DType
](A: CSCArray[dtype], b: NDArray[dtype]) raises -> NDArray[dtype]:
    """Solve `A x = b` for square CSC `A` by sparse LU.

    Parameters:
        dtype: The floating-point data type.

    Args:
        A: Square CSC matrix.
        b: Right-hand side, 1-D of length `n` or 2-D `(n, nrhs)`.

    Returns:
        The solution, with the shape of `b`.

    Raises:
        ScijoError: As for `splu` and `SparseLU.solve`.
    """
    return splu(A).solve(b)


def spsolve[
    dtype: DType
](A: CSRArray[dtype], b: NDArray[dtype]) raises -> NDArray[dtype]:
    """Solve `A x = b` for square CSR `A` by sparse LU.

    Parameters:
        dtype: The floating-point data type.

    Args:
        A: Square CSR matrix.
        b: Right-hand side, 1-D of length `n` or 2-D `(n, nrhs)`.

    Returns:
        The solution, with the shape of `b`.

    Raises:
        ScijoError: As for `splu` and `SparseLU.solve`.
    """
    return splu(A.to_csc()).solve(b)
