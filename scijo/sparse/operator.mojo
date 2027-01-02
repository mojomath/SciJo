# ===----------------------------------------------------------------------=== #
# SciJo: Sparse module - LinearOperator trait and composable operators
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Linear Operators (`scijo.sparse.operator`)
=============================================
A `LinearOperator` is anything that can apply itself and its transpose to
vectors, in the sense of `scipy.sparse.linalg.LinearOperator`. Algorithms
written generically over `Op: LinearOperator` (e.g. Krylov solvers) accept
sparse arrays, dense matrices, matrix-free operators, and lazy compositions
of these through static dispatch.

Concrete operators:
- `COOArray`, `CSRArray`, `CSCArray` (sparse arrays conform directly).
- `MatrixLinearOperator` (dense 2-D matrix; see `aslinearoperator`).
- `DiagonalLinearOperator` (e.g. a Jacobi preconditioner).
- `IdentityLinearOperator`.
- `FunctionLinearOperator` (matrix-free: user `matvec` / `rmatvec`).

Lazy compositions, which never materialize the resulting matrix:
- `AdjointLinearOperator` (`A^T`), `ScaledLinearOperator` (`alpha * A`),
  `SumLinearOperator` (`A + B` / `A - B`), `ProductLinearOperator`
  (`A @ B`), with the helpers `adjoint_operator`, `scaled_operator`,
  `sum_operator`, and `product_operator`.

Each composite stores its own copy of its operands (Mojo value semantics),
so later changes to an operand do not affect an operator built from it.
Only real dtypes are supported, so the adjoint is the transpose.

Mojo 1.3.0 notes:
- The element type is the associated member `element_dtype`, not `dtype`:
  a struct parameter named `dtype` cannot satisfy a trait member of the same
  name, and traits cannot take parameters. Conforming structs keep their
  `dtype` parameter and declare `comptime element_dtype: DType = Self.dtype`.
- `matmat` / `rmatmat` have default implementations on the trait that apply
  `matvec` / `rmatvec` column by column; sparse arrays and the concrete
  operators override them with direct products.
- The trait refines `Copyable, Deinitable, Movable` so that composites can
  hold operands of a generic operator type as fields.
- `FunctionLinearOperator` takes its callbacks as compile-time `thin`
  function parameters, which cannot capture state. For an operator that
  needs runtime data, write a small struct that conforms to
  `LinearOperator`.

Examples
--------
    ```mojo
    from numojo.core.ndarray import NDArray
    from scijo.sparse import (
        LinearOperator, identity, product_operator, adjoint_operator,
    )

    def apply[
        Op: LinearOperator
    ](op: Op, x: NDArray[Op.element_dtype]) raises -> NDArray[
        Op.element_dtype
    ]:
        return op.matvec(x)

    var A = identity(3)
    var AtA = product_operator(adjoint_operator(A), A)  # lazy A^T A
    ```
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
    _check_matmat_rhs,
    _check_vector,
)


trait LinearOperator(Copyable, Deinitable, Movable):
    """Abstract linear map `A` with forward and transpose products.

    Required: `element_dtype`, `shape`, `matvec`, `rmatvec`. `matmat` and
    `rmatmat` default to column-by-column `matvec` / `rmatvec`.
    """

    comptime element_dtype: DType
    """The floating-point data type of the operator and its vectors."""

    def shape(self) -> Tuple[Int, Int]:
        """Return `(nrows, ncols)` of the operator.

        Returns:
            The operator shape.
        """
        ...

    def matvec(
        self, x: NDArray[Self.element_dtype]
    ) raises -> NDArray[Self.element_dtype]:
        """Compute `y = A @ x` for a 1-D vector `x` of length `ncols`.

        Args:
            x: Input vector of length `ncols`.

        Returns:
            Output vector of length `nrows`.

        Raises:
            ScijoError: If `x` is not 1-D of length `ncols`.
        """
        ...

    def rmatvec(
        self, x: NDArray[Self.element_dtype]
    ) raises -> NDArray[Self.element_dtype]:
        """Compute `y = A^T @ x` for a 1-D vector `x` of length `nrows`.

        Args:
            x: Input vector of length `nrows`.

        Returns:
            Output vector of length `ncols`.

        Raises:
            ScijoError: If `x` is not 1-D of length `nrows`.
        """
        ...

    def matmat(
        self, x: NDArray[Self.element_dtype]
    ) raises -> NDArray[Self.element_dtype]:
        """Compute `Y = A @ X` for a 2-D `X` of shape `(ncols, k)`.

        The default applies `matvec` to each column of `X`.

        Args:
            x: A 2-D array with `ncols` rows.

        Returns:
            The `(nrows, k)` product.

        Raises:
            ScijoError: `shape` if `x` is not 2-D with `ncols` rows, or if
                `matvec` returns a vector of the wrong length.
        """
        var s = self.shape()
        _check_matmat_rhs[Self.element_dtype](
            x, s[0], s[1], s[1], "LinearOperator.matmat"
        )
        var k = x.shape[1]
        var out = zeros[Self.element_dtype](Shape(s[0], k))
        for j in range(k):
            var col = zeros[Self.element_dtype](Shape(s[1]))
            for i in range(s[1]):
                col.unsafe_store(i, x.item(i, j))
            var y = self.matvec(col)
            _check_result[Self.element_dtype](y, s[0], "LinearOperator.matmat")
            for i in range(s[0]):
                out.unsafe_store(i * k + j, y.item(i))
        return out^

    def rmatmat(
        self, x: NDArray[Self.element_dtype]
    ) raises -> NDArray[Self.element_dtype]:
        """Compute `Y = A^T @ X` for a 2-D `X` of shape `(nrows, k)`.

        The default applies `rmatvec` to each column of `X`.

        Args:
            x: A 2-D array with `nrows` rows.

        Returns:
            The `(ncols, k)` product.

        Raises:
            ScijoError: `shape` if `x` is not 2-D with `nrows` rows, or if
                `rmatvec` returns a vector of the wrong length.
        """
        var s = self.shape()
        _check_matmat_rhs[Self.element_dtype](
            x, s[0], s[1], s[0], "LinearOperator.rmatmat"
        )
        var k = x.shape[1]
        var out = zeros[Self.element_dtype](Shape(s[1], k))
        for j in range(k):
            var col = zeros[Self.element_dtype](Shape(s[0]))
            for i in range(s[0]):
                col.unsafe_store(i, x.item(i, j))
            var y = self.rmatvec(col)
            _check_result[Self.element_dtype](y, s[1], "LinearOperator.rmatmat")
            for i in range(s[1]):
                out.unsafe_store(i * k + j, y.item(i))
        return out^


# ===----------------------------------------------------------------------=== #
# Shared helpers
# ===----------------------------------------------------------------------=== #


def _check_result[
    dtype: DType
](y: NDArray[dtype], n: Int, fname: String) raises:
    """Validate that an operator returned a 1-D vector of length `n`.

    Parameters:
        dtype: The floating-point data type.

    Args:
        y: The vector returned by `matvec` / `rmatvec`.
        n: Expected length.
        fname: Function name reported as the error location.

    Raises:
        ScijoError: `shape` if `y` is not 1-D of length `n`.
    """
    if y.ndim != 1 or y.shape[0] != n:
        raise ScijoError.shape(
            "Operator returned an array of ndim="
            + String(y.ndim)
            + " and size "
            + String(y.size)
            + ", expected a 1-D vector of length "
            + String(n),
            fname,
        )


def _lincomb[
    dtype: DType
](
    alpha: Scalar[dtype],
    y1: NDArray[dtype],
    beta: Scalar[dtype],
    y2: NDArray[dtype],
    fname: String,
) raises -> NDArray[dtype]:
    """Return `alpha * y1 + beta * y2` as a new C-contiguous array.

    Elements are read with `item(i)` (logical row-major index), so any
    layout of the operator outputs is accepted.

    Parameters:
        dtype: The floating-point data type.

    Args:
        alpha: Coefficient of `y1`.
        y1: First array.
        beta: Coefficient of `y2`.
        y2: Second array, of the same shape as `y1`.
        fname: Function name reported as the error location.

    Returns:
        The linear combination.

    Raises:
        ScijoError: `shape` if the shapes differ.
    """
    var same = y1.ndim == y2.ndim
    if same:
        for d in range(y1.ndim):
            if y1.shape[d] != y2.shape[d]:
                same = False
    if not same:
        raise ScijoError.shape(
            "Operands returned arrays of different shapes", fname
        )
    var out = zeros[dtype](y1.shape)
    for i in range(y1.size):
        out.unsafe_store(i, alpha * y1.item(i) + beta * y2.item(i))
    return out^


def _scaled[
    dtype: DType
](alpha: Scalar[dtype], y: NDArray[dtype]) raises -> NDArray[dtype]:
    """Return `alpha * y` as a new C-contiguous array.

    Parameters:
        dtype: The floating-point data type.

    Args:
        alpha: Scale factor.
        y: Input array.

    Returns:
        The scaled array.
    """
    var out = zeros[dtype](y.shape)
    for i in range(y.size):
        out.unsafe_store(i, alpha * y.item(i))
    return out^


def _check_dims(nrows: Int, ncols: Int, fname: String) raises:
    """Validate a non-negative operator shape.

    Args:
        nrows: Number of rows.
        ncols: Number of columns.
        fname: Function name reported as the error location.

    Raises:
        ScijoError: `shape` if either dimension is negative.
    """
    if nrows < 0 or ncols < 0:
        raise ScijoError.shape(
            "Shape must be non-negative, got ("
            + String(nrows)
            + ", "
            + String(ncols)
            + ")",
            fname,
        )


# ===----------------------------------------------------------------------=== #
# Concrete operators
# ===----------------------------------------------------------------------=== #


struct MatrixLinearOperator[dtype: DType = DType.float64](
    Copyable, LinearOperator, Movable, Writable
):
    """A `LinearOperator` backed by a dense 2-D `NDArray`.

    Mirrors `scipy.sparse.linalg.MatrixLinearOperator`; build one with
    `aslinearoperator`.

    Parameters:
        dtype: The floating-point data type.
    """

    comptime element_dtype: DType = Self.dtype
    """The floating-point data type (`LinearOperator` requirement)."""
    var a: NDArray[Self.dtype]
    """The wrapped 2-D matrix."""
    var nrows: Int
    """Number of rows of `a`."""
    var ncols: Int
    """Number of columns of `a`."""

    def __init__(out self, var a: NDArray[Self.dtype]) raises:
        """Wrap a dense matrix.

        Args:
            a: A 2-D array.

        Raises:
            ScijoError: `shape` if `a` is not 2-D.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "SciJo [sparse]: dtype must be floating-point"
        _check_dense_2d[Self.dtype](a, "MatrixLinearOperator")
        self.nrows = a.shape[0]
        self.ncols = a.shape[1]
        self.a = a^

    def shape(self) -> Tuple[Int, Int]:
        """Return `(nrows, ncols)` of the wrapped matrix.

        Returns:
            The matrix shape.
        """
        return (self.nrows, self.ncols)

    def matvec(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Compute `y = A @ x` in `O(nrows * ncols)`.

        Args:
            x: Input vector of length `ncols`.

        Returns:
            Output vector of length `nrows`.

        Raises:
            ScijoError: `shape` if `x` is not 1-D of length `ncols`.
        """
        _check_vector[Self.dtype](x, self.ncols, "MatrixLinearOperator.matvec")
        var y = zeros[Self.dtype](Shape(self.nrows))
        for i in range(self.nrows):
            var acc: Scalar[Self.dtype] = 0
            for j in range(self.ncols):
                acc += self.a.item(i, j) * x.unsafe_load(j)
            y.unsafe_store(i, acc)
        return y^

    def rmatvec(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Compute `y = A^T @ x` in `O(nrows * ncols)`.

        Args:
            x: Input vector of length `nrows`.

        Returns:
            Output vector of length `ncols`.

        Raises:
            ScijoError: `shape` if `x` is not 1-D of length `nrows`.
        """
        _check_vector[Self.dtype](x, self.nrows, "MatrixLinearOperator.rmatvec")
        var y = zeros[Self.dtype](Shape(self.ncols))
        for i in range(self.nrows):
            var xi = x.unsafe_load(i)
            for j in range(self.ncols):
                y.unsafe_store(j, y.unsafe_load(j) + self.a.item(i, j) * xi)
        return y^

    def matmat(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Compute the dense product `Y = A @ X`.

        Args:
            x: A 2-D array of shape `(ncols, k)`.

        Returns:
            The `(nrows, k)` product.

        Raises:
            ScijoError: `shape` if `x` is not 2-D with `ncols` rows.
        """
        _check_matmat_rhs[Self.dtype](
            x, self.nrows, self.ncols, self.ncols, "MatrixLinearOperator.matmat"
        )
        var k = x.shape[1]
        var out = zeros[Self.dtype](Shape(self.nrows, k))
        for i in range(self.nrows):
            for p in range(self.ncols):
                var a_ip = self.a.item(i, p)
                for j in range(k):
                    out.unsafe_store(
                        i * k + j,
                        out.unsafe_load(i * k + j) + a_ip * x.item(p, j),
                    )
        return out^

    def rmatmat(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Compute the dense product `Y = A^T @ X`.

        Args:
            x: A 2-D array of shape `(nrows, k)`.

        Returns:
            The `(ncols, k)` product.

        Raises:
            ScijoError: `shape` if `x` is not 2-D with `nrows` rows.
        """
        _check_matmat_rhs[Self.dtype](
            x,
            self.nrows,
            self.ncols,
            self.nrows,
            "MatrixLinearOperator.rmatmat",
        )
        var k = x.shape[1]
        var out = zeros[Self.dtype](Shape(self.ncols, k))
        for i in range(self.nrows):
            for p in range(self.ncols):
                var a_ip = self.a.item(i, p)
                for j in range(k):
                    out.unsafe_store(
                        p * k + j,
                        out.unsafe_load(p * k + j) + a_ip * x.item(i, j),
                    )
        return out^

    def write_to(self, mut writer: Some[Writer]):
        """Write a concise summary of the operator.

        Args:
            writer: The writer to receive the summary.
        """
        writer.write(
            "MatrixLinearOperator(shape=(", self.nrows, ", ", self.ncols, "))"
        )


def aslinearoperator[
    dtype: DType
](a: NDArray[dtype]) raises -> MatrixLinearOperator[dtype]:
    """Wrap a dense 2-D array as a `LinearOperator`.

    Mirrors `scipy.sparse.linalg.aslinearoperator` for dense input. Sparse
    arrays already conform to `LinearOperator` and need no wrapping.

    Parameters:
        dtype: The floating-point data type.

    Args:
        a: A 2-D array (copied into the operator).

    Returns:
        The wrapping `MatrixLinearOperator`.

    Raises:
        ScijoError: `shape` if `a` is not 2-D.
    """
    return MatrixLinearOperator[dtype](a.copy())


struct DiagonalLinearOperator[dtype: DType = DType.float64](
    Copyable, LinearOperator, Movable, Writable
):
    """A square diagonal `LinearOperator`, `A = diag(d)`.

    `matvec` and `rmatvec` cost `O(n)`; with the reciprocal diagonal this is
    a Jacobi preconditioner.

    Parameters:
        dtype: The floating-point data type.
    """

    comptime element_dtype: DType = Self.dtype
    """The floating-point data type (`LinearOperator` requirement)."""
    var diag: NDArray[Self.dtype]
    """The diagonal entries (a contiguous 1-D copy of the input)."""
    var n: Int
    """Dimension of the operator."""

    def __init__(out self, d: NDArray[Self.dtype]) raises:
        """Build `diag(d)`.

        Args:
            d: A 1-D array of diagonal entries (copied).

        Raises:
            ScijoError: `shape` if `d` is not 1-D.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "SciJo [sparse]: dtype must be floating-point"
        if d.ndim != 1:
            raise ScijoError.shape(
                "Expected a 1-D diagonal, got ndim=" + String(d.ndim),
                "DiagonalLinearOperator",
            )
        self.n = d.shape[0]
        self.diag = zeros[Self.dtype](Shape(self.n))
        for i in range(self.n):
            self.diag.unsafe_store(i, d.item(i))

    def shape(self) -> Tuple[Int, Int]:
        """Return `(n, n)`.

        Returns:
            The operator shape.
        """
        return (self.n, self.n)

    def matvec(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Compute `y = d * x` elementwise.

        Args:
            x: Input vector of length `n`.

        Returns:
            Output vector of length `n`.

        Raises:
            ScijoError: `shape` if `x` is not 1-D of length `n`.
        """
        _check_vector[Self.dtype](x, self.n, "DiagonalLinearOperator.matvec")
        return self._apply(x)

    def rmatvec(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Compute `y = d * x` elementwise (a diagonal matrix is symmetric).

        Args:
            x: Input vector of length `n`.

        Returns:
            Output vector of length `n`.

        Raises:
            ScijoError: `shape` if `x` is not 1-D of length `n`.
        """
        _check_vector[Self.dtype](x, self.n, "DiagonalLinearOperator.rmatvec")
        return self._apply(x)

    def _apply(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Elementwise `d * x` for a validated vector.

        Args:
            x: Validated 1-D vector of length `n`.

        Returns:
            The product.
        """
        var y = zeros[Self.dtype](Shape(self.n))
        for i in range(self.n):
            y.unsafe_store(i, self.diag.unsafe_load(i) * x.unsafe_load(i))
        return y^

    def matmat(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Scale row `i` of `X` by `d[i]`.

        Args:
            x: A 2-D array with `n` rows.

        Returns:
            The `(n, k)` product.

        Raises:
            ScijoError: `shape` if `x` is not 2-D with `n` rows.
        """
        _check_matmat_rhs[Self.dtype](
            x, self.n, self.n, self.n, "DiagonalLinearOperator.matmat"
        )
        return self._apply_rows(x)

    def rmatmat(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Scale row `i` of `X` by `d[i]` (same as `matmat`).

        Args:
            x: A 2-D array with `n` rows.

        Returns:
            The `(n, k)` product.

        Raises:
            ScijoError: `shape` if `x` is not 2-D with `n` rows.
        """
        _check_matmat_rhs[Self.dtype](
            x, self.n, self.n, self.n, "DiagonalLinearOperator.rmatmat"
        )
        return self._apply_rows(x)

    def _apply_rows(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Row scaling `diag(d) @ X` for a validated 2-D `X`.

        Args:
            x: Validated 2-D array with `n` rows.

        Returns:
            The product.
        """
        var k = x.shape[1]
        var out = zeros[Self.dtype](Shape(self.n, k))
        for i in range(self.n):
            var di = self.diag.unsafe_load(i)
            for j in range(k):
                out.unsafe_store(i * k + j, di * x.item(i, j))
        return out^

    def write_to(self, mut writer: Some[Writer]):
        """Write a concise summary of the operator.

        Args:
            writer: The writer to receive the summary.
        """
        writer.write("DiagonalLinearOperator(n=", self.n, ")")


struct IdentityLinearOperator[dtype: DType = DType.float64](
    Copyable, LinearOperator, Movable, Writable
):
    """The `n x n` identity map as a `LinearOperator`.

    Parameters:
        dtype: The floating-point data type.
    """

    comptime element_dtype: DType = Self.dtype
    """The floating-point data type (`LinearOperator` requirement)."""
    var n: Int
    """Dimension of the operator."""

    def __init__(out self, n: Int) raises:
        """Build the `n x n` identity.

        Args:
            n: Dimension, `n >= 0`.

        Raises:
            ScijoError: `shape` if `n < 0`.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "SciJo [sparse]: dtype must be floating-point"
        if n < 0:
            raise ScijoError.shape(
                "n must be non-negative, got " + String(n),
                "IdentityLinearOperator",
            )
        self.n = n

    def shape(self) -> Tuple[Int, Int]:
        """Return `(n, n)`.

        Returns:
            The operator shape.
        """
        return (self.n, self.n)

    def matvec(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Return a copy of `x`.

        Args:
            x: Input vector of length `n`.

        Returns:
            A copy of `x`.

        Raises:
            ScijoError: `shape` if `x` is not 1-D of length `n`.
        """
        _check_vector[Self.dtype](x, self.n, "IdentityLinearOperator.matvec")
        return x.copy()

    def rmatvec(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Return a copy of `x`.

        Args:
            x: Input vector of length `n`.

        Returns:
            A copy of `x`.

        Raises:
            ScijoError: `shape` if `x` is not 1-D of length `n`.
        """
        _check_vector[Self.dtype](x, self.n, "IdentityLinearOperator.rmatvec")
        return x.copy()

    def matmat(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Return a copy of `X`.

        Args:
            x: A 2-D array with `n` rows.

        Returns:
            A copy of `x`.

        Raises:
            ScijoError: `shape` if `x` is not 2-D with `n` rows.
        """
        _check_matmat_rhs[Self.dtype](
            x, self.n, self.n, self.n, "IdentityLinearOperator.matmat"
        )
        return x.copy()

    def rmatmat(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Return a copy of `X`.

        Args:
            x: A 2-D array with `n` rows.

        Returns:
            A copy of `x`.

        Raises:
            ScijoError: `shape` if `x` is not 2-D with `n` rows.
        """
        _check_matmat_rhs[Self.dtype](
            x, self.n, self.n, self.n, "IdentityLinearOperator.rmatmat"
        )
        return x.copy()

    def write_to(self, mut writer: Some[Writer]):
        """Write a concise summary of the operator.

        Args:
            writer: The writer to receive the summary.
        """
        writer.write("IdentityLinearOperator(n=", self.n, ")")


struct FunctionLinearOperator[
    dtype: DType,
    mv: def(NDArray[dtype]) raises thin -> NDArray[dtype],
    rmv: def(NDArray[dtype]) raises thin -> NDArray[dtype],
](Copyable, LinearOperator, Movable, Writable):
    """A matrix-free `LinearOperator` defined by user functions.

    This is the main use of `scipy.sparse.linalg.LinearOperator`: an
    operator (e.g. a PDE stencil) that is applied without ever being stored.
    The input is validated before each call and the output length after it.
    `matmat` / `rmatmat` use the trait defaults (column by column).

    Parameters:
        dtype: The floating-point data type.
        mv: Computes `A @ x` for `x` of length `ncols`.
        rmv: Computes `A^T @ x` for `x` of length `nrows`.
    """

    comptime element_dtype: DType = Self.dtype
    """The floating-point data type (`LinearOperator` requirement)."""
    var nrows: Int
    """Number of rows."""
    var ncols: Int
    """Number of columns."""

    def __init__(out self, nrows: Int, ncols: Int) raises:
        """Build an `nrows x ncols` operator from `mv` and `rmv`.

        Args:
            nrows: Number of rows, `>= 0`.
            ncols: Number of columns, `>= 0`.

        Raises:
            ScijoError: `shape` if either dimension is negative.
        """
        comptime assert (
            Self.dtype.is_floating_point()
        ), "SciJo [sparse]: dtype must be floating-point"
        _check_dims(nrows, ncols, "FunctionLinearOperator")
        self.nrows = nrows
        self.ncols = ncols

    def shape(self) -> Tuple[Int, Int]:
        """Return `(nrows, ncols)`.

        Returns:
            The operator shape.
        """
        return (self.nrows, self.ncols)

    def matvec(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Compute `y = mv(x)`.

        Args:
            x: Input vector of length `ncols`.

        Returns:
            Output vector of length `nrows`.

        Raises:
            ScijoError: `shape` if `x` is not 1-D of length `ncols` or `mv`
                returns a vector of the wrong length; errors raised by `mv`
                propagate.
        """
        _check_vector[Self.dtype](
            x, self.ncols, "FunctionLinearOperator.matvec"
        )
        var y = Self.mv(x)
        _check_result[Self.dtype](
            y, self.nrows, "FunctionLinearOperator.matvec"
        )
        return y^

    def rmatvec(self, x: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Compute `y = rmv(x)`.

        Args:
            x: Input vector of length `nrows`.

        Returns:
            Output vector of length `ncols`.

        Raises:
            ScijoError: `shape` if `x` is not 1-D of length `nrows` or `rmv`
                returns a vector of the wrong length; errors raised by `rmv`
                propagate.
        """
        _check_vector[Self.dtype](
            x, self.nrows, "FunctionLinearOperator.rmatvec"
        )
        var y = Self.rmv(x)
        _check_result[Self.dtype](
            y, self.ncols, "FunctionLinearOperator.rmatvec"
        )
        return y^

    def write_to(self, mut writer: Some[Writer]):
        """Write a concise summary of the operator.

        Args:
            writer: The writer to receive the summary.
        """
        writer.write(
            "FunctionLinearOperator(shape=(",
            self.nrows,
            ", ",
            self.ncols,
            "))",
        )


# ===----------------------------------------------------------------------=== #
# Lazy compositions
# ===----------------------------------------------------------------------=== #


struct AdjointLinearOperator[Op: LinearOperator](
    Copyable, LinearOperator, Movable, Writable
):
    """Lazy transpose `A^T` of a real operator.

    Swaps the shape and exchanges `matvec` / `rmatvec` (and `matmat` /
    `rmatmat`) without materializing `A^T`.

    Parameters:
        Op: The wrapped operator type.
    """

    comptime element_dtype: DType = Self.Op.element_dtype
    """The floating-point data type of `Op`."""
    var op: Self.Op
    """The wrapped operator `A`."""

    def __init__(out self, var op: Self.Op):
        """Wrap `op` as its transpose.

        Args:
            op: The operator `A` (moved in).
        """
        self.op = op^

    def shape(self) -> Tuple[Int, Int]:
        """Return `(A.ncols, A.nrows)`.

        Returns:
            The operator shape.
        """
        var s = self.op.shape()
        return (s[1], s[0])

    def matvec(
        self, x: NDArray[Self.element_dtype]
    ) raises -> NDArray[Self.element_dtype]:
        """Compute `A^T @ x` as `A.rmatvec(x)`.

        Args:
            x: Input vector of length `A.nrows`.

        Returns:
            Output vector of length `A.ncols`.

        Raises:
            ScijoError: If `A.rmatvec` raises.
        """
        return self.op.rmatvec(x)

    def rmatvec(
        self, x: NDArray[Self.element_dtype]
    ) raises -> NDArray[Self.element_dtype]:
        """Compute `(A^T)^T @ x` as `A.matvec(x)`.

        Args:
            x: Input vector of length `A.ncols`.

        Returns:
            Output vector of length `A.nrows`.

        Raises:
            ScijoError: If `A.matvec` raises.
        """
        return self.op.matvec(x)

    def matmat(
        self, x: NDArray[Self.element_dtype]
    ) raises -> NDArray[Self.element_dtype]:
        """Compute `A^T @ X` as `A.rmatmat(X)`.

        Args:
            x: A 2-D array with `A.nrows` rows.

        Returns:
            The `(A.ncols, k)` product.

        Raises:
            ScijoError: If `A.rmatmat` raises.
        """
        return self.op.rmatmat(x)

    def rmatmat(
        self, x: NDArray[Self.element_dtype]
    ) raises -> NDArray[Self.element_dtype]:
        """Compute `A @ X` as `A.matmat(X)`.

        Args:
            x: A 2-D array with `A.ncols` rows.

        Returns:
            The `(A.nrows, k)` product.

        Raises:
            ScijoError: If `A.matmat` raises.
        """
        return self.op.matmat(x)

    def write_to(self, mut writer: Some[Writer]):
        """Write a concise summary of the operator.

        Args:
            writer: The writer to receive the summary.
        """
        var s = self.shape()
        writer.write("AdjointLinearOperator(shape=(", s[0], ", ", s[1], "))")


struct ScaledLinearOperator[Op: LinearOperator](
    Copyable, LinearOperator, Movable, Writable
):
    """Lazy scalar multiple `alpha * A`.

    Parameters:
        Op: The wrapped operator type.
    """

    comptime element_dtype: DType = Self.Op.element_dtype
    """The floating-point data type of `Op`."""
    var op: Self.Op
    """The wrapped operator `A`."""
    var alpha: Scalar[Self.Op.element_dtype]
    """The scale factor."""

    def __init__(
        out self, alpha: Scalar[Self.Op.element_dtype], var op: Self.Op
    ):
        """Build `alpha * op`.

        Args:
            alpha: Scale factor.
            op: The operator `A` (moved in).
        """
        self.alpha = alpha
        self.op = op^

    def shape(self) -> Tuple[Int, Int]:
        """Return the shape of `A`.

        Returns:
            The operator shape.
        """
        return self.op.shape()

    def matvec(
        self, x: NDArray[Self.element_dtype]
    ) raises -> NDArray[Self.element_dtype]:
        """Compute `alpha * (A @ x)`.

        Args:
            x: Input vector of length `ncols`.

        Returns:
            Output vector of length `nrows`.

        Raises:
            ScijoError: If `A.matvec` raises.
        """
        return _scaled[Self.element_dtype](self.alpha, self.op.matvec(x))

    def rmatvec(
        self, x: NDArray[Self.element_dtype]
    ) raises -> NDArray[Self.element_dtype]:
        """Compute `alpha * (A^T @ x)` (real `alpha`).

        Args:
            x: Input vector of length `nrows`.

        Returns:
            Output vector of length `ncols`.

        Raises:
            ScijoError: If `A.rmatvec` raises.
        """
        return _scaled[Self.element_dtype](self.alpha, self.op.rmatvec(x))

    def matmat(
        self, x: NDArray[Self.element_dtype]
    ) raises -> NDArray[Self.element_dtype]:
        """Compute `alpha * (A @ X)`.

        Args:
            x: A 2-D array with `ncols` rows.

        Returns:
            The `(nrows, k)` product.

        Raises:
            ScijoError: If `A.matmat` raises.
        """
        return _scaled[Self.element_dtype](self.alpha, self.op.matmat(x))

    def rmatmat(
        self, x: NDArray[Self.element_dtype]
    ) raises -> NDArray[Self.element_dtype]:
        """Compute `alpha * (A^T @ X)`.

        Args:
            x: A 2-D array with `nrows` rows.

        Returns:
            The `(ncols, k)` product.

        Raises:
            ScijoError: If `A.rmatmat` raises.
        """
        return _scaled[Self.element_dtype](self.alpha, self.op.rmatmat(x))

    def write_to(self, mut writer: Some[Writer]):
        """Write a concise summary of the operator.

        Args:
            writer: The writer to receive the summary.
        """
        var s = self.shape()
        writer.write(
            "ScaledLinearOperator(shape=(",
            s[0],
            ", ",
            s[1],
            "), alpha=",
            self.alpha,
            ")",
        )


struct SumLinearOperator[A: LinearOperator, B: LinearOperator](
    Copyable, LinearOperator, Movable, Writable
):
    """Lazy sum `A + B` (or difference `A - B`).

    `A` and `B` must have the same `element_dtype` (checked at compile time)
    and the same shape (checked at construction).

    Parameters:
        A: Type of the left operand.
        B: Type of the right operand.
    """

    comptime element_dtype: DType = Self.A.element_dtype
    """The floating-point data type of both operands."""
    var a: Self.A
    """The left operand."""
    var b: Self.B
    """The right operand."""
    var subtract: Bool
    """Whether the operator is `A - B` rather than `A + B`."""

    def __init__(
        out self, var a: Self.A, var b: Self.B, subtract: Bool = False
    ) raises:
        """Build `a + b`, or `a - b` if `subtract`.

        Args:
            a: The left operand (moved in).
            b: The right operand (moved in).
            subtract: Compute `a - b` instead of `a + b`.

        Raises:
            ScijoError: `shape` if the operand shapes differ.
        """
        comptime assert (
            Self.A.element_dtype == Self.B.element_dtype
        ), "SciJo [sparse]: SumLinearOperator operands must share a dtype"
        var sa = a.shape()
        var sb = b.shape()
        if sa[0] != sb[0] or sa[1] != sb[1]:
            raise ScijoError.shape(
                "Shape mismatch: ("
                + String(sa[0])
                + ", "
                + String(sa[1])
                + ") vs ("
                + String(sb[0])
                + ", "
                + String(sb[1])
                + ")",
                "SumLinearOperator",
            )
        self.a = a^
        self.b = b^
        self.subtract = subtract

    def shape(self) -> Tuple[Int, Int]:
        """Return the common shape of `A` and `B`.

        Returns:
            The operator shape.
        """
        return self.a.shape()

    def _combine(
        self,
        ya: NDArray[Self.element_dtype],
        var yb: NDArray[Self.B.element_dtype],
    ) raises -> NDArray[Self.element_dtype]:
        """Return `ya + yb` or `ya - yb`.

        Args:
            ya: Result from `A`.
            yb: Result from `B`.

        Returns:
            The combined result.
        """
        comptime assert (
            Self.A.element_dtype == Self.B.element_dtype
        ), "SciJo [sparse]: SumLinearOperator operands must share a dtype"
        var beta: Scalar[Self.element_dtype] = -1 if self.subtract else 1
        return _lincomb[Self.element_dtype](
            1,
            ya,
            beta,
            rebind_var[NDArray[Self.element_dtype]](yb^),
            "SumLinearOperator",
        )

    def matvec(
        self, x: NDArray[Self.element_dtype]
    ) raises -> NDArray[Self.element_dtype]:
        """Compute `A @ x ± B @ x`.

        Args:
            x: Input vector of length `ncols`.

        Returns:
            Output vector of length `nrows`.

        Raises:
            ScijoError: If either operand raises.
        """
        return self._combine(
            self.a.matvec(x),
            self.b.matvec(rebind[NDArray[Self.B.element_dtype]](x)),
        )

    def rmatvec(
        self, x: NDArray[Self.element_dtype]
    ) raises -> NDArray[Self.element_dtype]:
        """Compute `A^T @ x ± B^T @ x`.

        Args:
            x: Input vector of length `nrows`.

        Returns:
            Output vector of length `ncols`.

        Raises:
            ScijoError: If either operand raises.
        """
        return self._combine(
            self.a.rmatvec(x),
            self.b.rmatvec(rebind[NDArray[Self.B.element_dtype]](x)),
        )

    def matmat(
        self, x: NDArray[Self.element_dtype]
    ) raises -> NDArray[Self.element_dtype]:
        """Compute `A @ X ± B @ X`.

        Args:
            x: A 2-D array with `ncols` rows.

        Returns:
            The `(nrows, k)` product.

        Raises:
            ScijoError: If either operand raises.
        """
        return self._combine(
            self.a.matmat(x),
            self.b.matmat(rebind[NDArray[Self.B.element_dtype]](x)),
        )

    def rmatmat(
        self, x: NDArray[Self.element_dtype]
    ) raises -> NDArray[Self.element_dtype]:
        """Compute `A^T @ X ± B^T @ X`.

        Args:
            x: A 2-D array with `nrows` rows.

        Returns:
            The `(ncols, k)` product.

        Raises:
            ScijoError: If either operand raises.
        """
        return self._combine(
            self.a.rmatmat(x),
            self.b.rmatmat(rebind[NDArray[Self.B.element_dtype]](x)),
        )

    def write_to(self, mut writer: Some[Writer]):
        """Write a concise summary of the operator.

        Args:
            writer: The writer to receive the summary.
        """
        var s = self.shape()
        writer.write(
            "SumLinearOperator(shape=(",
            s[0],
            ", ",
            s[1],
            "), subtract=",
            self.subtract,
            ")",
        )


struct ProductLinearOperator[A: LinearOperator, B: LinearOperator](
    Copyable, LinearOperator, Movable, Writable
):
    """Lazy composition `A @ B`.

    `matvec(x) = A.matvec(B.matvec(x))` and
    `rmatvec(x) = B.rmatvec(A.rmatvec(x))`, i.e. `(A B)^T = B^T A^T`.
    `A` and `B` must have the same `element_dtype` (checked at compile time)
    and `A.ncols == B.nrows` (checked at construction).

    Parameters:
        A: Type of the left factor.
        B: Type of the right factor.
    """

    comptime element_dtype: DType = Self.A.element_dtype
    """The floating-point data type of both factors."""
    var a: Self.A
    """The left factor."""
    var b: Self.B
    """The right factor."""

    def __init__(out self, var a: Self.A, var b: Self.B) raises:
        """Build `a @ b`.

        Args:
            a: The left factor (moved in).
            b: The right factor (moved in).

        Raises:
            ScijoError: `shape` if `a.ncols != b.nrows`.
        """
        comptime assert (
            Self.A.element_dtype == Self.B.element_dtype
        ), "SciJo [sparse]: ProductLinearOperator factors must share a dtype"
        var sa = a.shape()
        var sb = b.shape()
        if sa[1] != sb[0]:
            raise ScijoError.shape(
                "Dimension mismatch: ("
                + String(sa[0])
                + ", "
                + String(sa[1])
                + ") @ ("
                + String(sb[0])
                + ", "
                + String(sb[1])
                + ")",
                "ProductLinearOperator",
            )
        self.a = a^
        self.b = b^

    def shape(self) -> Tuple[Int, Int]:
        """Return `(A.nrows, B.ncols)`.

        Returns:
            The operator shape.
        """
        return (self.a.shape()[0], self.b.shape()[1])

    def matvec(
        self, x: NDArray[Self.element_dtype]
    ) raises -> NDArray[Self.element_dtype]:
        """Compute `A @ (B @ x)`.

        Args:
            x: Input vector of length `B.ncols`.

        Returns:
            Output vector of length `A.nrows`.

        Raises:
            ScijoError: If either factor raises.
        """
        comptime assert Self.A.element_dtype == Self.B.element_dtype
        var bx = self.b.matvec(rebind[NDArray[Self.B.element_dtype]](x))
        return self.a.matvec(rebind_var[NDArray[Self.A.element_dtype]](bx^))

    def rmatvec(
        self, x: NDArray[Self.element_dtype]
    ) raises -> NDArray[Self.element_dtype]:
        """Compute `B^T @ (A^T @ x)`.

        Args:
            x: Input vector of length `A.nrows`.

        Returns:
            Output vector of length `B.ncols`.

        Raises:
            ScijoError: If either factor raises.
        """
        comptime assert Self.A.element_dtype == Self.B.element_dtype
        var ax = self.a.rmatvec(x)
        return rebind_var[NDArray[Self.element_dtype]](
            self.b.rmatvec(rebind_var[NDArray[Self.B.element_dtype]](ax^))
        )

    def matmat(
        self, x: NDArray[Self.element_dtype]
    ) raises -> NDArray[Self.element_dtype]:
        """Compute `A @ (B @ X)`.

        Args:
            x: A 2-D array with `B.ncols` rows.

        Returns:
            The `(A.nrows, k)` product.

        Raises:
            ScijoError: If either factor raises.
        """
        comptime assert Self.A.element_dtype == Self.B.element_dtype
        var bx = self.b.matmat(rebind[NDArray[Self.B.element_dtype]](x))
        return self.a.matmat(rebind_var[NDArray[Self.A.element_dtype]](bx^))

    def rmatmat(
        self, x: NDArray[Self.element_dtype]
    ) raises -> NDArray[Self.element_dtype]:
        """Compute `B^T @ (A^T @ X)`.

        Args:
            x: A 2-D array with `A.nrows` rows.

        Returns:
            The `(B.ncols, k)` product.

        Raises:
            ScijoError: If either factor raises.
        """
        comptime assert Self.A.element_dtype == Self.B.element_dtype
        var ax = self.a.rmatmat(x)
        return rebind_var[NDArray[Self.element_dtype]](
            self.b.rmatmat(rebind_var[NDArray[Self.B.element_dtype]](ax^))
        )

    def write_to(self, mut writer: Some[Writer]):
        """Write a concise summary of the operator.

        Args:
            writer: The writer to receive the summary.
        """
        var s = self.shape()
        writer.write("ProductLinearOperator(shape=(", s[0], ", ", s[1], "))")


# ===----------------------------------------------------------------------=== #
# Composition helpers
# ===----------------------------------------------------------------------=== #


def adjoint_operator[Op: LinearOperator](op: Op) -> AdjointLinearOperator[Op]:
    """Return the lazy transpose `op^T` (stores a copy of `op`).

    Parameters:
        Op: Inferred operator type.

    Args:
        op: The operator.

    Returns:
        The adjoint operator.
    """
    return AdjointLinearOperator[Op](op.copy())


def scaled_operator[
    dtype: DType, Op: LinearOperator
](alpha: Scalar[dtype], op: Op) -> ScaledLinearOperator[Op]:
    """Return the lazy multiple `alpha * op` (stores a copy of `op`).

    `alpha` has its own inferred `dtype` (Mojo cannot infer `Op` from the
    second argument before converting the first); it must equal
    `Op.element_dtype`, which is checked at compile time.

    Parameters:
        dtype: Inferred data type of `alpha`.
        Op: Inferred operator type.

    Args:
        alpha: Scale factor.
        op: The operator.

    Returns:
        The scaled operator.
    """
    comptime assert (
        dtype == Op.element_dtype
    ), "SciJo [sparse]: alpha dtype must match the operator dtype"
    return ScaledLinearOperator[Op](
        rebind[Scalar[Op.element_dtype]](alpha), op.copy()
    )


def sum_operator[
    A: LinearOperator, B: LinearOperator
](a: A, b: B, subtract: Bool = False) raises -> SumLinearOperator[A, B]:
    """Return the lazy sum `a + b`, or `a - b` if `subtract`.

    Stores copies of `a` and `b`.

    Parameters:
        A: Inferred type of the left operand.
        B: Inferred type of the right operand.

    Args:
        a: The left operand.
        b: The right operand.
        subtract: Compute `a - b` instead of `a + b`.

    Returns:
        The sum operator.

    Raises:
        ScijoError: `shape` if the shapes differ.
    """
    return SumLinearOperator[A, B](a.copy(), b.copy(), subtract)


def product_operator[
    A: LinearOperator, B: LinearOperator
](a: A, b: B) raises -> ProductLinearOperator[A, B]:
    """Return the lazy product `a @ b` (stores copies of `a` and `b`).

    Parameters:
        A: Inferred type of the left factor.
        B: Inferred type of the right factor.

    Args:
        a: The left factor.
        b: The right factor.

    Returns:
        The product operator.

    Raises:
        ScijoError: `shape` if `a.ncols != b.nrows`.
    """
    return ProductLinearOperator[A, B](a.copy(), b.copy())
