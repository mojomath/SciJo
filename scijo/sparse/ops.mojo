# ===----------------------------------------------------------------------=== #
# SciJo: Sparse module - free-function operations
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Sparse Operations (`scijo.sparse.ops`)
=========================================
Free-function forms of the sparse matrix methods, for functional-style use.
`matvec`, `rmatvec`, `matmat`, and `rmatmat` accept any
`LinearOperator`; the remaining functions
delegate to the corresponding `CSRArray` / `CSCArray` methods.

Examples
--------
    ```mojo
    from scijo.sparse import identity, matvec, norm
    import numojo as nm

    var A = identity(3)
    var y = matvec(A, nm.fromstring[nm.f64]("[1, 2, 3]"))
    print(norm(A))  # sqrt(3)
    ```
"""

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core.ndarray import NDArray

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.sparse.csc import CSCArray
from scijo.sparse.csr import CSRArray
from scijo.sparse.operator import LinearOperator


def matvec[
    Op: LinearOperator
](A: Op, x: NDArray[Op.element_dtype]) raises -> NDArray[Op.element_dtype]:
    """Compute `y = A @ x` for any linear operator.

    Parameters:
        Op: Inferred operator type.

    Args:
        A: The operator.
        x: Input vector of length `ncols`.

    Returns:
        Output vector of length `nrows`.

    Raises:
        ScijoError: `shape` if `x` has the wrong shape.
    """
    return A.matvec(x)


def rmatvec[
    Op: LinearOperator
](A: Op, x: NDArray[Op.element_dtype]) raises -> NDArray[Op.element_dtype]:
    """Compute `y = A^T @ x` for any linear operator.

    Parameters:
        Op: Inferred operator type.

    Args:
        A: The operator.
        x: Input vector of length `nrows`.

    Returns:
        Output vector of length `ncols`.

    Raises:
        ScijoError: `shape` if `x` has the wrong shape.
    """
    return A.rmatvec(x)


def matmat[
    Op: LinearOperator
](A: Op, X: NDArray[Op.element_dtype]) raises -> NDArray[Op.element_dtype]:
    """Compute `Y = A @ X` for any linear operator and 2-D `X`.

    Parameters:
        Op: Inferred operator type.

    Args:
        A: The operator.
        X: Dense 2-D right operand with `ncols` rows.

    Returns:
        The dense `(nrows, k)` product.

    Raises:
        ScijoError: `shape` if the dimensions are incompatible.
    """
    return A.matmat(X)


def rmatmat[
    Op: LinearOperator
](A: Op, X: NDArray[Op.element_dtype]) raises -> NDArray[Op.element_dtype]:
    """Compute `Y = A^T @ X` for any linear operator and 2-D `X`.

    Parameters:
        Op: Inferred operator type.

    Args:
        A: The operator.
        X: Dense 2-D right operand with `nrows` rows.

    Returns:
        The dense `(ncols, k)` product.

    Raises:
        ScijoError: `shape` if the dimensions are incompatible.
    """
    return A.rmatmat(X)


def matmul[
    dtype: DType
](A: CSRArray[dtype], B: CSRArray[dtype]) raises -> CSRArray[dtype]:
    """Compute the sparse-sparse product `A @ B` of two CSR matrices.

    Parameters:
        dtype: The floating-point data type.

    Args:
        A: Left operand.
        B: Right operand with `B.nrows == A.ncols`.

    Returns:
        The canonical CSR product.

    Raises:
        ScijoError: `shape` if the inner dimensions differ.
    """
    return A.matmul(B)


def matmul[
    dtype: DType
](A: CSCArray[dtype], B: CSCArray[dtype]) raises -> CSCArray[dtype]:
    """Compute the sparse-sparse product `A @ B` of two CSC matrices.

    Parameters:
        dtype: The floating-point data type.

    Args:
        A: Left operand.
        B: Right operand with `B.nrows == A.ncols`.

    Returns:
        The canonical CSC product.

    Raises:
        ScijoError: `shape` if the inner dimensions differ.
    """
    return A.matmul(B)


def add[
    dtype: DType
](A: CSRArray[dtype], B: CSRArray[dtype]) raises -> CSRArray[dtype]:
    """Compute `A + B` for CSR matrices of the same shape.

    Parameters:
        dtype: The floating-point data type.

    Args:
        A: Left operand.
        B: Right operand.

    Returns:
        The canonical CSR sum.

    Raises:
        ScijoError: `shape` if the shapes differ.
    """
    return A.add(B)


def add[
    dtype: DType
](A: CSCArray[dtype], B: CSCArray[dtype]) raises -> CSCArray[dtype]:
    """Compute `A + B` for CSC matrices of the same shape.

    Parameters:
        dtype: The floating-point data type.

    Args:
        A: Left operand.
        B: Right operand.

    Returns:
        The canonical CSC sum.

    Raises:
        ScijoError: `shape` if the shapes differ.
    """
    return A.add(B)


def sub[
    dtype: DType
](A: CSRArray[dtype], B: CSRArray[dtype]) raises -> CSRArray[dtype]:
    """Compute `A - B` for CSR matrices of the same shape.

    Parameters:
        dtype: The floating-point data type.

    Args:
        A: Left operand.
        B: Right operand.

    Returns:
        The canonical CSR difference.

    Raises:
        ScijoError: `shape` if the shapes differ.
    """
    return A.sub(B)


def sub[
    dtype: DType
](A: CSCArray[dtype], B: CSCArray[dtype]) raises -> CSCArray[dtype]:
    """Compute `A - B` for CSC matrices of the same shape.

    Parameters:
        dtype: The floating-point data type.

    Args:
        A: Left operand.
        B: Right operand.

    Returns:
        The canonical CSC difference.

    Raises:
        ScijoError: `shape` if the shapes differ.
    """
    return A.sub(B)


def scale[
    dtype: DType
](A: CSRArray[dtype], alpha: Scalar[dtype]) -> CSRArray[dtype]:
    """Compute `alpha * A` for a CSR matrix.

    Parameters:
        dtype: The floating-point data type.

    Args:
        A: The matrix.
        alpha: Scale factor.

    Returns:
        The scaled matrix, with the same sparsity structure.
    """
    return A.scale(alpha)


def scale[
    dtype: DType
](A: CSCArray[dtype], alpha: Scalar[dtype]) -> CSCArray[dtype]:
    """Compute `alpha * A` for a CSC matrix.

    Parameters:
        dtype: The floating-point data type.

    Args:
        A: The matrix.
        alpha: Scale factor.

    Returns:
        The scaled matrix, with the same sparsity structure.
    """
    return A.scale(alpha)


def norm[
    dtype: DType
](A: CSRArray[dtype], ord: String = "fro") raises -> Scalar[dtype]:
    """Compute a matrix norm of a CSR matrix.

    Parameters:
        dtype: The floating-point data type.

    Args:
        A: The matrix.
        ord: `"fro"`, `"1"` (max absolute column sum), or `"inf"` (max
            absolute row sum).

    Returns:
        The norm.

    Raises:
        ScijoError: `invalid_argument` if `ord` is not supported.
    """
    return A.norm(ord)


def norm[
    dtype: DType
](A: CSCArray[dtype], ord: String = "fro") raises -> Scalar[dtype]:
    """Compute a matrix norm of a CSC matrix.

    Parameters:
        dtype: The floating-point data type.

    Args:
        A: The matrix.
        ord: `"fro"`, `"1"` (max absolute column sum), or `"inf"` (max
            absolute row sum).

    Returns:
        The norm.

    Raises:
        ScijoError: `invalid_argument` if `ord` is not supported.
    """
    return A.norm(ord)
