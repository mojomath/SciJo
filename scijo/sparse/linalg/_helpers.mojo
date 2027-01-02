# ===----------------------------------------------------------------------=== #
# SciJo: Sparse linalg module - shared vector kernels and result struct
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Sparse Linalg Helpers (`scijo.sparse.linalg._helpers`)
=========================================================
Shared internals for the Krylov, least-squares, and eigen solvers: the
`IterativeResult` struct, dense vector kernels (`dot`, `nrm2`, `axpy`) on
solver-owned C-contiguous work vectors, input validation, and a small
deterministic pseudo-random generator for start vectors.

Caller-supplied vectors (`b`, `x0`, `v0`) are read once with `.item(i)`
into solver-owned `zeros(...)` buffers; every kernel below then works on
those buffers with `unsafe_load` / `unsafe_store`.

References:
    - Steele, G. L., Lea, D., & Flood, C. H. (2014). Fast Splittable
      Pseudorandom Number Generators. OOPSLA '14, ACM, 453-472 (SplitMix64
      finalizer used by `_SplitMix64`).
    - Daniel, J. W., Gragg, W. B., Kaufman, L., & Stewart, G. W. (1976).
      Reorthogonalization and stable algorithms for updating the
      Gram-Schmidt QR factorization. Mathematics of Computation, 30(136),
      772-795. DOI: 10.1090/S0025-5718-1976-0431641-8 (the
      "twice is enough" reorthogonalization test used by `_orthogonalize`).
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import isfinite, sqrt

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
from scijo.sparse.operator import LinearOperator


struct IterativeResult[dtype: DType = DType.float64](
    Copyable, Movable, Writable
):
    """Result of an iterative linear solver (`cg`, `minres`, `bicgstab`,
    `gmres`).

    `info` follows `scipy.sparse.linalg`: `0` converged, `> 0` the
    iteration limit was reached, `< 0` numerical breakdown.

    Parameters:
        dtype: The floating-point data type.
    """

    var x: NDArray[Self.dtype]
    """Approximate solution vector of length `n`."""
    var info: Int
    """Convergence status: `0` converged, `> 0` not converged within
    `maxiter`, `< 0` breakdown."""
    var iterations: Int
    """Number of iterations performed (for `gmres`, total inner Arnoldi
    steps)."""
    var residual_norm: Scalar[Self.dtype]
    """True final residual 2-norm, recomputed from `x` on exit."""

    def __init__(
        out self,
        var x: NDArray[Self.dtype],
        info: Int,
        iterations: Int,
        residual_norm: Scalar[Self.dtype],
    ):
        """Build a result.

        Args:
            x: Approximate solution.
            info: Convergence status.
            iterations: Iterations performed.
            residual_norm: Final residual 2-norm.
        """
        self.x = x^
        self.info = info
        self.iterations = iterations
        self.residual_norm = residual_norm

    def converged(self) -> Bool:
        """Return whether the solver converged (`info == 0`).

        Returns:
            `True` if `info == 0`.
        """
        return self.info == 0

    def write_to(self, mut writer: Some[Writer]):
        """Write a one-line summary of the result.

        Args:
            writer: The writer to receive the summary.
        """
        writer.write(
            "IterativeResult(info=",
            self.info,
            ", iterations=",
            self.iterations,
            ", residual_norm=",
            self.residual_norm,
            ", n=",
            self.x.size,
            ")",
        )


# ===----------------------------------------------------------------------=== #
# Scalars
# ===----------------------------------------------------------------------=== #


def _eps[dtype: DType]() -> Scalar[dtype]:
    """Return machine epsilon for a floating-point `dtype`.

    Parameters:
        dtype: The floating-point data type.

    Returns:
        Machine epsilon (IEEE 754 unit roundoff times two).
    """
    comptime if dtype == DType.float32:
        return Scalar[dtype](1.1920928955078125e-7)
    elif dtype == DType.float16:
        return Scalar[dtype](0.0009765625)
    elif dtype == DType.bfloat16:
        return Scalar[dtype](0.0078125)
    else:
        return Scalar[dtype](2.220446049250313e-16)


def _hypot[dtype: DType](a: Scalar[dtype], b: Scalar[dtype]) -> Scalar[dtype]:
    """Return `sqrt(a^2 + b^2)` without intermediate overflow.

    Parameters:
        dtype: The floating-point data type.

    Args:
        a: First value.
        b: Second value.

    Returns:
        The Euclidean norm of `(a, b)`.
    """
    var x = abs(a)
    var y = abs(b)
    var big = max(x, y)
    if big == 0:
        return Scalar[dtype](0)
    var small = min(x, y) / big
    return big * sqrt(Scalar[dtype](1) + small * small)


# ===----------------------------------------------------------------------=== #
# Validation
# ===----------------------------------------------------------------------=== #


def _check_square[Op: LinearOperator](A: Op, fname: String) raises -> Int:
    """Require a square operator and return its order `n`.

    Parameters:
        Op: The operator type.

    Args:
        A: The operator.
        fname: Function name reported as the error location.

    Returns:
        The order `n`.

    Raises:
        ScijoError: `shape` if `A` is not square.
    """
    var shp = A.shape()
    if shp[0] != shp[1]:
        raise ScijoError.shape(
            "Operator must be square, got ("
            + String(shp[0])
            + ", "
            + String(shp[1])
            + ")",
            fname,
        )
    return shp[0]


def _check_nonneg[
    dtype: DType
](value: Scalar[dtype], name: String, fname: String) raises:
    """Require a finite, non-negative tolerance-like parameter.

    Parameters:
        dtype: The floating-point data type.

    Args:
        value: The value to check.
        name: Parameter name for the message.
        fname: Function name reported as the error location.

    Raises:
        ScijoError: `invalid_argument` if `value` is negative or non-finite.
    """
    if not isfinite(value) or value < 0:
        raise ScijoError.invalid_argument(
            name + " must be finite and non-negative, got " + String(value),
            fname,
        )


def _load_vector[
    dtype: DType
](x: NDArray[dtype], n: Int, name: String, fname: String) raises -> NDArray[
    dtype
]:
    """Validate a caller vector and copy it into a solver-owned buffer.

    Elements are read with `.item(i)`, so any NuMojo layout is accepted.

    Parameters:
        dtype: The floating-point data type.

    Args:
        x: Caller-supplied vector.
        n: Required length.
        name: Argument name for messages.
        fname: Function name reported as the error location.

    Returns:
        A C-contiguous copy of `x`.

    Raises:
        ScijoError: `shape` if `x` is not 1-D of length `n`; `domain` if
            an entry is not finite.
    """
    if x.ndim != 1:
        raise ScijoError.shape(
            name + " must be 1-D, got ndim=" + String(x.ndim), fname
        )
    if x.shape[0] != n:
        raise ScijoError.shape(
            name
            + " must have length "
            + String(n)
            + ", got "
            + String(x.shape[0]),
            fname,
        )
    var out = zeros[dtype](Shape(n))
    for i in range(n):
        var v = x.item(i)
        if not isfinite(v):
            raise ScijoError.domain(
                name + " entries must be finite (index " + String(i) + ")",
                fname,
            )
        out.unsafe_store(i, v)
    return out^


def _own[dtype: DType](var y: NDArray[dtype], n: Int) raises -> NDArray[dtype]:
    """Return an operator output as a C-contiguous vector of length `n`.

    Sparse arrays and the built-in operators already return fresh
    `zeros(...)` buffers, which pass through unchanged; a user callback
    that returns a strided view is copied with `.item(i)`.

    Parameters:
        dtype: The floating-point data type.

    Args:
        y: Operator output.
        n: Required length.

    Returns:
        A C-contiguous vector.

    Raises:
        ScijoError: `shape` if `y` is not 1-D of length `n`.
    """
    if y.ndim != 1 or y.shape[0] != n:
        raise ScijoError.shape(
            "Operator returned a vector of the wrong shape", "_own"
        )
    if y.is_c_contiguous():
        return y^
    var out = zeros[dtype](Shape(n))
    for i in range(n):
        out.unsafe_store(i, y.item(i))
    return out^


# ===----------------------------------------------------------------------=== #
# Vector kernels (solver-owned C-contiguous buffers only)
# ===----------------------------------------------------------------------=== #


def _vec[dtype: DType](n: Int) raises -> NDArray[dtype]:
    """Return a zero vector of length `n`.

    Parameters:
        dtype: The floating-point data type.

    Args:
        n: Length.

    Returns:
        A new zero vector.
    """
    return zeros[dtype](Shape(n))


def _dot[
    dtype: DType
](x: NDArray[dtype], y: NDArray[dtype], n: Int) -> Scalar[dtype]:
    """Return `x^T y`.

    Parameters:
        dtype: The floating-point data type.

    Args:
        x: First vector.
        y: Second vector.
        n: Length of both vectors.

    Returns:
        The inner product.
    """
    var acc: Scalar[dtype] = 0
    for i in range(n):
        acc += x.unsafe_load(i) * y.unsafe_load(i)
    return acc


def _nrm2[dtype: DType](x: NDArray[dtype], n: Int) -> Scalar[dtype]:
    """Return `||x||_2`.

    Parameters:
        dtype: The floating-point data type.

    Args:
        x: Vector.
        n: Length.

    Returns:
        The Euclidean norm.
    """
    return sqrt(_dot[dtype](x, x, n))


def _axpy[
    dtype: DType
](mut y: NDArray[dtype], alpha: Scalar[dtype], x: NDArray[dtype], n: Int):
    """Update `y <- y + alpha * x` in place.

    Parameters:
        dtype: The floating-point data type.

    Args:
        y: Vector updated in place.
        alpha: Scalar multiplier.
        x: Vector added.
        n: Length of both vectors.
    """
    for i in range(n):
        y.unsafe_store(i, y.unsafe_load(i) + alpha * x.unsafe_load(i))


def _scal[dtype: DType](mut x: NDArray[dtype], alpha: Scalar[dtype], n: Int):
    """Update `x <- alpha * x` in place.

    Parameters:
        dtype: The floating-point data type.

    Args:
        x: Vector scaled in place.
        alpha: Scalar multiplier.
        n: Length.
    """
    for i in range(n):
        x.unsafe_store(i, alpha * x.unsafe_load(i))


def _all_finite[dtype: DType](x: NDArray[dtype], n: Int) -> Bool:
    """Return whether every entry of `x` is finite.

    Parameters:
        dtype: The floating-point data type.

    Args:
        x: Vector.
        n: Length.

    Returns:
        `True` if no entry is NaN or infinite.
    """
    for i in range(n):
        if not isfinite(x.unsafe_load(i)):
            return False
    return True


def _residual[
    Op: LinearOperator
](
    A: Op,
    b: NDArray[Op.element_dtype],
    x: NDArray[Op.element_dtype],
    n: Int,
    shift: Scalar[Op.element_dtype] = 0,
) raises -> NDArray[Op.element_dtype]:
    """Return `r = b - (A - shift * I) @ x`.

    Parameters:
        Op: The operator type.

    Args:
        A: Square operator.
        b: Right-hand side (solver-owned).
        x: Current iterate (solver-owned).
        n: Order of `A`.
        shift: Diagonal shift.

    Returns:
        The residual vector.
    """
    var ax = _own(A.matvec(x), n)
    var r = _vec[Op.element_dtype](n)
    for i in range(n):
        r.unsafe_store(
            i, b.unsafe_load(i) - ax.unsafe_load(i) + shift * x.unsafe_load(i)
        )
    return r^


def _orthogonalize[
    dtype: DType
](
    mut w: NDArray[dtype],
    basis: List[NDArray[dtype]],
    count: Int,
    n: Int,
    mut coeffs: List[Scalar[dtype]],
):
    """Orthogonalize `w` against `basis[0:count]` by modified Gram-Schmidt,
    with one DGKS reorthogonalization pass when needed.

    A second pass runs when `||w||` drops below `||w_before|| / sqrt(2)`
    (Daniel, Gragg, Kaufman & Stewart 1976). The projection coefficients of
    both passes are summed into `coeffs[0:count]`.

    Parameters:
        dtype: The floating-point data type.

    Args:
        w: Vector orthogonalized in place.
        basis: Orthonormal vectors.
        count: Number of basis vectors to use.
        n: Vector length.
        coeffs: Receives the accumulated coefficients (resized to `count`).
    """
    coeffs.clear()
    for _ in range(count):
        coeffs.append(Scalar[dtype](0))
    var before = _nrm2[dtype](w, n)
    for i in range(count):
        var h = _dot[dtype](basis[i], w, n)
        coeffs[i] += h
        _axpy[dtype](w, -h, basis[i], n)
    var after = _nrm2[dtype](w, n)
    if after * sqrt(Scalar[dtype](2)) < before:
        for i in range(count):
            var h = _dot[dtype](basis[i], w, n)
            coeffs[i] += h
            _axpy[dtype](w, -h, basis[i], n)


# ===----------------------------------------------------------------------=== #
# Deterministic start vectors
# ===----------------------------------------------------------------------=== #


struct _SplitMix64(Movable):
    """SplitMix64 generator (Steele, Lea & Flood 2014).

    Used only for reproducible Lanczos start / restart vectors, never for
    statistics or security.
    """

    var state: UInt64
    """Generator state (the Weyl sequence counter)."""

    def __init__(out self, seed: UInt64):
        """Seed the generator.

        Args:
            seed: Initial state.
        """
        self.state = seed

    def next(mut self) -> UInt64:
        """Advance and return the next 64-bit output.

        Returns:
            A pseudo-random 64-bit integer.
        """
        self.state += 0x9E3779B97F4A7C15
        var z = self.state
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) * 0x94D049BB133111EB
        return z ^ (z >> 31)

    def uniform[dtype: DType](mut self) -> Scalar[dtype]:
        """Return a pseudo-random value in `[-1, 1)`.

        Parameters:
            dtype: The floating-point data type.

        Returns:
            A value in `[-1, 1)`.
        """
        var u = Float64(self.next() >> 11) * (1.0 / 9007199254740992.0)
        return Scalar[dtype](2.0 * u - 1.0)


def _random_orthonormal[
    dtype: DType
](
    mut rng: _SplitMix64,
    basis: List[NDArray[dtype]],
    count: Int,
    n: Int,
) raises -> Optional[NDArray[dtype]]:
    """Draw a pseudo-random unit vector orthogonal to `basis[0:count]`.

    Tries a few draws; returns `None` if the complement is numerically
    empty (e.g. `count == n`).

    Parameters:
        dtype: The floating-point data type.

    Args:
        rng: Generator.
        basis: Orthonormal vectors.
        count: Number of basis vectors.
        n: Vector length.

    Returns:
        A unit vector, or `None`.
    """
    if count >= n:
        return None
    var coeffs = List[Scalar[dtype]]()
    for _ in range(5):
        var w = _vec[dtype](n)
        for i in range(n):
            w.unsafe_store(i, rng.uniform[dtype]())
        var before = _nrm2[dtype](w, n)
        _orthogonalize[dtype](w, basis, count, n, coeffs)
        _orthogonalize[dtype](w, basis, count, n, coeffs)
        var nrm = _nrm2[dtype](w, n)
        # Accept only if a non-negligible part of the draw survived.
        if nrm > before * sqrt(_eps[dtype]()):
            _scal[dtype](w, Scalar[dtype](1) / nrm, n)
            return Optional(w^)
    return None
