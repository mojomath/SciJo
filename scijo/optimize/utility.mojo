# ===----------------------------------------------------------------------=== #
# SciJo: Optimize module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Optimization Utility Functions (`scijo.optimize.utility`)
============================================================
Data structures for returning results from optimization and root-finding routines.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import isfinite

from numojo.core.ndarray import NDArray

from scijo.errors import ScijoError
from scijo.solver import SolverInfo


def _validate_options[
    operation: String, dtype: DType
](
    atol: Scalar[dtype], rtol: Scalar[dtype], maxiter: Int
) raises ScijoError where dtype.is_floating_point():
    if not isfinite(atol) or atol < 0:
        raise ScijoError.invalid_argument(
            "atol expected a finite nonnegative tolerance, got " + String(atol),
            operation,
        )
    if not isfinite(rtol) or rtol < 0:
        raise ScijoError.invalid_argument(
            "rtol expected a finite nonnegative tolerance, got " + String(rtol),
            operation,
        )
    if atol == 0 and rtol == 0:
        raise ScijoError.invalid_argument(
            "atol, rtol expected at least one positive tolerance, got 0, 0",
            operation,
        )
    if maxiter <= 0:
        raise ScijoError.invalid_argument(
            "maxiter expected a positive iteration budget, got "
            + String(maxiter),
            operation,
        )


def _all_finite[
    dtype: DType
](x: NDArray[dtype]) raises -> Bool where dtype.is_floating_point():
    for i in range(x.size):
        if not isfinite(x.item(i)):
            return False
    return True


def _validate_vector_options[
    operation: String, dtype: DType
](
    x0: NDArray[dtype],
    atol: Scalar[dtype],
    rtol: Scalar[dtype],
    maxiter: Int,
    fd_step: Optional[Scalar[dtype]] = None,
) raises where dtype.is_floating_point():
    _validate_options[operation](atol, rtol, maxiter)
    if x0.ndim != 1 or x0.size == 0 or not _all_finite(x0):
        raise ScijoError.invalid_argument(
            "x0 expected a nonempty finite vector, got " + String(x0),
            operation,
        )
    if fd_step:
        var step = fd_step.value()
        if not isfinite(step) or step <= 0:
            raise ScijoError.invalid_argument(
                "fd_step expected a finite positive step, got " + String(step),
                operation,
            )


@fieldwise_init
struct RootResult[dtype: DType = DType.float64](Copyable, Movable, Writable):
    """Scalar root estimate with diagnostics for the completed attempt."""

    var root: Scalar[Self.dtype]
    """Estimated root, including the last estimate on failure."""
    var info: SolverInfo
    """Termination reason and evaluation counts."""
    var method: String
    """Name of the scalar root solver."""

    def success(self) -> Bool:
        """Returns whether the stopping criterion was met."""
        return self.info.success()

    def message(self) -> String:
        """Describes the current termination reason."""
        return self.info.status.message()

    def write_to[W: Writer](self, mut writer: W):
        writer.write(
            "RootResult(root=",
            self.root,
            ", method=",
            self.method,
            ", ",
            self.info,
            ")",
        )


# ===----------------------------------------------------------------------=== #
# RootResultVector
# ===----------------------------------------------------------------------=== #


struct RootResultVector[dtype: DType = DType.float64](
    Copyable, Movable, Writable
):
    """Result structure for multi-dimensional root-finding operations.

    The vector-valued analog of `RootResult`: encapsulates the computed
    root vector, the residual at that root, convergence status, and
    diagnostic information returned by `scijo.optimize.root`.

    Parameters:
        dtype: The floating-point data type. Defaults to DType.float64.
    """

    var x: NDArray[Self.dtype]
    """The estimated root vector, of shape (n,)."""
    var fun: NDArray[Self.dtype]
    """The residual `f(x)` at the estimated root, of shape (n,)."""
    var nit: Int
    """Number of iterations performed."""
    var nfev: Int
    """Number of function evaluations used (including those spent on
    finite-difference Jacobians, if applicable)."""
    var njev: Int
    """Number of Jacobian evaluations, including numerical Jacobians."""
    var success: Bool
    """Whether the algorithm converged within tolerances."""
    var message: String
    """Human-readable status message."""
    var method: String
    """Name of the method used."""

    def __init__(
        out self,
        var x: NDArray[Self.dtype],
        var fun: NDArray[Self.dtype],
        nit: Int,
        nfev: Int,
        success: Bool,
        message: String,
        method: String,
        njev: Int = 0,
    ):
        """Constructs a RootResultVector from the outcome of a root-finding run.

        Args:
            x: The estimated root vector.
            fun: The residual `f(x)` at the estimated root.
            nit: Number of iterations performed.
            nfev: Number of function evaluations used.
            success: Whether the algorithm converged within tolerances.
            message: Human-readable status message.
            method: Name of the method used.
            njev: Number of Jacobian evaluations.
        """
        self.x = x^
        self.fun = fun^
        self.nit = nit
        self.nfev = nfev
        self.njev = njev
        self.success = success
        self.message = message
        self.method = method

    def write_to[W: Writer](self, mut writer: W):
        """Writes a formatted, multi-line report of the result.

        Parameters:
            W: The writer type.

        Args:
            writer: The writer to write the report to.
        """
        try:
            writer.write(
                String(
                    "Root Result\n"
                    "===========\n"
                    "x       : {}\n"
                    "fun     : {}\n"
                    "Iters   : {}\n"
                    "Evals   : {}\n"
                    "Jac eval: {}\n"
                    "Success : {}\n"
                    "Message : {}\n"
                    "Method  : {}\n"
                ).format(
                    self.x,
                    self.fun,
                    self.nit,
                    self.nfev,
                    self.njev,
                    self.success,
                    self.message,
                    self.method,
                )
            )
        except e:
            writer.write(
                "Error displaying RootResultVector: " + String(e) + "\n"
            )


# ===----------------------------------------------------------------------=== #
# OptimizeResultVector
# ===----------------------------------------------------------------------=== #


struct OptimizeResultVector[dtype: DType = DType.float64](
    Copyable, Movable, Writable
):
    """Result structure for multi-dimensional minimization operations.

    The vector-valued analog of `OptimizeResult`: encapsulates the
    minimizer vector, the objective value at that point, convergence
    status, and diagnostic information returned by
    `scijo.optimize.minimize`.

    Parameters:
        dtype: The floating-point data type. Defaults to DType.float64.
    """

    var x: NDArray[Self.dtype]
    """The estimated minimizer, of shape (n,)."""
    var fun: Scalar[Self.dtype]
    """The objective value `f(x)` at the estimated minimizer."""
    var nit: Int
    """Number of iterations performed."""
    var nfev: Int
    """Number of function evaluations used."""
    var success: Bool
    """Whether the algorithm converged within tolerances."""
    var message: String
    """Human-readable status message."""
    var method: String
    """Name of the method used."""

    def __init__(
        out self,
        var x: NDArray[Self.dtype],
        fun: Scalar[Self.dtype],
        nit: Int,
        nfev: Int,
        success: Bool,
        message: String,
        method: String,
    ):
        """Constructs an OptimizeResultVector from the outcome of a
        minimization run.

        Args:
            x: The estimated minimizer.
            fun: The objective value at the estimated minimizer.
            nit: Number of iterations performed.
            nfev: Number of function evaluations used.
            success: Whether the algorithm converged within tolerances.
            message: Human-readable status message.
            method: Name of the method used.
        """
        self.x = x^
        self.fun = fun
        self.nit = nit
        self.nfev = nfev
        self.success = success
        self.message = message
        self.method = method

    def write_to[W: Writer](self, mut writer: W):
        """Writes a formatted, multi-line report of the result.

        Parameters:
            W: The writer type.

        Args:
            writer: The writer to write the report to.
        """
        try:
            writer.write(
                String(
                    "Optimize Result\n"
                    "===============\n"
                    "x       : {}\n"
                    "fun     : {}\n"
                    "Iters   : {}\n"
                    "Evals   : {}\n"
                    "Success : {}\n"
                    "Message : {}\n"
                    "Method  : {}\n"
                ).format(
                    self.x,
                    self.fun,
                    self.nit,
                    self.nfev,
                    self.success,
                    self.message,
                    self.method,
                )
            )
        except e:
            writer.write(
                "Error displaying OptimizeResultVector: " + String(e) + "\n"
            )


# ===----------------------------------------------------------------------=== #
# LeastSquaresResult
# ===----------------------------------------------------------------------=== #


struct LeastSquaresResult[dtype: DType = DType.float64](
    Copyable, Movable, Writable
):
    """Result structure for nonlinear least-squares operations.

    Returned by `scijo.optimize.least_squares`. Unlike `RootResultVector`,
    `fun` need not vanish at `x` (the residual count `m` may exceed the
    parameter count `n`): `x` is the point minimizing `0.5 * sum(fun(x)**2)`,
    not a root of `fun`.

    Parameters:
        dtype: The floating-point data type. Defaults to DType.float64.
    """

    var x: NDArray[Self.dtype]
    """The estimated solution parameters, of shape (n,)."""
    var fun: NDArray[Self.dtype]
    """The residuals `f(x)` at the solution, of shape (m,)."""
    var cost: Scalar[Self.dtype]
    """The cost `0.5 * sum(fun**2)` at the solution."""
    var nit: Int
    """Number of iterations performed."""
    var nfev: Int
    """Number of function evaluations used (including those spent on
    finite-difference Jacobians)."""
    var njev: Int
    """Number of Jacobian evaluations, including numerical Jacobians."""
    var success: Bool
    """Whether the algorithm converged within tolerances."""
    var message: String
    """Human-readable status message."""
    var method: String
    """Name of the method used."""

    def __init__(
        out self,
        var x: NDArray[Self.dtype],
        var fun: NDArray[Self.dtype],
        cost: Scalar[Self.dtype],
        nit: Int,
        nfev: Int,
        success: Bool,
        message: String,
        method: String,
        njev: Int = 0,
    ):
        """Constructs a LeastSquaresResult from the outcome of a
        least-squares run.

        Args:
            x: The estimated solution parameters.
            fun: The residuals `f(x)` at the solution.
            cost: The cost `0.5 * sum(fun**2)` at the solution.
            nit: Number of iterations performed.
            nfev: Number of function evaluations used.
            success: Whether the algorithm converged within tolerances.
            message: Human-readable status message.
            method: Name of the method used.
            njev: Number of Jacobian evaluations.
        """
        self.x = x^
        self.fun = fun^
        self.cost = cost
        self.nit = nit
        self.nfev = nfev
        self.njev = njev
        self.success = success
        self.message = message
        self.method = method

    def write_to[W: Writer](self, mut writer: W):
        """Writes a formatted, multi-line report of the result.

        Parameters:
            W: The writer type.

        Args:
            writer: The writer to write the report to.
        """
        try:
            writer.write(
                String(
                    "Least Squares Result\n"
                    "=====================\n"
                    "x       : {}\n"
                    "fun     : {}\n"
                    "cost    : {}\n"
                    "Iters   : {}\n"
                    "Evals   : {}\n"
                    "Jac eval: {}\n"
                    "Success : {}\n"
                    "Message : {}\n"
                    "Method  : {}\n"
                ).format(
                    self.x,
                    self.fun,
                    self.cost,
                    self.nit,
                    self.nfev,
                    self.njev,
                    self.success,
                    self.message,
                    self.method,
                )
            )
        except e:
            writer.write(
                "Error displaying LeastSquaresResult: " + String(e) + "\n"
            )
