# ===----------------------------------------------------------------------=== #
# SciJo: Shared iterative solver diagnostics
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Termination reasons and evaluation counts for iterative solvers."""


@fieldwise_init
struct SolverStatus(Equatable, ImplicitlyCopyable, Writable):
    """Why a solver stopped. Compare named values instead of parsing messages.
    """

    var _code: Int

    comptime converged = Self(0)
    comptime max_iterations = Self(1)
    comptime zero_derivative = Self(2)
    comptime stalled = Self(3)
    comptime non_finite = Self(4)
    comptime step_too_small = Self(5)

    def __eq__(self, other: Self) -> Bool:
        return self._code == other._code

    def message(self) -> String:
        """Returns a human-readable description of the termination reason."""
        if self == Self.converged:
            return "converged"
        if self == Self.max_iterations:
            return "maximum iterations exceeded"
        if self == Self.zero_derivative:
            return "zero derivative"
        if self == Self.stalled:
            return "solver stalled"
        if self == Self.non_finite:
            return "non-finite value encountered"
        if self == Self.step_too_small:
            return "step too small to resolve distinct points"
        return "unknown solver status"

    def write_to[W: Writer](self, mut writer: W):
        writer.write(self.message())


@fieldwise_init
struct SolverInfo(ImplicitlyCopyable, Writable):
    """Diagnostics for a completed solve, including unsuccessful attempts."""

    var status: SolverStatus
    """Reason for termination."""
    var nit: Int
    """Completed iterations, excluding initialization."""
    var nfev: Int
    """Objective calls, including initial and rejected evaluations."""
    var njev: Int
    """Derivative or Jacobian evaluations, counted separately from the objective."""

    def success(self) -> Bool:
        """Returns whether the solver met its convergence criterion."""
        return self.status == SolverStatus.converged

    def write_to[W: Writer](self, mut writer: W):
        writer.write(
            "status=",
            self.status,
            ", nit=",
            self.nit,
            ", nfev=",
            self.nfev,
            ", njev=",
            self.njev,
        )
