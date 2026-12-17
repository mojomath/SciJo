# ===----------------------------------------------------------------------=== #
# SciJo: Optimize module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Method-specific options for multivariate minimization."""


struct NelderMeadOptions(ImplicitlyCopyable):
    """Options for Nelder-Mead minimization."""

    var xatol: Float64
    """Absolute tolerance on the point-to-point simplex spread."""

    var fatol: Float64
    """Absolute tolerance on the simplex function-value spread."""

    var maxiter: Int
    """Maximum number of iterations."""

    var initial_step: Float64
    """Fractional offset for nonzero initial simplex coordinates."""

    def __init__(
        out self,
        *,
        xatol: Float64 = 1e-4,
        fatol: Float64 = 1e-4,
        maxiter: Int = 1000,
        initial_step: Float64 = 0.05,
    ):
        self.xatol = xatol
        self.fatol = fatol
        self.maxiter = maxiter
        self.initial_step = initial_step


struct PowellOptions(ImplicitlyCopyable):
    """Options for Powell minimization."""

    var xatol: Float64
    """Absolute tolerance on the per-iteration displacement."""

    var fatol: Float64
    """Relative tolerance on the per-iteration objective decrease."""

    var maxiter: Int
    """Maximum number of iterations."""

    def __init__(
        out self,
        *,
        xatol: Float64 = 1e-4,
        fatol: Float64 = 1e-4,
        maxiter: Int = 1000,
    ):
        self.xatol = xatol
        self.fatol = fatol
        self.maxiter = maxiter


struct BFGSOptions(ImplicitlyCopyable):
    """Options for BFGS minimization."""

    var gtol: Float64
    """Absolute tolerance on the gradient norm."""

    var maxiter: Int
    """Maximum number of iterations."""

    var fd_step: Float64
    """Finite-difference step size."""

    def __init__(
        out self,
        *,
        gtol: Float64 = 1e-5,
        maxiter: Int = 1000,
        fd_step: Float64 = 1.4901161193847656e-8,
    ):
        self.gtol = gtol
        self.maxiter = maxiter
        self.fd_step = fd_step


struct CGOptions(ImplicitlyCopyable):
    """Options for CG minimization."""

    var gtol: Float64
    """Absolute tolerance on the gradient norm."""

    var maxiter: Int
    """Maximum number of iterations."""

    var fd_step: Float64
    """Finite-difference step size."""

    def __init__(
        out self,
        *,
        gtol: Float64 = 1e-5,
        maxiter: Int = 1000,
        fd_step: Float64 = 1.4901161193847656e-8,
    ):
        self.gtol = gtol
        self.maxiter = maxiter
        self.fd_step = fd_step


struct LBFGSBOptions(ImplicitlyCopyable):
    """Options for L-BFGS-B minimization."""

    var gtol: Float64
    """Absolute tolerance on the projected gradient norm."""

    var maxiter: Int
    """Maximum number of iterations."""

    var fd_step: Float64
    """Finite-difference step size."""

    def __init__(
        out self,
        *,
        gtol: Float64 = 1e-5,
        maxiter: Int = 1000,
        fd_step: Float64 = 1.4901161193847656e-8,
    ):
        self.gtol = gtol
        self.maxiter = maxiter
        self.fd_step = fd_step
