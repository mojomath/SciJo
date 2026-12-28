"""Time complete minimizations of a deterministic, diagonally scaled quadratic."""

from std.math import isfinite
from std.time import perf_counter_ns
import numojo as nm
from scijo.optimize import (
    BFGSOptions,
    CGOptions,
    PowellOptions,
    minimize,
)
from scijo.optimize.utility import OptimizeResultVector


def target[dtype: DType](i: Int) -> Scalar[dtype]:
    return Scalar[dtype](i % 7 - 3) * 0.25


def quadratic[dtype: DType](x: nm.NDArray[dtype]) raises -> Scalar[dtype]:
    var total = Scalar[dtype](0)
    for i in range(x.size):
        var delta = x.load(i) - target[dtype](i)
        # Vary curvature to exercise line search and multiple iterations.
        total += Scalar[dtype](1 << (i % 4)) * delta * delta
    return total


def solve[
    dtype: DType, method: String
](x0: nm.NDArray[dtype]) raises -> OptimizeResultVector[
    dtype
] where dtype.is_floating_point():
    # Larger finite-difference probes avoid cancellation in Float32.
    comptime step = 1e-3 if dtype == DType.float32 else 1e-6
    comptime gtol = 1e-3 if dtype == DType.float32 else 1e-5
    comptime if method == "CG":
        return minimize[dtype, method=method](
            quadratic[dtype], x0, options=CGOptions(gtol=gtol, fd_step=step)
        )
    elif method == "BFGS":
        return minimize[dtype, method=method](
            quadratic[dtype], x0, options=BFGSOptions(gtol=gtol, fd_step=step)
        )
    else:
        return minimize[dtype, method=method](
            quadratic[dtype], x0, options=PowellOptions(xatol=1e-6, fatol=1e-8)
        )


def measure[
    dtype: DType, method: String
](size: Int, repeats: Int) raises where dtype.is_floating_point():
    var x0 = nm.zeros[dtype](nm.Shape(size))
    for i in range(size):
        x0.store(i, val=Scalar[dtype](2 + i % 3))

    # Warm up and verify the known solution before timing.
    var reference = solve[dtype, method](x0)
    var max_error = Float64(0)
    for i in range(size):
        var expected = target[dtype](i)
        var error = abs(Float64(reference.x.load(i) - expected))
        if not isfinite(error):
            raise Error("Nonfinite minimizer")
        max_error = max(max_error, error)
    if not reference.success or not isfinite(reference.fun) or max_error > 1e-3:
        raise Error(
            String(
                "Accuracy check failed: ",
                method,
                " ",
                dtype,
                " size=",
                size,
                " fun=",
                reference.fun,
                " max_error=",
                max_error,
                " message=",
                reference.message,
            )
        )
    print(
        "check",
        method,
        dtype,
        size,
        "nit",
        reference.nit,
        "nfev",
        reference.nfev,
        "fun",
        reference.fun,
        "max_error",
        max_error,
    )

    var checksum = Float64(0)
    var start = perf_counter_ns()
    for _ in range(repeats):
        var result = solve[dtype, method](x0)
        if not result.success:
            raise Error(
                String(
                    "Timed solve failed: ",
                    method,
                    " ",
                    dtype,
                    " size=",
                    size,
                    " fun=",
                    result.fun,
                    " message=",
                    result.message,
                )
            )
        checksum += Float64(result.fun) + Float64(result.x.load(0))
    var elapsed = perf_counter_ns() - start
    print("checksum", method, dtype, size, repeats, checksum)
    print(
        "timing",
        method,
        dtype,
        size,
        repeats,
        "ns/solve",
        elapsed / repeats,
    )


def main() raises:
    measure[DType.float64, "CG"](4, 200)
    measure[DType.float64, "CG"](128, 10)
    measure[DType.float64, "BFGS"](4, 200)
    measure[DType.float64, "BFGS"](128, 3)
    measure[DType.float64, "Powell"](4, 200)
    measure[DType.float32, "CG"](4, 200)
    measure[DType.float32, "CG"](128, 10)
