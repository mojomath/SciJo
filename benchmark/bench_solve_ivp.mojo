"""Benchmark complete RK45 solves. A sample count of zero uses adaptive output."""

from std.os import abort
from std.benchmark import BenchId, QuickBench
from std.math import atan, exp, isfinite, sin, tan
import numojo as nm
from scijo.integrate import OdeResult, solve_ivp


def _rhs[
    dtype: DType, nonlinear: Bool
](t: Scalar[dtype], y: nm.NDArray[dtype]) raises -> nm.NDArray[
    dtype
] where dtype.is_floating_point():
    comptime if nonlinear:
        var out = nm.NDArray[dtype](nm.Shape(len(y)))
        for i in range(len(y)):
            out.store(i, val=-sin(y.load(i)))
        return out^
    else:
        return y * Scalar[dtype](-1)


def _case[
    dtype: DType, nonlinear: Bool
](
    mut bench: QuickBench, size: Int, samples: Int
) raises where dtype.is_floating_point():
    var name = String(
        dtype, "_", "sin" if nonlinear else "decay", "_", size, "_", samples
    )
    var y0 = nm.linspace[dtype](0.5, 1.0, size)
    var grid: Optional[nm.NDArray[dtype]] = None
    if samples:
        grid = nm.linspace[dtype](0.0, 2.0, samples)

    def solve() raises {y0, grid} -> OdeResult[dtype]:
        return solve_ivp[dtype](
            _rhs[dtype, nonlinear],
            (Scalar[dtype](0), Scalar[dtype](2)),
            y0,
            t_eval=grid,
            max_step=0.0625,
            atol=1e-6,
            rtol=1e-5,
        )

    # Check all output samples and warm up once outside the timed closure.
    var reference = solve()
    if not reference.success or (samples > 0 and len(reference.t) != samples):
        raise Error("Incomplete trajectory for " + name)
    var error = Float64(0)
    for j in range(len(reference.t)):
        var factor = exp(-Float64(reference.t.item(j)))
        for i in range(size):
            var initial = Float64(y0.item(i))
            var expected = initial * factor
            comptime if nonlinear:
                expected = 2 * atan(tan(initial * 0.5) * factor)
            var delta = abs(Float64(reference.y.item(i, j)) - expected)
            if not isfinite(delta):
                raise Error("Nonfinite result for " + name)
            error = max(error, delta)
    if error > 1e-5:
        raise Error("Accuracy check failed for " + name)
    print(
        "check",
        name,
        "status",
        reference.status,
        "steps",
        reference.nsteps,
        "nfev",
        reference.nfev,
        "outputs",
        len(reference.t),
        "max_error",
        error,
    )

    def run() {solve} -> Scalar[dtype]:
        try:
            var result = solve()
            if not result.success:
                abort("RK45 benchmark failed")
            return result.y.item(0, len(result.t) - 1)
        except err:
            abort(String(err))

    bench.run(run, bench_id=BenchId(name))


def main() raises:
    var bench = QuickBench()
    for size in [2, 1024]:
        for samples in [0, 5, 129]:
            _case[DType.float32, False](bench, size, samples)
            _case[DType.float32, True](bench, size, samples)
            _case[DType.float64, False](bench, size, samples)
            _case[DType.float64, True](bench, size, samples)
    bench.dump_report()
