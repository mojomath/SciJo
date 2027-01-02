"""
Tutorial 1: Getting Started with SciJo's Everyday SciPy-Style Workflows.

Covers:
  - Quadrature (`quad`) and ODE integration (`solve_ivp`)
  - Optimization (`minimize` with BFGS)
  - Interpolation (`CubicSpline`) and FFT (`fft` / `ifft`)
  - Dense linear algebra (`solve`, `eigh`)
  - Typed error handling (`ScijoError` / `ScijoErrorKind`)

Note: Array-level modules (`linalg`, `integrate`, `optimize`, `interpolate`,
`fft`, `signal`, `sparse`) run on CPU via NuMojo arrays.

```bash
mojo run -I . -I tests/ examples/tutorial_01_basics.mojo
```
"""

import numojo as nm
from scijo.errors import ScijoError, ScijoErrorKind
from scijo.fft import fft, ifft
from scijo.integrate import quad, solve_ivp
from scijo.interpolate import CubicSpline
from scijo.linalg import eigh, solve
from scijo.optimize import BFGSOptions, bisect, minimize
from scijo.prelude import cf64, f64


def gaussian[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
    return Scalar[dtype](-0.5) * x * x


def exp_integrand[
    dtype: DType
](x: Scalar[dtype]) -> Scalar[dtype] where dtype.is_floating_point():
    from std.math import exp

    return exp(gaussian(x))


def decay_ode[
    dtype: DType
](t: Scalar[dtype], y: nm.NDArray[dtype]) raises -> nm.NDArray[dtype]:
    return y * (-0.5)


def rosenbrock[dtype: DType](x: nm.NDArray[dtype]) raises -> Scalar[dtype]:
    var a = 1.0 - x.item(0)
    var b = x.item(1) - x.item(0) * x.item(0)
    return a * a + 100.0 * b * b


def bad_root(x: Float64) -> Float64:
    return x * x - 2.0


def main() raises:
    # 1. Adaptive quadrature (QUADPACK QAGS)
    var q = quad[f64, method="qags"](
        exp_integrand[f64], a=0.0, b=2.0, atol=1e-10
    )
    print("quad(exp(-x^2/2), 0, 2) =", q.integral, " err =", q.abserr)

    # 2. Initial value problem (RK45): dy/dt = -0.5 y, y(0) = 1 => y(2) = e^-1
    var ode = solve_ivp[f64](
        decay_ode[f64], (0.0, 2.0), nm.fromstring[f64]("[1.0]")
    )
    print("solve_ivp y(2)          =", ode.y.item(0, ode.t.size - 1))

    # 3. Unconstrained optimization (BFGS)
    var x0 = nm.fromstring[f64]("[-1.2, 1.0]")
    var opt = minimize[f64, method="BFGS"](
        rosenbrock[f64], x0, options=BFGSOptions(gtol=1e-6, maxiter=500)
    )
    print("minimize(rosenbrock) x  =", opt.x, " f =", opt.fun)

    # 4. Cubic spline interpolation
    var xs = nm.linspace[f64](0.0, 4.0, 9)
    var ys = xs * xs
    var cs = CubicSpline(xs, ys)
    print(
        "CubicSpline(2.35)       =", cs(Scalar[f64](2.35)), " (expect 5.5225)"
    )

    # 5. Arbitrary-length FFT round-trip
    var sig = nm.arange[cf64](nm.CScalar[cf64](0), nm.CScalar[cf64](6))
    var spec = fft[cf64](sig)
    var rec = ifft[cf64](spec)
    print("FFT round-trip[3]       =", rec.item(3))

    # 6. Dense linear algebra: solve & symmetric eigendecomposition
    var A = nm.fromstring[f64]("[[4, 1], [1, 3]]")
    var b = nm.fromstring[f64]("[1, 2]")
    print("linalg.solve(A, b)      =", solve(A, b))
    var w, _ = eigh(A)
    print("linalg.eigh(A) evals    =", w)

    # 7. Typed error handling (ScijoError & ScijoErrorKind)
    try:
        _ = bisect[DType.float64](bad_root, (0.0, 2.0), maxiter=0)
    except e:
        if e.kind == ScijoErrorKind.invalid_argument:
            print("Caught ScijoError:", e.kind, "-", e.message)
