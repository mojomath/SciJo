# Tutorial 1: Getting Started with SciJo

**Runnable example:** [examples/tutorial_01_basics.mojo](../../examples/tutorial_01_basics.mojo)

SciJo brings SciPy-style numerical computing to Mojo, built on top of [NuMojo](https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo) arrays. If you know `scipy.integrate`, `scipy.optimize`, `scipy.interpolate`, `scipy.fft`, or `scipy.linalg`, you already know most of SciJo's API.

> **Execution model:** Array-level modules (`scijo.linalg`, `scijo.sparse`, `scijo.integrate`, `scijo.optimize`, `scijo.interpolate`, `scijo.fft`, `scijo.signal`) run on **CPU** via NuMojo arrays. Scalar kernels in `scijo.special` and `scijo.types` also run on **GPU** (covered in [Tutorial 4](04_gpu_acceleration.md)).

---

## Why This Layer Exists

Everyday scientific computing relies on well-tested, high-level solvers with sane defaults: adaptive quadrature, Runge-Kutta ODE integration, quasi-Newton optimization, spline interpolation, arbitrary-length FFTs, and dense linear algebra. In SciJo, these routines:

1. Use **compile-time method parameters** in brackets (e.g., `quad[f64, method="qags"]`, `minimize[f64, method="BFGS"]`) so unsupported method names fail at compile time.
2. Accept **parametric Mojo callbacks** (`def[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]`) with zero Python/FFI overhead.
3. Report invalid inputs via **typed errors** (`ScijoError` / `ScijoErrorKind`).

---

## 1. Integration & ODEs (`scijo.integrate`)

```mojo
var q = quad[f64, method="qags"](exp_integrand[f64], a=0.0, b=2.0, atol=1e-10)
var ode = solve_ivp[f64](decay_ode[f64], (0.0, 2.0), nm.fromstring[f64]("[1.0]"))
```

- `quad` wraps QUADPACK-style adaptive Gauss-Kronrod quadrature (`qng`, `qag`, `qags`).
- `solve_ivp` integrates initial-value problems using adaptive `RK45` (Dormand-Prince).

## 2. Optimization (`scijo.optimize`)

```mojo
var opt = minimize[f64, method="BFGS"](
    rosenbrock[f64], x0, options=BFGSOptions(gtol=1e-6, maxiter=500)
)
```

SciJo provides scalar root-finders (`bisect`, `brentq`, `newton`, `secant`), scalar minimizers (`minimize_scalar`), multidimensional `minimize` (`Nelder-Mead`, `BFGS`, `CG`, `Powell`, `L-BFGS-B`), `root`, `least_squares`, and `curve_fit`.

## 3. Interpolation, FFT, and Dense Linear Algebra

- **`scijo.interpolate`**: `CubicSpline(xs, ys)` fits a natural/clamped cubic spline and evaluates via `cs(x)`.
- **`scijo.fft`**: `fft[cf64](sig)` and `ifft[cf64](spec)` handle arbitrary lengths in $O(n \log n)$ via Cooley-Tukey + Bluestein.
- **`scijo.linalg`**: `solve(A, b)` and `eigh(A)` provide LAPACK-style dense solvers and eigendecompositions.

## 4. Typed Error Handling (`scijo.errors`)

Functions that validate runtime arguments raise `ScijoError`, carrying a `ScijoErrorKind` enum (`invalid_argument`, `shape`, `domain`, `numerical`, `convergence`, `singular`, `index`), a `message`, and an optional `location`:

```mojo
try:
    _ = bisect[DType.float64](bad_root, (0.0, 2.0), maxiter=0)
except e:
    if e.kind == ScijoErrorKind.invalid_argument:
        print("Caught ScijoError:", e.kind, "-", e.message)
```

---

## Running the Example

```bash
pixi run --environment default package
pixi run --environment default mojo run -I . -I tests/ examples/tutorial_01_basics.mojo
```

**Next:** [Tutorial 2: Sparse Arrays and Large-Scale Linear Algebra](02_sparse_and_large_scale.md)
