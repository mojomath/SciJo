# SciJo

<div align="center">
  <img src="./assets/scijo.png" alt="SciJo Logo" width="200" style="border-radius: 32px; display: block; border: 3px solid rgba(0, 0, 0, 0.15); box-shadow: 0 20px 45px rgba(0, 0, 0, 0.25); background: #fff;"/>
  <p style="font-size: 1.15em; color: #666; margin: 16px 0 12px; line-height: 1.5;">
    <em>High-performance scientific computing for Mojo, inspired by SciPy with generic Numeric types, automatic differentiation, and GPU-safe special functions.</em>
  </p>

  [![Version](https://img.shields.io/badge/version-v0.6.0-blue)](https://github.com/mojomath/SciJo/releases/tag/v0.6.0)
  [![Mojo](https://img.shields.io/badge/mojo-1.3.0-orange)](https://docs.modular.com/mojo/manual/)
  [![Mojo Forge](https://img.shields.io/badge/pixi%20add-scijo-purple)](https://prefix.dev/channels/mojo-forge/packages/scijo)
  [![CI](https://img.shields.io/github/actions/workflow/status/mojomath/SciJo/run_tests.yaml?branch=main&label=tests)](https://github.com/mojomath/SciJo/actions/workflows/run_tests.yaml)
  [![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)
</div>

<p align="center">
  <strong><a href="docs/tutorials/01_getting_started.md">Tutorials »</a></strong> &nbsp;|&nbsp;
  <strong><a href="docs/MANUAL.md">Manual »</a></strong> &nbsp;|&nbsp;
  <strong><a href="docs/changelog.md">Changelog »</a></strong> &nbsp;|&nbsp;
  <strong><a href="examples/">Examples »</a></strong> &nbsp;|&nbsp;
  <strong><a href="https://github.com/mojomath/SciJo">Repository »</a></strong>
</p>

---

## Overview

**SciJo** brings SciPy-style numerical and scientific computing to pure Mojo, built on top of **[NuMojo](https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo)** arrays. It combines familiar, SciPy-inspired interfaces with Mojo's compile-time dispatch, typed error handling (`ScijoError`), and GPU-safe generic numeric programming:

- **Scalar & AD Kernels on GPU**: `scijo.types` (`SIMD`, `Complex`, `Dual`, `Gradient`, `DoubleFloat`, `Interval`) and all 98 branchless scalar functions in `scijo.special` run inside MAX GPU kernels (verified on Apple Silicon Metal).
- **Array Routines on CPU**: Array-level modules (`linalg`, `sparse`, `integrate`, `optimize`, `fft`, `signal`, `interpolate`) currently run on CPU via NuMojo arrays.

### Modules at a Glance

| Module | Highlights |
| --- | --- |
| **`scijo.linalg`** | Decompositions (`lu`, `lu_factor`/`lu_solve`, `qr`, `cholesky`, `cho_factor`/`cho_solve`, `hessenberg`, `schur`, `ldl`, `polar`), `eigh`/`eigh_generalized`/`eig`/`svd`, `solve`/`solve_triangular`/`solve_banded`/`lstsq`/`inv`/`pinv`, `norm`/`det`/`slogdet`, matrix functions (`expm`, `sqrtm`, `logm`, `cosm`, `sinm`, `fractional_matrix_power`), control equations (Sylvester, Lyapunov, CARE, DARE) |
| **`scijo.sparse`** & **`sparse.linalg`** | `COOArray`, `CSRArray`, `CSCArray` with `@`/`+`/`-`/`*`/`A[i, j]`, Gustavson SpGEMM, `eye`/`diags`/`block_diag`, composable `LinearOperator`, Krylov solvers (`cg`, `minres`, `bicgstab`, `gmres`), `lsqr`, direct Gilbert–Peierls `splu`/`spsolve`, `eigsh`, `svds` |
| **`scijo.special`** | 98 branchless, SIMD-wide, `Dual`-differentiable, GPU-safe special functions: gamma/beta/digamma/polygamma, erf/erfinv/ndtr, incomplete gamma & beta, Bessel/Struve/Airy/Faddeeva/Dawson, Carlson & Legendre elliptic integrals, `hyp1f1`/`hyp2f1`, `lambertw`, `zeta`, `owens_t`, orthogonal polynomials, ML/information primitives |
| **`scijo.types`** | `Numeric` trait (`SIMD`, `Complex`, `Dual`, `Gradient`, `DoubleFloat`, `Interval`), branchless GPU-safe helpers, forward-mode AD (`variable`, `variable2`, `deriv`, `grad`, `value_and_grad`) |
| **`scijo.integrate`** | Adaptive Gauss–Kronrod quadrature (`quad`: QNG, QAG, QAGS), `fixed_quad`, `dblquad`/`tplquad`/`nquad`, discrete rules (`trapezoid`, `simpson`, `romb`, `cumulative_*`), ODE solver `solve_ivp` (`RK45`) |
| **`scijo.interpolate`** | `LinearInterpolator`/`interp1d`, `CubicSpline`, `Akima1DInterpolator`, `PchipInterpolator`/`pchip_interpolate`, N-D `RegularGridInterpolator`/`interpn` (linear & nearest) |
| **`scijo.optimize`** | `root_scalar` (Newton, Brent, bisect, secant), `root` (Newton, Broyden1), `minimize_scalar` (Brent, golden, bounded), `minimize` (Nelder–Mead, BFGS, CG, Powell, L-BFGS-B with bounds), `least_squares` (LM), `curve_fit` |
| **`scijo.fft`** | Arbitrary-length 1-D / 2-D / N-D `fft`/`ifft` and `rfft`/`irfft` (radix-2 Cooley–Tukey + Bluestein `O(n log n)`), `fftfreq`/`rfftfreq` |
| **`scijo.signal`** | `convolve`/`correlate`, `fftconvolve`, `detrend`, `find_peaks`, `lfilter`, `filtfilt`, `butter` |
| **`scijo.differentiate`** | Adaptive finite-difference `derivative`, `jacobian`, and `hessian` (central/forward/backward, orders 1–8) |
| **`scijo.constants`** | CODATA 2022 physical constants (`value`, `unit`, `precision`, `find`), mathematical constants, SI/binary prefixes, temperature conversions |
| **`scijo.errors`** | Unified enum-based `ScijoError` and `ScijoErrorKind` (`invalid_argument`, `shape`, `domain`, `numerical`, `convergence`, `singular`, `index`) |

### Generic Numeric Types (`scijo.types`)

Scalar routines written against `scijo.types.Numeric` — including all 98 functions in `scijo.special` — compile with zero wrappers across hardware SIMD lanes, complex numbers, automatic differentiation, extended precision, and rigorous intervals:

| Type | Purpose |
| --- | --- |
| `Float64`, `Float32`, `SIMD[dtype, W]` | Direct retroactive `Numeric` conformance via `__extension SIMD(Numeric)` |
| `Complex[dtype, W]` | Complex arithmetic and transcendentals |
| `Dual[T]` | Forward-mode AD `(value, deriv)`; nests (`Dual[Dual[T]]`) for second derivatives |
| `Gradient[N, T]` | Single-pass vector forward-mode AD for all `N` partial derivatives |
| `DoubleFloat[dtype, W]` | Extended-precision `(hi, lo)` pair arithmetic (~106-bit significand for `Float64`) |
| `Interval[dtype, W]` | Closed interval `[lo, hi]` arithmetic with outward ULP widening |

---

## Installation

### Version Compatibility

| SciJo | Mojo | MAX Core | NuMojo |
| --- | --- | --- | --- |
| Development | `==1.3.0` | `==26.8.0` | `==0.13.0` |
| `v0.6.0` | `==1.3.0` | `==26.8.0` | `==0.13.0` |
| `v0.5.1` | `==1.3.0` | `==26.8.0` | `==0.13.0` |
| `v0.5.0` | `==1.3.0` | `==26.8.0` | `==0.13.0` |
| `v0.4.0` | `>=1.2.0` | — | `v0.12.0` |
| `v0.3.0` | `>=1.1.0` | — | `v0.11.0` |

### Method 1 (Recommended): Mojo Forge via Pixi

Add SciJo from [Mojo Forge](https://forge.mojolang.org) to your `pixi.toml`:

```toml
[workspace]
channels = [
    "https://forge.mojolang.org",
    "https://conda.modular.com/max",
    "conda-forge",
]
platforms = ["osx-arm64", "linux-64"]

[dependencies]
scijo = "==0.6.0"
```

```bash
pixi install
```

Mojo 1.3.0, MAX Core 26.8.0, and NuMojo 0.13.0 are resolved automatically.

### Method 2: Git Dependency with `pixi-build-mojo`

```toml
[workspace]
channels = [
    "https://forge.mojolang.org",
    "https://conda.modular.com/max",
    "conda-forge",
]
platforms = ["osx-arm64", "linux-64"]
preview = ["pixi-build"]

[dependencies]
scijo = { git = "https://github.com/mojomath/SciJo.git", tag = "v0.6.0" }
```

### Method 3: Build from Source

```bash
git clone https://github.com/mojomath/SciJo.git
cd SciJo
pixi install --locked
pixi run --environment default package   # mojo precompile scijo && cp scijo.mojoc tests/
pixi run --environment default mojo run -I . my_program.mojo
```

---

## Quick Start

SciJo uses compile-time method parameters in brackets (e.g. `quad[f64, method="qags"](...)`), keyword-only tolerances/options, and `ScijoError` for runtime validation. Unsupported method names fail at compile time.

### Sparse Arrays & Solvers

```mojo
import numojo as nm
from scijo.prelude import f64
from scijo.sparse import diags
from scijo.sparse.linalg import cg, spsolve

def main() raises:
    # 1-D Poisson tridiagonal matrix: diag(-1, 2, -1)
    var n = 100
    var main_diag = nm.full[f64](nm.Shape(n), 2.0)
    var off_diag = nm.full[f64](nm.Shape(n - 1), -1.0)
    var A = diags[f64](
        [off_diag.copy(), main_diag^, off_diag^], [-1, 0, 1]
    )
    var b = nm.ones[f64](nm.Shape(n))

    # Iterative (Conjugate Gradient) or direct (Gilbert-Peierls LU)
    var res = cg(A, b, rtol=1e-10)
    var x_direct = spsolve(A, b)
    print("CG iterations:", res.iterations, "residual:", res.residual_norm)
    print("x[0]:", x_direct.item(0))
```

### Linear Algebra & Matrix Functions

```mojo
import numojo as nm
from scijo.linalg import eigh, expm, solve, solve_continuous_lyapunov, sqrtm

def main() raises:
    var A = nm.fromstring[nm.f64]("[[3, 1], [1, 2]]")
    var b = nm.fromstring[nm.f64]("[9, 8]")

    print("x =", solve(A, b))
    var w_v = eigh(A)
    print("eigenvalues =", w_v[0])
    print("sqrtm(A) =", sqrtm(A))
    print("expm(A) =", expm(A))

    var Q = nm.eye[nm.f64](2)
    var X = solve_continuous_lyapunov(A * (-1.0), Q * (-1.0))
    print("Lyapunov X =", X)
```

### Special Functions & Automatic Differentiation

```mojo
from scijo.prelude import f64
from scijo.special import bessel_j0, bessel_j1, gamma
from scijo.types import Numeric, deriv, variable

def j0_kernel[T: Numeric](x: T) -> T:
    return bessel_j0(x)

def main() raises:
    print("gamma(5.0) =", gamma(Scalar[f64](5.0)))  # 24.0

    # Same generic kernel computes both J0(x) and exact J0'(x) == -J1(x):
    var d = j0_kernel(variable(Float64(3.0)))
    print("J0(3.0)  =", d.value)
    print("J0'(3.0) =", d.deriv, "(expect -J1 =", -bessel_j1(Scalar[f64](3.0)), ")")
    print("deriv    =", deriv[j0_kernel](Float64(3.0)))
```

### GPU Execution (`scijo.special` + `scijo.types`)

All 98 functions in `scijo.special` and all `scijo.types` (`Float32`, `Dual`, `Gradient`, `DoubleFloat`, `Interval`, `Complex`) run directly inside MAX GPU kernels. See [`examples/tutorial_04_gpu.mojo`](examples/tutorial_04_gpu.mojo) for a complete runnable host-to-device example:

```mojo
from layout import ImmTileTensor, MutTileTensor, TileTensor, row_major
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from std.sys import has_accelerator
from scijo.special import bessel_j0
from scijo.types import Dual, Numeric

def j0_kernel[T: Numeric](x: T) -> T:
    return bessel_j0(x)

def gpu_dual_j0(
    inp: ImmTileTensor[DType.float32, ..., ImmUnsafeUntrackedOrigin],
    out_val: MutTileTensor[DType.float32, ..., MutUnsafeUntrackedOrigin],
    out_der: MutTileTensor[DType.float32, ..., MutUnsafeUntrackedOrigin],
    size: Int32,
):
    var tid = global_idx.x
    if tid < Int(size):
        var x = rebind[SIMD[DType.float32, 1]](inp[tid])
        var res = j0_kernel(Dual[SIMD[DType.float32, 1]](x, SIMD[DType.float32, 1](1.0)))
        out_val[tid] = rebind[out_val.ElementType](res.value)
        out_der[tid] = rebind[out_der.ElementType](res.deriv)
```

### Quadrature, ODEs & Optimization

```mojo
import numojo as nm
from scijo.integrate import quad, solve_ivp
from scijo.optimize import BFGSOptions, minimize
from scijo.prelude import f64

def poly[dtype: DType](x: Scalar[dtype]) -> Scalar[dtype]:
    return 2.0 * x * x + 2.0 * x + 1.0

def decay[dtype: DType](t: Scalar[dtype], y: nm.NDArray[dtype]) raises -> nm.NDArray[dtype]:
    return y * (-1.0)

def rosenbrock[dtype: DType](x: nm.NDArray[dtype]) raises -> Scalar[dtype]:
    var a = 1.0 - x.item(0)
    var b = x.item(1) - x.item(0) * x.item(0)
    return a * a + 100.0 * b * b

def main() raises:
    var q = quad[f64, method="qags"](poly[f64], a=0.0, b=1.0, atol=1e-10)
    print("integral =", q.integral)

    var ode = solve_ivp[f64](decay[f64], (0.0, 1.0), nm.fromstring[f64]("[1.0]"))
    print("y(1) =", ode.y.item(0, ode.t.size - 1))

    var x0 = nm.fromstring[f64]("[-1.2, 1.0]")
    var opt = minimize[f64, method="BFGS"](
        rosenbrock[f64], x0, options=BFGSOptions(gtol=1e-6, maxiter=500)
    )
    print("minimum =", opt.x)
```

### Interpolation & FFT

```mojo
import numojo as nm
from scijo.fft import fft, ifft
from scijo.interpolate import CubicSpline, PchipInterpolator

def main() raises:
    var x = nm.linspace[nm.f64](0.0, 10.0, 11)
    var y = x * x
    var cs = CubicSpline(x, y)
    var pc = PchipInterpolator(x, y)
    print("CubicSpline(3.7) =", cs(Scalar[nm.f64](3.7)))
    print("PCHIP(3.7)       =", pc(Scalar[nm.f64](3.7)))

    var arr = nm.arange[nm.cf64](nm.CScalar[nm.cf64](0), nm.CScalar[nm.cf64](6))
    var spec = fft[nm.cf64](arr)        # arbitrary length via Bluestein O(n log n)
    print("roundtrip =", ifft[nm.cf64](spec))
```

See the **[Manual »](docs/MANUAL.md)** for a full module-by-module guide, and **[examples/ »](examples/)** for complete runnable programs (`bash examples/run_all.sh` after `pixi run --environment default package`).

---

## Tutorials

A 4-part progressive-disclosure sequence walks from everyday SciPy-style workflows to GPU-accelerated `Numeric` kernels:

1. **[Getting Started](docs/tutorials/01_getting_started.md)** ([`examples/tutorial_01_basics.mojo`](examples/tutorial_01_basics.mojo)) — `quad`, `solve_ivp`, `minimize`, `CubicSpline`, `fft`, `linalg.solve`/`eigh`, and `ScijoError`.
2. **[Sparse Arrays & Large-Scale Linear Algebra](docs/tutorials/02_sparse_and_large_scale.md)** ([`examples/tutorial_02_sparse.mojo`](examples/tutorial_02_sparse.mojo)) — `diags`, `CSRArray`, `spsolve`, preconditioned `cg`/`gmres`, `FunctionLinearOperator`, `eigsh`, and `svds`.
3. **[Generic Numeric Programming & Autodiff](docs/tutorials/03_generic_numeric_and_autodiff.md)** ([`examples/tutorial_03_numeric_ad.mojo`](examples/tutorial_03_numeric_ad.mojo)) — Write one `[T: Numeric]` kernel and run it on `Float64`, `SIMD`, `Complex`, `Dual` (1st & 2nd derivatives), `Gradient`, `DoubleFloat`, and `Interval`.
4. **[GPU Acceleration](docs/tutorials/04_gpu_acceleration.md)** ([`examples/tutorial_04_gpu.mojo`](examples/tutorial_04_gpu.mojo)) — Launch the same `[T: Numeric]` kernel on GPU threads (`Float32` and `Dual[Float32]`) via `DeviceContext` + `enqueue_function`.

For a comprehensive reference of every module, see the **[User Manual](docs/MANUAL.md)**.

---

## Project Structure

```text
SciJo
├── pixi.toml                  # Workspace, test env, and Mojo Forge package metadata
├── scijo/
│   ├── __init__.mojo          # Top-level exports (dtypes, ScijoError, ScijoErrorKind)
│   ├── prelude.mojo           # Re-exports NuMojo array types + common dtypes
│   ├── errors.mojo            # Unified enum-based ScijoError / ScijoErrorKind
│   ├── constants/             # CODATA 2022 physical & mathematical constants
│   ├── differentiate/         # Finite-difference derivative, jacobian, hessian
│   ├── fft/                   # 1-D / N-D FFT & RFFT (Cooley-Tukey + Bluestein)
│   ├── integrate/             # QUADPACK-style quad, fixed rules, RK45 solve_ivp
│   ├── interpolate/           # Linear, CubicSpline, Akima, PCHIP, RegularGridInterpolator
│   ├── linalg/                # Decompositions, solvers, eigen/SVD, matrix functions, control
│   ├── optimize/              # Scalar & N-D root finding, minimization, least_squares, curve_fit
│   ├── signal/                # Convolution, detrend, peak finding, IIR filtering & design
│   ├── sparse/                # COO/CSR/CSC arrays, operators, LinearOperator, sparse.linalg
│   ├── special/               # 98 GPU-safe Numeric special functions
│   └── types/                 # Numeric trait, Complex, Dual, Gradient, DoubleFloat, Interval
├── docs/                      # MANUAL.md, changelog.md, developer_guide.md
├── examples/                  # Runnable examples for every module
└── tests/                     # Unit tests (verified vs SciPy/NumPy/mpmath) + compile_fail/
```

---

## Roadmap

- **`scijo.integrate`**: Stiff IVP solvers (`Radau`, `BDF`), `RK23`/`DOP853`, user-supplied Jacobians, dense `OdeSolution`, and `quad_vec`.
- **`scijo.interpolate`**: `PPoly`, `BSpline` / `make_interp_spline` / `make_lsq_spline`, `RectBivariateSpline`, `RBFInterpolator`, `CubicHermiteSpline`, `BarycentricInterpolator`, and full `CubicSpline` boundary conditions.
- **`scijo.signal`**: Window functions, spectral analysis (`periodogram`, `welch`, `stft`/`istft`, `spectrogram`), `hilbert`, `savgol_filter`, `resample`, and Chebyshev/Bessel/elliptic filter design (`sosfilt`/`sosfiltfilt`).
- **`scijo.optimize`**: Analytic gradient overloads, `linprog`, `linear_sum_assignment`, global optimizers (`differential_evolution`, `dual_annealing`), and `milp`.
- **`scijo.fft`**: `dct`/`idct`, `dst`/`idst`, `fht`/`ifht`, `next_fast_len`.

---

## Contributing

Contributions are welcome — open an issue or PR for new algorithms, benchmarks, tests, or documentation. See [docs/developer_guide.md](docs/developer_guide.md) for testing, formatting (`mojo format`), and doc-check (`mojo doc --Werror`) conventions.

## Acknowledgements

SciJo's API is inspired by [SciPy](https://scipy.org), and its test suite cross-checks numerical accuracy against SciPy, NumPy, and `mpmath`. Many thanks to the SciPy, NumPy, and NuMojo communities.

## Citation

```bibtex
@software{scijo,
  author = {Shivasankar K.A. and SciJo Contributors},
  title = {SciJo: High-Performance Scientific Computing in Mojo},
  url = {https://github.com/mojomath/SciJo},
  year = {2026}
}
```

## License

Distributed under the Apache 2.0 License with LLVM Exceptions. See [LICENSE](LICENSE).
