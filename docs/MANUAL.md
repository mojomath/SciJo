# SciJo User Manual

A working guide to the library: what the functions are, what they expect, and
why a few things are spelled the way they are.

This manual is written for someone who already knows SciPy and is meeting
Mojo's idioms for the first time. Most of SciJo can be guessed at from
`scipy.optimize`, `scipy.integrate` and friends - the module names, the
argument names and the algorithms are deliberately familiar. What is not
obvious from SciPy alone is how a callback is spelled in Mojo, which is a
recurring shape across every module here and is worth reading once, in
[Passing a function to SciJo](#passing-a-function-to-scijo), before the rest.

The per-symbol reference lives in the docstrings on every public function -
each one documents its `Parameters:`, `Args:`, `Returns:` and `Raises:` in
full. This manual is the prose half: the shape of the API and the gotchas,
not an enumeration of every signature.

- [SciJo User Manual](#scijo-user-manual)
  - [Getting started](#getting-started)
    - [Passing a function to SciJo](#passing-a-function-to-scijo)
  - [Differentiation (`scijo.differentiate`)](#differentiation-scijodifferentiate)
    - [`derivative`](#derivative)
    - [`jacobian` and `hessian`](#jacobian-and-hessian)
  - [Integration (`scijo.integrate`)](#integration-scijointegrate)
    - [`quad` - adaptive quadrature of a function](#quad--adaptive-quadrature-of-a-function)
    - [Fixed-sample rules for discrete data](#fixed-sample-rules-for-discrete-data)
    - [Cumulative integration](#cumulative-integration)
  - [Interpolation (`scijo.interpolate`)](#interpolation-scijointerpolate)
    - [`interp1d` and `LinearInterpolator`](#interp1d-and-linearinterpolator)
    - [`CubicSpline` and `Akima1DInterpolator`](#cubicspline-and-akima1dinterpolator)
    - [The functional `interp`](#the-functional-interp)
  - [FFT (`scijo.fft`)](#fft-scijofft)
    - [`fft` and `ifft`](#fft-and-ifft)
    - [`fftn`, `ifftn`, `fft2`, and `ifft2`](#fftn-ifftn-fft2-and-ifft2)
    - [`rfft` and `irfft`](#rfft-and-irfft)
    - [Frequency helpers](#frequency-helpers)
  - [Constants (`scijo.constants`)](#constants-scijoconstants)
    - [Named constants vs. the CODATA table](#named-constants-vs-the-codata-table)
    - [Temperature and optics helpers](#temperature-and-optics-helpers)
  - [Linear Algebra (`scijo.linalg`)](#linear-algebra-scijolinalg)
    - [Decompositions](#decompositions)
    - [Eigenvalues and SVD](#eigenvalues-and-svd)
    - [Solving](#solving)
    - [Norms, determinant, trace](#norms-determinant-trace)
  - [Optimization (`scijo.optimize`)](#optimization-scijooptimize)
    - [`root_scalar` and the individual solvers](#root_scalar-and-the-individual-solvers)
    - [`minimize_scalar`](#minimize_scalar)
    - [`root` - multi-dimensional root finding](#root---multi-dimensional-root-finding)
    - [`minimize` - multi-dimensional minimization](#minimize---multi-dimensional-minimization)
  - [Types (`scijo.types`)](#types-scijotypes)
    - [`Numeric` and `NumericComparable`](#numeric-and-numericcomparable)
    - [`Primal`, `Complex`, and `Dual`](#primal-complex-and-dual)
  - [Special Functions (`scijo.special`)](#special-functions-scijospecial)
    - [Gamma, error, and beta functions](#gamma-error-and-beta-functions)
    - [Incomplete gamma and beta functions](#incomplete-gamma-and-beta-functions)
    - [Bessel functions](#bessel-functions)
  - [Errors](#errors)
  - [Appendix: NuMojo is the array backend](#appendix-numojo-is-the-array-backend)
  - [Appendix: what is not here yet](#appendix-what-is-not-here-yet)

---

## Getting started

SciJo is built on [NuMojo](https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo)
and targets Mojo `>=1.2.0,<2`. Inside a checkout, pixi builds and packages it:

```bash
pixi install
pixi run package     # mojo precompile scijo && cp scijo.mojoc tests/
```

A program compiles against the source tree, or the precompiled `.mojoc`,
with the package directory on the import path:

```bash
mojo run -I . my_program.mojo
```

One import gets you a module's public names:

```mojo
from scijo.differentiate import derivative
from scijo.integrate import quad, trapezoid
```

Everything that also needs a NuMojo array type or dtype alias - `NDArray`,
`f64`, `nm.linspace`, and so on - should additionally import the SciJo
prelude, which simply re-exports NuMojo's own prelude:

```mojo
from scijo.prelude import *    # f64, i32, NDArray, ... come from numojo.prelude
```

**`scijo`'s own top-level `__init__.mojo` does not export `f64` or any other
dtype alias itself** - it only re-exports `NumojoError`. A call like
`sj.f64` after a plain `import scijo as sj` does not compile; the alias has
to come from `scijo.prelude` (or directly from `numojo.prelude`). This
manual's examples therefore always pair a module import with
`from scijo.prelude import *` when they need `f64` or `NDArray`, exactly as
SciJo's own module docstrings do.

A first program:

```mojo
from scijo.differentiate import derivative
from scijo.prelude import *

def f[dtype: DType](x: Scalar[dtype]) capturing -> Scalar[dtype]:
    return x * x

def main() raises:
    var result = derivative[f64, f](1.0)
    print(result.df)      # 2.0
```

### Passing a function to SciJo

Every callback-based routine in SciJo - `derivative`, `jacobian`, `hessian`,
`quad`, `root_scalar` and its individual solvers, `root`, `minimize_scalar`,
`minimize` - takes the function to operate on as a **compile-time parameter**, not a
runtime argument. Each one comes in two overloads, differing only in
whether the callback takes an `args` parameter:

```mojo
def[dtype: DType](x: Scalar[dtype]) capturing -> Scalar[dtype]

def[dtype: DType](
    x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]
) capturing -> Scalar[dtype]
```

Read the first as: a `def` (not `fn`) taking just the evaluation point,
generic over `dtype`, returning a scalar of that dtype, and `capturing` so
it may close over outer variables. `jacobian`, `hessian`, and `root` take
the vector-valued version of the same two shapes, operating on
`NDArray[dtype]` instead of `Scalar[dtype]` (and `raises`, since array
operations can fail):

```mojo
def[dtype: DType](x: NDArray[dtype]) capturing raises -> NDArray[dtype]           # jacobian, root
def[dtype: DType](x: NDArray[dtype]) capturing raises -> Scalar[dtype]            # hessian
```

**Use the `args`-free overload by default.** It is the one shown in every
quick example in this manual, and it is what you want whenever the
function doesn't need extra runtime parameters:

```mojo
def parabola[dtype: DType](x: Scalar[dtype]) capturing -> Scalar[dtype]:
    return 2.0 * x * x

var d = derivative[f64, parabola](x0=1.0)
```

**Reach for the `args`-taking overload only when you need one function,
defined once at module level, reused across call sites with different
parameter values** - `args` exists specifically for that case, because a
top-level `def` (unlike one nested inside another function) has no
enclosing scope to `capturing`-capture from:

```mojo
def parabola[dtype: DType](
    x: Scalar[dtype], args: Optional[List[Scalar[dtype]]]
) capturing -> Scalar[dtype]:
    var a = args.value()[0]
    return a * x * x

var d1 = derivative[f64, parabola](x0=1.0, args=List[Scalar[f64]](2.0))
var d2 = derivative[f64, parabola](x0=1.0, args=List[Scalar[f64]](3.0))
```

If you only need a one-off closure over some outer value, prefer capturing
it directly instead - no `args` plumbing, and no `.value()[i]` indexing:

```mojo
def scale_and_differentiate[dtype: DType](a: Scalar[dtype], x0: Scalar[dtype]) raises -> Scalar[dtype]:
    
    def f(x: Scalar[dtype]) capturing -> Scalar[dtype]:
        return a * x * x
    return derivative[dtype, f](x0).df
```

**The function is a parameter, so the call site names it in brackets, next
to `dtype`.** This is what makes `derivative[f64, f](1.0)` read the way it
does - `f64` and `f` both go where NumPy would only ever see a runtime
argument:

```mojo
var d = derivative[f64, parabola](x0=1.0)
var r = root_scalar[f64, my_f](bracket=(0.0, 2.0), method="bisect")
var m = minimize_scalar[f64, my_f, method="Brent"](bracket=(0.0, 4.0))
```

Because the function is a compile-time parameter, SciJo can specialise the
whole call at compile time - there is no function-pointer indirection at
the call site - but it also means a function used with two different
`dtype`s needs to *be* generic over `dtype`, as every example in this manual
is. A concrete `fn(x: Float64) -> Float64` will not satisfy the parameter,
and a closure *returned from* another function (as opposed to one defined
inline with `@parameter` at the call site) cannot be passed as a
compile-time parameter either - Mojo rejects it as "a dynamic value in a
parameter list".

---

## Differentiation (`scijo.differentiate`)

`scijo.differentiate` computes derivatives of scalar and vector-valued
functions using finite differences - there is no symbolic or automatic
differentiation here, only numerical approximation with adaptive step
control.

### `derivative`

`derivative` computes the first derivative of a scalar function at a point,
using central, forward, or backward finite differences, refining the step
size until two successive estimates agree within tolerance (or `max_iter`
is reached).

```mojo
from scijo.differentiate import derivative
from scijo.prelude import *

def f[dtype: DType](x: Scalar[dtype]) capturing -> Scalar[dtype]:
    return x * x + 2.0 * x + 1.0

def main() raises:
    # Central differences (the default), order 8.
    var res = derivative[f64, f](x0=1.0)
    print(res.df, res.success, res.nit, res.nfev)

    # Forward differences, for a left boundary point.
    var res_fwd = derivative[f64, f, step_direction=1](x0=0.0, order=4)

    # Backward differences, for a right boundary point.
    var res_bwd = derivative[f64, f, step_direction=-1](x0=5.0, order=4)
```

`step_direction` is a keyword-only compile-time parameter: `0` for central
(the default), `1` for forward, `-1` for backward. It is not a runtime
argument, so it is written in the brackets alongside `dtype` and the
function, after a `*,` in the signature - `derivative[f64, f, step_direction=1](...)`.

The return value is a `DiffResult[dtype]`, with fields `success`, `df`
(the derivative), `error` (the last change between iterations), `nit`
(iterations used) and `nfev` (function evaluations used). `success=False`
means `max_iter` was reached without the tolerance being met - `df` still
holds the last estimate, which is often usable, but check `success` if the
distinction matters.

**`order` is restricted, and differently for each direction.** Central
differences accept `order ∈ {2, 4, 6, 8}`; forward and backward accept
`order ∈ {1, 2, 3, 4, 5, 6}`. Any other value raises `Error`, naming the
valid set. Higher orders converge faster (fewer iterations to reach a given
tolerance) but cost more function evaluations per iteration, since more
stencil points are needed.

`atol`, `rtol`, `max_iter`, `initial_step` and `step_factor` all have
defaults and are validated eagerly: a negative tolerance, a non-positive
`initial_step`, a `step_factor <= 1`, or a non-positive `max_iter` all raise
before any function evaluation happens.

### `jacobian` and `hessian`

`jacobian` computes the Jacobian of a vector-valued function using central
differences, one column per input dimension, evaluated in parallel:

```mojo
import numojo as nm
from scijo.differentiate import jacobian
from scijo.prelude import *

def f[dtype: DType](x: NDArray[dtype]) capturing raises -> NDArray[dtype]:
    return x * x

def main() raises:
    var x = nm.array[f64]([1.0, 2.0])
    var J = jacobian[f64, f](x)     # 2x2, diagonal ≈ [2.0, 4.0]
    print(J)
```

The callback must return a one-dimensional vector of consistent length
and be safe to call concurrently. Avoid unsynchronized writes to captured
state. If several perturbations fail, `jacobian` reports the lowest
zero-based column index that failed and includes the underlying message.

`jacobian` takes a single `step` argument (default `0.5`) rather than the
adaptive tolerance loop `derivative` uses - there is no Richardson
refinement here, so a step that is too large will show visibly in the
result on a curved function. `hessian` computes the full second-derivative
matrix of a scalar-valued function, using the standard central formula on
the diagonal and the mixed-partial four-point stencil off it:

```mojo
def g[dtype: DType](x: NDArray[dtype]) capturing raises -> Scalar[dtype]:
    return x.item(0) * x.item(0) + x.item(1) * x.item(1)

var x = nm.array[f64]([1.0, 2.0])
var H = hessian[f64, g](x)          # ≈ [[2, 0], [0, 2]]
```

`hessian`'s default `step` is `1e-5`, much smaller than `jacobian`'s `0.5`
- a second-derivative stencil divides by `step * step`, so the truncation
error scales differently and the right step size is not the same one.

`hessian` also has an overload for vector-valued functions (`f: R^n -> R^m`):
when the callback returns an `NDArray` instead of a `Scalar`, `hessian`
applies the same stencil to every output component and stacks the `m`
resulting `(n, n)` matrices into a single `(m, n, n)` tensor, `H[k, i, j] =
∂²f_k/∂x_i∂x_j`:

```mojo
def h[dtype: DType](x: NDArray[dtype]) capturing raises -> NDArray[dtype]:
    return x * x   # f_0 = x0^2, f_1 = x1^2

var x = nm.array[f64]([1.0, 2.0])
var H = hessian[f64, h](x)   # shape (2, 2, 2)
# H[0] ≈ [[2, 0], [0, 0]], H[1] ≈ [[0, 0], [0, 2]]
```

Both functions raise if any column's (or entry's) evaluation raises inside
the callback; `jacobian` collects errors from its parallel workers and
re-raises the first one it finds, prefixed `"SciJo [jacobian]: "`.

---

## Integration (`scijo.integrate`)

`scijo.integrate` has two distinct kinds of routine: `quad`, which
integrates a *function* you supply (adaptive quadrature, like
`scipy.integrate.quad`), and the fixed-sample family - `trapezoid`,
`simpson`, `romb`, and their cumulative variants - which integrate
*discrete data* you already have, as `NDArray` samples (like
`scipy.integrate.trapezoid`).

### `quad` - adaptive quadrature of a function

```mojo
from scijo.integrate import quad, QAG_GK61
from scijo.prelude import *

def integrand[dtype: DType](x: Scalar[dtype]) capturing -> Scalar[dtype]:
    return x * x

def main() raises:
    var result = quad[f64, integrand](a=0.0, b=1.0)
    print(result.integral, result.abserr)        # ≈ 0.3333..., tiny

    # A higher-order Gauss-Kronrod rule under the adaptive "qag" method.
    var result_hi = quad[f64, integrand, method="qag", qag_rule=QAG_GK61](
        a=0.0, b=1.0, atol=1e-10, rtol=1e-10
    )
```

`method` (a compile-time, keyword-only parameter defaulting to `"qng"`)
selects the algorithm, all built natively on the Gauss-Kronrod rules and
adaptive-subdivision priority queue in `scijo.integrate.utility`
(QUADPACK-style, no external backend):

| `method` | What it does |
| --- | --- |
| `"qng"` | Non-adaptive Gauss-Kronrod-Patterson cascade (21, then 43, then 87-point rules, stopping at the first that meets tolerance); the default. |
| `"qag"` | Adaptive Gauss-Kronrod, refining subintervals until `limit` is reached or tolerance is met. `qag_rule=` selects the rule: `QAG_GK15`, `QAG_GK21` (default), `QAG_GK31`, `QAG_GK41`, `QAG_GK51`, `QAG_GK61`. Only 15-, 21-, 43-, and 87-point rules are tabulated, so `QAG_GK31`/`QAG_GK41` are served by the 43-point rule and `QAG_GK51`/`QAG_GK61` by the 87-point rule - both strictly more accurate than requested. |
| `"qags"` | The same adaptive engine as `"qag"`, plus Wynn epsilon extrapolation on the running integral estimate, for integrands with endpoint singularities or slow convergence. |

The return value is an `IntegralResult[dtype]` with fields `integral`,
`abserr`, `nfev`, and `ier` (`0` on success, `1` if the requested tolerance
wasn't met within `limit` subintervals or the `qng` cascade). `limit <= 0`
raises before any integration is attempted, and an unrecognised `method`
string raises naming the three supported values.

### Fixed-sample rules for discrete data

`trapezoid`, `simpson` and `romb` all take an already-sampled `NDArray` and
integrate it - either against a uniform spacing `dx`, or against an
explicit array of sample points `x` (only `trapezoid` and `simpson` have
the `x`-taking overload; `romb` requires uniform spacing):

```mojo
import numojo as nm
from scijo.integrate import trapezoid, simpson, romb
from scijo.prelude import *

def main() raises:
    var y = nm.linspace[f64](0.0, 10.0, 100) ** 2

    var area_trap = trapezoid(y, dx=0.1)
    var area_sim  = simpson(y, dx=0.1)

    # romb requires 2^k + 1 points for some integer k >= 1.
    var y_romb = nm.linspace[f64](0.0, 1.0, 9) ** 2     # 9 = 2^3 + 1
    var area_rom = romb(y_romb, dx=0.125)

    # Non-uniform spacing: pass x explicitly instead of dx.
    var x = nm.linspace[f64](0.0, 10.0, 100)
    var area_trap_x = trapezoid(y, x)
    var area_sim_x  = simpson(y, x)
```

All three currently require **1-D input** - every routine raises (via
`NumojoError`) if `y.ndim != 1`, there is no `axis` argument that does
anything yet despite the parameter existing in the signature for
SciPy-compatibility. `trapezoid` and `simpson` on an empty or single-point
array return `0.0` rather than raising (for `trapezoid`); `romb` raises if
`y.size` is not of the form `2^k + 1`, naming the size it received.

`simpson` on an **even-length** array (an odd number of intervals) applies
Simpson's rule to as many interior pairs as it can and falls back to a
trapezoidal estimate on the final leftover interval - this matches
`scipy.integrate.simpson`'s behaviour for even-length input, but it means
the accuracy on that last panel drops to `O(h^2)` from `O(h^4)`.

### Cumulative integration

`cumulative_trapezoid` and `cumulative_simpson` return the running integral
as an array rather than a single number, matching
`scipy.integrate.cumulative_trapezoid` / `cumulative_simpson`:

```mojo
import numojo as nm
from scijo.integrate import cumulative_trapezoid, cumulative_simpson
from scijo.prelude import *

def main() raises:
    var y = nm.array[f64]([1.0, 2.0, 3.0, 4.0])

    var cum = cumulative_trapezoid(y, dx=1.0, initial=0.0)
    print(cum)     # [0.0, 1.5, 4.0, 7.5]

    # Without `initial`, the result is one element shorter than `y`.
    var cum_short = cumulative_trapezoid(y, dx=1.0)
    print(cum_short)  # [1.5, 4.0, 7.5]
```

**The output length depends on whether `initial` is given.** With
`initial=None` (the default) the result has `n - 1` elements - there is no
"integral up to the first point" to report. Passing `initial=0.0` (or any
other starting value) prepends it, so the result has the same length `n` as
the input and lines up index-for-index with `y`. Both cumulative routines
also accept an `x` array in place of `dx` for non-uniform spacing, the same
way `trapezoid` and `simpson` do.

---

## Interpolation (`scijo.interpolate`)

`scijo.interpolate` provides 1-D interpolation only - there is no
multi-dimensional interpolation yet. Three methods are available: linear,
natural cubic spline, and Akima; each comes as both a reusable callable
object and, for linear, a one-shot functional form.

### `interp1d` and `LinearInterpolator`

```mojo
import numojo as nm
from scijo.interpolate import interp1d
from scijo.prelude import *

def main() raises:
    var x = nm.arange[f64](0.0, 1.0, 0.5)          # [0.0, 0.5, 1.0]
    var y = nm.array[f64]([0.0, 0.25, 1.0])

    var li = interp1d(x, y, bounds_error=False, fill_value=0.0)
    print(li(Scalar[f64](0.25)))                    # a single point
    print(li(nm.array[f64]([0.1, 0.5, 0.9])))        # an array of points
```

`interp1d(x, y, ...)` is a convenience constructor for `LinearInterpolator`
- both take the same arguments and `interp1d` just forwards to
`LinearInterpolator[dtype](x, y, bounds_error, fill_value)`. Once built, the
object is callable on either a `Scalar[dtype]` or an `NDArray[dtype]`;
`x` must be strictly increasing and have the same length as `y`, checked at
construction time.

**Out-of-bounds behaviour is controlled by `bounds_error` and
`fill_value`, and the two interact in a specific order:**

| `bounds_error` | `fill_value` | Behaviour outside `[x.min(), x.max()]` |
| --- | --- | --- |
| `True` (default) | (ignored) | Raises `Error` naming the point and the valid range. |
| `False` | a value | Returns that constant value. |
| `False` | `None` (default) | Clamps to the nearest boundary `y` value - **not** linear extrapolation. |

This differs from plain `scipy.interpolate.interp1d`, whose
`fill_value=None` extrapolates by default; here, `fill_value=None` with
`bounds_error=False` clamps. Ask for extrapolation explicitly through the
functional `interp` (below) if you want it.

### `CubicSpline` and `Akima1DInterpolator`

```mojo
import numojo as nm
from scijo.interpolate import CubicSpline, Akima1DInterpolator
from scijo.prelude import *

def main() raises:
    var x = nm.linspace[f64](0.0, 10.0, 11)
    var y = x * x

    var cs = CubicSpline(x, y)
    print(cs(nm.linspace[f64](0.5, 9.5, 5)))

    var ak = Akima1DInterpolator(x, y)
    print(ak(Scalar[f64](3.7)))
```

`CubicSpline` builds a natural cubic spline - second derivatives at both
endpoints are pinned to zero - matching `scipy.interpolate.CubicSpline`
with `bc_type="natural"`. It is the only boundary condition SciJo currently
supports: `CubicSpline[bc_type="not-a-knot"](...)` compiles (the parameter
exists for SciPy-compatibility) but raises at construction, since only
`"natural"` has an implementation. `Akima1DInterpolator` builds the
Akima piecewise-cubic interpolant, which resists the oscillation near
outliers that a global cubic spline can show; with fewer than 5 points it
falls back to `CubicSpline` internally rather than raising.

Both objects clamp to the boundary `y` value outside `[x.min(), x.max()]`
rather than raising or extrapolating - there is no `bounds_error` option on
these two types, unlike `LinearInterpolator`.

### The functional `interp`

`interp` is the one-shot equivalent of building an interpolator object and
calling it once, similar to `numpy.interp` but generalised to more than
linear:

```mojo
import numojo as nm
from scijo.interpolate import interp
from scijo.prelude import *

def main() raises:
    var x = nm.arange[f64](0.0, 1.0, 0.5)
    var y = x * x
    var xq = nm.array[f64]([0.1, 0.5, 0.9])

    var yq = interp[f64, type="linear", fill_method="interpolate"](xq, x, y)
    var yq_extrap = interp[f64, type="linear", fill_method="extrapolate"](xq, x, y)
    var yq_cubic = interp[f64, type="cubic"](xq, x, y)
    var yq_akima = interp[f64, type="akima"](xq, x, y)
```

`type` and `fill_method` are both compile-time, keyword-only parameters.
**`fill_method="extrapolate"` is only implemented for `type="linear"`** -
combining it with `"cubic"` or `"akima"` raises `Error` at call time naming
the unsupported combination; those two methods only support
`fill_method="interpolate"` (boundary clamping). Reach for a
`LinearInterpolator` directly, rather than `interp`, when you need to
evaluate the same data repeatedly - building the interpolator once and
calling it many times avoids repeating the input validation on every call.

---

## FFT (`scijo.fft`)

`scijo.fft` implements the Cooley-Tukey radix-2 decimation-in-time FFT.
**Every transformed axis must have a length that is a power of two**
(`rfft` and `irfft` zero-pad to the next power of two automatically; `fft`,
`ifft`, `fftn`, `ifftn`, `fft2`, and `ifft2` do not - they raise if a
transformed axis's length is not already a power of two). `fft`/`ifft` are
1-D only; `fftn`/`ifftn`/`fft2`/`ifft2` transform an N-dimensional array
over one or more axes by applying the 1-D transform to every line along
each requested axis in turn.

### `fft` and `ifft`

```mojo
import numojo as nm
from scijo.fft import fft, ifft
from scijo.prelude import *

def main() raises:
    var arr = nm.arange[cf64](CScalar[cf64](0), CScalar[cf64](8))

    var freq = fft(arr)      # forward transform
    var time = ifft(freq)    # inverse - recovers arr, up to floating-point error
```

`fft` and `ifft` both operate on `ComplexNDArray[cdtype]`, parameterised on
a `ComplexDType` (default `ComplexDType.float64`) rather than a plain
`DType` - a real-valued signal has to be lifted into a complex array with a
zero imaginary part before calling `fft` directly, which is what `rfft`
does for you. `ifft` applies the `1/N` normalization internally, so
`ifft(fft(x))` recovers `x` without any manual rescaling.

**Length must already be a power of 2** for both - `fft`/`ifft` on a
5-element array raises `Error`, it does not round up for you. `n <= 1` is
accepted trivially and returns a copy of the input unchanged (there is
nothing to transform).

### `fftn`, `ifftn`, `fft2`, and `ifft2`

`fftn`/`ifftn` transform an N-dimensional `ComplexNDArray` over one or more
axes by applying the 1-D `fft`/`ifft` to every line along each axis in
turn, matching `scipy.fft.fftn`/`ifftn`. `fft2`/`ifft2` are convenience
wrappers that default to the last two axes, matching `scipy.fft.fft2`/`ifft2`:

```mojo
import numojo as nm
from scijo.fft import fftn, ifftn, fft2, ifft2
from scijo.prelude import *

def main() raises:
    var arr = nm.arange[cf64](CScalar[cf64](0), CScalar[cf64](16)).reshape(
        Shape(4, 4)
    )

    var freq = fftn(arr)              # transform over every axis (default)
    var freq2 = fft2(arr)             # same result, via the fft2 wrapper

    var axis_1: List[Int] = [1]
    var freq_rows = fftn(arr, axes=axis_1^)  # transform along axis 1 only

    var time = ifftn(freq)            # recovers arr, up to floating-point error
```

`axes` defaults to every axis, transformed in the order given; negative
axes count from the end, matching NumPy/SciPy. **Every transformed axis's
length must be a power of 2** - the same constraint as `fft`/`ifft`, just
checked per axis instead of once. `ifftn`/`ifft2` normalize once by the
product of the transformed axes' lengths (rather than per axis), which is
mathematically equivalent but does one division pass instead of `len(axes)`
of them.

### `rfft` and `irfft`

`rfft` computes the FFT of a real-valued array and returns only the
non-redundant half of the spectrum - `N // 2 + 1` bins - since the rest is
the complex-conjugate mirror of what is returned, exactly like
`scipy.fft.rfft` / `numpy.fft.rfft`:

```mojo
import numojo as nm
from scijo.fft import rfft, irfft
from scijo.prelude import *

def main() raises:
    var x = nm.linspace[f64](0.0, 1.0, 6)   # length 6, not a power of 2
    var freqs = rfft(x)                      # zero-padded to 8, returns 5 bins
    var x_rec = irfft(freqs, 8)              # reconstructs the padded 8-length signal
```

**Unlike `fft`, `rfft` accepts any length and zero-pads to the next power
of two itself** - matching NumPy's zero-padding behaviour, but meaning the
output corresponds to the *padded* length, not the original one, so
`x_rec` above has 8 samples, not 6. `irfft`'s `n` argument names the
desired output length; if omitted it defaults to `2 * (len(arr) - 1)`, and
either way the result is rounded up to a power of two if it is not one
already.

### Frequency helpers

```mojo
from scijo.fft import fftfreq, rfftfreq, fftshift, ifftshift, next_fast_len

var freqs = fftfreq(8, d=0.1)      # bin centres for an 8-point fft, spacing 0.1
var rfreqs = rfftfreq(8, d=0.1)    # bin centres for an 8-point rfft (non-negative only)
var shifted = fftshift(freqs)      # zero-frequency moved to the centre
var restored = ifftshift(shifted)  # equals freqs again

print(next_fast_len(100))          # 128 - smallest power of 2 >= 100
```

`next_fast_len` reports the smallest power of two `>= n`, which for this
implementation *is* the fast length - unlike SciPy's version, which also
accepts other highly-composite sizes, SciJo's Cooley-Tukey implementation
only ever runs efficiently at a power of two, so that is the only answer
`next_fast_len` gives. `fftshift` and `ifftshift` are each other's inverse
and both require 1-D input.

---

## Constants (`scijo.constants`)

`scijo.constants` mirrors `scipy.constants`: a set of named module-level
constants for the ones you reach for constantly (`pi`, `c`, `h`, ...), plus
a CODATA 2022 lookup table reachable by string key for everything else.

### Named constants vs. the CODATA table

```mojo
from scijo.constants import pi, c, h, hbar, golden, N_A, k
from scijo.constants import value, unit, precision, find

def main() raises:
    print(pi)                                    # 3.141592653589793
    print(c)                                      # 299792458.0 (speed of light)

    # The same constants, and hundreds more, via the CODATA table:
    print(value("speed_of_light_in_vacuum"))      # 299792458.0
    print(unit("Planck_constant"))                # "J Hz^-1"
    print(precision("Planck_constant"))            # relative uncertainty

    var names = find("electron")                  # every key containing "electron"
```

The named constants (`pi`, `c`, `h`, `hbar`, `G`, `g`, `e`, `R`, `alpha`,
`N_A`, `k`, `sigma`, `Wien`, `Rydberg`, `golden`, and more) are `comptime`
aliases in `scijo.constants.constants` - plain compile-time values, cheap
to use, with both a short SciPy-style name (`h`) and a long descriptive one
(`Planck`) for most of them. `value`, `unit`, `precision`, `find`,
`get_constant_tuple` and `list_all_constants` instead go through
`physical_constants`, a `Dict[String, PhysicalConstant[f64]]` keyed by the
CODATA name (`"speed_of_light_in_vacuum"`, not `"c"`) - the two spellings
are not interchangeable, and a lookup by the short name in the table raises
`Error: Unknown physical constant`.

`precision(key)` returns `uncertainty / value`, matching
`scipy.constants.precision`; it returns `0.0` rather than dividing by zero
for the handful of constants (like `c` itself) that are exact by
definition and so carry zero uncertainty.

### Temperature and optics helpers

```mojo
from scijo.constants import convert_temperature, lambdanu, nulambda

def main() raises:
    var k_temp = convert_temperature["Celsius", "Kelvin"](0.0)       # 273.15
    var c_temp = convert_temperature["Fahrenheit", "Celsius"](32.0)  # 0.0

    var wavelength = lambdanu(5e14)     # c / frequency
    var frequency  = nulambda(500e-9)   # c / wavelength
```

`convert_temperature` takes the two scales as compile-time string
parameters (`"Celsius"`, `"Fahrenheit"`, `"Kelvin"`) rather than runtime
arguments - an unsupported scale name raises `Error` listing the three
valid ones. `lambdanu` and `nulambda` are literally the same formula,
`c / x`, offered under both names because the physics reads either
direction depending on which quantity you have in hand.

---

## Linear Algebra (`scijo.linalg`)

`scijo.linalg` is a SciPy-style layer on top of NuMojo's linalg primitives
(`numojo.linalg`): decompositions, solvers, and norms, with the small API
differences (1-D right-hand sides, `(P, L, U)` from `lu`, string `ord` on
`norm`) that make it read like `scipy.linalg` rather than `numpy.linalg`.

### Decompositions

```mojo
from scijo.linalg import lu, qr, cholesky
import numojo as nm

def main() raises:
    var A = nm.fromstring[nm.f64]("[[4, 3], [6, 3]]")
    var PLU = lu(A)                 # A == P @ L @ U
    var P = PLU[0].copy()
    var L = PLU[1].copy()
    var U = PLU[2].copy()

    var Q_R = qr(A)                 # reduced (economy) QR, matches numpy's mode="reduced"
    var C = nm.fromstring[nm.f64]("[[4, 2], [2, 3]]")
    var L2 = cholesky(C)            # lower factor by default; cholesky(C, lower=False) for upper
```

`lu` differs from NuMojo's own `lu_decomposition`: NuMojo's version factors
the matrix as-is and can blow up on a matrix that needs pivoting (e.g. a
zero in a pivot position). `scijo.linalg.lu` pivots first via NuMojo's
`partial_pivoting`, then returns `(P, L, U)` so `A == P @ L @ U` holds
directly, matching `scipy.linalg.lu`. `qr` and `cholesky` are thin
wrappers with no behavior change, offered here so the whole module has one
import path.

### Eigenvalues and SVD

```mojo
from scijo.linalg import eigh, eigvalsh, svd, svdvals, matrix_rank, cond
import numojo as nm

def main() raises:
    var A = nm.fromstring[nm.f64]("[[2, 1], [1, 2]]")
    var w_v = eigh(A)           # (eigenvalues ascending, eigenvectors as columns)
    var w = eigvalsh(A)         # eigenvalues only

    var B = nm.fromstring[nm.f64]("[[1, 2], [3, 4], [5, 6]]")
    var usvt = svd(B)           # (U, s, Vt), s descending, A == U @ diag(s) @ Vt
    var s = svdvals(B)          # singular values only
    var rank = matrix_rank(B)
    var c = cond(B)             # 2-norm condition number: smax / smin
```

`eigh`/`eigvalsh` cover the symmetric (Hermitian, for real input) case,
via the classic cyclic Jacobi eigenvalue algorithm: it iterates full
sweeps until the off-diagonal norm falls below `tol` (not a fixed sweep
count), so it keeps working on matrices that need more than the usual
handful of sweeps. `lower` selects which triangle of `A` is read; the
matrix is treated as symmetric regardless of what the other triangle
holds. The general (non-symmetric) eigenvalue problem, where eigenvalues
may be complex, is not yet available.

`svd`/`svdvals` use one-sided Jacobi column orthogonalization, which
works directly on `A` (`m >= n`, or transposed when `m < n`) rather than
forming `A.T @ A` and calling an eigensolver on it - the latter squares
the condition number and loses up to half the significant digits of the
small singular values. `matrix_rank` and `cond` are both built on
`svdvals`.

### Solving

```mojo
from scijo.linalg import solve, solve_triangular, inv, pinv, lstsq
import numojo as nm

def main() raises:
    var A = nm.fromstring[nm.f64]("[[3, 1], [1, 2]]")
    var b = nm.fromstring[nm.f64]("[9, 8]")     # 1-D right-hand side works directly
    var x = solve(A, b)

    var Lower = nm.fromstring[nm.f64]("[[2, 0], [1, 3]]")
    var y = solve_triangular(Lower, b, lower=True)   # forward/back substitution, no LU pass

    var A_inv = inv(A)

    var Tall = nm.fromstring[nm.f64]("[[1, 1], [1, 2], [1, 3]]")
    var target = nm.fromstring[nm.f64]("[6, 0, 0]")
    var coeffs = lstsq(Tall, target)      # least-squares fit
    var Tall_pinv = pinv(Tall)            # Moore-Penrose pseudo-inverse, via SVD
```

`solve` and `solve_triangular` both accept a 1-D `b` (shape `(m,)`) and
return a 1-D result, even though the underlying NuMojo `solve` only takes a
matrix right-hand side - the 1-D case is reshaped to a column and flattened
back on the way out. `solve_triangular` does not go through LU
decomposition at all: pass it a matrix that is only known to be
triangular (e.g. `R` from a QR decomposition) and it runs forward or back
substitution directly, which is both cheaper and correct in cases where
`solve` would be wasteful.

`pinv` is computed from the SVD as `V @ diag(1/s) @ U.T`, with singular
values at or below `rcond` times the largest treated as zero, so it
handles rank-deficient input correctly. `lstsq` still only supports
full-rank matrices, since it goes through NuMojo's own `lstsq`, which
does not yet handle a rank-deficient `A`.

### Norms, determinant, trace

```mojo
from scijo.linalg import norm, det, trace
import numojo as nm

def main() raises:
    var x = nm.fromstring[nm.f64]("[3, 4]")
    print(norm(x))              # 5.0, Euclidean (default)
    print(norm(x, ord="1"))     # 7.0, sum of absolute values
    print(norm(x, ord="inf"))   # 4.0, max absolute value

    var A = nm.fromstring[nm.f64]("[[1, -2], [-3, 4]]")
    print(norm(A))               # Frobenius norm (default for a matrix)
    print(norm(A, ord="1"))      # max absolute column sum
    print(norm(A, ord="inf"))    # max absolute row sum
    print(norm(A, ord="2"))      # induced 2-norm (largest singular value), via svdvals
    print(det(A))
    print(trace(A))              # returns a length-1 NDArray, not a bare scalar
```

`norm`'s `ord` is a runtime `String`, not a Python-style `None`/number/`inf`
value, because Mojo has no convenient sentinel for "unset or infinity" in
one parameter. The default (`ord=""`) picks the Euclidean norm for a 1-D
array and the Frobenius norm for a 2-D array. `trace` is re-exported from
NuMojo as-is and returns a length-1 `NDArray`, unlike `det`, which
returns a bare `Scalar`.

---

## Optimization (`scijo.optimize`)

`scijo.optimize` covers scalar root-finding, multi-dimensional
root-finding, scalar minimization, and multi-dimensional minimization.
Every solver follows the callback shape from
[Passing a function to SciJo](#passing-a-function-to-scijo).

### `root_scalar` and the individual solvers

```mojo
from scijo.optimize import root_scalar
from scijo.prelude import *

def f[dtype: DType](x: Scalar[dtype]) capturing -> Scalar[dtype]:
    return x * x - 2.0

def fprime[dtype: DType](x: Scalar[dtype]) capturing -> Scalar[dtype]:
    return 2.0 * x

def main() raises:
    var r_bisect = root_scalar[f64, f, method="bisect"](bracket=(0.0, 2.0))
    var r_brent  = root_scalar[f64, f, method="brent"](bracket=(0.0, 2.0))
    var r_secant = root_scalar[f64, f, method="secant"](x0=1.0, x1=2.0)

    # Newton needs a derivative, so it is a different overload of root_scalar,
    # naming fprime as a second function parameter:
    var r_newton = root_scalar[f64, f, fprime, method="newton"](x0=1.0)

    print(r_bisect.root, r_bisect.success, r_bisect.method)
```

**`method` is a compile-time, keyword-only parameter, not a runtime
argument** - like `step_direction` on `derivative`, it is written in the
brackets next to `dtype` and the function(s), after the `*,` in the
signature, not among the parentheses. `root_scalar[dtype, f]` (one function
parameter) supports `method` values `"bisect"`, `"brent"` and `"secant"`;
asking it for `"newton"` raises, directing you to the two-function-parameter
overload `root_scalar[dtype, f, fprime]`, which additionally supports
`"newton"` (alongside the same three). **Which runtime arguments are
required depends on the method** - `bracket=(a, b)` for bisect/brent, `x0=`
and `x1=` for secant, `x0=` alone for newton - and passing the wrong ones
raises `Error` naming what was missing, rather than silently picking a
default. `bisect`, `brent`, `secant` and `newton` are also directly
importable and callable without going through `root_scalar` at all, if you
already know which method you want.

Every solver returns a `RootResult[dtype]`: `root`, `nit`, `nfev`,
`success`, `message` (a short human-readable status, e.g. `"converged"` or
`"maximum iterations exceeded"`) and `method` (the name of the algorithm
that ran).

### `minimize_scalar`

```mojo
from scijo.optimize import minimize_scalar
from scijo.prelude import *

def objective[dtype: DType](x: Scalar[dtype]) capturing -> Scalar[dtype]:
    return (x - 2.0) * (x - 2.0) + 1.0

def main() raises:
    var result = minimize_scalar[f64, objective, method="Brent"](
        bracket=(0.0, 4.0), atol=1e-8, maxiter=100
    )
    print(result)          # multi-line report via write_to
    print(result.x, result.fun, result.success)
```

### `root` - multi-dimensional root finding

```mojo
from scijo.optimize import root
from scijo.linalg import matmul
import numojo as nm

def f[dtype: DType](x: nm.NDArray[dtype]) capturing raises -> nm.NDArray[dtype]:
    var A = nm.fromstring[dtype]("[[3, 1], [1, 2]]")
    var b = nm.fromstring[dtype]("[9, 8]")
    return matmul(A, x) - b            # root at the solution of Ax = b

def jac[dtype: DType](x: nm.NDArray[dtype]) capturing raises -> nm.NDArray[dtype]:
    return nm.fromstring[dtype]("[[3, 1], [1, 2]]")

def main() raises:
    var x0 = nm.fromstring[nm.f64]("[0, 0]")

    # Finite-difference Jacobian, re-estimated every iteration:
    var r1 = root[nm.f64, f](x0)

    # Analytic Jacobian - skips the finite-difference cost, and converges
    # in one Newton step here since the system is already linear:
    var r2 = root[nm.f64, f, jac](x0)

    # Broyden's method - never forms a Jacobian at all, finite-difference
    # or analytic; approximates the inverse Jacobian from successive steps:
    var r3 = root[nm.f64, f, method="broyden1"](x0)

    print(r1.x, r1.success, r1.nit)
```

`root` mirrors `scipy.optimize.root`'s frontend: `f` maps `R^n -> R^n` (as
many equations as unknowns), and the result is the vector where all of
them are simultaneously zero. Like `root_scalar`, `method` is a
compile-time, keyword-only parameter, accepting `"newton"` (the default)
or `"broyden1"`. Unlike `root_scalar`, there is a single unified entry
point `root` (no separately-callable `newton`/`broyden1` function at this
level - the scalar `newton` already has that name, and the multivariate
solvers are only reachable through `root`).

For `method="newton"`, whether `root[dtype, f]` or `root[dtype, f, jac]`
is chosen matters for cost, not just convenience: every Newton iteration
needs a Jacobian, and without one, `root` estimates it with
`scijo.differentiate.jacobian` - `2n` extra function evaluations per
iteration, for an `n`-dimensional problem. Supplying `jac` replaces that
with one direct call. `f` and `jac(x)` are checked for shape at runtime:
`f(x0)` must be the same length as `x0` (raises `Error` immediately if
not, rather than trying to solve a non-square Jacobian), and `jac(x)` is
expected to return an `(n, n)` matrix.

`method="broyden1"` (Broyden's "good" method) sidesteps the Jacobian
question entirely: it maintains a running `n x n` approximation of the
*inverse* Jacobian, starting at the identity and refined after every step
by a rank-1 correction built from that step and the resulting change in
`f` - so `f` is the only function ever evaluated, at the cost of usually
needing more iterations than Newton's method (with a good Jacobian) to
reach the same tolerance. It only takes the `root[dtype, f]` /
`root[dtype, f, args=...]` overloads - there is no analytic-derivative
variant to skip, so it never appears alongside `jac`.

Convergence uses two independent checks per iteration, mirroring
`root_scalar`'s `atol`/`rtol`: `||f(x)|| <= atol` (residual small enough)
and `||dx|| <= rtol * (||x|| + atol)` (Newton step no longer moving `x`
meaningfully), using `scijo.linalg.norm`'s default (Euclidean) norm for
both. `result.success` reflects only the first check, evaluated once more
after the loop exits - so a run that stops on `maxiter` with a genuinely
small residual is still reported as converged, and one that stalls on a
tiny step far from a root is correctly reported as not.

`root` returns `RootResultVector[dtype]`: `x` (the root vector), `fun`
(the residual `f(x)` there - near-zero at a true root, informative when
`success` is `False`), `nit`, `nfev`, `success`, `message`, and `method` -
the vector-valued counterpart of `RootResult`, printable the same way via
`write_to`.

`method` (default `"Brent"`) accepts `"Brent"`, `"Golden"` or `"Bounded"`,
case-insensitively (`"brent"` and `"Brent"` both work). Brent and Golden
take a `bracket=(a, b)` **or** a `bounds=(a, b)` - either is accepted and
used the same way, since both methods bracket the minimum themselves -
while Bounded requires `bounds=` specifically and searches strictly within
`[a, b]`, never evaluating outside it. Omitting the argument the chosen
method needs raises `Error` naming it. The result is an
`OptimizeResult[dtype]` with `x`, `fun` (the value at `x`), `success`,
`message`, `nit` and `nfev`; printing it directly (`print(result)`) runs
its `write_to`, producing a multi-line report rather than the compact
`__str__` form.

### `minimize` - multi-dimensional minimization

```mojo
from scijo.optimize import minimize
import numojo as nm

def rosenbrock[dtype: DType](x: nm.NDArray[dtype]) capturing raises -> Scalar[dtype]:
    var a = 1.0 - x.item(0)
    var b = x.item(1) - x.item(0) * x.item(0)
    return a * a + 100.0 * b * b       # minimum at (1, 1)

def main() raises:
    var x0 = nm.fromstring[nm.f64]("[-1.2, 1.0]")
    var result = minimize[nm.f64, rosenbrock](x0, maxiter=2000)
    print(result)
```

`minimize` mirrors `scipy.optimize.minimize`'s frontend: `f` maps
`R^n -> R` (a scalar-valued function of several variables), and the result
is the point where it is (locally) smallest. Like `root`, `method` is a
compile-time, keyword-only parameter, with three supported values:

- `"Nelder-Mead"` (the default), the derivative-free simplex method. It
  never evaluates a gradient or Hessian, only `f` itself, which makes it
  the right default when `f` is not (easily) differentiable, at the cost
  of typically needing more function evaluations than a gradient-based
  method would for a smooth, well-scaled problem. The algorithm maintains
  a simplex of `n + 1` points (`n` = `len(x0)`), built by perturbing `x0`
  by `initial_step * x0[i]` along each coordinate (default
  `initial_step=0.05`; a small fixed step if `x0[i] == 0`), and repeatedly
  reflects, expands, or contracts it around the worst point, shrinking the
  whole simplex toward the best point when none of those help. Convergence
  is checked the way SciPy checks it: both the simplex's point-to-point
  spread (`xatol`, default `1e-4`) and its function-value spread (`fatol`,
  default `1e-4`) must fall below tolerance.
- `"BFGS"`, a quasi-Newton method that maintains a running approximation
  of the inverse Hessian (updated at every step via the BFGS secant
  formula) and a backtracking line search satisfying the Armijo
  sufficient-decrease condition. The gradient is estimated with central
  finite differences (`fd_step`, default matching SciPy's own
  `sqrt(machine epsilon)`); there is no overload accepting an analytic
  gradient yet. Converges once `||grad f(x)|| <= gtol` (default `1e-5`).
- `"CG"`, nonlinear conjugate gradient (Polak-Ribiere, with periodic
  restarts along steepest descent), using the same finite-difference
  gradient and line search as `"BFGS"` but O(n) memory per iteration
  instead of O(n^2), so it scales better to large `n` at the cost of
  usually needing more iterations to reach the same tolerance.

`minimize` returns `OptimizeResultVector[dtype]`: `x` (the minimizer),
`fun` (the objective value there), `nit`, `nfev`, `success`, `message`, and
`method` - the vector-valued counterpart of `OptimizeResult`, printable the
same way via `write_to`.

---

## Types (`scijo.types`)

`scijo.types` is the opt-in half of a pattern used throughout the rest of
SciJo: every ordinary function in this manual takes and returns a plain
`Scalar`/`SIMD` value, no `scijo.types` import required. A power user who
wants an exact derivative, or who wants to run the same code over a complex
value, opts into this module instead of hand-deriving a formula.

### `Numeric` and `NumericComparable`

`Numeric` is a trait capturing the minimal arithmetic a differentiable
scalar kernel needs - `+`, `-`, `*`, `/`, `exp`, `log`, `sqrt`, `sin`,
`cos`, and the `one()`/`constant()` factories every conformer provides.
Every operator also accepts a bare `Float64` on either side, so a kernel
reads like ordinary arithmetic (`2.0 * x + 1.0`) rather than
`T.constant(2.0) * x + T.constant(1.0)`.

A function written once, generically over `T: Numeric`, works unchanged on
any conformer:

```mojo
from scijo.types import Numeric, Primal, variable
from scijo.prelude import *

def f[T: Numeric](x: T) -> T:
    return x * x + 2.0 * x

def main() raises:
    print(f(Primal[f64](3.0)).v)     # 15.0, plain value
    print(f(variable(3.0)).deriv.v)  # f'(3) = 2*3 + 2 = 8.0, exact derivative
```

`NumericComparable` extends `Numeric` with `<`, `<=`, `>`, `==`, and
`floor()` - everything a *branchy* numerical algorithm needs to pick a
series vs. an asymptotic expansion, a reflection formula, or a convergence
cutoff, without ever looking at a conformer's derivative. This is what
`scijo.special` is written against (see below): every comparison or
`floor()` on a `Dual` inspects its primal `value` only, so the branch a
`Dual`-valued call takes is always the same branch the matching `Scalar`
call would take, and the chain rule still applies cleanly to whichever
branch ran.

### `Primal`, `Complex`, and `Dual`

- **`Primal[dtype, width]`** - a zero-cost wrapper over
  `SIMD[dtype, width]`. This is what a concrete `Scalar`-taking function
  wraps its generic implementation in; most users never construct one
  directly.
- **`Complex[dtype, width]`** - `re + im*i`, with the usual complex
  arithmetic and transcendentals (`log`/`sqrt` use the principal branch,
  the same convention as NumPy).
- **`Dual[Inner: Numeric]`** - forward-mode automatic differentiation:
  a `(value, derivative)` pair, both of type `Inner`. Arithmetic on a
  `Dual` applies the chain rule automatically (`(f*g)' = f'*g + f*g'`, and
  so on through `exp`/`log`/`sin`/`cos`), so a kernel written once,
  generically over `Numeric`, gets an exact derivative for free by simply
  being called on a `Dual` instead of a `Primal` - no separate derivative
  formula to write or maintain. Nesting `Dual[Dual[Primal[f64]]]` tracks a
  second derivative with the same chain rule applied twice, and
  `Dual[Complex[f64]]` differentiates a complex-valued kernel the same way.
- **`variable(x)`** / **`variable2(x)`** - build a `Dual`/nested `Dual`
  seeded at a point (derivative `1.0`), without having to name the nested
  generic type by hand.

---

## Special Functions (`scijo.special`)

Every function in `scijo.special` has two overloads: a concrete one taking
and returning a plain `Scalar[dtype]` (what most users call), and a
generic one written once over `scijo.types.NumericComparable`. The concrete
overload is a thin wrapper around the generic one via `Primal`; since the
generic algorithm is the *only* implementation, calling it on a `Dual`
instead gives an exact derivative with no hand-written derivative formula
anywhere in the module:

```mojo
from scijo.special import bessel_j0, bessel_j1
from scijo.types import NumericComparable, variable
from scijo.prelude import *

def j0_kernel[T: NumericComparable](x: T) -> T:
    return bessel_j0(x)

def main() raises:
    var result = j0_kernel(variable(3.0))
    print(result.value.v)   # J0(3.0)
    print(result.deriv.v)   # J0'(3.0) == -J1(3.0), exact
```

### Gamma, error, and beta functions

- **`gamma(x)`** / **`lngamma(x)`** - `Gamma(x)` and `ln(|Gamma(x)|)`, via
  the Lanczos approximation for `x >= 0.5` and the reflection formula
  `Gamma(x)*Gamma(1-x) = pi/sin(pi*x)` for `x < 0.5`.
- **`erf(x)`** / **`erfc(x)`** - the error function and its complement
  (`erfc` computed directly, not by subtraction, so it stays accurate for
  large `x`), via a convergent power series for `|x| < 2` and a continued
  fraction for `|x| >= 2`.
- **`digamma(x)`** - `d/dx[ln(Gamma(x))]`, via the recurrence
  `psi(x) = psi(x+1) - 1/x` into an asymptotic series, with the reflection
  formula for `x <= 0`.
- **`beta(a, b)`** / **`lnbeta(a, b)`** - `Gamma(a)*Gamma(b)/Gamma(a+b)`
  and its log, built on `lngamma` so it stays accurate where `Gamma` itself
  would overflow. Domain: `a > 0`, `b > 0`.

### Incomplete gamma and beta functions

- **`gamma_inc(a, x)`** - the regularized *lower* incomplete gamma
  function, `P(a, x)`, and **`gamma_incc(a, x)`** - its complement
  `Q(a, x) = 1 - P(a, x)`, via a power series for `x < a + 1` and a
  continued fraction for `x >= a + 1` (the well-conditioned form for that
  tail). Domain: `a > 0`, `x >= 0`.
- **`beta_inc(a, b, x)`** - the regularized incomplete beta function,
  `I_x(a, b)`, via Lentz's modified continued fraction, swapped to its
  complement `1 - I_{1-x}(b, a)` above `x = (a+1)/(a+b+2)` where the same
  continued fraction converges quickly instead. Domain: `a > 0`, `b > 0`,
  `0 <= x <= 1`.

These are the functions behind the CDFs of the gamma, chi-squared, and
beta distributions, and are the natural next thing to reach for before a
`scijo.stats` module exists.

### Bessel functions

Order-0 and order-1 Bessel functions of the first kind (`bessel_j0`,
`bessel_j1`), second kind (`bessel_y0`, `bessel_y1`), and the modified
first kind (`bessel_i0`, `bessel_i1`) and second kind (`bessel_k0`,
`bessel_k1`). Each uses a convergent power series for small `|x|` and a
shared asymptotic expansion for large `|x|`, where the series either
converges too slowly (`J`, `Y`, `I`) or loses precision to cancellation
(`K`).

General-order Bessel functions (`bessel_jn`/`yn`/`in`/`kn`), polygamma,
Airy functions, and Legendre polynomials are not yet in `scijo.special` -
see the [Appendix](#appendix-what-is-not-here-yet).

---

## Errors

SciJo functions are `raises` almost everywhere, since the checks that
matter - array shape, dtype floating-point-ness, bracket validity, method
names - are runtime facts. Two error-construction styles appear across the
codebase:

A plain `Error` with a descriptive message, often multi-line and including
the value that was rejected:

```console
Error: SciJo Derivative (Central): Invalid accuracy order specified.
  Expected: order ∈ {2, 4, 6, 8}
  Got: order = 3
  ...
```

And, in modules that integrate more closely with NuMojo's own array
checking (`trapezoid`, `simpson`, `romb`), an `Error` built from
`NumojoError`, which carries a `category`, a `message` and a `location`:

```mojo
raise Error(
    NumojoError(
        category="shape",
        message="Expected y to be 1-D, received ndim=2.",
        location="trapezoid(y, dx=1.0)",
    )
)
```

Both print as an ordinary Mojo `Error` when caught with `except e:` - there
are no distinct exception types to match on, only the message text. Common
raise conditions across the library: an unsupported `order` (differentiate),
a non-power-of-2 length (`fft`/`ifft`), wrong-dimensional or mismatched-size
arrays (integrate, interpolate), a missing method-specific argument
(optimize), and an unrecognised `method`/`type` string (`quad`, `interp`,
`root_scalar`, `minimize_scalar`, `minimize`). Validate the obviously-checkable things
- array shapes, bracket ordering, whether you actually have the arguments a
given `method` needs - before the call if you want to avoid the exception
path in a hot loop.

---

## Appendix: NuMojo is the array backend

SciJo does not define its own array type. Every `NDArray[dtype]`,
`ComplexNDArray[cdtype]`, `Shape`, and every array-construction routine
(`nm.linspace`, `nm.arange`, `nm.array`, `nm.zeros`, ...) that appears in
this manual and in SciJo's source comes directly from
[NuMojo](https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo).
SciJo's `scijo.prelude` module is nothing more than `from numojo.prelude
import *`, re-exported under SciJo's own name for convenience - there is
no SciJo-specific array API layered on top, and NuMojo's own documentation
is the reference for everything array-shaped: indexing, slicing, dtypes,
complex arrays, and array construction.

What SciJo adds on top is the numerical routines themselves - the finite
differences, the quadrature, the interpolants, the FFT, the solvers - all
written to take and return NuMojo's own types.

---

## Appendix: what is not here yet

This manual documents what exists. The README's roadmap tracks what does
not; as of this writing, the notable gaps are:

- **Optimization**: `scijo.optimize.minimize` covers multi-dimensional
  minimization with Nelder-Mead, BFGS, and CG; there is no overload of
  BFGS/CG accepting an analytic gradient yet (finite differences only).
- **Differentiation**: higher-order Jacobians (e.g. a third-order tensor
  of second derivatives of a vector-valued function's Jacobian itself).
- **Linear algebra**: the general (non-symmetric) eigenvalue problem,
  where eigenvalues may be complex (`eig`/`eigvals`), and a
  rank-deficient `lstsq`. Everything else in `scijo.linalg` - LU, QR,
  Cholesky, `eigh`/`eigvalsh`, `svd`/`svdvals`, `matrix_rank`, `cond`,
  `solve`, `solve_triangular`, `inv`, `pinv`, and norms - is implemented.
- **Signal processing and sparse matrices** are listed as future
  directions but have no code in the repository yet.
- **Special functions**: `scijo.special` covers gamma/error/beta,
  digamma, the regularized incomplete gamma/beta functions, and order-0/1
  Bessel functions - all generic over `NumericComparable`, so each also
  works on a `Dual` for an exact derivative (e.g. `digamma`'s derivative,
  the trigamma function, falls out automatically with no hand-written
  formula). General-order Bessel functions, polygamma, Airy functions,
  Legendre polynomials, and complex-valued special functions are not yet
  implemented.

None of these are silently half-implemented - a 2-D array handed to `fft`,
or a bracket-based multi-dimensional call to `root_scalar`, simply does not
compile or raises, rather than producing a plausible-looking wrong answer.
