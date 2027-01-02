# ===----------------------------------------------------------------------=== #
# SciJo: Integrate module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Radau IIA Solver (`scijo.integrate.ivp_radau`)
=================================================
Implicit 3-stage Radau IIA collocation method of order 5 for stiff systems,
following RADAU5 (Hairer & Wanner 1996, section IV.8). The pieces are as
follows.

- The stage system `Z = h (A kron I) F(Z)` is solved by simplified Newton
  iterations in the transformed variables `W = (T^{-1} kron I) Z`, which
  split into one real system with matrix `MU_REAL/h I - J` and one complex
  system with matrix `(MU_RE - i MU_IM)/h I - J` (HW IV.8, eq. (8.16)).
- Newton stops early when the observed contraction `rate` predicts the
  tolerance cannot be met within `NEWTON_MAXITER` iterations (HW IV.8,
  eqs. (8.10)-(8.11)).
- The local error uses the embedded order-3 formula filtered through the
  real LU factorization (HW IV.8, eqs. (8.19)-(8.20)), recomputed once from
  `f(t, y + err)` after a rejection.
- Step sizes follow Gustafsson's predictive controller (HW IV.8, eq.
  (8.25)); the Jacobian is reused while Newton converges quickly.
- The collocation polynomial through the stages is the dense output.

References
----------
- Hairer, E.; Wanner, G. (1996). "Solving Ordinary Differential Equations
  II", 2nd ed., Springer, section IV.8.
- Gustafsson, K. (1994). "Control-theoretic techniques for stepsize
  selection in implicit Runge-Kutta methods." ACM TOMS 20(4), 496-517.
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import (
    isfinite,
    nextafter,
    pow,
)
from std.utils.numerics import inf

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core import Shape
from numojo.core.ndarray import NDArray
from numojo.routines.creation import empty

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.integrate.ode_utility import (
    _DenseLU,
    _DenseSegment,
    _eval_jac,
    _IvpSetup,
    _newton_tol,
    _OdeRecorder,
    _prepare_rhs,
    _rms_scaled,
    _select_initial_step,
    ODE_MAX_FACTOR,
    ODE_MIN_FACTOR,
    OdeResult,
    RADAU_C1,
    RADAU_C2,
    RADAU_C3,
    RADAU_E,
    RADAU_MU_IM,
    RADAU_MU_RE,
    RADAU_MU_REAL,
    RADAU_NEWTON_MAXITER,
    RADAU_P,
    RADAU_T,
    RADAU_TI,
)

# ===----------------------------------------------------------------------=== #
# Complex LU
# ===----------------------------------------------------------------------=== #


struct _ComplexLU[dtype: DType](Movable):
    """LU factorization (partial pivoting) of `(alpha_re + i alpha_im) I - J`
    for a real Jacobian `J`, stored as separate real and imaginary parts.

    Parameters:
        dtype: The floating-point data type.
    """

    var n: Int
    """Matrix order."""
    var re: List[Scalar[Self.dtype]]
    """Real part of packed `L`/`U`, row-major."""
    var im: List[Scalar[Self.dtype]]
    """Imaginary part of packed `L`/`U`, row-major."""
    var piv: List[Int]
    """Row `k` was swapped with row `piv[k]` at step `k`."""
    var ok: Bool
    """False if a pivot was zero or not finite."""

    def __init__(
        out self,
        jac: List[Scalar[Self.dtype]],
        n: Int,
        alpha_re: Scalar[Self.dtype],
        alpha_im: Scalar[Self.dtype],
    ):
        """Factor `(alpha_re + i alpha_im) I - J`.

        Args:
            jac: Row-major real Jacobian.
            n: Matrix order.
            alpha_re: Real part of the shift.
            alpha_im: Imaginary part of the shift.
        """
        self.n = n
        self.re = List[Scalar[Self.dtype]](capacity=n * n)
        self.im = List[Scalar[Self.dtype]](length=n * n, fill=0)
        for k in range(n * n):
            self.re.append(-jac[k])
        for i in range(n):
            self.re[i * n + i] += alpha_re
            self.im[i * n + i] = alpha_im
        self.piv = List[Int](length=n, fill=0)
        self.ok = True
        for k in range(n):
            var p = k
            var best = self.re[k * n + k] ** 2 + self.im[k * n + k] ** 2
            for i in range(k + 1, n):
                var v = self.re[i * n + k] ** 2 + self.im[i * n + k] ** 2
                if v > best:
                    best = v
                    p = i
            self.piv[k] = p
            if best == 0 or not isfinite(best):
                self.ok = False
                return
            if p != k:
                for j in range(n):
                    var tr = self.re[k * n + j]
                    self.re[k * n + j] = self.re[p * n + j]
                    self.re[p * n + j] = tr
                    var ti = self.im[k * n + j]
                    self.im[k * n + j] = self.im[p * n + j]
                    self.im[p * n + j] = ti
            var pr = self.re[k * n + k]
            var pi = self.im[k * n + k]
            for i in range(k + 1, n):
                var xr = self.re[i * n + k]
                var xi = self.im[i * n + k]
                var mr = (xr * pr + xi * pi) / best
                var mi = (xi * pr - xr * pi) / best
                self.re[i * n + k] = mr
                self.im[i * n + k] = mi
                if mr != 0 or mi != 0:
                    for j in range(k + 1, n):
                        var ur = self.re[k * n + j]
                        var ui = self.im[k * n + j]
                        self.re[i * n + j] -= mr * ur - mi * ui
                        self.im[i * n + j] -= mr * ui + mi * ur

    def solve(
        self,
        mut b_re: List[Scalar[Self.dtype]],
        mut b_im: List[Scalar[Self.dtype]],
    ):
        """Overwrite `b_re + i b_im` with the solution.

        Args:
            b_re: Real part of the right-hand side.
            b_im: Imaginary part of the right-hand side.
        """
        var n = self.n
        for k in range(n):
            var p = self.piv[k]
            if p != k:
                var tr = b_re[k]
                b_re[k] = b_re[p]
                b_re[p] = tr
                var ti = b_im[k]
                b_im[k] = b_im[p]
                b_im[p] = ti
        for i in range(n):
            var ar = b_re[i]
            var ai = b_im[i]
            for j in range(i):
                var lr = self.re[i * n + j]
                var li = self.im[i * n + j]
                ar -= lr * b_re[j] - li * b_im[j]
                ai -= lr * b_im[j] + li * b_re[j]
            b_re[i] = ar
            b_im[i] = ai
        for i in range(n - 1, -1, -1):
            var ar = b_re[i]
            var ai = b_im[i]
            for j in range(i + 1, n):
                var ur = self.re[i * n + j]
                var ui = self.im[i * n + j]
                ar -= ur * b_re[j] - ui * b_im[j]
                ai -= ur * b_im[j] + ui * b_re[j]
            var dr = self.re[i * n + i]
            var di = self.im[i * n + i]
            var den = dr * dr + di * di
            b_re[i] = (ar * dr + ai * di) / den
            b_im[i] = (ai * dr - ar * di) / den


# ===----------------------------------------------------------------------=== #
# Radau IIA
# ===----------------------------------------------------------------------=== #


struct _RadauNewton[dtype: DType](Movable):
    """Outcome of one simplified-Newton solve of the collocation system."""

    var converged: Bool
    """Whether the iteration met the tolerance."""
    var n_iter: Int
    """Iterations performed."""
    var z: List[Scalar[Self.dtype]]
    """Stage increments `Z`, stage-major `(3, n)`."""
    var rate: Scalar[Self.dtype]
    """Last observed contraction rate (negative if fewer than two
    iterations ran)."""

    def __init__(
        out self,
        converged: Bool,
        n_iter: Int,
        var z: List[Scalar[Self.dtype]],
        rate: Scalar[Self.dtype],
    ):
        """Assemble the outcome.

        Args:
            converged: Whether the iteration met the tolerance.
            n_iter: Iterations performed.
            z: Stage increments.
            rate: Last contraction rate.
        """
        self.converged = converged
        self.n_iter = n_iter
        self.z = z^
        self.rate = rate


def _radau_newton[
    dtype: DType,
    F: def(Scalar[dtype], NDArray[dtype]) raises -> NDArray[dtype],
](
    rhs_func: F,
    t: Scalar[dtype],
    y: NDArray[dtype],
    h: Scalar[dtype],
    z0: List[Scalar[dtype]],
    scale: List[Scalar[dtype]],
    tol: Scalar[dtype],
    lu_real: _DenseLU[dtype],
    lu_complex: _ComplexLU[dtype],
    mut nfev: Int,
) raises -> _RadauNewton[dtype] where dtype.is_floating_point():
    """Simplified Newton for the transformed collocation system (HW IV.8,
    eq. (8.16)); a non-finite stage derivative counts as divergence."""
    var n = len(y)
    var tm = materialize[RADAU_T]()
    var ti = materialize[RADAU_TI]()
    var c: List[Scalar[dtype]] = [
        RADAU_C1.cast[dtype](),
        RADAU_C2.cast[dtype](),
        RADAU_C3.cast[dtype](),
    ]
    var mu_real = RADAU_MU_REAL.cast[dtype]() / h
    var mu_re = RADAU_MU_RE.cast[dtype]() / h
    var mu_im = RADAU_MU_IM.cast[dtype]() / h
    var w = List[Scalar[dtype]](length=3 * n, fill=0)
    for r in range(3):
        for i in range(n):
            var acc: Scalar[dtype] = 0
            for s in range(3):
                acc += ti[r * 3 + s].cast[dtype]() * z0[s * n + i]
            w[r * n + i] = acc
    var z = z0.copy()
    var fs = List[Scalar[dtype]](length=3 * n, fill=0)
    var dw = List[Scalar[dtype]](length=3 * n, fill=0)
    var d_re = List[Scalar[dtype]](length=n, fill=0)
    var d_im = List[Scalar[dtype]](length=n, fill=0)
    var ys = empty[dtype](Shape(n))
    var rate: Scalar[dtype] = -1
    var norm_old: Scalar[dtype] = -1
    var converged = False
    var k = 0
    while k < RADAU_NEWTON_MAXITER:
        var finite = True
        for s in range(3):
            for i in range(n):
                var v = y.load(i) + z[s * n + i]
                if not isfinite(v):
                    finite = False
                ys.unsafe_store(i, v)
            if not finite:
                break
            var fv = rhs_func(t + c[s] * h, ys)
            nfev += 1
            if not _prepare_rhs(fv, n):
                finite = False
                break
            for i in range(n):
                fs[s * n + i] = fv.load(i)
        if not finite:
            k += 1
            break
        for i in range(n):
            var g0: Scalar[dtype] = 0
            var g1: Scalar[dtype] = 0
            var g2: Scalar[dtype] = 0
            for s in range(3):
                var fv = fs[s * n + i]
                g0 += ti[s].cast[dtype]() * fv
                g1 += ti[3 + s].cast[dtype]() * fv
                g2 += ti[6 + s].cast[dtype]() * fv
            var w0 = w[i]
            var w1 = w[n + i]
            var w2 = w[2 * n + i]
            dw[i] = g0 - mu_real * w0
            d_re[i] = g1 - (mu_re * w1 + mu_im * w2)
            d_im[i] = g2 - (mu_re * w2 - mu_im * w1)
        lu_real.solve(dw, 0)
        lu_complex.solve(d_re, d_im)
        for i in range(n):
            dw[n + i] = d_re[i]
            dw[2 * n + i] = d_im[i]
        var dw_norm = _rms_scaled(dw, scale)
        if not isfinite(dw_norm):
            k += 1
            break
        if norm_old >= 0:
            rate = dw_norm / norm_old
        if rate >= 0 and (
            rate >= 1
            or pow(rate, Scalar[dtype](RADAU_NEWTON_MAXITER - k))
            / (1 - rate)
            * dw_norm
            > tol
        ):
            k += 1
            break
        for idx in range(3 * n):
            w[idx] += dw[idx]
        for s in range(3):
            for i in range(n):
                var acc: Scalar[dtype] = 0
                for r in range(3):
                    acc += tm[s * 3 + r].cast[dtype]() * w[r * n + i]
                z[s * n + i] = acc
        if dw_norm == 0 or (rate >= 0 and rate / (1 - rate) * dw_norm < tol):
            converged = True
            k += 1
            break
        norm_old = dw_norm
        k += 1
    return _RadauNewton[dtype](converged, k, z^, rate)


def _predict_factor[
    dtype: DType
](
    h_abs: Scalar[dtype],
    h_abs_old: Scalar[dtype],
    err: Scalar[dtype],
    err_old: Scalar[dtype],
) -> Scalar[dtype] where dtype.is_floating_point():
    """Gustafsson's predictive step factor (HW IV.8, eq. (8.25)) before the
    safety factor; `h_abs_old < 0` or `err_old <= 0` means no history."""
    if err == 0:
        return inf[dtype]()
    var multiplier: Scalar[dtype] = 1
    if h_abs_old > 0 and err_old > 0:
        multiplier = h_abs / h_abs_old * pow(err_old / err, Scalar[dtype](0.25))
    return min(Scalar[dtype](1), multiplier) * pow(err, Scalar[dtype](-0.25))


def _radau_impl[
    dtype: DType,
    F: def(Scalar[dtype], NDArray[dtype]) raises -> NDArray[dtype],
    J: def(Scalar[dtype], NDArray[dtype]) raises -> NDArray[dtype],
    fd: Bool,
](
    rhs_func: F,
    jac: J,
    var setup: _IvpSetup[dtype],
    dense_output: Bool,
    atol: Scalar[dtype],
    rtol: Scalar[dtype],
    max_step: Scalar[dtype],
    first_step: Optional[Scalar[dtype]],
    maxiter: Int,
) raises -> OdeResult[dtype] where dtype.is_floating_point():
    """Integrate with the 3-stage Radau IIA method."""
    comptime NAME = "Radau"
    var recorder = _OdeRecorder[dtype](setup, dense_output)
    var t = setup.t0
    var tf = setup.tf
    var direction = setup.direction
    var y = setup.y.copy()
    var n = len(y)
    if t == tf:
        return recorder.finish(0, 0, 0, 0, 0, NAME)

    var f = rhs_func(t, y)
    var nfev = 1
    var njev = 0
    var nlu = 0
    if not _prepare_rhs(f, n):
        return recorder.finish(nfev, njev, nlu, 0, -3, NAME)

    var h_abs: Scalar[dtype]
    if first_step:
        h_abs = first_step.value()
    else:
        var initial = _select_initial_step[dtype](
            rhs_func,
            t,
            y,
            f,
            direction,
            3,
            atol,
            rtol,
            min(abs(tf - t), max_step),
            nfev,
        )
        if not initial:
            return recorder.finish(nfev, njev, nlu, 0, -3, NAME)
        h_abs = abs(initial.value())

    var jac_eval = _eval_jac[dtype, F, J, fd](
        rhs_func, jac, t, y, f, atol, rtol, nfev, njev
    )
    if not jac_eval:
        return recorder.finish(nfev, njev, nlu, 0, -3, NAME)
    var jmat = jac_eval.take()
    var current_jac = True
    var lu_real: Optional[_DenseLU[dtype]] = None
    var lu_complex: Optional[_ComplexLU[dtype]] = None
    var prev: Optional[_DenseSegment[dtype]] = None
    var h_abs_old: Scalar[dtype] = -1
    var err_old: Scalar[dtype] = -1
    var tol = _newton_tol(rtol)
    var e = materialize[RADAU_E]()
    var p = materialize[RADAU_P]()
    var c: List[Scalar[dtype]] = [
        RADAU_C1.cast[dtype](),
        RADAU_C2.cast[dtype](),
        RADAU_C3.cast[dtype](),
    ]
    var mu_real = RADAU_MU_REAL.cast[dtype]()
    var maxit = Scalar[dtype](RADAU_NEWTON_MAXITER)
    var min_factor = ODE_MIN_FACTOR.cast[dtype]()
    var max_factor = ODE_MAX_FACTOR.cast[dtype]()
    var nsteps = 0
    var status = 0
    var probe = empty[dtype](Shape(n))

    while (t - tf) * direction < 0:
        var toward = inf[dtype]() if direction > 0 else -inf[dtype]()
        var min_step = 10 * abs(nextafter(t, toward) - t)
        if h_abs > max_step:
            h_abs = max_step
            h_abs_old = -1
            err_old = -1
        elif h_abs < min_step:
            h_abs = min_step
            h_abs_old = -1
            err_old = -1

        var rejected = False
        var accepted = False
        var t_new = t
        var err_norm: Scalar[dtype] = 0
        var safety: Scalar[dtype] = 0.9
        var newton = _RadauNewton[dtype](False, 0, List[Scalar[dtype]](), -1)
        var y_new = empty[dtype](Shape(n))
        while not accepted:
            if nsteps >= maxiter:
                status = -2
                break
            if h_abs < min_step:
                status = -1
                break
            var h = h_abs * direction
            t_new = t + h
            if (t_new - tf) * direction > 0:
                t_new = tf
            h = t_new - t
            h_abs = abs(h)
            nsteps += 1

            # Predict the stages from the previous collocation polynomial.
            var z0 = List[Scalar[dtype]](length=3 * n, fill=0)
            if prev:
                for s in range(3):
                    prev.value().eval_into(t + c[s] * h, probe, 0, 1)
                    for i in range(n):
                        z0[s * n + i] = probe.unsafe_load(i) - y.load(i)
            var scale = List[Scalar[dtype]](capacity=n)
            for i in range(n):
                scale.append(atol + rtol * abs(y.load(i)))

            var converged = False
            while not converged:
                if not lu_real or not lu_complex:
                    lu_real = _DenseLU[dtype](jmat, n, mu_real / h, -1)
                    lu_complex = _ComplexLU[dtype](
                        jmat,
                        n,
                        RADAU_MU_RE.cast[dtype]() / h,
                        -RADAU_MU_IM.cast[dtype]() / h,
                    )
                    nlu += 2
                if lu_real.value().ok and lu_complex.value().ok:
                    newton = _radau_newton[dtype](
                        rhs_func,
                        t,
                        y,
                        h,
                        z0,
                        scale,
                        tol,
                        lu_real.value(),
                        lu_complex.value(),
                        nfev,
                    )
                    converged = newton.converged
                if not converged:
                    if current_jac:
                        break
                    var fresh = _eval_jac[dtype, F, J, fd](
                        rhs_func, jac, t, y, f, atol, rtol, nfev, njev
                    )
                    if not fresh:
                        status = -3
                        break
                    jmat = fresh.take()
                    current_jac = True
                    lu_real = None
                    lu_complex = None
            if status != 0:
                break
            if not converged:
                h_abs *= 0.5
                lu_real = None
                lu_complex = None
                continue

            for i in range(n):
                y_new.unsafe_store(i, y.load(i) + newton.z[2 * n + i])
            var ze = List[Scalar[dtype]](length=n, fill=0)
            for i in range(n):
                var acc: Scalar[dtype] = 0
                for s in range(3):
                    acc += e[s].cast[dtype]() * newton.z[s * n + i]
                ze[i] = acc / h
            var err = List[Scalar[dtype]](capacity=n)
            for i in range(n):
                err.append(f.load(i) + ze[i])
            lu_real.value().solve(err, 0)
            var scale_new = List[Scalar[dtype]](capacity=n)
            for i in range(n):
                scale_new.append(
                    atol + rtol * max(abs(y.load(i)), abs(y_new.load(i)))
                )
            err_norm = _rms_scaled(err, scale_new)
            safety = (
                0.9
                * (2 * maxit + 1)
                / (2 * maxit + Scalar[dtype](newton.n_iter))
            )
            if rejected and err_norm > 1:
                var finite = True
                for i in range(n):
                    var v = y.load(i) + err[i]
                    if not isfinite(v):
                        finite = False
                    probe.unsafe_store(i, v)
                if finite:
                    var f_probe = rhs_func(t, probe)
                    nfev += 1
                    if _prepare_rhs(f_probe, n):
                        for i in range(n):
                            err[i] = f_probe.load(i) + ze[i]
                        lu_real.value().solve(err, 0)
                        err_norm = _rms_scaled(err, scale_new)
            if not isfinite(err_norm) or err_norm > 1:
                var factor = _predict_factor(
                    h_abs, h_abs_old, err_norm, err_old
                )
                var shrink = safety * factor
                if not isfinite(shrink) or shrink < min_factor:
                    shrink = min_factor
                h_abs *= shrink
                lu_real = None
                lu_complex = None
                rejected = True
            else:
                accepted = True
        if not accepted:
            break

        var recompute_jac = newton.n_iter > 2 and newton.rate > 1e-3
        var factor = min(
            max_factor,
            safety * _predict_factor(h_abs, h_abs_old, err_norm, err_old),
        )
        if not recompute_jac and factor < 1.2:
            factor = 1
        else:
            lu_real = None
            lu_complex = None
        var f_new = rhs_func(t_new, y_new)
        nfev += 1
        if not _prepare_rhs(f_new, n):
            status = -3
            break

        var coeffs = empty[dtype](Shape(n, 3))
        for i in range(n):
            for q in range(3):
                var acc: Scalar[dtype] = 0
                for s in range(3):
                    acc += newton.z[s * n + i] * p[s * 3 + q].cast[dtype]()
                coeffs.unsafe_store(i * 3 + q, acc)
        var segment = _DenseSegment[dtype](t, t_new, y.copy(), coeffs^)
        var recorded: Optional[_DenseSegment[dtype]] = None
        if recorder.wants_segment(t_new):
            recorded = segment.copy()
        recorder.record(t_new, y_new, recorded^)
        prev = segment^

        if recompute_jac:
            var fresh = _eval_jac[dtype, F, J, fd](
                rhs_func, jac, t_new, y_new, f_new, atol, rtol, nfev, njev
            )
            if not fresh:
                status = -3
                break
            jmat = fresh.take()
            current_jac = True
        else:
            current_jac = False
        h_abs_old = h_abs
        err_old = err_norm
        h_abs *= factor
        t = t_new
        y = y_new^
        f = f_new^

    return recorder.finish(nfev, njev, nlu, nsteps, status, NAME)
