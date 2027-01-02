# ===----------------------------------------------------------------------=== #
# SciJo: Integrate module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""BDF Solver (`scijo.integrate.ivp_bdf`)
=========================================
Variable-order (1-5), quasi-constant-step numerical differentiation formulas
(NDFs) for stiff systems, in the formulation of Shampine & Reichelt (1997),
sections 2.1-2.3. The pieces are as follows.

- The solution history is held as modified divided differences
  `D = [y, h y', h^2 y''/2!, ...]` (backward differences on an equal
  grid). A step-size change by `factor` interpolates the history onto the
  new grid through the matrices `R(factor)` and `U = R(1)` (eqs. (2.3)-
  (2.5) of the reference; `D <- (R U)^T D`).
- Each step predicts `y_pred = sum_{j<=k} D_j`, then solves
  `(I - h/alpha_k J) d = ...` by simplified Newton for the correction
  `d = y_new - y_pred`, where `alpha_k = (1 - kappa_k) gamma_k`.
- The local error is `(kappa_k gamma_k + 1/(k+1)) d`; after `k+1` steps
  at constant size the order moves by at most one, to whichever of
  `k-1, k, k+1` allows the largest next step.
- The NDF `kappa` values are those of Table 1 of the reference.

References
----------
- Shampine, L. F.; Reichelt, M. W. (1997). "The MATLAB ODE Suite." SIAM J.
  Sci. Comput. 18(1), 1-22.
- Byrne, G. D.; Hindmarsh, A. C. (1975). "A polyalgorithm for the numerical
  solution of ordinary differential equations." ACM TOMS 1(1), 71-96.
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
    _vector_from,
    BDF_KAPPA,
    BDF_MAX_ORDER,
    BDF_NEWTON_MAXITER,
    ODE_MAX_FACTOR,
    ODE_MIN_FACTOR,
    OdeResult,
)


def _compute_r[
    dtype: DType
](order: Int, factor: Scalar[dtype]) -> List[
    Scalar[dtype]
] where dtype.is_floating_point():
    """`R(factor)`, `(order+1) x (order+1)` row-major: column-wise
    cumulative products of `M[0, :] = 1`, `M[i, j] = (i - 1 - factor j) / i`
    (Shampine & Reichelt 1997, section 2.3)."""
    var m = order + 1
    var r = List[Scalar[dtype]](length=m * m, fill=0)
    for j in range(m):
        r[j] = 1
    for i in range(1, m):
        for j in range(m):
            var entry: Scalar[dtype] = 0
            if j >= 1:
                entry = (
                    Scalar[dtype](i - 1) - factor * Scalar[dtype](j)
                ) / Scalar[dtype](i)
            r[i * m + j] = r[(i - 1) * m + j] * entry
    return r^


def _change_d[
    dtype: DType
](
    mut d: List[Scalar[dtype]], n: Int, order: Int, factor: Scalar[dtype]
) where dtype.is_floating_point():
    """Rescale the difference array to step `factor * h`:
    `D[:order+1] <- (R(factor) U)^T D[:order+1]`."""
    var m = order + 1
    var r = _compute_r[dtype](order, factor)
    var u = _compute_r[dtype](order, 1)
    var ru = List[Scalar[dtype]](length=m * m, fill=0)
    for i in range(m):
        for j in range(m):
            var acc: Scalar[dtype] = 0
            for k in range(m):
                acc += r[i * m + k] * u[k * m + j]
            ru[i * m + j] = acc
    var updated = List[Scalar[dtype]](length=m * n, fill=0)
    for j in range(m):
        for c in range(n):
            var acc: Scalar[dtype] = 0
            for k in range(m):
                acc += ru[k * m + j] * d[k * n + c]
            updated[j * n + c] = acc
    for idx in range(m * n):
        d[idx] = updated[idx]


struct _BdfNewton[dtype: DType](Movable):
    """Outcome of one simplified-Newton solve for the NDF correction."""

    var converged: Bool
    """Whether the iteration met the tolerance."""
    var n_iter: Int
    """Iterations performed."""
    var y: List[Scalar[Self.dtype]]
    """Corrected solution."""
    var d: List[Scalar[Self.dtype]]
    """Correction `y - y_pred`."""

    def __init__(
        out self,
        converged: Bool,
        n_iter: Int,
        var y: List[Scalar[Self.dtype]],
        var d: List[Scalar[Self.dtype]],
    ):
        """Assemble the outcome.

        Args:
            converged: Whether the iteration met the tolerance.
            n_iter: Iterations performed.
            y: Corrected solution.
            d: Correction.
        """
        self.converged = converged
        self.n_iter = n_iter
        self.y = y^
        self.d = d^


def _bdf_newton[
    dtype: DType,
    F: def(Scalar[dtype], NDArray[dtype]) raises -> NDArray[dtype],
](
    rhs_func: F,
    t_new: Scalar[dtype],
    y_pred: List[Scalar[dtype]],
    c: Scalar[dtype],
    psi: List[Scalar[dtype]],
    lu: _DenseLU[dtype],
    scale: List[Scalar[dtype]],
    tol: Scalar[dtype],
    mut nfev: Int,
) raises -> _BdfNewton[dtype] where dtype.is_floating_point():
    """Solve `d = c f(t_new, y_pred + d) - psi` by simplified Newton with
    the rate-based stopping test of HW IV.8 (eq. (8.10)); a non-finite
    derivative counts as divergence."""
    var n = len(y_pred)
    var y = y_pred.copy()
    var d = List[Scalar[dtype]](length=n, fill=0)
    var dy = List[Scalar[dtype]](length=n, fill=0)
    var norm_old: Scalar[dtype] = -1
    var converged = False
    var k = 0
    while k < BDF_NEWTON_MAXITER:
        var yv = _vector_from(y)
        var fv = rhs_func(t_new, yv)
        nfev += 1
        if not _prepare_rhs(fv, n):
            k += 1
            break
        for i in range(n):
            dy[i] = c * fv.load(i) - psi[i] - d[i]
        lu.solve(dy, 0)
        var dy_norm = _rms_scaled(dy, scale)
        if not isfinite(dy_norm):
            k += 1
            break
        var rate: Scalar[dtype] = -1
        if norm_old >= 0:
            rate = dy_norm / norm_old
        if rate >= 0 and (
            rate >= 1
            or pow(rate, Scalar[dtype](BDF_NEWTON_MAXITER - k))
            / (1 - rate)
            * dy_norm
            > tol
        ):
            k += 1
            break
        for i in range(n):
            y[i] += dy[i]
            d[i] += dy[i]
        if dy_norm == 0 or (rate >= 0 and rate / (1 - rate) * dy_norm < tol):
            converged = True
            k += 1
            break
        norm_old = dy_norm
        k += 1
    return _BdfNewton[dtype](converged, k, y^, d^)


def _bdf_segment[
    dtype: DType
](
    d: List[Scalar[dtype]],
    n: Int,
    order: Int,
    t_old: Scalar[dtype],
    t_new: Scalar[dtype],
) raises -> _DenseSegment[dtype] where dtype.is_floating_point():
    """Interpolating polynomial through the history after a step, in
    monomials of `x = (t - t_old) / h`:
    `p(x) = D_0 + sum_{k=1}^{order} D_k prod_{j<k} (x - 1 + j) / (1 + j)`."""
    var basis = List[Scalar[dtype]](length=(order + 1) * (order + 1), fill=0)
    # basis row k holds the monomial coefficients of prod_{j<k}(x-1+j)/(1+j).
    basis[0] = 1
    for k in range(1, order + 1):
        var shift = Scalar[dtype](k - 2)
        var denom = Scalar[dtype](k)
        for p in range(k + 1):
            var acc: Scalar[dtype] = 0
            if p >= 1:
                acc += basis[(k - 1) * (order + 1) + p - 1]
            if p <= k - 1:
                acc += shift * basis[(k - 1) * (order + 1) + p]
            basis[k * (order + 1) + p] = acc / denom
    var y_old = empty[dtype](Shape(n))
    var coeffs = empty[dtype](Shape(n, order))
    for i in range(n):
        for p in range(order + 1):
            var acc: Scalar[dtype] = 0
            for k in range(p, order + 1):
                acc += basis[k * (order + 1) + p] * d[k * n + i]
            if p == 0:
                y_old.unsafe_store(i, acc)
            else:
                coeffs.unsafe_store(i * order + p - 1, acc)
    return _DenseSegment[dtype](t_old, t_new, y_old^, coeffs^)


def _bdf_impl[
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
    """Integrate with variable-order NDFs (orders 1-5)."""
    comptime NAME = "BDF"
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
            1,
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

    # gamma_k = sum_{j<=k} 1/j, alpha_k = (1 - kappa_k) gamma_k and the
    # error constants kappa_k gamma_k + 1/(k+1) (Shampine & Reichelt 1997,
    # eqs. (2.1)-(2.2)).
    var kappa = materialize[BDF_KAPPA]()
    var gamma = List[Scalar[dtype]](length=BDF_MAX_ORDER + 1, fill=0)
    var alpha = List[Scalar[dtype]](length=BDF_MAX_ORDER + 1, fill=0)
    var error_const = List[Scalar[dtype]](length=BDF_MAX_ORDER + 1, fill=0)
    for k in range(1, BDF_MAX_ORDER + 1):
        gamma[k] = gamma[k - 1] + 1 / Scalar[dtype](k)
    for k in range(BDF_MAX_ORDER + 1):
        var kk = kappa[k].cast[dtype]()
        alpha[k] = (1 - kk) * gamma[k]
        error_const[k] = kk * gamma[k] + 1 / Scalar[dtype](k + 1)

    var d = List[Scalar[dtype]](length=(BDF_MAX_ORDER + 3) * n, fill=0)
    for i in range(n):
        d[i] = y.load(i)
        d[n + i] = f.load(i) * h_abs * direction
    var order = 1
    var n_equal_steps = 0
    var lu: Optional[_DenseLU[dtype]] = None
    var tol = _newton_tol(rtol)
    var maxit = Scalar[dtype](BDF_NEWTON_MAXITER)
    var min_factor = ODE_MIN_FACTOR.cast[dtype]()
    var max_factor = ODE_MAX_FACTOR.cast[dtype]()
    var nsteps = 0
    var status = 0

    while (t - tf) * direction < 0:
        var toward = inf[dtype]() if direction > 0 else -inf[dtype]()
        var min_step = 10 * abs(nextafter(t, toward) - t)
        if h_abs > max_step:
            _change_d(d, n, order, max_step / h_abs)
            h_abs = max_step
            n_equal_steps = 0
            lu = None
        elif h_abs < min_step:
            _change_d(d, n, order, min_step / h_abs)
            h_abs = min_step
            n_equal_steps = 0
            lu = None

        var current_jac = False
        var accepted = False
        var t_new = t
        var err_norm: Scalar[dtype] = 0
        var safety: Scalar[dtype] = 0.9
        var newton = _BdfNewton[dtype](
            False, 0, List[Scalar[dtype]](), List[Scalar[dtype]]()
        )
        var scale = List[Scalar[dtype]](length=n, fill=0)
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
                _change_d(d, n, order, abs(t_new - t) / h_abs)
                n_equal_steps = 0
                lu = None
            h = t_new - t
            h_abs = abs(h)
            nsteps += 1

            var y_pred = List[Scalar[dtype]](length=n, fill=0)
            var psi = List[Scalar[dtype]](length=n, fill=0)
            for i in range(n):
                var acc: Scalar[dtype] = 0
                for k in range(order + 1):
                    acc += d[k * n + i]
                y_pred[i] = acc
                scale[i] = atol + rtol * abs(acc)
                var ps: Scalar[dtype] = 0
                for k in range(1, order + 1):
                    ps += d[k * n + i] * gamma[k]
                psi[i] = ps / alpha[order]
            var c = h / alpha[order]

            var converged = False
            while not converged:
                if not lu:
                    lu = _DenseLU[dtype](jmat, n, 1, -c)
                    nlu += 1
                if lu.value().ok:
                    newton = _bdf_newton[dtype](
                        rhs_func,
                        t_new,
                        y_pred,
                        c,
                        psi,
                        lu.value(),
                        scale,
                        tol,
                        nfev,
                    )
                    converged = newton.converged
                if not converged:
                    if current_jac:
                        break
                    var y_pv = _vector_from(y_pred)
                    # The FD Jacobian needs f at its base point; an analytic
                    # Jacobian does not, so skip that evaluation.
                    var f_pv = y_pv.copy()
                    comptime if fd:
                        f_pv = rhs_func(t_new, y_pv)
                        nfev += 1
                        if not _prepare_rhs(f_pv, n):
                            status = -3
                            break
                    var fresh = _eval_jac[dtype, F, J, fd](
                        rhs_func, jac, t_new, y_pv, f_pv, atol, rtol, nfev, njev
                    )
                    if not fresh:
                        status = -3
                        break
                    jmat = fresh.take()
                    lu = None
                    current_jac = True
            if status != 0:
                break
            if not converged:
                h_abs *= 0.5
                _change_d(d, n, order, 0.5)
                n_equal_steps = 0
                lu = None
                continue

            safety = (
                0.9
                * (2 * maxit + 1)
                / (2 * maxit + Scalar[dtype](newton.n_iter))
            )
            var err = List[Scalar[dtype]](length=n, fill=0)
            for i in range(n):
                scale[i] = atol + rtol * abs(newton.y[i])
                err[i] = error_const[order] * newton.d[i]
            err_norm = _rms_scaled(err, scale)
            if not isfinite(err_norm) or err_norm > 1:
                var factor = min_factor
                if isfinite(err_norm):
                    factor = max(
                        min_factor,
                        safety * pow(err_norm, -1 / Scalar[dtype](order + 1)),
                    )
                h_abs *= factor
                _change_d(d, n, order, factor)
                n_equal_steps = 0
                # Intentionally keep `lu` here (matching SciPy's BDF): if the
                # stale factorization still converges, we save an LU factor;
                # otherwise Newton triggers a fresh Jacobian and LU.
            else:
                accepted = True
        if not accepted:
            break

        n_equal_steps += 1
        var t_old = t
        t = t_new
        var y_new = _vector_from(newton.y)
        for i in range(n):
            var dv = newton.d[i]
            d[(order + 2) * n + i] = dv - d[(order + 1) * n + i]
            d[(order + 1) * n + i] = dv
        for k in range(order, -1, -1):
            for i in range(n):
                d[k * n + i] += d[(k + 1) * n + i]

        var segment: Optional[_DenseSegment[dtype]] = None
        if recorder.wants_segment(t):
            segment = _bdf_segment[dtype](d, n, order, t_old, t)
        recorder.record(t, y_new, segment^)

        if n_equal_steps < order + 1:
            continue

        var err_m_norm = inf[dtype]()
        var err_p_norm = inf[dtype]()
        var buf = List[Scalar[dtype]](length=n, fill=0)
        if order > 1:
            for i in range(n):
                buf[i] = error_const[order - 1] * d[order * n + i]
            err_m_norm = _rms_scaled(buf, scale)
        if order < BDF_MAX_ORDER:
            for i in range(n):
                buf[i] = error_const[order + 1] * d[(order + 2) * n + i]
            err_p_norm = _rms_scaled(buf, scale)
        var norms: List[Scalar[dtype]] = [err_m_norm, err_norm, err_p_norm]
        var best = -1
        var best_factor: Scalar[dtype] = -1
        for idx in range(3):
            var e = norms[idx]
            var fac: Scalar[dtype]
            if e == 0:
                fac = inf[dtype]()
            elif not isfinite(e):
                fac = 0
            else:
                fac = pow(e, -1 / Scalar[dtype](order + idx))
            if fac > best_factor:
                best_factor = fac
                best = idx
        order += best - 1
        var factor = min(max_factor, safety * best_factor)
        h_abs *= factor
        _change_d(d, n, order, factor)
        n_equal_steps = 0
        lu = None

    return recorder.finish(nfev, njev, nlu, nsteps, status, NAME)
