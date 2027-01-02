# ===----------------------------------------------------------------------=== #
# SciJo: Tests for scijo.sparse.linalg solvers
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
# Reference values come from NumPy / SciPy (dense `numpy.linalg`,
# `scipy.linalg.eigh`, and `scipy.sparse.linalg`) through Python interop.

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import nan, sqrt
from std.python import (
    Python,
    PythonObject,
)
from std.testing import (
    assert_almost_equal,
    assert_equal,
    assert_false,
    assert_true,
    TestSuite,
)

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core import Shape
from numojo.core.ndarray import NDArray
from numojo.routines.creation import zeros

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo import (
    f32,
    f64,
)
from scijo.errors import ScijoErrorKind
from scijo.sparse import (
    CSCArray,
    CSRArray,
    DiagonalLinearOperator,
    FunctionLinearOperator,
    IdentityLinearOperator,
    scaled_operator,
    sum_operator,
)
from scijo.sparse.linalg import (
    bicgstab,
    cg,
    eigsh,
    gmres,
    IterativeResult,
    lsqr,
    LSQRResult,
    minres,
    SparseLU,
    splu,
    spsolve,
    svds,
)

# ===----------------------------------------------------------------------=== #
# Helpers
# ===----------------------------------------------------------------------=== #


def _to_numpy[dtype: DType](A: NDArray[dtype]) raises -> PythonObject:
    var np = Python.import_module("numpy")
    var rows = Python.list()
    for i in range(A.shape[0]):
        var row = Python.list()
        for j in range(A.shape[1]):
            row.append(Float64(A.item(i, j)))
        rows.append(row)
    return np.array(rows, dtype=np.float64).reshape(A.shape[0], A.shape[1])


def _vec_to_numpy[dtype: DType](x: NDArray[dtype]) raises -> PythonObject:
    var np = Python.import_module("numpy")
    var vals = Python.list()
    for i in range(x.shape[0]):
        vals.append(Float64(x.item(i)))
    return np.array(vals, dtype=np.float64)


def _from_numpy[dtype: DType](a: PythonObject) raises -> NDArray[dtype]:
    var m = Int(py=a.shape[0])
    var n = Int(py=a.shape[1])
    var out = zeros[dtype](Shape(m, n))
    for i in range(m):
        for j in range(n):
            out.itemset([i, j], Scalar[dtype](Float64(py=a[i, j])))
    return out^


def _vec_from_numpy[dtype: DType](x: PythonObject) raises -> NDArray[dtype]:
    var n = Int(py=x.shape[0])
    var out = zeros[dtype](Shape(n))
    for i in range(n):
        out.itemset(i, Scalar[dtype](Float64(py=x[i])))
    return out^


def _csr[dtype: DType = f64](a: PythonObject) raises -> CSRArray[dtype]:
    return CSRArray[dtype].from_dense(_from_numpy[dtype](a))


def _random_dense(
    m: Int, n: Int, density: Float64, seed: Int
) raises -> PythonObject:
    """Deterministic random sparse test matrix from SciPy, as dense numpy."""
    var sp = Python.import_module("scipy.sparse")
    var np = Python.import_module("numpy")
    var rng = np.random.default_rng(seed)
    return sp.random_array(
        Python.tuple(m, n), density=density, rng=rng, dtype=np.float64
    ).toarray()


def _random_vec(n: Int, seed: Int) raises -> PythonObject:
    var np = Python.import_module("numpy")
    return np.random.default_rng(seed).standard_normal(n)


def _lap1d(n: Int) raises -> PythonObject:
    """Dense 1-D Dirichlet Laplacian tridiag(-1, 2, -1)."""
    var np = Python.import_module("numpy")
    return 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)


def _lap2d(nx: Int, ny: Int, wy: Float64 = 1.0) raises -> PythonObject:
    """Dense 2-D Laplacian `I (x) L_x + wy L_y (x) I` on an nx-by-ny grid."""
    var np = Python.import_module("numpy")
    return np.kron(np.eye(ny), _lap1d(nx)) + wy * np.kron(
        _lap1d(ny), np.eye(nx)
    )


def _convdiff(n: Int, c: Float64) raises -> PythonObject:
    """Dense 1-D convection-diffusion tridiag(-1 - c, 3 + 0.5 sin(i), -1 + c).

    Strictly diagonally dominant for |c| <= 1 (diagonal >= 2.5 > 2), hence
    nonsingular and well conditioned.
    """
    var np = Python.import_module("numpy")
    var d = np.diag(3.0 + 0.5 * np.sin(np.arange(n)))
    return d - (1.0 + c) * np.eye(n, k=-1) - (1.0 - c) * np.eye(n, k=1)


def _jacobi[
    dtype: DType
](a: PythonObject) raises -> DiagonalLinearOperator[dtype]:
    var np = Python.import_module("numpy")
    return DiagonalLinearOperator(
        _vec_from_numpy[dtype](1.0 / np.abs(np.diag(a)))
    )


def _norm(x: PythonObject) raises -> Float64:
    var np = Python.import_module("numpy")
    return Float64(py=np.linalg.norm(x))


def _true_resid[
    dtype: DType
](a: PythonObject, x: NDArray[dtype], b: PythonObject) raises -> Float64:
    return _norm(b - a.dot(_vec_to_numpy(x)))


def _assert_vec[
    dtype: DType
](
    actual: NDArray[dtype],
    expected: PythonObject,
    atol: Float64 = 1e-12,
    msg: String = "",
) raises:
    assert_equal(actual.ndim, 1, msg=msg + " ndim")
    assert_equal(actual.shape[0], Int(py=expected.shape[0]), msg=msg + " len")
    for i in range(actual.shape[0]):
        assert_almost_equal(
            Float64(actual.item(i)),
            Float64(py=expected[i]),
            atol=atol,
            msg=msg + " [" + String(i) + "]",
        )


def _assert_dense[
    dtype: DType
](
    actual: NDArray[dtype],
    expected: PythonObject,
    atol: Float64 = 1e-12,
    msg: String = "",
) raises:
    assert_equal(actual.ndim, 2, msg=msg + " ndim")
    assert_equal(actual.shape[0], Int(py=expected.shape[0]), msg=msg + " rows")
    assert_equal(actual.shape[1], Int(py=expected.shape[1]), msg=msg + " cols")
    for i in range(actual.shape[0]):
        for j in range(actual.shape[1]):
            assert_almost_equal(
                Float64(actual.item(i, j)),
                Float64(py=expected[i, j]),
                atol=atol,
                msg=msg + " (" + String(i) + "," + String(j) + ")",
            )


def _assert_kind(e: Error, kind: ScijoErrorKind, msg: String) raises:
    var s = String(e)
    assert_true(String(kind) in s, msg=msg + ": got '" + s + "'")


def _check_solution[
    dtype: DType
](
    res: IterativeResult[dtype],
    a: PythonObject,
    b: PythonObject,
    rtol: Float64,
    msg: String,
) raises:
    """Converged, true residual meets the target, and matches the reported
    one; `x` agrees with the dense NumPy solution."""
    var np = Python.import_module("numpy")
    assert_equal(res.info, 0, msg=msg + " info")
    assert_true(res.converged(), msg=msg + " converged")
    var r = _true_resid(a, res.x, b)
    assert_true(
        r <= rtol * _norm(b) * 1.0000001,
        msg=msg + " residual " + String(r),
    )
    assert_almost_equal(
        Float64(res.residual_norm),
        r,
        atol=1e-13 * _norm(b) + 1e-6 * r,
        msg=msg + " rn",
    )
    var cond = Float64(py=np.linalg.cond(a))
    _assert_vec(
        res.x,
        np.linalg.solve(a, b),
        atol=10.0
        * cond
        * rtol
        * Float64(py=np.abs(np.linalg.solve(a, b)).max()),
        msg=msg + " x",
    )


def _laplacian_mv(x: NDArray[f64]) raises -> NDArray[f64]:
    """Matrix-free 1-D Dirichlet Laplacian stencil `[-1, 2, -1]`."""
    var n = x.shape[0]
    var y = zeros[f64](Shape(n))
    for i in range(n):
        var v = 2.0 * x.item(i)
        if i > 0:
            v -= x.item(i - 1)
        if i < n - 1:
            v -= x.item(i + 1)
        y.itemset(i, v)
    return y^


# ===----------------------------------------------------------------------=== #
# cg
# ===----------------------------------------------------------------------=== #


def test_cg_poisson() raises:
    var sla = Python.import_module("scipy.sparse.linalg")
    var a = _lap2d(8, 8)
    var A = _csr(a)
    var b = _random_vec(64, 1)
    var res = cg(A, _vec_from_numpy[f64](b), rtol=1e-10)
    _check_solution(res, a, b, 1e-10, "cg poisson")
    # SciPy's CG uses the same stopping rule, so the iteration counts agree
    # up to rounding.
    var sref = sla.cg(a, b, rtol=1e-10)
    assert_equal(Int(py=sref[1]), 0)
    _assert_vec(res.x, sref[0], atol=1e-8, msg="cg vs scipy")
    # SciPy's iteration count: the smallest maxiter that converges.
    var it_ref = 0
    for m in range(1, 65):
        if Int(py=sla.cg(a, b, rtol=1e-10, maxiter=m)[1]) == 0:
            it_ref = m
            break
    assert_true(
        abs(res.iterations - it_ref) <= 2,
        msg="cg iterations " + String(res.iterations) + " vs " + String(it_ref),
    )
    assert_true(res.iterations <= 64)
    assert_true(String(res).startswith("IterativeResult(info=0"))


def test_cg_jacobi_and_function_operator() raises:
    var np = Python.import_module("numpy")
    # SPD with a strongly varying diagonal, where Jacobi helps.
    var a = _lap1d(40) + np.diag(np.linspace(0.1, 50.0, 40))
    var A = _csr(a)
    var b = _random_vec(40, 2)
    var plain = cg(A, _vec_from_numpy[f64](b), rtol=1e-10)
    var pre = cg(A, _vec_from_numpy[f64](b), _jacobi[f64](a), rtol=1e-10)
    _check_solution(plain, a, b, 1e-10, "cg plain")
    _check_solution(pre, a, b, 1e-10, "cg jacobi")
    assert_true(pre.iterations < plain.iterations, msg="Jacobi speeds up cg")

    var L = FunctionLinearOperator[f64, _laplacian_mv, _laplacian_mv](30, 30)
    var b2 = _random_vec(30, 3)
    var res = cg(L, _vec_from_numpy[f64](b2), rtol=1e-10)
    _check_solution(res, _lap1d(30), b2, 1e-10, "cg function op")


def test_cg_edge_cases() raises:
    var np = Python.import_module("numpy")
    var a = _lap1d(20)
    var A = _csr(a)
    var b = _random_vec(20, 4)
    # Zero right-hand side: x = 0 exactly, no iterations.
    var z = cg(A, zeros[f64](Shape(20)))
    assert_equal(z.info, 0)
    assert_equal(z.iterations, 0)
    assert_equal(Float64(z.residual_norm), 0.0)
    _assert_vec(z.x, np.zeros(20), msg="cg zero rhs")
    # x0 = exact solution: converged at iteration 0.
    var xs = np.linalg.solve(a, b)
    var r0 = cg(A, _vec_from_numpy[f64](b), x0=_vec_from_numpy[f64](xs))
    assert_equal(r0.info, 0)
    assert_equal(r0.iterations, 0)
    # A nonzero x0 still converges to the same solution.
    var r1 = cg(
        A,
        _vec_from_numpy[f64](b),
        x0=_vec_from_numpy[f64](_random_vec(20, 5)),
        rtol=1e-10,
    )
    _check_solution(r1, a, b, 1e-10, "cg x0")
    # Indefinite A: breakdown.
    var ind = np.diag(np.array([1.0, -1.0, 2.0, -3.0]))
    var bad = cg(_csr(ind), _vec_from_numpy[f64](np.ones(4)))
    assert_true(bad.info < 0, msg="cg indefinite info " + String(bad.info))
    assert_false(bad.converged())
    # Iteration limit.
    var lim = cg(A, _vec_from_numpy[f64](b), rtol=1e-12, maxiter=3)
    assert_equal(lim.info, 3)
    assert_equal(lim.iterations, 3)
    # atol dominates when larger than rtol * ||b||.
    var loose = cg(A, _vec_from_numpy[f64](b), rtol=0.0, atol=1e-3)
    assert_equal(loose.info, 0)
    assert_true(Float64(loose.residual_norm) <= 1e-3)


# ===----------------------------------------------------------------------=== #
# minres
# ===----------------------------------------------------------------------=== #


def test_minres_indefinite_shift_precond() raises:
    var np = Python.import_module("numpy")
    var sla = Python.import_module("scipy.sparse.linalg")
    var n = 40
    var L = _lap1d(n)
    # Indefinite: the Laplacian's spectrum (0, 4) shifted by -1.5.
    var a = L - 1.5 * np.eye(n)
    var b = _random_vec(n, 6)
    var res = minres(_csr(a), _vec_from_numpy[f64](b), rtol=1e-10)
    _check_solution(res, a, b, 1e-10, "minres indefinite")
    var sref = sla.minres(a, b, rtol=1e-12)
    _assert_vec(res.x, sref[0], atol=1e-6, msg="minres vs scipy")

    # The same system through `shift`: (L - 1.5 I) x = b.
    var sh = minres(_csr(L), _vec_from_numpy[f64](b), rtol=1e-10, shift=1.5)
    _check_solution(sh, a, b, 1e-10, "minres shift")
    _assert_vec(sh.x, _vec_to_numpy(res.x), atol=1e-6, msg="shift == explicit")

    # SPD preconditioner on a badly scaled symmetric indefinite matrix.
    var d = np.diag(np.linspace(1.0, 100.0, n))
    var a2 = d.dot(a).dot(d)
    var pre = minres(
        _csr(a2), _vec_from_numpy[f64](b), _jacobi[f64](a2), rtol=1e-10
    )
    _check_solution(pre, a2, b, 1e-10, "minres precond")

    var lim = minres(_csr(a), _vec_from_numpy[f64](b), rtol=1e-14, maxiter=2)
    assert_equal(lim.info, 2)


# ===----------------------------------------------------------------------=== #
# bicgstab
# ===----------------------------------------------------------------------=== #


def test_bicgstab_convection_diffusion() raises:
    var sla = Python.import_module("scipy.sparse.linalg")
    var a = _convdiff(60, 0.4)
    var b = _random_vec(60, 7)
    var res = bicgstab(_csr(a), _vec_from_numpy[f64](b), rtol=1e-10)
    _check_solution(res, a, b, 1e-10, "bicgstab")
    var pre = bicgstab(
        _csr(a), _vec_from_numpy[f64](b), _jacobi[f64](a), rtol=1e-10
    )
    _check_solution(pre, a, b, 1e-10, "bicgstab jacobi")
    var sref = sla.bicgstab(a, b, rtol=1e-10)
    assert_equal(Int(py=sref[1]), 0)
    _assert_vec(res.x, sref[0], atol=1e-7, msg="bicgstab vs scipy")
    var z = bicgstab(_csr(a), zeros[f64](Shape(60)))
    assert_equal(z.iterations, 0)
    var lim = bicgstab(_csr(a), _vec_from_numpy[f64](b), rtol=1e-14, maxiter=2)
    assert_equal(lim.info, 2)


# ===----------------------------------------------------------------------=== #
# gmres
# ===----------------------------------------------------------------------=== #


def test_gmres_restart_precond_composites() raises:
    var np = Python.import_module("numpy")
    var sla = Python.import_module("scipy.sparse.linalg")
    var a = _convdiff(50, 0.7)
    var A = _csr(a)
    var b = _random_vec(50, 8)
    var r20 = gmres(A, _vec_from_numpy[f64](b), rtol=1e-10, restart=20)
    _check_solution(r20, a, b, 1e-10, "gmres(20)")
    var r5 = gmres(A, _vec_from_numpy[f64](b), rtol=1e-10, restart=5)
    _check_solution(r5, a, b, 1e-10, "gmres(5)")
    var sref = sla.gmres(a, b, rtol=1e-10, restart=20)
    assert_equal(Int(py=sref[1]), 0)
    _assert_vec(r20.x, sref[0], atol=1e-7, msg="gmres vs scipy")
    # Full GMRES (restart >= n) terminates in at most n steps.
    var full = gmres(A, _vec_from_numpy[f64](b), rtol=1e-12, restart=200)
    assert_equal(full.info, 0)
    assert_true(full.iterations <= 50)

    var pre = gmres(
        A, _vec_from_numpy[f64](b), _jacobi[f64](a), rtol=1e-10, restart=5
    )
    _check_solution(pre, a, b, 1e-10, "gmres jacobi")

    # Lazy composites: (A + 2 I) and 0.5 * A.
    var S = sum_operator(
        A, scaled_operator(2.0, IdentityLinearOperator[f64](50))
    )
    var rs = gmres(S, _vec_from_numpy[f64](b), rtol=1e-10)
    _check_solution(rs, a + 2.0 * np.eye(50), b, 1e-10, "gmres sum op")
    var H = scaled_operator(0.5, A)
    var rh = gmres(H, _vec_from_numpy[f64](b), rtol=1e-10)
    _check_solution(rh, 0.5 * a, b, 1e-10, "gmres scaled op")

    # maxiter counts restart cycles; iterations counts inner steps.
    var lim = gmres(
        A, _vec_from_numpy[f64](b), rtol=1e-14, restart=3, maxiter=2
    )
    assert_equal(lim.info, 2)
    assert_equal(lim.iterations, 6)


# ===----------------------------------------------------------------------=== #
# lsqr
# ===----------------------------------------------------------------------=== #


def _check_lsqr(
    res: LSQRResult[f64],
    a: PythonObject,
    b: PythonObject,
    damp: Float64,
    msg: String,
) raises:
    var np = Python.import_module("numpy")
    var sla = Python.import_module("scipy.sparse.linalg")
    var n = Int(py=a.shape[1])
    # Reference: least squares on the augmented system [A; damp I].
    var aug = np.vstack(Python.list(a, damp * np.eye(n)))
    var baug = np.concatenate(Python.list(b, np.zeros(n)))
    var xref = np.linalg.lstsq(aug, baug, rcond=Python.none())[0]
    assert_true(res.converged(), msg=msg + " istop " + String(res.istop))
    _assert_vec(res.x, xref, atol=1e-7, msg=msg + " x")
    var r1 = _norm(b - a.dot(_vec_to_numpy(res.x)))
    var xn = _norm(_vec_to_numpy(res.x))
    assert_almost_equal(Float64(res.r1norm), r1, atol=1e-10, msg=msg + " r1")
    assert_almost_equal(
        Float64(res.r2norm),
        sqrt(r1 * r1 + damp * damp * xn * xn),
        atol=1e-10,
        msg=msg + " r2",
    )
    assert_almost_equal(Float64(res.xnorm), xn, atol=1e-10, msg=msg + " xn")
    # SciPy's LSQR with the same tolerances agrees on x and the norms.
    var sref = sla.lsqr(a, b, damp=damp, atol=1e-12, btol=1e-12)
    _assert_vec(res.x, sref[0], atol=1e-7, msg=msg + " vs scipy x")
    assert_almost_equal(
        Float64(res.r1norm), Float64(py=sref[3]), atol=1e-7, msg=msg + " sp r1"
    )
    assert_almost_equal(
        Float64(res.r2norm), Float64(py=sref[4]), atol=1e-7, msg=msg + " sp r2"
    )


def test_lsqr_shapes_and_damping() raises:
    var np = Python.import_module("numpy")
    var over = _random_dense(40, 20, 0.3, 9) + np.eye(40, 20)
    var b40 = _random_vec(40, 10)
    var r = lsqr(_csr(over), _vec_from_numpy[f64](b40), atol=1e-12, btol=1e-12)
    _check_lsqr(r, over, b40, 0.0, "lsqr over")
    # Least-squares (inconsistent) problem: stops on the A^T r test.
    assert_true(r.istop == 2 or r.istop == 5, msg="istop " + String(r.istop))

    var under = _random_dense(20, 40, 0.3, 11) + np.eye(20, 40)
    var b20 = _random_vec(20, 12)
    var u = lsqr(_csr(under), _vec_from_numpy[f64](b20), atol=1e-12, btol=1e-12)
    # Minimum-norm solution of the consistent system.
    _check_lsqr(u, under, b20, 0.0, "lsqr under")

    var sq = _convdiff(30, 0.2)
    var b30 = _random_vec(30, 13)
    var s = lsqr(_csr(sq), _vec_from_numpy[f64](b30), atol=1e-12, btol=1e-12)
    _check_lsqr(s, sq, b30, 0.0, "lsqr square")

    var d = lsqr(
        _csr(over),
        _vec_from_numpy[f64](b40),
        damp=0.7,
        atol=1e-12,
        btol=1e-12,
    )
    _check_lsqr(d, over, b40, 0.7, "lsqr damped")

    # x0: same solution from a different start (damp = 0).
    var x0 = lsqr(
        _csr(over),
        _vec_from_numpy[f64](b40),
        atol=1e-12,
        btol=1e-12,
        x0=_vec_from_numpy[f64](_random_vec(20, 14)),
    )
    _assert_vec(x0.x, _vec_to_numpy(r.x), atol=1e-7, msg="lsqr x0")

    # b = 0: x = 0 is exact (istop 0).
    var z = lsqr(_csr(over), zeros[f64](Shape(40)))
    assert_equal(z.istop, 0)
    assert_equal(z.itn, 0)
    # Iteration limit.
    var lim = lsqr(
        _csr(over),
        _vec_from_numpy[f64](b40),
        atol=1e-15,
        btol=1e-15,
        iter_lim=2,
    )
    assert_equal(lim.istop, 7)
    assert_false(lim.converged())
    assert_true(String(lim).startswith("LSQRResult(istop=7"))


# ===----------------------------------------------------------------------=== #
# splu / spsolve
# ===----------------------------------------------------------------------=== #


def _pivot_matrix() raises -> PythonObject:
    """Nonsingular 30 x 30 matrix with many zero diagonal entries."""
    var np = Python.import_module("numpy")
    var n = 30
    var a = _random_dense(n, n, 0.08, 15) + np.fliplr(np.eye(n)) * 2.0
    var idx = np.arange(0, n, 3)
    a[idx, idx] = 0.0
    return a


def test_splu_factors_and_permutations() raises:
    var np = Python.import_module("numpy")
    var a = _pivot_matrix()
    var n = 30
    assert_true(Float64(py=np.abs(np.linalg.det(a))) > 1e-8)
    var A = CSCArray[f64].from_dense(_from_numpy[f64](a))
    var lu = splu(A)
    assert_equal(lu.shape()[0], n)
    assert_equal(lu.nnz(), lu.L.nnz() + lu.U.nnz())
    assert_true(lu.L.has_sorted_indices())
    assert_true(lu.U.has_sorted_indices())
    var L = _to_numpy(lu.L.to_dense())
    var U = _to_numpy(lu.U.to_dense())
    _assert_dense(lu.L.to_dense(), np.tril(L), msg="L lower")
    _assert_vec(lu.L.diagonal(), np.ones(n), msg="L unit diagonal")
    _assert_dense(lu.U.to_dense(), np.triu(U), msg="U upper")
    # Permutations are bijections, and P_r A P_c == L U with SciPy's
    # convention P_r[perm_r[i], i] = 1, P_c[i, perm_c[i]] = 1.
    var pr = Python.list()
    var pc = Python.list()
    for i in range(n):
        pr.append(lu.perm_r[i])
        pc.append(lu.perm_c[i])
    var prn = np.array(pr)
    var pcn = np.array(pc)
    _assert_vec(
        _vec_from_numpy[f64](np.sort(prn).astype(np.float64)),
        np.arange(n).astype(np.float64),
        msg="perm_r bijection",
    )
    var Pr = np.zeros(Python.tuple(n, n))
    Pr[prn, np.arange(n)] = 1.0
    var Pc = np.zeros(Python.tuple(n, n))
    Pc[np.arange(n), pcn] = 1.0
    _assert_dense(
        _from_numpy[f64](Pr.dot(a).dot(Pc)), L.dot(U), atol=1e-12, msg="PAQ=LU"
    )
    # Partial pivoting (thresh = 1): |L| <= 1.
    assert_true(Float64(py=np.abs(L).max()) <= 1.0 + 1e-15)
    assert_true(String(lu).startswith("SparseLU(shape=(30, 30)"))

    # thresh = 0 keeps every nonzero diagonal pivot: a diagonally dominant
    # nonsymmetric matrix needs no row exchanges.
    var dd = _convdiff(20, 0.9)
    var lu0 = splu(
        CSCArray[f64].from_dense(_from_numpy[f64](dd)), diag_pivot_thresh=0.0
    )
    for i in range(20):
        assert_equal(lu0.perm_r[i], i)


def test_splu_solve_and_spsolve() raises:
    var np = Python.import_module("numpy")
    var a = _pivot_matrix()
    var A = CSCArray[f64].from_dense(_from_numpy[f64](a))
    var lu = splu(A)
    var b = _random_vec(30, 16)
    var B = _random_dense(30, 3, 1.0, 17)
    _assert_vec(
        lu.solve(_vec_from_numpy[f64](b)),
        np.linalg.solve(a, b),
        atol=1e-10,
        msg="solve N 1-D",
    )
    _assert_vec(
        lu.solve(_vec_from_numpy[f64](b), trans="T"),
        np.linalg.solve(a.T, b),
        atol=1e-10,
        msg="solve T 1-D",
    )
    _assert_dense(
        lu.solve(_from_numpy[f64](B)),
        np.linalg.solve(a, B),
        atol=1e-10,
        msg="solve N 2-D",
    )
    _assert_dense(
        lu.solve(_from_numpy[f64](B), trans="T"),
        np.linalg.solve(a.T, B),
        atol=1e-10,
        msg="solve T 2-D",
    )
    var sla = Python.import_module("scipy.sparse.linalg")
    var sp = Python.import_module("scipy.sparse")
    var sref = sla.spsolve(sp.csc_array(a), b)
    _assert_vec(
        spsolve(A, _vec_from_numpy[f64](b)), sref, atol=1e-10, msg="csc"
    )
    _assert_vec(
        spsolve(A.to_csr(), _vec_from_numpy[f64](b)),
        sref,
        atol=1e-10,
        msg="csr",
    )
    _assert_dense(
        spsolve(A.to_csr(), _from_numpy[f64](B)),
        np.linalg.solve(a, B),
        atol=1e-10,
        msg="spsolve 2-D",
    )
    # splu on CSR directly.
    _assert_vec(
        splu(A.to_csr()).solve(_vec_from_numpy[f64](b)),
        sref,
        atol=1e-10,
        msg="splu csr",
    )


def test_splu_singular() raises:
    var np = Python.import_module("numpy")
    var seen = 0
    # Structurally singular: an empty column.
    var a = _lap1d(6)
    a[Python.import_module("builtins").slice(0, 6), 3] = 0.0
    try:
        _ = splu(CSCArray[f64].from_dense(_from_numpy[f64](a)))
    except e:
        _assert_kind(e, ScijoErrorKind.singular, "empty column")
        seen += 1
    # Numerically singular: dependent rows.
    var d = np.array(
        Python.list(
            Python.list(1.0, 2.0, 0.0),
            Python.list(2.0, 4.0, 0.0),
            Python.list(0.0, 1.0, 3.0),
        )
    )
    try:
        _ = splu(CSCArray[f64].from_dense(_from_numpy[f64](d)))
    except e:
        _assert_kind(e, ScijoErrorKind.singular, "dependent rows")
        seen += 1
    assert_equal(seen, 2)


# ===----------------------------------------------------------------------=== #
# eigsh
# ===----------------------------------------------------------------------=== #


def _expected_eigs(
    a: PythonObject, k: Int, which: String
) raises -> PythonObject:
    """Select SciPy dense eigenvalues as ARPACK's `which`, ascending."""
    var np = Python.import_module("numpy")
    var sl = Python.import_module("scipy.linalg")
    var w = sl.eigh(a, eigvals_only=True)
    var n = Int(py=w.shape[0])
    var idx = Python.list()
    if which == "LA":
        for i in range(n - k, n):
            idx.append(i)
    elif which == "SA":
        for i in range(k):
            idx.append(i)
    elif which == "BE":
        for i in range(k // 2):
            idx.append(i)
        for i in range(n - (k - k // 2), n):
            idx.append(i)
    else:
        var order = np.argsort(np.abs(w))
        for t in range(k):
            var pos = t if which == "SM" else n - 1 - t
            idx.append(order[pos])
    return np.sort(w[np.array(idx)])


def _check_eigsh[
    dtype: DType
](
    a: PythonObject,
    res: Tuple[NDArray[dtype], NDArray[dtype]],
    k: Int,
    which: String,
    atol: Float64,
    msg: String,
) raises:
    var np = Python.import_module("numpy")
    var w = _vec_to_numpy(res[0])
    var V = _to_numpy(res[1])
    assert_equal(Int(py=V.shape[1]), k, msg=msg + " k")
    _assert_vec(res[0], _expected_eigs(a, k, which), atol=atol, msg=msg + " w")
    var R = a.dot(V) - V * w
    var scale = max(Float64(py=np.abs(w).max()), 1.0)
    assert_true(
        Float64(py=np.linalg.norm(R, axis=0).max()) <= 100.0 * atol * scale,
        msg=msg + " residual",
    )
    assert_true(
        Float64(py=np.linalg.norm(V.T.dot(V) - np.eye(k))) <= 10.0 * atol,
        msg=msg + " orthonormality",
    )
    for i in range(k - 1):
        assert_true(
            Float64(py=w[i]) <= Float64(py=w[i + 1]), msg=msg + " ascending"
        )


def test_eigsh_modes_laplacians() raises:
    var sla = Python.import_module("scipy.sparse.linalg")
    var a1 = _lap1d(30)
    var A1 = _csr(a1)
    var modes: List[String] = ["LM", "SM", "LA", "SA", "BE"]
    for w in modes:
        _check_eigsh(a1, eigsh(A1, k=3, which=w), 3, w, 1e-9, "lap1d " + w)
        # Small ncv forces thick restarts.
        _check_eigsh(
            a1, eigsh(A1, k=3, which=w, ncv=8), 3, w, 1e-9, "lap1d ncv8 " + w
        )
    # ARPACK's BE convention (one extra from the high end for odd k).
    _assert_vec(
        eigsh(A1, k=3, which="BE")[0],
        sla.eigsh(a1, k=3, which="BE")[0],
        atol=1e-9,
        msg="BE vs ARPACK",
    )
    # Anisotropic 2-D Laplacian (simple spectrum), n = 48.
    var a2 = _lap2d(6, 8, 1.3)
    var A2 = _csr(a2)
    for w in modes:
        _check_eigsh(a2, eigsh(A2, k=4, which=w), 4, w, 1e-9, "lap2d " + w)


def test_eigsh_random_and_function_operator() raises:
    var np = Python.import_module("numpy")
    var r = _random_dense(50, 50, 0.1, 18)
    var a = r + r.T
    var A = _csr(a)
    var modes: List[String] = ["LM", "SM", "LA", "SA", "BE"]
    for w in modes:
        _check_eigsh(a, eigsh(A, k=5, which=w), 5, w, 1e-9, "random " + w)
    # Start vector and tolerance are honoured.
    var v0 = _vec_from_numpy[f64](np.ones(50))
    _check_eigsh(
        a, eigsh(A, k=2, which="LA", v0=v0^, tol=1e-12), 2, "LA", 1e-9, "v0"
    )
    var L = FunctionLinearOperator[f64, _laplacian_mv, _laplacian_mv](40, 40)
    _check_eigsh(_lap1d(40), eigsh(L, k=3, which="SA"), 3, "SA", 1e-9, "fn op")


# ===----------------------------------------------------------------------=== #
# svds
# ===----------------------------------------------------------------------=== #


def _check_svds[
    dtype: DType
](
    a: PythonObject,
    res: Tuple[NDArray[dtype], NDArray[dtype], NDArray[dtype]],
    k: Int,
    which: String,
    atol: Float64,
    msg: String,
) raises:
    var np = Python.import_module("numpy")
    var sall = np.linalg.svd(a, compute_uv=False)
    var r = Int(py=sall.shape[0])
    var want = Python.list()
    for t in range(k):
        want.append(sall[t] if which == "LM" else sall[r - 1 - t])
    var U = _to_numpy(res[0])
    var s = _vec_to_numpy(res[1])
    var Vt = _to_numpy(res[2])
    assert_equal(Int(py=U.shape[0]), Int(py=a.shape[0]), msg=msg + " U rows")
    assert_equal(Int(py=Vt.shape[1]), Int(py=a.shape[1]), msg=msg + " Vt cols")
    _assert_vec(res[1], np.sort(np.array(want)), atol=atol, msg=msg + " s")
    var scale = max(Float64(py=s.max()), 1.0)
    var r1 = a.dot(Vt.T) - U * s
    var r2 = a.T.dot(U) - Vt.T * s
    assert_true(
        Float64(py=np.linalg.norm(r1)) <= 100.0 * atol * scale,
        msg=msg + " A v = s u",
    )
    assert_true(
        Float64(py=np.linalg.norm(r2)) <= 100.0 * atol * scale,
        msg=msg + " A^T u = s v",
    )
    assert_true(
        Float64(py=np.linalg.norm(U.T.dot(U) - np.eye(k))) <= 10.0 * atol,
        msg=msg + " U orthonormal",
    )
    assert_true(
        Float64(py=np.linalg.norm(Vt.dot(Vt.T) - np.eye(k))) <= 10.0 * atol,
        msg=msg + " V orthonormal",
    )


def test_svds_tall_wide() raises:
    var sla = Python.import_module("scipy.sparse.linalg")
    var tall = _random_dense(40, 20, 0.5, 19)
    var wide = _random_dense(20, 40, 0.5, 20)
    var modes: List[String] = ["LM", "SM"]
    for w in modes:
        _check_svds(
            tall, svds(_csr(tall), k=3, which=w), 3, w, 1e-9, "40x20 " + w
        )
        _check_svds(
            wide, svds(_csr(wide), k=3, which=w), 3, w, 1e-9, "20x40 " + w
        )
        _check_svds(
            tall,
            svds(_csr(tall), k=3, which=w, ncv=8),
            3,
            w,
            1e-9,
            "40x20 ncv8 " + w,
        )
        _check_svds(
            wide,
            svds(_csr(wide), k=3, which=w, ncv=8),
            3,
            w,
            1e-9,
            "20x40 ncv8 " + w,
        )
    # Same ascending order as SciPy's svds.
    _assert_vec(
        svds(_csr(tall), k=4)[1],
        sla.svds(tall, k=4)[1],
        atol=1e-9,
        msg="svds vs scipy",
    )


# ===----------------------------------------------------------------------=== #
# float32
# ===----------------------------------------------------------------------=== #


def test_float32_smoke() raises:
    var np = Python.import_module("numpy")
    var a = _lap1d(30)
    var A = _csr[f32](a)
    var b = _random_vec(30, 21)
    var bf = _vec_from_numpy[f32](b)
    var c = cg(A, bf, rtol=1e-5)
    assert_equal(c.info, 0)
    assert_true(_true_resid(a, c.x, b) <= 2e-5 * _norm(b))
    var g = gmres(A, bf, rtol=1e-5, restart=10)
    assert_equal(g.info, 0)
    assert_true(_true_resid(a, g.x, b) <= 2e-5 * _norm(b))
    var xs = spsolve(CSCArray[f32].from_dense(_from_numpy[f32](a)), bf)
    _assert_vec(xs, np.linalg.solve(a, b), atol=1e-3, msg="f32 spsolve")
    var e = eigsh(A, k=3, which="LA")
    _assert_vec(e[0], _expected_eigs(a, 3, "LA"), atol=1e-4, msg="f32 eigsh")
    var tall = _random_dense(40, 20, 0.5, 22)
    var s = svds(_csr[f32](tall), k=3)
    _assert_vec(
        s[1],
        np.sort(
            np.linalg.svd(tall, compute_uv=False)[
                Python.import_module("builtins").slice(0, 3)
            ]
        ),
        atol=1e-4,
        msg="f32 svds",
    )


# ===----------------------------------------------------------------------=== #
# Errors
# ===----------------------------------------------------------------------=== #


def test_iterative_errors() raises:
    var A = _csr(_lap1d(5))
    var R = _csr(_random_dense(5, 4, 1.0, 23))
    var b = _vec_from_numpy[f64](_random_vec(5, 24))
    var seen = 0
    try:
        _ = cg(R, b)
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "cg non-square")
        seen += 1
    try:
        _ = gmres(A, zeros[f64](Shape(4)))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "gmres b length")
        seen += 1
    try:
        _ = bicgstab(A, zeros[f64](Shape(5, 1)))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "bicgstab b 2-D")
        seen += 1
    try:
        var bn = b.copy()
        bn.itemset(2, nan[f64]())
        _ = cg(A, bn)
    except e:
        _assert_kind(e, ScijoErrorKind.domain, "cg NaN b")
        seen += 1
    try:
        var x0 = zeros[f64](Shape(5))
        x0.itemset(0, nan[f64]())
        _ = minres(A, b, x0=x0^)
    except e:
        _assert_kind(e, ScijoErrorKind.domain, "minres NaN x0")
        seen += 1
    try:
        _ = cg(A, b, rtol=-1.0)
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "cg rtol")
        seen += 1
    try:
        _ = bicgstab(A, b, atol=nan[f64]())
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "bicgstab atol")
        seen += 1
    try:
        _ = gmres(A, b, restart=0)
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "gmres restart")
        seen += 1
    try:
        _ = minres(A, b, shift=nan[f64]())
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "minres shift")
        seen += 1
    try:
        _ = cg(A, b, IdentityLinearOperator[f64](4))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "preconditioner shape")
        seen += 1
    try:
        _ = lsqr(R, zeros[f64](Shape(4)))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "lsqr b length")
        seen += 1
    try:
        _ = lsqr(R, b, damp=-1.0)
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "lsqr damp")
        seen += 1
    try:
        _ = lsqr(R, b, x0=zeros[f64](Shape(5)))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "lsqr x0 length")
        seen += 1
    assert_equal(seen, 13)


def test_direct_errors() raises:
    var np = Python.import_module("numpy")
    var seen = 0
    try:
        _ = splu(
            CSCArray[f64].from_dense(
                _from_numpy[f64](np.ones(Python.tuple(3, 4)))
            )
        )
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "splu non-square")
        seen += 1
    var A = CSCArray[f64].from_dense(_from_numpy[f64](_lap1d(4)))
    try:
        _ = splu(A, diag_pivot_thresh=1.5)
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "thresh > 1")
        seen += 1
    try:
        _ = splu(A, diag_pivot_thresh=-0.1)
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "thresh < 0")
        seen += 1
    try:
        var B = A.copy()
        B.data[0] = nan[f64]()
        _ = splu(B)
    except e:
        _assert_kind(e, ScijoErrorKind.domain, "splu NaN")
        seen += 1
    var lu = splu(A)
    try:
        _ = lu.solve(zeros[f64](Shape(4)), trans="X")
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "solve trans")
        seen += 1
    try:
        _ = lu.solve(zeros[f64](Shape(3)))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "solve b length")
        seen += 1
    try:
        _ = lu.solve(zeros[f64](Shape(3, 2)))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "solve B rows")
        seen += 1
    try:
        _ = spsolve(A.to_csr(), zeros[f64](Shape(5)))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "spsolve b length")
        seen += 1
    assert_equal(seen, 8)


def test_eigen_errors() raises:
    var A = _csr(_lap1d(10))
    var seen = 0
    try:
        _ = eigsh(_csr(_random_dense(4, 3, 1.0, 25)), k=1)
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "eigsh non-square")
        seen += 1
    try:
        _ = eigsh(A, k=0)
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "eigsh k=0")
        seen += 1
    try:
        _ = eigsh(A, k=10)
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "eigsh k=n")
        seen += 1
    try:
        _ = eigsh(A, k=2, which="XX")
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "eigsh which")
        seen += 1
    try:
        _ = eigsh(A, k=3, ncv=3)
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "eigsh ncv <= k")
        seen += 1
    try:
        _ = eigsh(A, k=3, ncv=11)
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "eigsh ncv > n")
        seen += 1
    try:
        _ = eigsh(A, k=2, tol=-1.0)
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "eigsh tol")
        seen += 1
    try:
        _ = eigsh(A, k=2, v0=zeros[f64](Shape(10)))
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "eigsh v0 = 0")
        seen += 1
    try:
        var v0 = zeros[f64](Shape(10))
        v0.itemset(1, nan[f64]())
        _ = eigsh(A, k=2, v0=v0^)
    except e:
        _assert_kind(e, ScijoErrorKind.domain, "eigsh v0 NaN")
        seen += 1
    try:
        _ = eigsh(A, k=2, v0=zeros[f64](Shape(9)))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "eigsh v0 length")
        seen += 1
    try:
        _ = eigsh(_csr(_lap1d(60)), k=3, which="SM", ncv=5, maxiter=1)
    except e:
        _assert_kind(e, ScijoErrorKind.convergence, "eigsh maxiter")
        seen += 1
    var R = _csr(_random_dense(12, 8, 0.6, 26))
    try:
        _ = svds(R, k=8)
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "svds k")
        seen += 1
    try:
        _ = svds(R, k=2, which="LA")
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "svds which")
        seen += 1
    try:
        _ = svds(R, k=2, ncv=9)
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "svds ncv")
        seen += 1
    try:
        _ = svds(R, k=2, v0=zeros[f64](Shape(12)))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "svds v0 length")
        seen += 1
    try:
        _ = svds(
            _csr(_random_dense(60, 40, 0.3, 27)),
            k=3,
            which="SM",
            ncv=5,
            maxiter=1,
        )
    except e:
        _assert_kind(e, ScijoErrorKind.convergence, "svds maxiter")
        seen += 1
    assert_equal(seen, 16)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
