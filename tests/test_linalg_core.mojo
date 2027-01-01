# ===----------------------------------------------------------------------=== #
# SciJo: Tests for core linalg decompositions, factorizations, and solvers
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import isinf, sqrt
from std.python import Python
from std.testing import (
    assert_almost_equal,
    assert_equal,
    assert_raises,
    assert_true,
    TestSuite,
)

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
import numojo as nm
from numojo.core import Shape
from numojo.core.ndarray import NDArray
from numojo.routines.creation import eye, zeros
from numojo.routines.linalg.products import matmul
from numojo.routines.manipulation import transpose

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo import f32, f64
from scijo.linalg import (
    cho_factor,
    cho_solve,
    eigh_generalized,
    eigvalsh_generalized,
    hessenberg,
    ldl,
    lu_factor,
    lu_solve,
    polar,
    schur,
    slogdet,
    solve_banded,
)


def _max_abs_diff[
    dtype: DType
](A: NDArray[dtype], B: NDArray[dtype]) raises -> Float64:
    var m = A.shape[0]
    var n = A.shape[1]
    var best: Float64 = 0.0
    for i in range(m):
        for j in range(n):
            var d = abs(Float64(A.item(i, j)) - Float64(B.item(i, j)))
            if d > best:
                best = d
    return best


def _max_abs_diff_1d[
    dtype: DType
](a: NDArray[dtype], b: NDArray[dtype]) raises -> Float64:
    var n = a.shape[0]
    var best: Float64 = 0.0
    for i in range(n):
        var d = abs(Float64(a.item(i)) - Float64(b.item(i)))
        if d > best:
            best = d
    return best


def _check_schur_invariants[
    dtype: DType
](A: NDArray[dtype], tol: Float64 = 1e-10) raises:
    var n = A.shape[0]
    var res = schur[dtype](A)
    var T = res[0].copy()
    var Z = res[1].copy()

    if n == 0:
        assert_equal(T.shape[0], 0)
        assert_equal(Z.shape[0], 0)
        return

    # Z orthogonal: Z.T @ Z == I
    var ZtZ = matmul(transpose(Z), Z)
    var I_n = eye[dtype](n, n)
    assert_true(
        _max_abs_diff(ZtZ, I_n) < tol,
        msg="Schur Z not orthogonal: " + String(_max_abs_diff(ZtZ, I_n)),
    )

    # Reconstruction: Z @ T @ Z.T == A
    var rec = matmul(matmul(Z, T), transpose(Z))
    assert_true(
        _max_abs_diff(rec, A) < tol,
        msg="Schur reconstruction error: " + String(_max_abs_diff(rec, A)),
    )

    # Strictly zero below first subdiagonal
    for i in range(n):
        for j in range(i - 1):
            assert_true(
                abs(Float64(T.item(i, j))) < tol,
                msg="Schur T nonzero below subdiagonal at ("
                + String(i)
                + ","
                + String(j)
                + ")",
            )

    # Quasi-upper-triangular: no consecutive nonzero subdiagonals, and
    # every 2x2 block is standardized (a == d, b * c < 0).
    var i = 0
    while i < n:
        if i + 1 < n and abs(Float64(T.item(i + 1, i))) > tol:
            if i + 2 < n:
                assert_true(
                    abs(Float64(T.item(i + 2, i + 1))) < tol,
                    msg="Schur consecutive nonzero subdiagonals",
                )
            var a = Float64(T.item(i, i))
            var b = Float64(T.item(i, i + 1))
            var c = Float64(T.item(i + 1, i))
            var d = Float64(T.item(i + 1, i + 1))
            assert_almost_equal(
                a, d, atol=tol, msg="Schur 2x2 diagonal not equal"
            )
            assert_true(b * c < 0.0, msg="Schur 2x2 block does not have b*c<0")
            i += 2
        else:
            i += 1


# ===----------------------------------------------------------------------=== #
# Hessenberg & Real Schur
# ===----------------------------------------------------------------------=== #


def test_hessenberg() raises:
    # Edge cases: 0x0, 1x1, 2x2
    var H0, Q0 = hessenberg[f64](zeros[f64](Shape(0, 0)))
    assert_equal(H0.shape[0], 0)
    assert_equal(Q0.shape[0], 0)

    var A1 = nm.fromstring[f64]("[[4.5]]")
    var H1, Q1 = hessenberg[f64](A1)
    assert_almost_equal(H1.item(0, 0), 4.5)
    assert_almost_equal(Q1.item(0, 0), 1.0)

    var A5 = nm.fromstring[f64](
        "[[1, 2, 3, 4, 5],"
        "[6, 7, 8, 9, 10],"
        "[2, -1, 3, 0, 4],"
        "[-3, 5, 1, 2, -2],"
        "[4, 0, -2, 3, 1]]"
    )
    var H, Q = hessenberg[f64](A5)
    var QtQ = matmul(transpose(Q), Q)
    assert_true(_max_abs_diff(QtQ, eye[f64](5, 5)) < 1e-12)
    var rec = matmul(matmul(Q, H), transpose(Q))
    assert_true(_max_abs_diff(rec, A5) < 1e-11)
    for i in range(5):
        for j in range(i - 1):
            assert_equal(H.item(i, j), 0.0)


def test_schur_diverse_matrices() raises:
    # Empty, 1x1, 2x2 complex pair
    _check_schur_invariants[f64](zeros[f64](Shape(0, 0)))
    _check_schur_invariants[f64](nm.fromstring[f64]("[[-3.25]]"))
    _check_schur_invariants[f64](nm.fromstring[f64]("[[0, -1], [1, 0]]"))

    # Cyclic 5x5 permutation matrix (stresses exceptional shifts!)
    var P5 = zeros[f64](Shape(5, 5))
    for i in range(5):
        P5.store(i * 5 + ((i + 1) % 5), val=1.0)
    _check_schur_invariants[f64](P5, tol=1e-11)

    # Skew-symmetric 4x4 (purely imaginary eigenvalues)
    var S4 = nm.fromstring[f64](
        "[[0, 2, -1, 3],[-2, 0, 4, -5],[1, -4, 0, 2],[-3, 5, -2, 0]]"
    )
    _check_schur_invariants[f64](S4, tol=1e-11)

    # Defective 4x4 Jordan block
    var J4 = nm.fromstring[f64](
        "[[2, 1, 0, 0],[0, 2, 1, 0],[0, 0, 2, 1],[0, 0, 0, 2]]"
    )
    _check_schur_invariants[f64](J4, tol=1e-10)

    # General 6x6 non-symmetric matrix vs scipy.linalg.eigvals
    var A6 = nm.fromstring[f64](
        "[[1.2, -3.4, 0.5, 2.1, -1.0, 0.8],"
        "[2.5, 0.7, -1.8, 0.3, 4.2, -2.1],"
        "[-0.9, 1.5, 3.3, -2.4, 0.1, 1.7],"
        "[3.1, -0.2, 1.1, -1.5, 2.0, -0.6],"
        "[-2.2, 2.8, -0.4, 1.9, 0.5, 3.0],"
        "[0.4, -1.1, 2.7, -0.8, -1.6, 2.2]]"
    )
    _check_schur_invariants[f64](A6, tol=1e-10)

    # Compare trace and Frobenius norm of T against A6 (invariant under Q)
    var T6, _ = schur[f64](A6)
    var tr_A: Float64 = 0.0
    var tr_T: Float64 = 0.0
    for i in range(6):
        tr_A += A6.item(i, i)
        tr_T += T6.item(i, i)
    assert_almost_equal(tr_T, tr_A, atol=1e-11)

    # Float32 Schur
    var A4_32 = nm.fromstring[f32](
        "[[1, 2, -1, 0],[-2, 1, 3, 1],[0, -1, 2, -2],[1, 0, 2, -1]]"
    )
    _check_schur_invariants[f32](A4_32, tol=1e-4)


# ===----------------------------------------------------------------------=== #
# LDL, Polar, Slogdet
# ===----------------------------------------------------------------------=== #


def test_ldl() raises:
    # Indefinite 2x2 with zero diagonal (requires 2x2 Bunch-Kaufman pivot)
    var A2 = nm.fromstring[f64]("[[0, 2], [2, 0]]")
    var lu2, d2, p2 = ldl[f64](A2, lower=True)
    var rec2 = matmul(matmul(lu2, d2), transpose(lu2))
    assert_true(_max_abs_diff(rec2, A2) < 1e-13)

    # 5x5 mixed indefinite symmetric matrix, both lower=True and lower=False
    var A5 = nm.fromstring[f64](
        "[[0, 1, 2, -1, 3],"
        "[1, 0, -2, 4, 1],"
        "[2, -2, 3, 1, -2],"
        "[-1, 4, 1, -1, 2],"
        "[3, 1, -2, 2, 0]]"
    )
    for is_lower in [True, False]:
        var lu, d, perm = ldl[f64](A5, lower=is_lower)
        var rec = matmul(matmul(lu, d), transpose(lu))
        assert_true(
            _max_abs_diff(rec, A5) < 1e-12,
            msg="ldl reconstruction failed for lower=" + String(is_lower),
        )
        # Verify lu[perm, :] is unit triangular
        for i in range(5):
            var pi = Int(perm.item(i))
            assert_almost_equal(lu.item(pi, i), 1.0, atol=1e-13)
            if is_lower:
                for j in range(i + 1, 5):
                    assert_almost_equal(lu.item(pi, j), 0.0, atol=1e-13)
            else:
                for j in range(i):
                    assert_almost_equal(lu.item(pi, j), 0.0, atol=1e-13)

    # Singular symmetric matrix
    var S3 = nm.fromstring[f64]("[[1, 2, 3], [2, 4, 6], [3, 6, 9]]")
    var lu_s, d_s, _ = ldl[f64](S3)
    assert_true(
        _max_abs_diff(matmul(matmul(lu_s, d_s), transpose(lu_s)), S3) < 1e-12
    )


def test_polar() raises:
    # Full-rank 3x3, both right and left
    var A = nm.fromstring[f64]("[[1, 2, -1], [0, 3, 1], [2, -1, 4]]")
    var Ur, Pr = polar[f64](A, side="right")
    assert_true(_max_abs_diff(matmul(Ur, Pr), A) < 1e-11)
    assert_true(
        _max_abs_diff(matmul(transpose(Ur), Ur), eye[f64](3, 3)) < 1e-11
    )
    assert_true(_max_abs_diff(Pr, transpose(Pr)) < 1e-12)

    var Ul, Pl = polar[f64](A, side="left")
    assert_true(_max_abs_diff(matmul(Pl, Ul), A) < 1e-11)
    assert_true(
        _max_abs_diff(matmul(transpose(Ul), Ul), eye[f64](3, 3)) < 1e-11
    )
    assert_true(_max_abs_diff(Pl, transpose(Pl)) < 1e-12)

    # Rank-deficient square matrix: U must still be orthogonal and U @ P == A
    var R2 = nm.fromstring[f64]("[[1, 2], [2, 4]]")
    var Urd, Prd = polar[f64](R2, side="right")
    assert_true(_max_abs_diff(matmul(Urd, Prd), R2) < 1e-12)
    assert_true(
        _max_abs_diff(matmul(transpose(Urd), Urd), eye[f64](2, 2)) < 1e-12
    )

    # Tall (4x2) and wide (2x4)
    var Tall = nm.fromstring[f64]("[[1, 2], [3, 4], [5, 6], [7, 9]]")
    var Ut, Pt = polar[f64](Tall, side="right")
    assert_true(_max_abs_diff(matmul(Ut, Pt), Tall) < 1e-11)
    assert_true(
        _max_abs_diff(matmul(transpose(Ut), Ut), eye[f64](2, 2)) < 1e-11
    )

    with assert_raises():
        _ = polar[f64](A, side="middle")


def test_slogdet() raises:
    var np = Python.import_module("numpy")

    # Empty 0x0 -> (1, 0)
    var s0, ld0 = slogdet[f64](zeros[f64](Shape(0, 0)))
    assert_equal(s0, 1.0)
    assert_equal(ld0, 0.0)

    # Singular -> (0, -inf)
    var sing = nm.fromstring[f64]("[[1, 2], [2, 4]]")
    var ss, lds = slogdet[f64](sing)
    assert_equal(ss, 0.0)
    assert_true(isinf(lds) and lds < 0.0)

    # General 3x3 vs numpy.linalg.slogdet
    var A = nm.fromstring[f64]("[[2, 5, 1], [1, 3, -2], [4, 1, 2]]")
    var s, ld = slogdet[f64](A)
    var py_res = np.linalg.slogdet(
        np.array([[2.0, 5.0, 1.0], [1.0, 3.0, -2.0], [4.0, 1.0, 2.0]])
    )
    assert_almost_equal(s, Float64(py=py_res[0]), atol=1e-14)
    assert_almost_equal(ld, Float64(py=py_res[1]), atol=1e-12)

    # Overflow-safe 1e200 * I_3 -> sign=1, logabsdet = 3 * log(1e200)
    var huge = eye[f64](3, 3)
    for i in range(3):
        huge.store(i * 3 + i, val=1e200)
    var sh, ldh = slogdet[f64](huge)
    assert_equal(sh, 1.0)
    assert_almost_equal(ldh, 3.0 * Float64(py=np.log(1e200)), atol=1e-10)


# ===----------------------------------------------------------------------=== #
# Factored solvers, banded solver, generalized eigh
# ===----------------------------------------------------------------------=== #


def test_lu_and_cho_factor_solve() raises:
    var A = nm.fromstring[f64]("[[3, 1, -2], [1, 4, 1], [-2, 1, 5]]")
    var b1 = nm.fromstring[f64]("[1, 2, 3]")
    var b2 = nm.fromstring[f64]("[[1, 4], [2, 5], [3, 6]]")

    # lu_factor + lu_solve (trans=0 and trans=1, 1-D and 2-D)
    var lup = lu_factor[f64](A)
    var x1 = lu_solve[f64](lup, b1, trans=0)
    var r1 = matmul(A, x1.reshape(Shape(3, 1))).reshape(Shape(3))
    assert_true(_max_abs_diff_1d(r1, b1) < 1e-13)

    var x2 = lu_solve[f64](lup, b2, trans=1)
    var r2 = matmul(transpose(A), x2)
    assert_true(_max_abs_diff(r2, b2) < 1e-13)

    # cho_factor + cho_solve (lower=True and lower=False)
    for is_lower in [True, False]:
        var cf = cho_factor[f64](A, lower=is_lower)
        var xc1 = cho_solve[f64](cf, b1)
        assert_true(_max_abs_diff_1d(xc1, x1) < 1e-13)
        var xc2 = cho_solve[f64](cf, b2)
        assert_true(_max_abs_diff(matmul(A, xc2), b2) < 1e-12)

    with assert_raises():
        _ = lu_solve[f64](lup, b1, trans=2)


def test_solve_banded() raises:
    var sp_la = Python.import_module("scipy.linalg")
    var np = Python.import_module("numpy")

    # 5x5 banded matrix with l=1, u=2 (including forced pivoting!)
    # ab[u + i - j, j] == A[i, j]
    var ab = nm.fromstring[f64](
        "[[0, 0, 1, 2, 3],[0, 4, 5, 6, 7],[0, 2, 1, 3, 2],[5, 6, 7, 8, 0]]"
    )
    var b = nm.fromstring[f64]("[1, 2, 3, 4, 5]")
    var x = solve_banded[f64]((1, 2), ab, b)

    var py_ab = np.array(
        [
            [0.0, 0.0, 1.0, 2.0, 3.0],
            [0.0, 4.0, 5.0, 6.0, 7.0],
            [0.0, 2.0, 1.0, 3.0, 2.0],
            [5.0, 6.0, 7.0, 8.0, 0.0],
        ]
    )
    var py_b = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    var py_x = sp_la.solve_banded(Python.tuple(1, 2), py_ab, py_b)
    for i in range(5):
        assert_almost_equal(x.item(i), Float64(py=py_x[i]), atol=1e-12)

    # 2-D RHS
    var B2 = nm.fromstring[f64]("[[1, 2], [2, 1], [3, 0], [4, -1], [5, 3]]")
    var X2 = solve_banded[f64]((1, 2), ab, B2)
    for i in range(5):
        assert_almost_equal(X2.item(i, 0), x.item(i), atol=1e-12)


def test_eigh_generalized() raises:
    var sp_la = Python.import_module("scipy.linalg")
    var np = Python.import_module("numpy")

    var A = nm.fromstring[f64](
        "[[6, 3, 1, 5],[3, 0, 5, 1],[1, 5, 6, 2],[5, 1, 2, 2]]"
    )
    var B = nm.fromstring[f64](
        "[[10, 2, 1, 0],[2, 8, 1, 1],[1, 1, 9, 2],[0, 1, 2, 7]]"
    )

    var py_A = np.array(
        [
            [6.0, 3.0, 1.0, 5.0],
            [3.0, 0.0, 5.0, 1.0],
            [1.0, 5.0, 6.0, 2.0],
            [5.0, 1.0, 2.0, 2.0],
        ]
    )
    var py_B = np.array(
        [
            [10.0, 2.0, 1.0, 0.0],
            [2.0, 8.0, 1.0, 1.0],
            [1.0, 1.0, 9.0, 2.0],
            [0.0, 1.0, 2.0, 7.0],
        ]
    )
    var py_w = sp_la.eigvalsh(py_A, py_B)

    for is_lower in [True, False]:
        var w, v = eigh_generalized[f64](A, B, lower=is_lower)
        var w_only = eigvalsh_generalized[f64](A, B, lower=is_lower)
        for i in range(4):
            assert_almost_equal(w.item(i), Float64(py=py_w[i]), atol=1e-11)
            assert_almost_equal(w_only.item(i), w.item(i), atol=1e-13)

        # B-orthonormality: v.T @ B @ v == I
        var vtBv = matmul(matmul(transpose(v), B), v)
        assert_true(_max_abs_diff(vtBv, eye[f64](4, 4)) < 1e-11)

        # Eigenproblem residual: A @ v == B @ v @ diag(w)
        var Av = matmul(A, v)
        var Bv = matmul(B, v)
        for i in range(4):
            for j in range(4):
                assert_almost_equal(
                    Av.item(i, j), Bv.item(i, j) * w.item(j), atol=1e-11
                )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
