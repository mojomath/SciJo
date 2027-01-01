# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import cos, exp, log, pi, sin, sqrt
from std.python import Python, PythonObject
from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_raises,
    assert_true,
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
    cosm,
    expm,
    fractional_matrix_power,
    inv,
    logm,
    sinm,
    solve_continuous_are,
    solve_continuous_lyapunov,
    solve_discrete_are,
    solve_discrete_lyapunov,
    solve_sylvester,
    sqrtm,
)


def _to_numpy[dtype: DType](A: NDArray[dtype]) raises -> PythonObject:
    var np = Python.import_module("numpy")
    var rows = A.shape[0]
    var cols = A.shape[1]
    var py_rows = Python.list()
    for i in range(rows):
        var row = Python.list()
        for j in range(cols):
            row.append(Float64(A.item(i, j)))
        py_rows.append(row)
    return np.array(py_rows, dtype=np.float64)


def _assert_matches_numpy[
    dtype: DType
](
    actual: NDArray[dtype],
    expected_np: PythonObject,
    atol: Float64 = 1e-9,
    rtol: Float64 = 1e-9,
    msg: String = "",
) raises:
    var rows = actual.shape[0]
    var cols = actual.shape[1]
    assert_equal(rows, Int(py=expected_np.shape[0]))
    assert_equal(cols, Int(py=expected_np.shape[1]))
    for i in range(rows):
        for j in range(cols):
            var exp_val = Float64(py=expected_np[i, j].real)
            var act_val = Float64(actual.item(i, j))
            assert_almost_equal(
                act_val,
                exp_val,
                atol=atol,
                rtol=rtol,
                msg=msg + " (" + String(i) + "," + String(j) + ")",
            )


def _assert_matrices_close[
    dtype: DType
](
    A: NDArray[dtype],
    B: NDArray[dtype],
    atol: Float64 = 1e-9,
    rtol: Float64 = 1e-9,
    msg: String = "",
) raises:
    assert_equal(A.shape[0], B.shape[0])
    assert_equal(A.shape[1], B.shape[1])
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            assert_almost_equal(
                Float64(A.item(i, j)),
                Float64(B.item(i, j)),
                atol=atol,
                rtol=rtol,
                msg=msg + " (" + String(i) + "," + String(j) + ")",
            )


# ===----------------------------------------------------------------------=== #
# Matrix functions: sqrtm, logm, cosm, sinm, fractional_matrix_power
# ===----------------------------------------------------------------------=== #


def test_sqrtm_spd_and_complex_spectrum() raises:
    var spla = Python.import_module("scipy.linalg")

    # SPD 3x3
    var A = nm.fromstring[f64]("[[4, 1, 0.5], [1, 5, 0.3], [0.5, 0.3, 3]]")
    var S = sqrtm(A)
    _assert_matrices_close(matmul(S, S), A, atol=1e-11, msg="S^2 == A (SPD)")
    _assert_matches_numpy(
        S, spla.sqrtm(_to_numpy(A)), atol=1e-11, msg="sqrtm SPD"
    )

    # Nonsymmetric with complex-conjugate eigenvalues (negative real part)
    var B = nm.fromstring[f64](
        "[[-0.5, -2.0, 0.4], [2.0, -0.5, -0.3], [0.0, 0.0, 4.0]]"
    )
    var SB = sqrtm(B)
    _assert_matrices_close(matmul(SB, SB), B, atol=1e-11, msg="SB^2 == B")
    _assert_matches_numpy(
        SB, spla.sqrtm(_to_numpy(B)), atol=1e-11, msg="sqrtm complex"
    )

    # Float32
    var A32 = nm.fromstring[f32]("[[4, 1], [1, 3]]")
    var S32 = sqrtm(A32)
    _assert_matrices_close(
        matmul(S32, S32), A32, atol=1e-5, rtol=1e-5, msg="sqrtm f32"
    )

    # Negative real eigenvalue must raise
    var neg = nm.fromstring[f64]("[[-2.0, 0.0], [0.0, 3.0]]")
    with assert_raises():
        _ = sqrtm(neg)


def test_logm_spd_and_complex_spectrum() raises:
    var spla = Python.import_module("scipy.linalg")

    var A = nm.fromstring[f64](
        "[[3.0, 0.5, 0.1], [0.5, 4.0, 0.2], [0.1, 0.2, 2.5]]"
    )
    var L = logm(A)
    _assert_matches_numpy(
        L, spla.logm(_to_numpy(A)), atol=1e-11, msg="logm SPD"
    )
    _assert_matrices_close(expm(L), A, atol=1e-8, msg="expm(logm(A)) == A")

    # 2x2 rotation matrix (complex conjugate eigenvalues on unit circle)
    var theta = 0.7
    var R = zeros[f64](Shape(2, 2))
    R.store(0, val=cos(theta))
    R.store(1, val=-sin(theta))
    R.store(2, val=sin(theta))
    R.store(3, val=cos(theta))
    var LR = logm(R)
    _assert_matches_numpy(
        LR, spla.logm(_to_numpy(R)), atol=1e-11, msg="logm rotation"
    )

    # Non-positive real eigenvalue must raise
    var sing = nm.fromstring[f64]("[[1.0, 0.0], [0.0, 0.0]]")
    with assert_raises():
        _ = logm(sing)


def test_cosm_and_sinm() raises:
    var spla = Python.import_module("scipy.linalg")

    var A = nm.fromstring[f64](
        "[[1.2, -0.7, 0.3], [0.5, -0.8, 1.1], [-0.4, 0.6, 0.9]]"
    )
    var C = cosm(A)
    var S = sinm(A)
    _assert_matches_numpy(C, spla.cosm(_to_numpy(A)), atol=1e-11, msg="cosm")
    _assert_matches_numpy(S, spla.sinm(_to_numpy(A)), atol=1e-11, msg="sinm")

    # Fundamental identity: cos^2(A) + sin^2(A) == I
    var id_check = matmul(C, C) + matmul(S, S)
    _assert_matrices_close(
        id_check, eye[f64](3, 3), atol=1e-11, msg="cos^2+sin^2=I"
    )

    # Larger norm requiring multiple halvings/doublings
    var B = nm.fromstring[f64]("[[4.0, -3.0], [2.0, 5.0]]")
    _assert_matches_numpy(
        cosm(B), spla.cosm(_to_numpy(B)), atol=1e-9, rtol=1e-9, msg="cosm large"
    )
    _assert_matches_numpy(
        sinm(B), spla.sinm(_to_numpy(B)), atol=1e-9, rtol=1e-9, msg="sinm large"
    )


def test_fractional_matrix_power() raises:
    var spla = Python.import_module("scipy.linalg")

    var A = nm.fromstring[f64](
        "[[4.0, 1.0, 0.2], [0.5, 3.0, 0.4], [0.1, 0.3, 2.0]]"
    )
    var A_p03 = fractional_matrix_power(A, 0.3)
    var A_p07 = fractional_matrix_power(A, 0.7)
    var A_neg = fractional_matrix_power(A, -0.5)

    _assert_matches_numpy(
        A_p03,
        spla.fractional_matrix_power(_to_numpy(A), 0.3),
        atol=1e-8,
        msg="A^0.3",
    )
    _assert_matches_numpy(
        A_neg,
        spla.fractional_matrix_power(_to_numpy(A), -0.5),
        atol=1e-8,
        msg="A^-0.5",
    )
    _assert_matrices_close(
        matmul(A_p03, A_p07), A, atol=1e-8, msg="A^0.3 @ A^0.7 == A"
    )
    _assert_matrices_close(
        fractional_matrix_power(A, 0.0),
        eye[f64](3, 3),
        atol=1e-14,
        msg="A^0 == I",
    )
    _assert_matrices_close(
        fractional_matrix_power(A, 1.0), A, atol=1e-14, msg="A^1 == A"
    )


# ===----------------------------------------------------------------------=== #
# Control equations: Sylvester, Lyapunov (cont/disc), ARE (cont/disc)
# ===----------------------------------------------------------------------=== #


def test_solve_sylvester() raises:
    var spla = Python.import_module("scipy.linalg")

    # Rectangular Q (3x2) with complex-conjugate eigenvalues in A and B
    var A = nm.fromstring[f64](
        "[[-1.0, -2.0, 0.5], [2.0, -1.0, 0.3], [0.0, 0.2, -3.0]]"
    )
    var B = nm.fromstring[f64]("[[-2.0, -1.5], [1.5, -2.0]]")
    var Q = nm.fromstring[f64]("[[1.0, 2.0], [-1.0, 0.5], [3.0, -2.0]]")

    var X = solve_sylvester(A, B, Q)
    var res = matmul(A, X) + matmul(X, B)
    _assert_matrices_close(res, Q, atol=1e-11, msg="AX + XB == Q")
    _assert_matches_numpy(
        X,
        spla.solve_sylvester(_to_numpy(A), _to_numpy(B), _to_numpy(Q)),
        atol=1e-11,
        msg="solve_sylvester",
    )

    # Singular Sylvester (A and -B share eigenvalue) must raise
    var A_s = nm.fromstring[f64]("[[1.0, 0.0], [0.0, 2.0]]")
    var B_s = nm.fromstring[f64]("[[-1.0, 0.0], [0.0, 3.0]]")
    var Q_s = eye[f64](2, 2)
    with assert_raises():
        _ = solve_sylvester(A_s, B_s, Q_s)


def test_solve_continuous_lyapunov() raises:
    var spla = Python.import_module("scipy.linalg")

    # Stable A with complex conjugate pair and non-symmetric Q
    var A = nm.fromstring[f64](
        "[[-2.0, -3.0, 0.5], [3.0, -2.0, -0.2], [0.1, 0.4, -4.0]]"
    )
    var Q = nm.fromstring[f64](
        "[[1.0, 0.5, -0.3], [0.2, 2.0, 0.4], [-0.1, 0.6, 1.5]]"
    )
    var X = solve_continuous_lyapunov(A, Q)
    var res = matmul(A, X) + matmul(X, transpose(A))
    _assert_matrices_close(res, Q, atol=1e-11, msg="AX + XA^T == Q")
    _assert_matches_numpy(
        X,
        spla.solve_continuous_lyapunov(_to_numpy(A), _to_numpy(Q)),
        atol=1e-11,
        msg="solve_continuous_lyapunov",
    )


def test_solve_discrete_lyapunov() raises:
    var spla = Python.import_module("scipy.linalg")

    # Schur-stable A with complex conjugate eigenvalues (|lambda| < 1)
    var A = nm.fromstring[f64](
        "[[0.4, -0.5, 0.1], [0.5, 0.4, -0.2], [0.0, 0.1, 0.3]]"
    )
    var Q = nm.fromstring[f64](
        "[[2.0, 0.3, -0.1], [0.3, 1.5, 0.2], [-0.1, 0.2, 1.0]]"
    )
    var X = solve_discrete_lyapunov(A, Q)
    var res = X - matmul(matmul(A, X), transpose(A))
    _assert_matrices_close(res, Q, atol=1e-11, msg="X - A X A^T == Q")
    _assert_matches_numpy(
        X,
        spla.solve_discrete_lyapunov(_to_numpy(A), _to_numpy(Q)),
        atol=1e-11,
        msg="solve_discrete_lyapunov",
    )

    # Singular (eigenvalue 1) must raise
    var A_bad = eye[f64](2, 2)
    with assert_raises():
        _ = solve_discrete_lyapunov(A_bad, eye[f64](2, 2))


def test_solve_continuous_are() raises:
    var spla = Python.import_module("scipy.linalg")

    # 3-state, 2-input LQR problem (unstable open-loop A with complex pair)
    var A = nm.fromstring[f64](
        "[[0.5, -1.5, 0.2], [1.5, 0.5, -0.3], [0.1, 0.2, -0.8]]"
    )
    var B = nm.fromstring[f64]("[[1.0, 0.0], [0.0, 1.0], [0.5, -0.5]]")
    var Q = nm.fromstring[f64](
        "[[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 1.0]]"
    )
    var R = nm.fromstring[f64]("[[1.0, 0.2], [0.2, 2.0]]")

    var X = solve_continuous_are(A, B, Q, R)
    _assert_matches_numpy(
        X,
        spla.solve_continuous_are(
            _to_numpy(A), _to_numpy(B), _to_numpy(Q), _to_numpy(R)
        ),
        atol=1e-10,
        rtol=1e-10,
        msg="solve_continuous_are",
    )

    # Residual: A^T X + X A - X B R^{-1} B^T X + Q == 0
    var R_inv = inv(R)
    var resid = (
        matmul(transpose(A), X)
        + matmul(X, A)
        - matmul(matmul(matmul(matmul(X, B), R_inv), transpose(B)), X)
        + Q
    )
    _assert_matrices_close(
        resid, zeros[f64](Shape(3, 3)), atol=1e-10, msg="CARE resid"
    )

    # Float32 sanity
    var A32 = nm.fromstring[f32]("[[0.0, 1.0], [-2.0, -1.0]]")
    var B32 = nm.fromstring[f32]("[[0.0], [1.0]]")
    var Q32 = eye[f32](2, 2)
    var R32 = eye[f32](1, 1)
    var X32 = solve_continuous_are(A32, B32, Q32, R32)
    _assert_matches_numpy(
        X32,
        spla.solve_continuous_are(
            _to_numpy(A32), _to_numpy(B32), _to_numpy(Q32), _to_numpy(R32)
        ),
        atol=1e-4,
        rtol=1e-4,
        msg="CARE f32",
    )


def test_solve_discrete_are() raises:
    var spla = Python.import_module("scipy.linalg")

    # Standard 2-state, 1-input unstable discrete-time system
    var A = nm.fromstring[f64]("[[1.0, 0.5], [0.0, 1.1]]")
    var B = nm.fromstring[f64]("[[0.125], [0.5]]")
    var Q = nm.fromstring[f64]("[[2.0, 0.0], [0.0, 1.0]]")
    var R = nm.fromstring[f64]("[[1.0]]")

    var X = solve_discrete_are(A, B, Q, R)
    _assert_matches_numpy(
        X,
        spla.solve_discrete_are(
            _to_numpy(A), _to_numpy(B), _to_numpy(Q), _to_numpy(R)
        ),
        atol=1e-10,
        rtol=1e-10,
        msg="solve_discrete_are",
    )

    # Residual: A^T X A - X - A^T X B (R + B^T X B)^{-1} B^T X A + Q == 0
    var BtX = matmul(transpose(B), X)
    var M = inv(R + matmul(BtX, B))
    var AtXB = matmul(matmul(transpose(A), X), B)
    var resid = (
        matmul(matmul(transpose(A), X), A)
        - X
        - matmul(matmul(AtXB, M), transpose(AtXB))
        + Q
    )
    _assert_matrices_close(
        resid, zeros[f64](Shape(2, 2)), atol=1e-10, msg="DARE resid"
    )

    # Singular A (shift register / deadbeat control) — SDA handles this natively
    var A_sing = nm.fromstring[f64](
        "[[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]"
    )
    var B_sing = nm.fromstring[f64]("[[0.0], [0.0], [1.0]]")
    var Q_sing = eye[f64](3, 3)
    var R_sing = eye[f64](1, 1)
    var X_sing = solve_discrete_are(A_sing, B_sing, Q_sing, R_sing)
    _assert_matches_numpy(
        X_sing,
        spla.solve_discrete_are(
            _to_numpy(A_sing),
            _to_numpy(B_sing),
            _to_numpy(Q_sing),
            _to_numpy(R_sing),
        ),
        atol=1e-11,
        msg="DARE singular A",
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
