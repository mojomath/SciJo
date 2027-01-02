# ===----------------------------------------------------------------------=== #
# SciJo: Tests for scijo.sparse core formats, operations, and operators
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import inf, isinf, isnan, nan, sqrt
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
import numojo as nm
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
    add,
    adjoint_operator,
    aslinearoperator,
    block_diag,
    COOArray,
    CSCArray,
    CSRArray,
    DiagonalLinearOperator,
    diags,
    eye,
    FunctionLinearOperator,
    identity,
    IdentityLinearOperator,
    LinearOperator,
    matmat,
    matmul,
    matvec,
    MatrixLinearOperator,
    norm,
    product_operator,
    rmatmat,
    rmatvec,
    scale,
    scaled_operator,
    sub,
    sum_operator,
    SumLinearOperator,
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


def _scipy_csr[dtype: DType](A: CSRArray[dtype]) raises -> PythonObject:
    var sp = Python.import_module("scipy.sparse")
    var np = Python.import_module("numpy")
    var data = Python.list()
    var indices = Python.list()
    var indptr = Python.list()
    for p in range(A.nnz()):
        data.append(Float64(A.data[p]))
        indices.append(A.indices[p])
    for i in range(A.nrows + 1):
        indptr.append(A.indptr[i])
    return sp.csr_array(
        Python.tuple(
            np.array(data, dtype=np.float64),
            np.array(indices, dtype=np.int64),
            np.array(indptr, dtype=np.int64),
        ),
        shape=Python.tuple(A.nrows, A.ncols),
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


def _assert_canonical_csr[dtype: DType](A: CSRArray[dtype]) raises:
    assert_true(A.has_canonical_format(), msg="CSR not canonical")


def _assert_canonical_csc[dtype: DType](A: CSCArray[dtype]) raises:
    assert_true(A.has_canonical_format(), msg="CSC not canonical")


def _seq[dtype: DType](n: Int, start: Float64 = 1.0) raises -> NDArray[dtype]:
    var x = zeros[dtype](Shape(n))
    for i in range(n):
        x.itemset(i, Scalar[dtype](start + Float64(i) * 0.5 - Float64(i % 3)))
    return x^


def _assert_kind(e: Error, kind: ScijoErrorKind, msg: String) raises:
    var s = String(e)
    assert_true(String(kind) in s, msg=msg + ": got '" + s + "'")


# ===----------------------------------------------------------------------=== #
# 1. Construction & canonicalization
# ===----------------------------------------------------------------------=== #


def _messy_coo() raises -> COOArray[f64]:
    # Unsorted, with duplicates at (1, 2) x3 and (0, 0) x2, a cancelling pair
    # at (2, 1), and an explicit zero at (2, 3).
    return COOArray[f64](
        3,
        4,
        [1, 0, 2, 1, 0, 2, 1, 2, 2],
        [2, 3, 1, 2, 0, 1, 2, 3, 0],
        [1.0, 2.0, 5.0, 3.0, 4.0, -5.0, -0.5, 0.0, 7.0],
    )


def _messy_scipy() raises -> PythonObject:
    var sp = Python.import_module("scipy.sparse")
    var np = Python.import_module("numpy")
    var rows: PythonObject = [1, 0, 2, 1, 0, 2, 1, 2, 2]
    var cols: PythonObject = [2, 3, 1, 2, 0, 1, 2, 3, 0]
    var data: PythonObject = [1.0, 2.0, 5.0, 3.0, 4.0, -5.0, -0.5, 0.0, 7.0]
    return sp.coo_array(
        Python.tuple(
            np.array(data), Python.tuple(np.array(rows), np.array(cols))
        ),
        shape=Python.tuple(3, 4),
    )


def test_coo_canonicalization_matches_scipy() raises:
    var A = _messy_coo()
    var expect = _messy_scipy()
    assert_equal(A.nnz(), 9)
    _assert_dense(A.to_dense(), expect.toarray(), msg="COO to_dense")

    var csr = A.to_csr()
    var ref_csr = expect.tocsr()
    _assert_canonical_csr(csr)
    assert_equal(csr.nnz(), Int(py=ref_csr.nnz))
    for i in range(csr.nrows + 1):
        assert_equal(csr.indptr[i], Int(py=ref_csr.indptr[i]))
    for p in range(csr.nnz()):
        assert_equal(csr.indices[p], Int(py=ref_csr.indices[p]))
        assert_almost_equal(
            Float64(csr.data[p]), Float64(py=ref_csr.data[p]), atol=0
        )

    var csc = A.to_csc()
    var ref_csc = expect.tocsc()
    _assert_canonical_csc(csc)
    assert_equal(csc.nnz(), Int(py=ref_csc.nnz))
    for j in range(csc.ncols + 1):
        assert_equal(csc.indptr[j], Int(py=ref_csc.indptr[j]))
    for p in range(csc.nnz()):
        assert_equal(csc.indices[p], Int(py=ref_csc.indices[p]))
    _assert_dense(csc.to_dense(), expect.toarray(), msg="COO to_csc")

    var B = A.copy()
    B.sum_duplicates()
    expect.sum_duplicates()
    assert_equal(B.nnz(), Int(py=expect.nnz))
    for k in range(B.nnz()):
        assert_equal(B.rows[k], Int(py=expect.row[k]))
        assert_equal(B.cols[k], Int(py=expect.col[k]))
        assert_almost_equal(Float64(B.data[k]), Float64(py=expect.data[k]))

    B.eliminate_zeros()
    expect.eliminate_zeros()
    assert_equal(B.nnz(), Int(py=expect.nnz))
    _assert_dense(B.to_dense(), expect.toarray(), msg="COO eliminate_zeros")


def test_csr_sort_and_sum_duplicates() raises:
    # Row 0: cols [2, 0, 2]; row 1: empty; row 2: cols [1, 0].
    var A = CSRArray[f64](
        3, 3, [0, 3, 3, 5], [2, 0, 2, 1, 0], [1.0, 2.0, 3.0, 4.0, 5.0]
    )
    assert_false(A.has_sorted_indices())
    assert_false(A.has_canonical_format())
    var dense_before = A.to_dense()
    assert_almost_equal(A.get(0, 2), 4.0)

    var S = A.copy()
    S.sort_indices()
    assert_true(S.has_sorted_indices())
    assert_false(S.has_canonical_format())
    assert_equal(S.nnz(), 5)
    _assert_dense(S.to_dense(), _to_numpy(dense_before), msg="sort_indices")

    var D = A.copy()
    D.sum_duplicates()
    _assert_canonical_csr(D)
    assert_equal(D.nnz(), 4)
    assert_equal(D.indptr[1], 2)
    assert_almost_equal(D.get(0, 2), 4.0)
    _assert_dense(D.to_dense(), _to_numpy(dense_before), msg="sum_duplicates")

    var Z = CSRArray[f64](2, 2, [0, 2, 3], [0, 1, 1], [0.0, 1.0, 0.0])
    Z.eliminate_zeros()
    assert_equal(Z.nnz(), 1)
    assert_equal(Z.indptr[1], 1)
    assert_equal(Z.indptr[2], 1)
    assert_almost_equal(Z.get(0, 1), 1.0)


def test_csc_sort_and_sum_duplicates() raises:
    var A = CSCArray[f64](
        3, 3, [0, 3, 3, 5], [2, 0, 2, 1, 0], [1.0, 2.0, 3.0, 4.0, 5.0]
    )
    var dense_before = A.to_dense()
    assert_almost_equal(A.get(2, 0), 4.0)
    var D = A.copy()
    D.sum_duplicates()
    _assert_canonical_csc(D)
    assert_equal(D.nnz(), 4)
    _assert_dense(D.to_dense(), _to_numpy(dense_before), msg="csc sum_dup")
    var S = A.copy()
    S.sort_indices()
    assert_true(S.has_sorted_indices())
    assert_equal(S.nnz(), 5)
    _assert_dense(S.to_dense(), _to_numpy(dense_before), msg="csc sort")
    # Non-canonical conversions still produce canonical output.
    _assert_canonical_csr(A.to_csr())
    _assert_canonical_csc(A.transpose())
    _assert_dense(A.to_csr().to_dense(), _to_numpy(dense_before))


def test_from_dense_tolerance_and_nan() raises:
    var np = Python.import_module("numpy")
    var a = zeros[f64](Shape(2, 3))
    a.itemset([0, 1], 1e-9)
    a.itemset([0, 2], 2.0)
    a.itemset([1, 0], -3.0)
    a.itemset([1, 2], -1e-3)
    var A = CSRArray[f64].from_dense(a)
    assert_equal(A.nnz(), 4)
    var B = CSRArray[f64].from_dense(a, tol=1e-6)
    assert_equal(B.nnz(), 3)
    var C = CSCArray[f64].from_dense(a, tol=1e-2)
    assert_equal(C.nnz(), 2)
    var D = COOArray[f64].from_dense(a, tol=1e-2)
    assert_equal(D.nnz(), 2)
    _assert_dense(C.to_dense(), np.array([[0.0, 0.0, 2.0], [-3.0, 0.0, 0.0]]))
    # NaN is stored, as in SciPy.
    var n = zeros[f64](Shape(2, 2))
    n.itemset([1, 0], nan[f64]())
    assert_equal(CSRArray[f64].from_dense(n).nnz(), 1)


# ===----------------------------------------------------------------------=== #
# 2. Round-trip conversions
# ===----------------------------------------------------------------------=== #


def _roundtrip(a: PythonObject, label: String) raises:
    var dense = _from_numpy[f64](a)
    var coo = COOArray[f64].from_dense(dense)
    var csr = coo.to_csr()
    _assert_canonical_csr(csr)
    var csc = csr.to_csc()
    _assert_canonical_csc(csc)
    var csr2 = csc.to_csr()
    _assert_canonical_csr(csr2)
    var coo2 = csr2.to_coo()
    _assert_dense(coo2.to_dense(), a, atol=0, msg=label + " round-trip")
    _assert_dense(csc.to_coo().to_dense(), a, atol=0, msg=label + " csc->coo")
    assert_equal(csr2.nnz(), coo.nnz(), msg=label + " nnz")
    for i in range(csr.nrows + 1):
        assert_equal(csr.indptr[i], csr2.indptr[i])
    for p in range(csr.nnz()):
        assert_equal(csr.indices[p], csr2.indices[p])
    _assert_dense(
        CSCArray[f64].from_dense(dense).to_dense(), a, msg=label + " csc fd"
    )


def test_roundtrip_shapes() raises:
    var np = Python.import_module("numpy")
    _roundtrip(_random_dense(6, 6, 0.4, 1), "square")
    _roundtrip(_random_dense(9, 4, 0.3, 2), "tall")
    _roundtrip(_random_dense(3, 8, 0.5, 3), "wide")
    _roundtrip(np.zeros(Python.tuple(4, 5)), "all-zero")
    _roundtrip(np.zeros(Python.tuple(0, 0)), "0x0")
    _roundtrip(np.zeros(Python.tuple(0, 3)), "0x3")
    _roundtrip(np.zeros(Python.tuple(3, 0)), "3x0")


def test_empty_matrices() raises:
    var E = CSRArray[f64](0, 3, [0], [], [])
    assert_equal(E.nnz(), 0)
    assert_equal(E.shape()[0], 0)
    assert_equal(E.shape()[1], 3)
    assert_equal(E.matvec(zeros[f64](Shape(3))).shape[0], 0)
    assert_equal(E.rmatvec(zeros[f64](Shape(0))).shape[0], 3)
    assert_equal(E.norm("fro"), 0.0)
    assert_equal(E.norm("1"), 0.0)
    assert_equal(E.norm("inf"), 0.0)
    assert_equal(E.transpose().nrows, 3)
    assert_equal(E.diagonal().shape[0], 0)
    assert_equal(E.trace(), 0.0)
    var Z = CSCArray[f64](3, 0, [0], [], [])
    assert_equal(Z.matmul(CSCArray[f64](0, 2, [0, 0, 0], [], [])).nnz(), 0)
    assert_equal(Z.matvec(zeros[f64](Shape(0))).shape[0], 3)


# ===----------------------------------------------------------------------=== #
# 3. Transpose, diagonal, trace, get
# ===----------------------------------------------------------------------=== #


def test_transpose_diagonal_trace_get() raises:
    var sp = Python.import_module("scipy.sparse")
    var shapes: List[Tuple[Int, Int]] = [(5, 5), (6, 3), (3, 7)]
    var ks: List[Int] = [-3, -1, 0, 1, 3, 10]
    for s in range(len(shapes)):
        var m = shapes[s][0]
        var n = shapes[s][1]
        var a = _random_dense(m, n, 0.5, 10 + s)
        var expect = sp.csr_array(a)
        var dense = _from_numpy[f64](a)
        var coo = COOArray[f64].from_dense(dense)
        var csr = CSRArray[f64].from_dense(dense)
        var csc = CSCArray[f64].from_dense(dense)

        var at = expect.T.toarray()
        _assert_dense(coo.transpose().to_dense(), at, msg="coo T")
        var csr_t = csr.transpose()
        _assert_canonical_csr(csr_t)
        _assert_dense(csr_t.to_dense(), at, msg="csr T")
        var csc_t = csc.transpose()
        _assert_canonical_csc(csc_t)
        _assert_dense(csc_t.to_dense(), at, msg="csc T")

        for t in range(len(ks)):
            var k = ks[t]
            var d_ref = expect.diagonal(k)
            var label = "diag k=" + String(k)
            _assert_vec(coo.diagonal(k), d_ref, msg="coo " + label)
            _assert_vec(csr.diagonal(k), d_ref, msg="csr " + label)
            _assert_vec(csc.diagonal(k), d_ref, msg="csc " + label)

        var tr = Float64(py=expect.trace())
        assert_almost_equal(Float64(coo.trace()), tr, atol=1e-12)
        assert_almost_equal(Float64(csr.trace()), tr, atol=1e-12)
        assert_almost_equal(Float64(csc.trace()), tr, atol=1e-12)

        for i in range(m):
            for j in range(n):
                var v = Float64(py=a[i, j])
                assert_almost_equal(Float64(csr.get(i, j)), v, atol=0)
                assert_almost_equal(Float64(csc.get(i, j)), v, atol=0)


def test_diagonal_sums_duplicates() raises:
    var A = COOArray[f64](3, 3, [1, 1, 0], [1, 1, 2], [2.0, 3.0, 4.0])
    assert_almost_equal(A.diagonal().item(1), 5.0)
    assert_almost_equal(A.diagonal(2).item(0), 4.0)
    assert_almost_equal(A.trace(), 5.0)
    var C = CSRArray[f64](2, 2, [0, 2, 2], [0, 0], [1.0, 2.0])
    assert_almost_equal(C.diagonal().item(0), 3.0)
    assert_almost_equal(C.trace(), 3.0)


# ===----------------------------------------------------------------------=== #
# 4. SpMV & SpMM
# ===----------------------------------------------------------------------=== #


def test_matvec_rmatvec_matmat() raises:
    var sp = Python.import_module("scipy.sparse")
    var shapes: List[Tuple[Int, Int]] = [(7, 7), (8, 5), (4, 9)]
    for s in range(len(shapes)):
        var m = shapes[s][0]
        var n = shapes[s][1]
        var a = _random_dense(m, n, 0.4, 20 + s)
        var expect = sp.csr_array(a)
        var dense = _from_numpy[f64](a)
        var coo = COOArray[f64].from_dense(dense)
        var csr = CSRArray[f64].from_dense(dense)
        var csc = CSCArray[f64].from_dense(dense)

        var x = _seq[f64](n)
        var y = _seq[f64](m, start=-2.0)
        var ax = expect.dot(_vec_to_numpy(x))
        var aty = expect.T.dot(_vec_to_numpy(y))
        _assert_vec(coo.matvec(x), ax, msg="coo matvec")
        _assert_vec(csr.matvec(x), ax, msg="csr matvec")
        _assert_vec(csc.matvec(x), ax, msg="csc matvec")
        _assert_vec(coo.rmatvec(y), aty, msg="coo rmatvec")
        _assert_vec(csr.rmatvec(y), aty, msg="csr rmatvec")
        _assert_vec(csc.rmatvec(y), aty, msg="csc rmatvec")

        var b = _random_dense(n, 3, 0.9, 30 + s)
        var ab = expect.dot(b)
        var B = _from_numpy[f64](b)
        _assert_dense(csr.matmat(B), ab, msg="csr matmat")
        _assert_dense(csc.matmat(B), ab, msg="csc matmat")
        _assert_dense(coo.matmat(B), ab, msg="coo matmat")
        _assert_dense(matmat(csr, B), ab, msg="free matmat csr")
        _assert_dense(matmat(csc, B), ab, msg="free matmat csc")

        var c = _random_dense(m, 2, 0.9, 50 + s)
        var atc = expect.T.dot(c)
        var C = _from_numpy[f64](c)
        _assert_dense(csr.rmatmat(C), atc, msg="csr rmatmat")
        _assert_dense(csc.rmatmat(C), atc, msg="csc rmatmat")
        _assert_dense(coo.rmatmat(C), atc, msg="coo rmatmat")
        _assert_dense(rmatmat(csr, C), atc, msg="free rmatmat csr")


def test_matmul_spgemm() raises:
    var sp = Python.import_module("scipy.sparse")
    var a = _random_dense(6, 8, 0.35, 40)
    var b = _random_dense(8, 5, 0.35, 41)
    var expect = sp.csr_array(a).dot(sp.csr_array(b))
    var A = CSRArray[f64].from_dense(_from_numpy[f64](a))
    var B = CSRArray[f64].from_dense(_from_numpy[f64](b))
    var C = A.matmul(B)
    _assert_canonical_csr(C)
    assert_equal(C.nnz(), Int(py=expect.nnz))
    _assert_dense(C.to_dense(), expect.toarray(), msg="csr spgemm")
    _assert_dense(matmul(A, B).to_dense(), expect.toarray(), msg="free matmul")

    var Ac = A.to_csc()
    var Bc = B.to_csc()
    var Cc = Ac.matmul(Bc)
    _assert_canonical_csc(Cc)
    assert_equal(Cc.nnz(), Int(py=expect.nnz))
    _assert_dense(Cc.to_dense(), expect.toarray(), msg="csc spgemm")
    _assert_dense(matmul(Ac, Bc).to_dense(), expect.toarray())

    # Non-canonical operands (duplicates) give the same product.
    var Ad = CSRArray[f64](2, 2, [0, 2, 3], [1, 1, 0], [1.0, 1.0, 3.0])
    var Id = identity(2)
    _assert_dense(
        Ad.matmul(Id).to_dense(), _to_numpy(Ad.to_dense()), msg="dup spgemm"
    )


def test_matmul_exact_cancellation() raises:
    var sp = Python.import_module("scipy.sparse")
    var np = Python.import_module("numpy")
    # Row 0 of A @ B is [1*1 + 1*(-1), 2] -> first entry cancels exactly.
    var a = np.array([[1.0, 1.0], [0.0, 2.0]])
    var b = np.array([[1.0, 0.0], [-1.0, 1.0]])
    var expect = sp.csr_array(a).dot(sp.csr_array(b))
    var C = (
        CSRArray[f64]
        .from_dense(_from_numpy[f64](a))
        .matmul(CSRArray[f64].from_dense(_from_numpy[f64](b)))
    )
    assert_equal(C.nnz(), Int(py=expect.nnz))
    assert_equal(C.nnz(), 3)
    _assert_dense(C.to_dense(), expect.toarray())
    var Cc = (
        CSCArray[f64]
        .from_dense(_from_numpy[f64](a))
        .matmul(CSCArray[f64].from_dense(_from_numpy[f64](b)))
    )
    assert_equal(Cc.nnz(), 3)


# ===----------------------------------------------------------------------=== #
# 5. Arithmetic & norms
# ===----------------------------------------------------------------------=== #


def test_add_sub_scale() raises:
    var sp = Python.import_module("scipy.sparse")
    var a = _random_dense(6, 7, 0.4, 50)
    var b = _random_dense(6, 7, 0.4, 51)
    var sa = sp.csr_array(a)
    var sb = sp.csr_array(b)
    var A = CSRArray[f64].from_dense(_from_numpy[f64](a))
    var B = CSRArray[f64].from_dense(_from_numpy[f64](b))

    var S = A.add(B)
    _assert_canonical_csr(S)
    _assert_dense(S.to_dense(), (sa + sb).toarray(), msg="csr add")
    assert_equal(S.nnz(), Int(py=(sa + sb).nnz))
    var D = A.sub(B)
    _assert_canonical_csr(D)
    _assert_dense(D.to_dense(), (sa - sb).toarray(), msg="csr sub")
    _assert_dense(add(A, B).to_dense(), (sa + sb).toarray())
    _assert_dense(sub(A, B).to_dense(), (sa - sb).toarray())

    var Ac = A.to_csc()
    var Bc = B.to_csc()
    _assert_canonical_csc(Ac.add(Bc))
    _assert_dense(Ac.add(Bc).to_dense(), (sa + sb).toarray(), msg="csc add")
    _assert_dense(Ac.sub(Bc).to_dense(), (sa - sb).toarray(), msg="csc sub")
    _assert_dense(add(Ac, Bc).to_dense(), (sa + sb).toarray())
    _assert_dense(sub(Ac, Bc).to_dense(), (sa - sb).toarray())

    # Exact cancellation drops entries; A - A is empty.
    assert_equal(A.sub(A).nnz(), 0)
    assert_equal(A.add(A.scale(-1.0)).nnz(), 0)
    assert_equal(Ac.sub(Ac).nnz(), 0)

    _assert_dense(A.scale(2.5).to_dense(), (sa * 2.5).toarray(), msg="scale")
    _assert_dense(scale(Ac, -1.5).to_dense(), (sa * -1.5).toarray())
    # Scaling keeps the sparsity structure, as in SciPy.
    assert_equal(scale(A, 0.0).nnz(), A.nnz())

    # Non-canonical operands are canonicalized first.
    var Dup = CSRArray[f64](2, 2, [0, 2, 2], [1, 1], [1.0, 2.0])
    var Dup_sum = Dup.add(Dup)
    _assert_canonical_csr(Dup_sum)
    assert_almost_equal(Dup_sum.get(0, 1), 6.0)


def test_norms() raises:
    var sp = Python.import_module("scipy.sparse")
    var spla = Python.import_module("scipy.sparse.linalg")
    var np = Python.import_module("numpy")
    var a = _random_dense(7, 5, 0.5, 60) - 0.5 * _random_dense(7, 5, 0.5, 61)
    var expect = sp.csr_array(a)
    var A = CSRArray[f64].from_dense(_from_numpy[f64](a))
    var Ac = A.to_csc()
    var ords: List[String] = ["fro", "1", "inf"]
    for t in range(len(ords)):
        var o = ords[t]
        var py_ord: PythonObject
        if o == "fro":
            py_ord = "fro"
        elif o == "1":
            py_ord = 1
        else:
            py_ord = np.inf
        var expected = Float64(py=spla.norm(expect, py_ord))
        assert_almost_equal(Float64(A.norm(o)), expected, atol=1e-12)
        assert_almost_equal(Float64(Ac.norm(o)), expected, atol=1e-12)
        assert_almost_equal(Float64(norm(A, o)), expected, atol=1e-12)
        assert_almost_equal(Float64(norm(Ac, o)), expected, atol=1e-12)

    # Duplicates are summed before taking norms: |1 + (-3)| = 2.
    var Dup = CSRArray[f64](1, 2, [0, 2], [0, 0], [1.0, -3.0])
    assert_almost_equal(Dup.norm("1"), 2.0)
    assert_almost_equal(Dup.norm("fro"), 2.0)
    assert_almost_equal(Dup.norm("inf"), 2.0)
    assert_almost_equal(Dup.norm(), 2.0)


# ===----------------------------------------------------------------------=== #
# 6. Constructors
# ===----------------------------------------------------------------------=== #


def test_norm_overflow_safe_frobenius() raises:
    # sqrt((1e200)^2 + (1e200)^2 + 3^2) = sqrt(2) * 1e200 exactly to double
    # precision; naive summation of squares overflows to inf.
    var A = CSRArray[f64](2, 2, [0, 2, 3], [0, 1, 1], [1e200, -1e200, 3.0])
    var expected = sqrt(2.0) * 1e200
    var got = Float64(A.norm("fro"))
    assert_false(isinf(got), msg="fro overflowed")
    assert_almost_equal(got / expected, 1.0, atol=1e-15)
    assert_almost_equal(
        Float64(A.to_csc().norm("fro")) / expected, 1.0, atol=1e-15
    )
    # Tiny entries must not underflow to zero either.
    var T = CSRArray[f64](1, 2, [0, 2], [0, 1], [3e-200, 4e-200])
    assert_almost_equal(Float64(T.norm()) / 5e-200, 1.0, atol=1e-15)
    # float32 overflow threshold is ~1.8e19 for squaring.
    var F = CSRArray[f32](1, 2, [0, 2], [0, 1], [3e30, 4e30])
    assert_almost_equal(Float64(F.norm()) / 5e30, 1.0, atol=1e-6)


def test_norm_nan_inf_propagation() raises:
    var ords: List[String] = ["fro", "1", "inf"]
    # NaN placed first and last so a max() that drops NaN on either side
    # would be caught.
    var nan_first = CSRArray[f64](
        2, 2, [0, 2, 4], [0, 1, 0, 1], [nan[f64](), 1.0, 2.0, 3.0]
    )
    var nan_last = CSRArray[f64](
        2, 2, [0, 2, 4], [0, 1, 0, 1], [5.0, 1.0, 2.0, nan[f64]()]
    )
    var has_inf = CSRArray[f64](
        2, 2, [0, 2, 4], [0, 1, 0, 1], [1.0, -inf[f64](), 2.0, 3.0]
    )
    for t in range(len(ords)):
        var o = ords[t]
        assert_true(isnan(Float64(nan_first.norm(o))), msg="csr nan first " + o)
        assert_true(isnan(Float64(nan_last.norm(o))), msg="csr nan last " + o)
        assert_true(
            isnan(Float64(nan_first.to_csc().norm(o))), msg="csc nan first " + o
        )
        assert_true(
            isnan(Float64(nan_last.to_csc().norm(o))), msg="csc nan last " + o
        )
        var v = Float64(has_inf.norm(o))
        assert_true(isinf(v) and v > 0, msg="csr inf " + o)
        var w = Float64(has_inf.to_csc().norm(o))
        assert_true(isinf(w) and w > 0, msg="csc inf " + o)


def test_eye_identity() raises:
    var sp = Python.import_module("scipy.sparse")
    var np = Python.import_module("numpy")
    var cases: List[Tuple[Int, Int, Int]] = [
        (4, 4, 0),
        (4, 6, 2),
        (5, 3, -1),
        (3, 3, 5),
        (3, 3, -3),
        (0, 0, 0),
    ]
    for c in range(len(cases)):
        var m = cases[c][0]
        var n = cases[c][1]
        var k = cases[c][2]
        var E = eye(m, n, k)
        _assert_canonical_csr(E)
        # SciPy raises for |k| beyond the matrix; SciJo follows numpy.eye
        # and returns the zero matrix, so compare against numpy.
        var expect = np.eye(m, n, k=k)
        _assert_dense(E.to_dense(), expect, msg="eye")
        assert_equal(E.nnz(), Int(py=np.count_nonzero(expect)))
        if abs(k) < max(m, n):
            assert_equal(E.nnz(), Int(py=sp.eye_array(m, n, k=k).nnz))
    var sq = eye(3)
    assert_equal(sq.ncols, 3)
    var I = identity[f32](4)
    assert_equal(I.nnz(), 4)
    _assert_dense(I.to_dense(), sp.identity(4).toarray())


def test_diags() raises:
    var sp = Python.import_module("scipy.sparse")
    var np = Python.import_module("numpy")

    # Tridiagonal (inferred 5x5).
    var tri = diags[f64](
        [
            nm.fromstring[f64]("[1, 1, 1, 1]"),
            nm.fromstring[f64]("[-2, -2, -2, -2, -2]"),
            nm.fromstring[f64]("[1, 1, 1, 1]"),
        ],
        [-1, 0, 1],
    )
    var ref_tri = sp.diags_array(
        [
            np.array([1.0, 1, 1, 1]),
            np.array([-2.0, -2, -2, -2, -2]),
            np.array([1.0, 1, 1, 1]),
        ],
        offsets=[-1, 0, 1],
    )
    _assert_canonical_csr(tri)
    _assert_dense(tri.to_dense(), ref_tri.toarray(), msg="tridiagonal")
    assert_equal(tri.nrows, 5)

    # Pentadiagonal, given in shuffled offset order; inferred from first.
    var penta = diags[f64](
        [
            nm.fromstring[f64]("[6, 6, 6, 6, 6, 6]"),
            nm.fromstring[f64]("[1, 1, 1, 1]"),
            nm.fromstring[f64]("[-4, -4, -4, -4, -4]"),
            nm.fromstring[f64]("[-4, -4, -4, -4, -4]"),
            nm.fromstring[f64]("[1, 1, 1, 1]"),
        ],
        [0, 2, -1, 1, -2],
    )
    var ref_penta = sp.diags_array(
        [
            np.full(6, 6.0),
            np.ones(4),
            np.full(5, -4.0),
            np.full(5, -4.0),
            np.ones(4),
        ],
        offsets=[0, 2, -1, 1, -2],
    )
    _assert_canonical_csr(penta)
    _assert_dense(penta.to_dense(), ref_penta.toarray(), msg="pentadiagonal")

    # Rectangular with explicit shape; a zero value is not stored.
    var rect = diags[f64](
        [nm.fromstring[f64]("[1, 0, 3]"), nm.fromstring[f64]("[7, 8]")],
        [0, 3],
        nrows=3,
        ncols=5,
    )
    var ref_rect = sp.diags_array(
        [np.array([1.0, 0, 3]), np.array([7.0, 8])],
        offsets=[0, 3],
        shape=Python.tuple(3, 5),
    ).tocsr()
    _assert_dense(rect.to_dense(), ref_rect.toarray(), msg="rectangular")
    assert_equal(rect.nnz(), Int(py=ref_rect.nnz))

    # Tall rectangular with negative offset.
    var tall = diags[f64](
        [nm.fromstring[f64]("[2, 3, 4]"), nm.fromstring[f64]("[5, 6, 7]")],
        [0, -2],
        nrows=6,
        ncols=3,
    )
    var ref_tall = sp.diags_array(
        [np.array([2.0, 3, 4]), np.array([5.0, 6, 7])],
        offsets=[0, -2],
        shape=Python.tuple(6, 3),
    )
    _assert_dense(tall.to_dense(), ref_tall.toarray(), msg="tall")

    # No diagonals with an explicit shape -> zero matrix.
    var empty = diags[f64](List[NDArray[f64]](), List[Int](), nrows=2)
    assert_equal(empty.nnz(), 0)
    assert_equal(empty.ncols, 2)


def test_diags_offset_boundary_matches_scipy() raises:
    # SciPy 1.18.1 accepts k == ncols and k == -nrows (empty diagonal) and
    # raises only when min(m + k, n - k, min(m, n)) < 0.
    var sp = Python.import_module("scipy.sparse")
    var np = Python.import_module("numpy")
    var empty = List[NDArray[f64]]()
    empty.append(zeros[f64](Shape(0)))
    var upper = diags[f64](empty.copy(), [4], nrows=3, ncols=4)
    assert_equal(upper.nnz(), 0)
    assert_equal(
        Int(
            py=sp.diags_array(
                [np.ones(0)], offsets=[4], shape=Python.tuple(3, 4)
            ).nnz
        ),
        0,
    )
    var lower = diags[f64](empty.copy(), [-3], nrows=3, ncols=4)
    assert_equal(lower.nnz(), 0)
    var seen = 0
    for k in [5, -4]:
        try:
            _ = diags[f64](empty.copy(), [k], nrows=3, ncols=4)
        except e:
            _assert_kind(e, ScijoErrorKind.invalid_argument, "diags k oob")
            seen += 1
    assert_equal(seen, 2)


def test_get_unsorted_and_duplicates() raises:
    # get() scans one row/column only; it must still sum duplicates and
    # find entries in unsorted storage.
    var A = CSRArray[f64](
        2, 4, [0, 4, 5], [3, 1, 3, 0, 2], [1.0, 2.0, 4.0, 8.0, 16.0]
    )
    assert_almost_equal(A.get(0, 3), 5.0)
    assert_almost_equal(A.get(0, 1), 2.0)
    assert_almost_equal(A.get(0, 0), 8.0)
    assert_almost_equal(A.get(0, 2), 0.0)
    assert_almost_equal(A.get(1, 2), 16.0)
    var C = CSCArray[f64](
        4, 2, [0, 4, 5], [3, 1, 3, 0, 2], [1.0, 2.0, 4.0, 8.0, 16.0]
    )
    assert_almost_equal(C.get(3, 0), 5.0)
    assert_almost_equal(C.get(2, 1), 16.0)
    assert_almost_equal(C.get(1, 1), 0.0)


def test_block_diag() raises:
    var sp = Python.import_module("scipy.sparse")
    var a = _random_dense(2, 3, 0.7, 70)
    var b = _random_dense(3, 2, 0.7, 71)
    var A = CSRArray[f64].from_dense(_from_numpy[f64](a))
    var B = CSRArray[f64].from_dense(_from_numpy[f64](b))
    var Dup = CSRArray[f64](1, 1, [0, 2], [0, 0], [1.0, 2.0])
    var blocks: List[CSRArray[f64]] = [A.copy(), B.copy(), Dup.copy()]
    var M = block_diag(blocks)
    _assert_canonical_csr(M)
    var expect = sp.block_diag(
        [
            sp.csr_array(a),
            sp.csr_array(b),
            sp.csr_array(Dup.to_dense().to_numpy()),
        ]
    )
    _assert_dense(M.to_dense(), expect.toarray(), msg="block_diag")
    var none = block_diag(List[CSRArray[f64]]())
    assert_equal(none.nrows, 0)
    assert_equal(none.ncols, 0)


# ===----------------------------------------------------------------------=== #
# 7. LinearOperator
# ===----------------------------------------------------------------------=== #


def _apply_op[
    Op: LinearOperator
](
    op: Op, x: NDArray[Op.element_dtype], y: NDArray[Op.element_dtype]
) raises -> Tuple[NDArray[Op.element_dtype], NDArray[Op.element_dtype]]:
    var s = op.shape()
    assert_equal(x.shape[0], s[1])
    assert_equal(y.shape[0], s[0])
    return (op.matvec(x), op.rmatvec(y))


def test_linear_operator_generic() raises:
    var sp = Python.import_module("scipy.sparse")
    var a = _random_dense(5, 4, 0.5, 80)
    var expect = sp.csr_array(a)
    var dense = _from_numpy[f64](a)
    var x = _seq[f64](4)
    var y = _seq[f64](5, start=3.0)
    var ax = expect.dot(_vec_to_numpy(x))
    var aty = expect.T.dot(_vec_to_numpy(y))

    var r_coo = _apply_op(COOArray[f64].from_dense(dense), x, y)
    _assert_vec(r_coo[0], ax, msg="op coo")
    _assert_vec(r_coo[1], aty, msg="op coo T")
    var r_csr = _apply_op(CSRArray[f64].from_dense(dense), x, y)
    _assert_vec(r_csr[0], ax, msg="op csr")
    _assert_vec(r_csr[1], aty, msg="op csr T")
    var r_csc = _apply_op(CSCArray[f64].from_dense(dense), x, y)
    _assert_vec(r_csc[0], ax, msg="op csc")
    _assert_vec(r_csc[1], aty, msg="op csc T")
    var r_dense = _apply_op(MatrixLinearOperator[f64](dense.copy()), x, y)
    _assert_vec(r_dense[0], ax, msg="op dense")
    _assert_vec(r_dense[1], aty, msg="op dense T")

    var d = nm.fromstring[f64]("[2, -1, 0.5, 4]")
    var r_diag = _apply_op(DiagonalLinearOperator[f64](d), x, x)
    for i in range(4):
        assert_almost_equal(r_diag[0].item(i), d.item(i) * x.item(i))
        assert_almost_equal(r_diag[1].item(i), d.item(i) * x.item(i))
    var r_id = _apply_op(IdentityLinearOperator[f64](4), x, x)
    _assert_vec(r_id[0], _vec_to_numpy(x), atol=0, msg="op identity")
    _assert_vec(r_id[1], _vec_to_numpy(x), atol=0, msg="op identity T")

    _assert_vec(matvec(CSRArray[f64].from_dense(dense), x), ax)
    _assert_vec(rmatvec(MatrixLinearOperator[f64](dense.copy()), y), aty)
    assert_equal(
        String(IdentityLinearOperator[f64](4)), "IdentityLinearOperator(n=4)"
    )


# ===----------------------------------------------------------------------=== #
# 8. Float32
# ===----------------------------------------------------------------------=== #


def test_float32_core_ops() raises:
    var sp = Python.import_module("scipy.sparse")
    var a = _random_dense(6, 5, 0.5, 90)
    var b = _random_dense(5, 4, 0.5, 91)
    var expect = sp.csr_array(a)
    var A = CSRArray[f32].from_dense(_from_numpy[f32](a))
    var B = CSRArray[f32].from_dense(_from_numpy[f32](b))
    var x = _seq[f32](5)
    _assert_vec(A.matvec(x), expect.dot(_vec_to_numpy(x)), atol=1e-5)
    _assert_vec(A.to_csc().matvec(x), expect.dot(_vec_to_numpy(x)), atol=1e-5)
    _assert_dense(
        A.matmul(B).to_dense(), expect.dot(sp.csr_array(b)).toarray(), atol=1e-5
    )
    _assert_dense(A.transpose().to_dense(), expect.T.toarray(), atol=1e-6)
    _assert_dense(A.add(A).to_dense(), (expect + expect).toarray(), atol=1e-5)
    var coo = A.to_coo()
    _assert_dense(coo.to_csc().to_dense(), a, atol=1e-6)
    assert_almost_equal(
        Float64(A.norm()),
        Float64(py=Python.import_module("scipy.sparse.linalg").norm(expect)),
        atol=1e-5,
    )
    var T = diags[f32]([nm.fromstring[f32]("[1, 2, 3]")], [0])
    assert_almost_equal(T.trace(), Float32(6))
    assert_equal(
        String(A), "CSRArray(shape=(6, 5), nnz=" + String(A.nnz()) + ")"
    )


# ===----------------------------------------------------------------------=== #
# 9. Error paths
# ===----------------------------------------------------------------------=== #


def test_errors_construction() raises:
    var seen = 0
    try:
        _ = COOArray[f64](-1, 3, [], [], [])
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "COO negative dim")
        seen += 1
    try:
        _ = COOArray[f64](2, 2, [0, 1], [0], [1.0, 2.0])
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "COO length mismatch")
        seen += 1
    try:
        _ = COOArray[f64](2, 2, [0, 2], [0, 1], [1.0, 2.0])
    except e:
        _assert_kind(e, ScijoErrorKind.index, "COO row out of range")
        seen += 1
    try:
        _ = COOArray[f64](2, 2, [0, 1], [0, -1], [1.0, 2.0])
    except e:
        _assert_kind(e, ScijoErrorKind.index, "COO negative col")
        seen += 1
    try:
        _ = CSRArray[f64](2, 2, [0, 1], [0], [1.0])
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "CSR indptr length")
        seen += 1
    try:
        _ = CSRArray[f64](2, 2, [0, 2, 1], [0, 1], [1.0, 2.0])
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "CSR non-monotonic")
        seen += 1
    try:
        _ = CSRArray[f64](2, 2, [1, 1, 2], [0, 1], [1.0, 2.0])
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "CSR indptr[0]")
        seen += 1
    try:
        _ = CSRArray[f64](2, 2, [0, 1, 1], [0, 1], [1.0, 2.0])
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "CSR indptr[-1]")
        seen += 1
    try:
        _ = CSRArray[f64](2, 2, [0, 1, 2], [0, 2], [1.0, 2.0])
    except e:
        _assert_kind(e, ScijoErrorKind.index, "CSR col out of range")
        seen += 1
    try:
        _ = CSCArray[f64](2, -2, [0], [], [])
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "CSC negative dim")
        seen += 1
    try:
        _ = CSCArray[f64](3, 2, [0, 1, 2], [0, 3], [1.0, 2.0])
    except e:
        _assert_kind(e, ScijoErrorKind.index, "CSC row out of range")
        seen += 1
    try:
        _ = CSRArray[f64].from_dense(nm.fromstring[f64]("[1, 2]"))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "from_dense 1-D")
        seen += 1
    try:
        _ = CSCArray[f64].from_dense(nm.fromstring[f64]("[[1, 2]]"), tol=-1.0)
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "negative tol")
        seen += 1
    try:
        _ = IdentityLinearOperator[f64](-1)
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "identity op negative")
        seen += 1
    try:
        _ = MatrixLinearOperator[f64](nm.fromstring[f64]("[1, 2]"))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "dense op 1-D")
        seen += 1
    try:
        _ = DiagonalLinearOperator[f64](nm.fromstring[f64]("[[1, 2]]"))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "diag op 2-D")
        seen += 1
    assert_equal(seen, 16)


def test_errors_operations() raises:
    var A = identity(3)
    var Ac = A.to_csc()
    var seen = 0
    try:
        _ = A.get(3, 0)
    except e:
        _assert_kind(e, ScijoErrorKind.index, "get out of bounds")
        seen += 1
    try:
        _ = Ac.get(0, -1)
    except e:
        _assert_kind(e, ScijoErrorKind.index, "csc get negative")
        seen += 1
    try:
        _ = A.matvec(zeros[f64](Shape(4)))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "matvec length")
        seen += 1
    try:
        _ = Ac.rmatvec(zeros[f64](Shape(3, 1)))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "rmatvec 2-D")
        seen += 1
    try:
        _ = A.to_coo().matvec(zeros[f64](Shape(2)))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "coo matvec length")
        seen += 1
    try:
        _ = A.matmat(zeros[f64](Shape(2, 2)))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "matmat mismatch")
        seen += 1
    try:
        _ = Ac.matmat(zeros[f64](Shape(3)))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "matmat 1-D")
        seen += 1
    try:
        _ = A.matmul(eye(2, 3))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "matmul mismatch")
        seen += 1
    try:
        _ = Ac.matmul(eye(2).to_csc())
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "csc matmul mismatch")
        seen += 1
    try:
        _ = A.add(eye(3, 4))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "add mismatch")
        seen += 1
    try:
        _ = Ac.sub(eye(4, 3).to_csc())
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "sub mismatch")
        seen += 1
    try:
        _ = A.norm("2")
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "norm ord")
        seen += 1
    try:
        _ = norm(Ac, "nuc")
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "csc norm ord")
        seen += 1
    try:
        _ = eye(-1)
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "eye negative")
        seen += 1
    try:
        _ = diags[f64]([nm.fromstring[f64]("[1, 2]")], [0, 1])
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "diags count mismatch")
        seen += 1
    try:
        _ = diags[f64](
            [nm.fromstring[f64]("[1, 2]"), nm.fromstring[f64]("[1, 2]")],
            [0, 0],
            nrows=2,
        )
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "diags repeated")
        seen += 1
    try:
        _ = diags[f64]([nm.fromstring[f64]("[1, 2]")], [0], nrows=3)
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "diags wrong length")
        seen += 1
    try:
        _ = diags[f64]([nm.fromstring[f64]("[1]")], [5], nrows=3, ncols=3)
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "diags offset oob")
        seen += 1
    try:
        _ = diags[f64](List[NDArray[f64]](), List[Int]())
    except e:
        _assert_kind(e, ScijoErrorKind.invalid_argument, "diags no shape")
        seen += 1
    try:
        _ = diags[f64]([nm.fromstring[f64]("[[1, 2]]")], [0])
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "diags 2-D diagonal")
        seen += 1
    try:
        _ = matvec(
            DiagonalLinearOperator[f64](nm.fromstring[f64]("[1, 2]")),
            zeros[f64](Shape(3)),
        )
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "diag op matvec")
        seen += 1
    assert_equal(seen, 21)


# ===----------------------------------------------------------------------=== #
# 8. Operator overloading
# ===----------------------------------------------------------------------=== #


def test_operator_overloading_csr_csc() raises:
    var sp = Python.import_module("scipy.sparse")
    var a = _random_dense(5, 6, 0.4, 60)
    var b = _random_dense(6, 4, 0.4, 61)
    var c = _random_dense(5, 6, 0.4, 62)
    var sa = sp.csr_array(a)
    var sb = sp.csr_array(b)
    var sc = sp.csr_array(c)
    var x = _seq[f64](6)
    var X = _from_numpy[f64](_random_dense(6, 3, 0.9, 63))

    var A = CSRArray[f64].from_dense(_from_numpy[f64](a))
    var B = CSRArray[f64].from_dense(_from_numpy[f64](b))
    var C = CSRArray[f64].from_dense(_from_numpy[f64](c))
    _assert_vec(A @ x, sa.dot(_vec_to_numpy(x)), msg="csr A@x")
    _assert_dense(A @ X, sa.dot(_to_numpy(X)), msg="csr A@X")
    var AB = A @ B
    _assert_canonical_csr(AB)
    _assert_dense(AB.to_dense(), sa.dot(sb).toarray(), msg="csr A@B")
    _assert_dense((A + C).to_dense(), (sa + sc).toarray(), msg="csr +")
    _assert_dense((A - C).to_dense(), (sa - sc).toarray(), msg="csr -")
    _assert_dense((-A).to_dense(), (-sa).toarray(), msg="csr neg")
    _assert_dense((A * 2.5).to_dense(), (sa * 2.5).toarray(), msg="csr A*a")
    _assert_dense((2.5 * A).to_dense(), (sa * 2.5).toarray(), msg="csr a*A")
    for i in range(5):
        for j in range(6):
            assert_equal(Float64(A[i, j]), Float64(py=a[i, j]), msg="csr [i,j]")

    var Ac = A.to_csc()
    var Bc = B.to_csc()
    var Cc = C.to_csc()
    _assert_vec(Ac @ x, sa.dot(_vec_to_numpy(x)), msg="csc A@x")
    _assert_dense(Ac @ X, sa.dot(_to_numpy(X)), msg="csc A@X")
    var ABc = Ac @ Bc
    _assert_canonical_csc(ABc)
    _assert_dense(ABc.to_dense(), sa.dot(sb).toarray(), msg="csc A@B")
    _assert_dense((Ac + Cc).to_dense(), (sa + sc).toarray(), msg="csc +")
    _assert_dense((Ac - Cc).to_dense(), (sa - sc).toarray(), msg="csc -")
    _assert_dense((-Ac).to_dense(), (-sa).toarray(), msg="csc neg")
    _assert_dense((Ac * 2.5).to_dense(), (sa * 2.5).toarray(), msg="csc A*a")
    _assert_dense((2.5 * Ac).to_dense(), (sa * 2.5).toarray(), msg="csc a*A")
    for i in range(5):
        for j in range(6):
            assert_equal(
                Float64(Ac[i, j]), Float64(py=a[i, j]), msg="csc [i,j]"
            )


def test_operator_overloading_coo() raises:
    var coo = _messy_coo()
    var expect = _messy_scipy()
    var n = coo.ncols
    var x = _seq[f64](n)
    var X = _from_numpy[f64](_random_dense(n, 2, 0.9, 64))
    _assert_vec(coo @ x, expect.dot(_vec_to_numpy(x)), msg="coo A@x")
    _assert_dense(coo @ X, expect.dot(_to_numpy(X)), msg="coo A@X")
    _assert_dense((-coo).to_dense(), (-expect).toarray(), msg="coo neg")
    _assert_dense(
        (coo * 3.0).to_dense(), (expect * 3.0).toarray(), msg="coo A*a"
    )
    _assert_dense(
        (3.0 * coo).to_dense(), (expect * 3.0).toarray(), msg="coo a*A"
    )


def test_operator_overloading_errors() raises:
    var A = identity(3)
    var Ac = A.to_csc()
    var Ao = A.to_coo()
    var bad = zeros[f64](Shape(3, 3, 1))
    var seen = 0
    try:
        _ = A[3, 0]
    except e:
        _assert_kind(e, ScijoErrorKind.index, "csr [] out of bounds")
        seen += 1
    try:
        _ = Ac[0, -1]
    except e:
        _assert_kind(e, ScijoErrorKind.index, "csc [] out of bounds")
        seen += 1
    try:
        _ = A @ bad
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "csr @ 3-D")
        seen += 1
    try:
        _ = Ac @ bad
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "csc @ 3-D")
        seen += 1
    try:
        _ = Ao @ bad
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "coo @ 3-D")
        seen += 1
    try:
        _ = A @ zeros[f64](Shape(4))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "csr @ wrong length")
        seen += 1
    try:
        _ = A @ eye(4)
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "csr @ sparse mismatch")
        seen += 1
    try:
        _ = A + eye(3, 4)
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "csr + mismatch")
        seen += 1
    assert_equal(seen, 8)


# ===----------------------------------------------------------------------=== #
# 9. Composable LinearOperator
# ===----------------------------------------------------------------------=== #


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


def _backdiff_mv(x: NDArray[f64]) raises -> NDArray[f64]:
    """Nonsymmetric backward difference `y[i] = x[i] - x[i-1]`."""
    var n = x.shape[0]
    var y = zeros[f64](Shape(n))
    for i in range(n):
        var v = x.item(i)
        if i > 0:
            v -= x.item(i - 1)
        y.itemset(i, v)
    return y^


def _backdiff_rmv(x: NDArray[f64]) raises -> NDArray[f64]:
    """Transpose of `_backdiff_mv`: `y[i] = x[i] - x[i+1]`."""
    var n = x.shape[0]
    var y = zeros[f64](Shape(n))
    for i in range(n):
        var v = x.item(i)
        if i < n - 1:
            v -= x.item(i + 1)
        y.itemset(i, v)
    return y^


def _wrong_length_mv(x: NDArray[f64]) raises -> NDArray[f64]:
    """Buggy callback that returns a vector of the wrong length."""
    return zeros[f64](Shape(1))


def test_function_linear_operator() raises:
    var np = Python.import_module("numpy")
    var n = 6
    var lap = 2.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    var L = FunctionLinearOperator[f64, _laplacian_mv, _laplacian_mv](n, n)
    assert_equal(L.shape()[0], n)
    assert_equal(String(L), "FunctionLinearOperator(shape=(6, 6))")
    var x = _seq[f64](n)
    var X = _from_numpy[f64](_random_dense(n, 3, 0.9, 70))
    _assert_vec(L.matvec(x), lap.dot(_vec_to_numpy(x)), msg="lap matvec")
    _assert_vec(L.rmatvec(x), lap.T.dot(_vec_to_numpy(x)), msg="lap rmatvec")
    _assert_dense(L.matmat(X), lap.dot(_to_numpy(X)), msg="lap matmat")
    _assert_dense(L.rmatmat(X), lap.T.dot(_to_numpy(X)), msg="lap rmatmat")

    # A nonsymmetric stencil distinguishes matvec from rmatvec.
    var d = np.eye(n) - np.eye(n, k=-1)
    var D = FunctionLinearOperator[f64, _backdiff_mv, _backdiff_rmv](n, n)
    _assert_vec(D.matvec(x), d.dot(_vec_to_numpy(x)), msg="diff matvec")
    _assert_vec(D.rmatvec(x), d.T.dot(_vec_to_numpy(x)), msg="diff rmatvec")
    _assert_dense(D.matmat(X), d.dot(_to_numpy(X)), msg="diff matmat")
    _assert_dense(D.rmatmat(X), d.T.dot(_to_numpy(X)), msg="diff rmatmat")

    var seen = 0
    try:
        _ = L.matvec(zeros[f64](Shape(n + 1)))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "function op input length")
        seen += 1
    try:
        var W = FunctionLinearOperator[f64, _wrong_length_mv, _wrong_length_mv](
            n, n
        )
        _ = W.matvec(x)
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "function op output length")
        seen += 1
    try:
        _ = L.matmat(zeros[f64](Shape(n + 1, 2)))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "default matmat rows")
        seen += 1
    try:
        _ = FunctionLinearOperator[f64, _laplacian_mv, _laplacian_mv](-1, 2)
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "function op negative shape")
        seen += 1
    assert_equal(seen, 4)


@fieldwise_init
struct _MatvecOnly(Copyable, LinearOperator, Movable):
    """Stateful user operator that implements only `matvec` / `rmatvec`.

    Exercises the trait's default column-wise `matmat` / `rmatmat`.
    """

    comptime element_dtype: DType = f64
    var a: CSRArray[f64]

    def shape(self) -> Tuple[Int, Int]:
        return self.a.shape()

    def matvec(self, x: NDArray[f64]) raises -> NDArray[f64]:
        return self.a.matvec(x)

    def rmatvec(self, x: NDArray[f64]) raises -> NDArray[f64]:
        return self.a.rmatvec(x)


def test_default_matmat_rmatmat() raises:
    var sp = Python.import_module("scipy.sparse")
    var a = _random_dense(5, 7, 0.4, 80)
    var expect = sp.csr_array(a)
    var op = _MatvecOnly(CSRArray[f64].from_dense(_from_numpy[f64](a)))
    var X = _from_numpy[f64](_random_dense(7, 3, 0.9, 81))
    var Y = _from_numpy[f64](_random_dense(5, 2, 0.9, 82))
    _assert_dense(op.matmat(X), expect.dot(_to_numpy(X)), msg="default mm")
    _assert_dense(op.rmatmat(Y), expect.T.dot(_to_numpy(Y)), msg="default rmm")
    _assert_dense(matmat(op, X), expect.dot(_to_numpy(X)), msg="free mm")
    _assert_dense(rmatmat(op, Y), expect.T.dot(_to_numpy(Y)), msg="free rmm")
    var seen = 0
    try:
        _ = op.rmatmat(zeros[f64](Shape(7, 2)))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "default rmatmat rows")
        seen += 1
    try:
        _ = op.matmat(zeros[f64](Shape(7)))
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "default matmat 1-D")
        seen += 1
    assert_equal(seen, 2)


def test_aslinearoperator() raises:
    var np = Python.import_module("numpy")
    var a = _random_dense(4, 6, 0.7, 90)
    var M = aslinearoperator(_from_numpy[f64](a))
    assert_equal(M.shape()[0], 4)
    assert_equal(M.shape()[1], 6)
    assert_equal(String(M), "MatrixLinearOperator(shape=(4, 6))")
    var x = _seq[f64](6)
    var y = _seq[f64](4, start=-1.0)
    var X = _from_numpy[f64](_random_dense(6, 3, 0.9, 91))
    var Y = _from_numpy[f64](_random_dense(4, 2, 0.9, 92))
    _assert_vec(M.matvec(x), a.dot(_vec_to_numpy(x)), msg="mlo matvec")
    _assert_vec(M.rmatvec(y), a.T.dot(_vec_to_numpy(y)), msg="mlo rmatvec")
    _assert_dense(M.matmat(X), np.matmul(a, _to_numpy(X)), msg="mlo matmat")
    _assert_dense(M.rmatmat(Y), np.matmul(a.T, _to_numpy(Y)), msg="mlo rmatmat")


def test_composite_operators() raises:
    var sp = Python.import_module("scipy.sparse")
    var a = _random_dense(5, 4, 0.5, 100)
    var b = _random_dense(4, 6, 0.5, 101)
    var c = _random_dense(5, 4, 0.8, 102)
    var sa = sp.csr_array(a)
    var sb = sp.csr_array(b)
    var A = CSRArray[f64].from_dense(_from_numpy[f64](a))
    var B = CSCArray[f64].from_dense(_from_numpy[f64](b))
    var Cm = aslinearoperator(_from_numpy[f64](c))
    var x4 = _seq[f64](4)
    var x5 = _seq[f64](5, start=-1.5)
    var x6 = _seq[f64](6, start=0.5)
    var X4 = _from_numpy[f64](_random_dense(4, 3, 0.9, 103))
    var X5 = _from_numpy[f64](_random_dense(5, 2, 0.9, 104))
    var X6 = _from_numpy[f64](_random_dense(6, 2, 0.9, 105))

    # Adjoint: shape swapped, matvec <-> rmatvec.
    var At = adjoint_operator(A)
    assert_equal(At.shape()[0], 4)
    assert_equal(At.shape()[1], 5)
    assert_equal(String(At), "AdjointLinearOperator(shape=(4, 5))")
    _assert_vec(At.matvec(x5), sa.T.dot(_vec_to_numpy(x5)), msg="adj mv")
    _assert_vec(At.rmatvec(x4), sa.dot(_vec_to_numpy(x4)), msg="adj rmv")
    _assert_dense(At.matmat(X5), sa.T.dot(_to_numpy(X5)), msg="adj mm")
    _assert_dense(At.rmatmat(X4), sa.dot(_to_numpy(X4)), msg="adj rmm")

    # Scaled.
    var S = scaled_operator(Scalar[f64](-2.5), A)
    _assert_vec(S.matvec(x4), (sa * -2.5).dot(_vec_to_numpy(x4)), msg="sc mv")
    _assert_vec(
        S.rmatvec(x5), (sa * -2.5).T.dot(_vec_to_numpy(x5)), msg="sc rmv"
    )
    _assert_dense(S.matmat(X4), (sa * -2.5).dot(_to_numpy(X4)), msg="sc mm")
    _assert_dense(S.rmatmat(X5), (sa * -2.5).T.dot(_to_numpy(X5)), msg="sc rmm")

    # Sum and difference of a sparse and a dense operator.
    var P = sum_operator(A, Cm)
    var Q = sum_operator(A, Cm, subtract=True)
    var apc = sa.toarray() + c
    var amc = sa.toarray() - c
    _assert_vec(P.matvec(x4), apc.dot(_vec_to_numpy(x4)), msg="sum mv")
    _assert_vec(P.rmatvec(x5), apc.T.dot(_vec_to_numpy(x5)), msg="sum rmv")
    _assert_dense(P.matmat(X4), apc.dot(_to_numpy(X4)), msg="sum mm")
    _assert_dense(P.rmatmat(X5), apc.T.dot(_to_numpy(X5)), msg="sum rmm")
    _assert_vec(Q.matvec(x4), amc.dot(_vec_to_numpy(x4)), msg="diff mv")
    _assert_vec(Q.rmatvec(x5), amc.T.dot(_vec_to_numpy(x5)), msg="diff rmv")
    _assert_dense(Q.matmat(X4), amc.dot(_to_numpy(X4)), msg="diff mm")
    _assert_dense(Q.rmatmat(X5), amc.T.dot(_to_numpy(X5)), msg="diff rmm")

    # Product: (A @ B) @ x == A @ (B @ x) and (A @ B)^T @ y == B^T @ (A^T @ y).
    var AB = product_operator(A, B)
    assert_equal(String(AB), "ProductLinearOperator(shape=(5, 6))")
    var sab = sa.dot(sb)
    _assert_vec(AB.matvec(x6), sab.dot(_vec_to_numpy(x6)), msg="prod mv")
    _assert_vec(
        AB.matvec(x6), _vec_to_numpy(A.matvec(B.matvec(x6))), msg="prod"
    )
    _assert_vec(AB.rmatvec(x5), sab.T.dot(_vec_to_numpy(x5)), msg="prod rmv")
    _assert_vec(
        AB.rmatvec(x5), _vec_to_numpy(B.rmatvec(A.rmatvec(x5))), msg="prod T"
    )
    _assert_dense(AB.matmat(X6), sab.dot(_to_numpy(X6)), msg="prod mm")
    _assert_dense(AB.rmatmat(X5), sab.T.dot(_to_numpy(X5)), msg="prod rmm")

    # Nested composition: A^T A (4 x 4), including a COO operand.
    var AtA = product_operator(adjoint_operator(A.to_coo()), A)
    _assert_vec(
        AtA.matvec(x4), sa.T.dot(sa).dot(_vec_to_numpy(x4)), msg="AtA mv"
    )

    var seen = 0
    try:
        _ = sum_operator(A, B)
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "sum shape mismatch")
        seen += 1
    try:
        _ = product_operator(A, Cm)
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "product inner mismatch")
        seen += 1
    try:
        _ = AB.matvec(x5)
    except e:
        _assert_kind(e, ScijoErrorKind.shape, "product matvec length")
        seen += 1
    assert_equal(seen, 3)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
