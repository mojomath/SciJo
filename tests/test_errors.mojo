"""Unified enum-based errors at typed and generic Mojo boundaries."""

from std.testing import assert_equal, assert_false, assert_true, TestSuite
from scijo.errors import ScijoError, ScijoErrorKind


def test_error_kind_formatting_and_equality() raises:
    var kinds: List[ScijoErrorKind] = [
        ScijoErrorKind.invalid_argument,
        ScijoErrorKind.shape,
        ScijoErrorKind.domain,
        ScijoErrorKind.numerical,
        ScijoErrorKind.convergence,
        ScijoErrorKind.singular,
        ScijoErrorKind.index,
    ]
    var expected: List[String] = [
        "InvalidArgumentError",
        "ShapeError",
        "DomainError",
        "NumericalError",
        "ConvergenceError",
        "SingularMatrixError",
        "IndexError",
    ]
    for i in range(len(kinds)):
        assert_equal(String(kinds[i]), expected[i])
        assert_true(kinds[i] == kinds[i])
        for j in range(len(kinds)):
            if i == j:
                assert_false(kinds[i] != kinds[j])
            else:
                assert_true(kinds[i] != kinds[j])
                assert_false(kinds[i] == kinds[j])


def test_direct_construction_and_formatting() raises:
    var no_loc = ScijoError(
        kind=ScijoErrorKind.shape, message="Matrix must be square"
    )
    assert_true(no_loc.kind == ScijoErrorKind.shape)
    assert_equal(no_loc.message, "Matrix must be square")
    assert_false(Bool(no_loc.location))
    assert_equal(String(no_loc), "ShapeError: Matrix must be square")

    var with_loc = ScijoError(
        ScijoErrorKind.domain,
        "Entries must be finite",
        String("eigh"),
    )
    assert_true(with_loc.kind == ScijoErrorKind.domain)
    assert_equal(with_loc.message, "Entries must be finite")
    assert_true(Bool(with_loc.location))
    assert_equal(with_loc.location.value(), "eigh")
    assert_equal(
        String(with_loc), "DomainError: Entries must be finite [at eigh]"
    )


def test_static_constructors() raises:
    var without_loc: List[ScijoError] = [
        ScijoError.invalid_argument("bad arg"),
        ScijoError.shape("bad shape"),
        ScijoError.domain("bad domain"),
        ScijoError.numerical("bad numerical"),
        ScijoError.convergence("did not converge"),
        ScijoError.singular("singular matrix"),
        ScijoError.index("bad index"),
    ]
    var expected_kinds: List[ScijoErrorKind] = [
        ScijoErrorKind.invalid_argument,
        ScijoErrorKind.shape,
        ScijoErrorKind.domain,
        ScijoErrorKind.numerical,
        ScijoErrorKind.convergence,
        ScijoErrorKind.singular,
        ScijoErrorKind.index,
    ]
    var expected_no_loc: List[String] = [
        "InvalidArgumentError: bad arg",
        "ShapeError: bad shape",
        "DomainError: bad domain",
        "NumericalError: bad numerical",
        "ConvergenceError: did not converge",
        "SingularMatrixError: singular matrix",
        "IndexError: bad index",
    ]
    for i in range(len(without_loc)):
        assert_true(without_loc[i].kind == expected_kinds[i])
        assert_false(Bool(without_loc[i].location))
        assert_equal(String(without_loc[i]), expected_no_loc[i])

    var with_loc: List[ScijoError] = [
        ScijoError.invalid_argument("bad arg", "fn_a"),
        ScijoError.shape("bad shape", "fn_b"),
        ScijoError.domain("bad domain", "fn_c"),
        ScijoError.numerical("bad numerical", "fn_d"),
        ScijoError.convergence("did not converge", "fn_e"),
        ScijoError.singular("singular matrix", "fn_f"),
        ScijoError.index("bad index", "fn_g"),
    ]
    var expected_locs: List[String] = [
        "fn_a",
        "fn_b",
        "fn_c",
        "fn_d",
        "fn_e",
        "fn_f",
        "fn_g",
    ]
    for i in range(len(with_loc)):
        assert_true(with_loc[i].kind == expected_kinds[i])
        assert_true(Bool(with_loc[i].location))
        assert_equal(with_loc[i].location.value(), expected_locs[i])
        assert_equal(
            String(with_loc[i]),
            expected_no_loc[i] + " [at " + expected_locs[i] + "]",
        )


def _raise_typed(idx: Int) raises ScijoError:
    if idx == 0:
        raise ScijoError.invalid_argument("maxsweeps must be positive", "svd")
    elif idx == 1:
        raise ScijoError.shape("A must be square", "lu")
    elif idx == 2:
        raise ScijoError.domain("matrix is not positive-definite", "cho_factor")
    elif idx == 3:
        raise ScijoError.numerical("reduced matrix C is nonfinite")
    elif idx == 4:
        raise ScijoError.convergence("failed to converge", "schur")
    elif idx == 5:
        raise ScijoError.singular("zero pivot", "solve_triangular")
    else:
        raise ScijoError.index("pivot index out of bounds", "lu_solve")


def test_typed_wrapper_preserves_fields() raises:
    var expected_kinds: List[ScijoErrorKind] = [
        ScijoErrorKind.invalid_argument,
        ScijoErrorKind.shape,
        ScijoErrorKind.domain,
        ScijoErrorKind.numerical,
        ScijoErrorKind.convergence,
        ScijoErrorKind.singular,
        ScijoErrorKind.index,
    ]
    var expected_msgs: List[String] = [
        "maxsweeps must be positive",
        "A must be square",
        "matrix is not positive-definite",
        "reduced matrix C is nonfinite",
        "failed to converge",
        "zero pivot",
        "pivot index out of bounds",
    ]
    for i in range(7):
        try:
            _raise_typed(i)
        except e:
            assert_true(e.kind == expected_kinds[i])
            assert_equal(e.message, expected_msgs[i])
            if i == 3:
                assert_false(Bool(e.location))
            else:
                assert_true(Bool(e.location))
            continue
        raise Error("Expected a typed ScijoError")


def _mixed_errors(idx: Int) raises:
    _raise_typed(idx)


def test_generic_wrapper_preserves_context() raises:
    var expected: List[String] = [
        "InvalidArgumentError: maxsweeps must be positive [at svd]",
        "ShapeError: A must be square [at lu]",
        "DomainError: matrix is not positive-definite [at cho_factor]",
        "NumericalError: reduced matrix C is nonfinite",
        "ConvergenceError: failed to converge [at schur]",
        "SingularMatrixError: zero pivot [at solve_triangular]",
        "IndexError: pivot index out of bounds [at lu_solve]",
    ]
    for i in range(len(expected)):
        try:
            _mixed_errors(i)
        except e:
            assert_equal(String(e), expected[i])
            continue
        raise Error("Expected an error from the generic wrapper")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
