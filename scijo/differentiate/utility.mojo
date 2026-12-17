# ===----------------------------------------------------------------------=== #
# SciJo: Differentiate module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Differentiation Utility Functions (`scijo.differentiate.utility`)
====================================================================
Utility functions and data structures for numerical differentiation using finite
difference methods. Implements central, forward, and backward finite difference
coefficient tables.

References
----------
- Wikipedia: Finite difference coefficient
  https://en.wikipedia.org/wiki/Finite_difference_coefficient
- Fornberg, B. (1988). Generation of Finite Difference Formulas on
  Arbitrarily Spaced Grids. Mathematics of Computation, 51(184), 699-706.
"""

from scijo.solver import SolverInfo


@fieldwise_init
struct DerivativeResult[dtype: DType](ImplicitlyCopyable, Writable):
    """First derivative estimate and diagnostics for one evaluation point."""

    var df: Scalar[Self.dtype]
    """Last finite derivative estimate, or NaN if no round completed."""
    var x: Scalar[Self.dtype]
    """Point at which the derivative was requested."""
    var error: Optional[Scalar[Self.dtype]]
    """Absolute change between the last two estimates, if available."""
    var info: SolverInfo
    """Termination reason, completed rounds and callback counts."""

    def success(self) -> Bool:
        """Returns whether successive estimates met the tolerance."""
        return self.info.success()

    def message(self) -> String:
        """Describes why refinement stopped."""
        return self.info.status.message()

    def write_to[W: Writer](self, mut writer: W):
        writer.write(
            "DerivativeResult(df=", self.df, ", x=", self.x, ", error="
        )
        if self.error:
            writer.write(self.error.value())
        else:
            writer.write("unavailable")
        writer.write(", ", self.info, ")")


# ===----------------------------------------------------------------------=== #
# Finite difference tables
# ===----------------------------------------------------------------------=== #


def generate_central_finite_difference_table[
    dtype: DType
]() -> Dict[Int, List[Scalar[dtype]]]:
    """Generates central finite difference coefficients for first-order derivatives.

    Creates a lookup table of coefficients for central difference approximations
    using symmetric stencils: f'(x) ≈ Σ(c_i * f(x + i*h)) / h.

    Parameters:
        dtype: The floating-point data type for the coefficients.

    Returns:
        Coefficient arrays indexed by accuracy order.
        Available orders: 2, 4, 6, 8 with truncation errors O(h²), O(h⁴), O(h⁶), O(h⁸).
    """
    var coefficients: Dict[Int, List[Scalar[dtype]]] = {
        2: [-0.5, 0.0, 0.5],
        4: [
            1.0 / 12.0,
            -2.0 / 3.0,
            0.0,
            2.0 / 3.0,
            -1.0 / 12.0,
        ],
        6: [
            -1.0 / 60.0,
            3.0 / 20.0,
            -3.0 / 4.0,
            0.0,
            3.0 / 4.0,
            -3.0 / 20.0,
            1.0 / 60.0,
        ],
        8: [
            1.0 / 280.0,
            -4.0 / 105.0,
            1.0 / 5.0,
            -4.0 / 5.0,
            0.0,
            4.0 / 5.0,
            -1.0 / 5.0,
            4.0 / 105.0,
            -1.0 / 280.0,
        ],
    }
    return coefficients^


def generate_forward_finite_difference_table[
    dtype: DType
]() -> Dict[Int, List[Scalar[dtype]]]:
    """Generates forward finite difference coefficients for first-order derivatives.

    Creates a lookup table of coefficients for forward difference approximations
    using one-sided stencils: f'(x) ≈ Σ(c_i * f(x + i*h)) / h.

    Forward differences are necessary at left domain boundaries or when backward
    evaluations are not feasible.

    Parameters:
        dtype: The floating-point data type for the coefficients.

    Returns:
        Coefficient arrays indexed by accuracy order.
        Available orders: 1, 2, 3, 4, 5, 6 with truncation errors O(h) through O(h⁶).
    """
    var coefficients: Dict[Int, List[Scalar[dtype]]] = {
        1: [-1.0, 1.0],
        2: [-3.0 / 2.0, 2.0, -1.0 / 2.0],
        3: [
            -11.0 / 6.0,
            3.0,
            -3.0 / 2.0,
            1.0 / 3.0,
        ],
        4: [
            -25.0 / 12.0,
            4.0,
            -3.0,
            4.0 / 3.0,
            -1.0 / 4.0,
        ],
        5: [
            -137.0 / 60.0,
            5.0,
            -5.0,
            10.0 / 3.0,
            -5.0 / 4.0,
            1.0 / 5.0,
        ],
        6: [
            -49.0 / 20.0,
            6.0,
            -15.0 / 2.0,
            20.0 / 3.0,
            -15.0 / 4.0,
            6.0 / 5.0,
            -1.0 / 6.0,
        ],
    }

    return coefficients^


def generate_backward_finite_difference_table[
    dtype: DType
]() -> Dict[Int, List[Scalar[dtype]]]:
    """Generates backward finite difference coefficients for first-order derivatives.

    Creates a lookup table of coefficients for backward difference approximations
    using one-sided stencils: f'(x) ≈ Σ(c_i * f(x - i*h)) / h.

    Backward differences are derived from forward differences by reversing the
    stencil and adjusting signs. They are necessary at right domain boundaries
    or when forward evaluations are not feasible.

    Parameters:
        dtype: The floating-point data type for the coefficients.

    Returns:
        Coefficient arrays indexed by accuracy order.
        Available orders: 1, 2, 3, 4, 5, 6 with truncation errors O(h) through O(h⁶).
    """
    var coefficients: Dict[Int, List[Scalar[dtype]]] = {
        1: [-1.0, 1.0],
        2: [1.0 / 2.0, -2.0, 3.0 / 2.0],
        3: [
            -1.0 / 3.0,
            3.0 / 2.0,
            -3.0,
            11.0 / 6.0,
        ],
        4: [
            1.0 / 4.0,
            -4.0 / 3.0,
            3.0,
            -4.0,
            25.0 / 12.0,
        ],
        5: [
            -1.0 / 5.0,
            5.0 / 4.0,
            -10.0 / 3.0,
            5.0,
            -5.0,
            137.0 / 60.0,
        ],
        6: [
            1.0 / 6.0,
            -6.0 / 5.0,
            15.0 / 4.0,
            -20.0 / 3.0,
            15.0 / 2.0,
            -6.0,
            49.0 / 20.0,
        ],
    }

    return coefficients^
