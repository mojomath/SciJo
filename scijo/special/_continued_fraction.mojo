# ===----------------------------------------------------------------------=== #
# SciJo: Continued-fraction parameters for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
from scijo.types import NumericComparable


def _convergence_parameters[T: NumericComparable]() -> Tuple[Float64, Float64]:
    """Return convergence tolerance and denominator floor.

    Detect the precision through the conformer's arithmetic so Dual uses
    the same thresholds as its primal value. The floor and its reciprocal
    can both be squared in the Dual quotient rule.
    """
    var one = T.one()
    if one + 1e-8 == one:
        return (2e-7, 1e-15)
    return (3e-16, 1e-150)
