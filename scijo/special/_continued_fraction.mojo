# ===----------------------------------------------------------------------=== #
# SciJo: Continued-fraction helpers for scijo.special
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Continued-fraction constants and branchless denominator floor for
`scijo.special`.
"""

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.types import Numeric, blend, ge_indicator

# Denominator floor for Lentz's modified continued fraction: 1e-18 and its
# reciprocal 1e18 can both be squared safely in Float32, Float64, and
# Dual[Float32] ((1e18)^2 = 1e36 < 3.4e38).
comptime _CONTINUED_FRACTION_MIN_DENOM: Float64 = 1e-18


@inline(.always)
def _clamp_small_denominator[T: Numeric](value: T) -> T:
    """Branchlessly replaces denominators with `|value| <= 1e-18` by `1e-18`."""
    var min_denom = T.constant(_CONTINUED_FRACTION_MIN_DENOM)
    # 1 where |value| <= min_denom (too close to zero), 0 otherwise.
    var is_too_small = ge_indicator(min_denom, value.abs())
    return blend(is_too_small, min_denom, value)
