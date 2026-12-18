# ===----------------------------------------------------------------------=== #
# SciJo: Linalg module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
from std.math import isfinite, sqrt


def _hypot[dtype: DType](a: Scalar[dtype], b: Scalar[dtype]) -> Scalar[dtype]:
    if not isfinite(a):
        return abs(a)
    if not isfinite(b):
        return abs(b)
    var large = max(abs(a), abs(b))
    if large == 0:
        return large
    var ratio = min(abs(a), abs(b)) / large
    return large * sqrt(Scalar[dtype](1) + ratio * ratio)
