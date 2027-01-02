# ===----------------------------------------------------------------------=== #
# SciJo: Linalg module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
from std.math import isfinite

from scijo.errors import ScijoError


def _validate_rcond[
    dtype: DType
](operation: String, rcond: Scalar[dtype]) raises:
    if not isfinite(rcond) or rcond < 0:
        raise ScijoError.invalid_argument(
            "rcond must be finite and nonnegative", operation
        )
