from numojo import NDArray, fromstring
from scijo.optimize import root


def callback(x: NDArray[DType.float64]) raises -> NDArray[DType.float64]:
    return x.copy()


def main() raises:
    _ = root[DType.float64, method="unknown"](
        callback, fromstring[DType.float64]("[1]")
    )
