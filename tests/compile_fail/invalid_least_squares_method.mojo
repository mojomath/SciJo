from numojo import NDArray, fromstring
from scijo.optimize import least_squares


def callback(x: NDArray[DType.float64]) raises -> NDArray[DType.float64]:
    return x.copy()


def main() raises:
    _ = least_squares[DType.float64, method="trf"](
        callback, fromstring[DType.float64]("[1]")
    )
