from numojo import NDArray, fromstring
from scijo.optimize import BFGSOptions, minimize


def callback(x: NDArray[DType.float64]) raises -> Float64:
    return x.item(0)


def main() raises:
    _ = minimize[DType.float64, method="BFGS"](
        callback,
        fromstring[DType.float64]("[1]"),
        options=BFGSOptions(xatol=1e-6),
    )
