# ===----------------------------------------------------------------------=== #
# SciJo: Integrate module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""Integration Utility Functions (`scijo.integrate.utility`)
============================================================
Utility functions, data structures, and Gauss-Kronrod quadrature tables for
numerical integration. Includes result types, priority queue for adaptive
subdivision, machine epsilon computation, and precomputed quadrature nodes
and weights from Netlib QUADPACK.

References
----------
- Netlib QUADPACK: https://www.netlib.org/quadpack/
- Advanpix G10K21 coefficients:
  https://www.advanpix.com/2011/11/07/gauss-kronrod-quadrature-nodes-weights/
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.utils import StaticTuple
from std.utils.numerics import (
    max_finite,
    min_finite,
)

comptime smallest_positive_dtype[dtype: DType] = min_finite[dtype]()
comptime largest_positive_dtype[dtype: DType] = max_finite[dtype]()


# ===----------------------------------------------------------------------=== #
# Helpers
# ===----------------------------------------------------------------------=== #


def machine_epsilon[dtype: DType]() -> Float64 where dtype.is_floating_point():
    """Returns the machine epsilon for the given floating-point dtype.

    Parameters:
        dtype: The floating-point data type (float16, float32, or float64).

    Returns:
        The machine epsilon as a Float64 value.
    """
    comptime if dtype == DType.float16:
        return Float64(0.0009765625)  # 2**-10
    elif dtype == DType.float32:
        return Float64(1.1920928955078125e-07)  # 2**-23
    else:
        return Float64(2.220446049250313e-16)  # 2**-52


# ===----------------------------------------------------------------------=== #
# Adaptive intervals
# ===----------------------------------------------------------------------=== #


struct QAGSInterval[dtype: DType](ImplicitlyCopyable, Movable):
    """Represents an integration subinterval with error estimate for adaptive subdivision.

    Parameters:
        dtype: The floating-point data type.
    """

    var a: Float64
    """Left endpoint."""
    var b: Float64
    """Right endpoint."""
    var integral: Float64
    """Integral estimate for this interval."""
    var error: Float64
    """Error estimate for this interval."""
    var level: Int
    """Subdivision level."""

    def __init__(
        out self,
        a: Float64,
        b: Float64,
        integral: Float64,
        error: Float64,
        level: Int = 0,
    ):
        """Constructs a QAGSInterval.

        Args:
            a: Left endpoint.
            b: Right endpoint.
            integral: Integral estimate for this interval.
            error: Error estimate for this interval.
            level: Subdivision level. Defaults to 0.
        """
        self.a = a
        self.b = b
        self.integral = integral
        self.error = error
        self.level = level


struct QAGSPriorityQueue[dtype: DType]:
    """Max-heap priority queue for QAGS intervals, ordered by error estimate.

    Parameters:
        dtype: The floating-point data type.
    """

    var intervals: List[QAGSInterval[Self.dtype]]
    """Heap-ordered list of integration intervals."""

    def __init__(out self):
        """Constructs an empty QAGSPriorityQueue."""
        self.intervals = List[QAGSInterval[Self.dtype]]()

    def __len__(self) -> Int:
        """Returns the number of intervals currently in the queue.

        Returns:
            The number of intervals held by the queue.
        """
        return len(self.intervals)

    def is_empty(self) -> Bool:
        """Returns True if the queue contains no intervals.

        Returns:
            True if the queue is empty, False otherwise.
        """
        return len(self.intervals) == 0

    def _parent(self, i: Int) -> Int:
        return (i - 1) // 2

    def _left_child(self, i: Int) -> Int:
        return 2 * i + 1

    def _right_child(self, i: Int) -> Int:
        return 2 * i + 2

    def _swap(mut self, i: Int, j: Int):
        var temp = self.intervals[i]
        self.intervals[i] = self.intervals[j]
        self.intervals[j] = temp

    def _heapify_up(mut self, index: Int):
        if index == 0:
            return

        var parent_idx = self._parent(index)
        if self.intervals[index].error > self.intervals[parent_idx].error:
            self._swap(index, parent_idx)
            self._heapify_up(parent_idx)

    def _heapify_down(mut self, index: Int):
        var largest = index
        var left = self._left_child(index)
        var right = self._right_child(index)
        var size = len(self.intervals)

        if (
            left < size
            and self.intervals[left].error > self.intervals[largest].error
        ):
            largest = left

        if (
            right < size
            and self.intervals[right].error > self.intervals[largest].error
        ):
            largest = right

        if largest != index:
            self._swap(index, largest)
            self._heapify_down(largest)

    def push(mut self, interval: QAGSInterval[Self.dtype]):
        """Adds an interval to the priority queue.

        Args:
            interval: The integration interval to insert.
        """
        self.intervals.append(interval)
        self._heapify_up(len(self.intervals) - 1)

    def pop(mut self) -> QAGSInterval[Self.dtype]:
        """Removes and returns the interval with the largest error estimate.

        Returns:
            The interval with maximum error. Returns a zero-valued interval
            if the queue is empty.
        """
        if self.is_empty():
            return QAGSInterval[Self.dtype](
                Float64(0),
                Float64(0),
                Float64(0),
                Float64(0),
            )

        var max_interval = self.intervals[0]
        var last_interval = self.intervals.pop()

        if not self.is_empty():
            self.intervals[0] = last_interval
            self._heapify_down(0)

        return max_interval

    def peek(self) -> QAGSInterval[Self.dtype]:
        """Returns the interval with the largest error estimate without removing it.

        Returns:
            The interval at the top of the heap.
        """
        return self.intervals[0]


def get_quad_error_message(ier: Int) -> String:
    """Returns the error message corresponding to a SciJo integration error code.

    Args:
        ier: Integration error code (0 = success, >0 = error type).

    Returns:
        A human-readable description of the error condition.
    """
    if ier == 0:
        return String("The integral converged successfully.")
    elif ier == 1:
        return String(
            "Maximum subdivisions reached. The integrand may have singularities"
            " or discontinuities. Try splitting the integration interval at"
            " problem points or using a specialized integrator."
        )
    elif ier == 7:
        return String(
            "QNG exhausted its fixed rules before meeting the requested"
            " tolerance."
        )
    elif ier == 2:
        return String(
            "Roundoff error prevents achieving the requested tolerance. The"
            " error estimate may be inaccurate."
        )
    elif ier == 3:
        return String(
            "The function has problematic behavior at some points in the"
            " integration interval."
        )
    elif ier == 4:
        return String(
            "Algorithm failed to converge due to roundoff errors. The result"
            " may be the best possible approximation."
        )
    elif ier == 5:
        return String(
            "The integral is likely divergent or converges very slowly."
        )
    elif ier == 6:
        return String(
            "Invalid input parameters: tolerance values or limits are out of"
            " valid range."
        )
    else:
        return String("Unknown error code.")


# ===----------------------------------------------------------------------=== #
# Result types
# ===----------------------------------------------------------------------=== #


struct IntegralResult[dtype: DType](Copyable, Movable, Writable):
    """Result structure for numerical integration operations.

    Encapsulates the computed integral value, error estimate, function evaluation
    count, and status code returned by quadrature routines.

    Parameters:
        dtype: The floating-point data type (e.g., DType.float32, DType.float64).
    """

    var integral: Scalar[Self.dtype]
    """The computed integral value."""
    var abserr: Scalar[Self.dtype]
    """Absolute error estimate."""
    var nfev: Int
    """Number of function evaluations used."""
    var ier: Int
    """Integration error code (0 = success, >0 = error type)."""

    def __init__(
        out self,
        integral: Scalar[Self.dtype] = 0,
        abserr: Scalar[Self.dtype] = 0,
        nfev: Int = 0,
        ier: Int = 0,
    ):
        """Constructs an IntegralResult from the outcome of a quadrature run.

        Args:
            integral: The computed integral value. Defaults to 0.
            abserr: Absolute error estimate. Defaults to 0.
            nfev: Number of function evaluations used. Defaults to 0.
            ier: Integration error code (0 = success, >0 = error type).
                Defaults to 0.
        """
        self.integral = integral
        self.abserr = abserr
        self.nfev = nfev
        self.ier = ier

    def success(self) -> Bool:
        """Returns True if integration converged successfully (ier == 0).

        Returns:
            True if the integration converged, False otherwise.
        """
        return self.ier == 0

    def message(self) -> String:
        """Returns a human-readable status message for this result.

        Returns:
            A description of the integration status/error condition.
        """
        return get_quad_error_message(self.ier)

    def __str__(self) raises -> String:
        """Returns a single-line summary of the result.

        Returns:
            A compact string representation of this IntegralResult.
        """
        var status = "SUCCESS" if self.success() else "ERROR"
        return String(
            "QuadResult(status={}, message='{}', integral={}, abserr={:.2e},"
            " nfev={})"
        ).format(
            status,
            self.message(),
            self.integral,
            self.abserr,
            self.nfev,
        )

    def write_to[W: Writer](self, mut writer: W):
        """Writes a formatted, multi-line report of the result.

        Parameters:
            W: The writer type.

        Args:
            writer: The writer to write the report to.
        """
        try:
            var status = "SUCCESS" if self.success() else "ERROR"
            writer.write(
                String(
                    "Numerical Integration Result\n"
                    + "============================\n"
                    + "Status      : {}\n"
                    + "Message     : {}\n"
                    + "Integral    : {}\n"
                    + "Error Est.  : {}\n"
                    + "Func Evals  : {}\n"
                ).format(
                    status,
                    self.message(),
                    self.integral,
                    self.abserr,
                    self.nfev,
                )
            )
        except e:
            writer.write("Error displaying QuadResult: " + String(e) + "\n")


# ===----------------------------------------------------------------------=== #
# Gauss-Kronrod Quadrature Rules (from Netlib QUADPACK qng.f)
# ===----------------------------------------------------------------------=== #
# These rules use symmetric nodes about 0, so we only store positive nodes
# and weights. During integration, we evaluate f(a+x) + f(a-x) for each node.

# -----------------------------------------------------------------------------
# G5K10: 10-point Kronrod rule with embedded 5-point Gauss rule
# x1 in QUADPACK: nodes common to 10-, 21-, 43-, and 87-point rules
# w10 in QUADPACK: weights of the 10-point formula
# -----------------------------------------------------------------------------
comptime x1_nodes: StaticTuple[Float64, 5] = StaticTuple[Float64, 5](
    0.9739065285171717,  # ± (Gauss node)
    0.8650633666889845,  # ± (Gauss node)
    0.6794095682990244,  # ± (Gauss node)
    0.4333953941292472,  # ± (Gauss node)
    0.1488743389816312,  # ± (Gauss node)
)

comptime w10_gauss_weights: StaticTuple[Float64, 5] = StaticTuple[Float64, 5](
    0.0666713443086881,  # ±0.9739065285171717
    0.1494513491505806,  # ±0.8650633666889845
    0.2190863625159820,  # ±0.6794095682990244
    0.2692667193099964,  # ±0.4333953941292472
    0.2955242247147529,  # ±0.1488743389816312
)

# -----------------------------------------------------------------------------
# G10K21: 21-point Kronrod rule with embedded 10-point Gauss rule
# x1 + x2 in QUADPACK
# w21a: weights for x1 nodes, w21b: weights for x2 nodes (+ center)
# -----------------------------------------------------------------------------
comptime x2_nodes: StaticTuple[Float64, 5] = StaticTuple[Float64, 5](
    0.9956571630258081,  # ± (Kronrod only)
    0.9301574913557082,  # ± (Kronrod only)
    0.7808177265864169,  # ± (Kronrod only)
    0.5627571346686047,  # ± (Kronrod only)
    0.2943928627014602,  # ± (Kronrod only)
)

comptime w21a_kronrod_weights: StaticTuple[Float64, 5] = StaticTuple[
    Float64, 5
](
    0.0325581623079647,  # for x1[0] (Gauss node)
    0.0750396748109200,  # for x1[1] (Gauss node)
    0.1093871588022976,  # for x1[2] (Gauss node)
    0.1347092173114733,  # for x1[3] (Gauss node)
    0.1477391049013385,  # for x1[4] (Gauss node)
)

comptime w21b_kronrod_weights: StaticTuple[Float64, 6] = StaticTuple[
    Float64, 6
](
    0.011694638867371874,  # for x2[0] (Kronrod only)
    0.0547558965743520,  # for x2[1] (Kronrod only)
    0.0931254545836976,  # for x2[2] (Kronrod only)
    0.1234919762620659,  # for x2[3] (Kronrod only)
    0.1427759385770601,  # for x2[4] (Kronrod only)
    0.1494455540029169,  # center point (x=0)
)

# -----------------------------------------------------------------------------
# G21K43: 43-point Kronrod rule with embedded 21-point Gauss-Kronrod rule
# x1 + x2 + x3 in QUADPACK
# w43a: weights for x1, x3 nodes; w43b: weights for x3 nodes (+ center)
# -----------------------------------------------------------------------------
comptime x3_nodes: StaticTuple[Float64, 11] = StaticTuple[Float64, 11](
    0.9993333609019321,  # ± (Kronrod only)
    0.9874334029080889,  # ± (Kronrod only)
    0.9548079348142663,  # ± (Kronrod only)
    0.9001486957483283,  # ± (Kronrod only)
    0.8251983149831142,  # ± (Kronrod only)
    0.7321483889893050,  # ± (Kronrod only)
    0.6228479705377252,  # ± (Kronrod only)
    0.4994795740710565,  # ± (Kronrod only)
    0.3649016613465808,  # ± (Kronrod only)
    0.2222549197766013,  # ± (Kronrod only)
    0.0746506174613833,  # ± (Kronrod only)
)

comptime w43a_kronrod_weights: StaticTuple[Float64, 10] = StaticTuple[
    Float64, 10
](
    0.0162967342896666,  # for x1[0]
    0.0375228761208695,  # for x1[1]
    0.0546949020582554,  # for x1[2]
    0.0673554146094781,  # for x1[3]
    0.0738701996323940,  # for x1[4]
    0.0057685560597698,  # for x2[0]
    0.0273718905932488,  # for x2[1]
    0.0465608269104288,  # for x2[2]
    0.0617449952014426,  # for x2[3]
    0.0713872672686934,  # for x2[4]
)

comptime w43b_kronrod_weights: StaticTuple[Float64, 12] = StaticTuple[
    Float64, 12
](
    0.0018444776402124,  # for x3[0]
    0.0107986895858917,  # for x3[1]
    0.0218953638677954,  # for x3[2]
    0.0325974639753457,  # for x3[3]
    0.0421631379351918,  # for x3[4]
    0.0507419396001846,  # for x3[5]
    0.0583793955426193,  # for x3[6]
    0.0647464049514459,  # for x3[7]
    0.0695661979123565,  # for x3[8]
    0.0728244414718332,  # for x3[9]
    0.0745077510141751,  # for x3[10]
    0.0747221475174030,  # center point (x=0)
)

# -----------------------------------------------------------------------------
# G43K87: 87-point Kronrod rule with embedded 43-point Gauss-Kronrod rule
# x1 + x2 + x3 + x4 in QUADPACK
# w87a: weights for x1, x2, x3 nodes; w87b: weights for x4 nodes (+ center)
# -----------------------------------------------------------------------------
comptime x4_nodes: StaticTuple[Float64, 22] = StaticTuple[Float64, 22](
    0.9999029772627292,  # ± (Kronrod only)
    0.9979898959866787,  # ± (Kronrod only)
    0.9921754978606872,  # ± (Kronrod only)
    0.9813581635727128,  # ± (Kronrod only)
    0.9650576238583846,  # ± (Kronrod only)
    0.9431676131336706,  # ± (Kronrod only)
    0.9158064146855072,  # ± (Kronrod only)
    0.8832216577713165,  # ± (Kronrod only)
    0.8457107484624157,  # ± (Kronrod only)
    0.8035576580352310,  # ± (Kronrod only)
    0.7570057306854956,  # ± (Kronrod only)
    0.7062732097873218,  # ± (Kronrod only)
    0.6515894665011779,  # ± (Kronrod only)
    0.5932233740579611,  # ± (Kronrod only)
    0.5314936059708319,  # ± (Kronrod only)
    0.4667636230420228,  # ± (Kronrod only)
    0.3994248478592188,  # ± (Kronrod only)
    0.3298748771061883,  # ± (Kronrod only)
    0.2585035592021616,  # ± (Kronrod only)
    0.1856953965683467,  # ± (Kronrod only)
    0.1118422131799075,  # ± (Kronrod only)
    0.0373521233946199,  # ± (Kronrod only)
)

comptime w87a_kronrod_weights: StaticTuple[Float64, 21] = StaticTuple[
    Float64, 21
](
    0.0081483773841492,  # for x1[0]
    0.0187614382015628,  # for x1[1]
    0.0273474510500523,  # for x1[2]
    0.0336777073116379,  # for x1[3]
    0.0369350998204279,  # for x1[4]
    0.0028848724302115,  # for x2[0]
    0.0136859460227127,  # for x2[1]
    0.0232804135028883,  # for x2[2]
    0.0308724976117134,  # for x2[3]
    0.0356936336394188,  # for x2[4]
    0.0009152833452022,  # for x3[0]
    0.0053992802193005,  # for x3[1]
    0.0109476796011189,  # for x3[2]
    0.0162987316967873,  # for x3[3]
    0.0210815688892038,  # for x3[4]
    0.0253709697692538,  # for x3[5]
    0.0291896977564758,  # for x3[6]
    0.0323732024672028,  # for x3[7]
    0.0347830989503651,  # for x3[8]
    0.0364122207313518,  # for x3[9]
    0.0372538755030477,  # for x3[10]
)

comptime w87b_kronrod_weights: StaticTuple[Float64, 23] = StaticTuple[
    Float64, 23
](
    0.0002741455637621,  # for x4[0]
    0.0018071241550579,  # for x4[1]
    0.0040968692827592,  # for x4[2]
    0.0067582900518474,  # for x4[3]
    0.0095499576722016,  # for x4[4]
    0.0123294476522449,  # for x4[5]
    0.0150104473463890,  # for x4[6]
    0.0175489679862432,  # for x4[7]
    0.0199380377864409,  # for x4[8]
    0.0221949359610123,  # for x4[9]
    0.0243391471260008,  # for x4[10]
    0.0263745054148392,  # for x4[11]
    0.0282869107887712,  # for x4[12]
    0.0300525811280927,  # for x4[13]
    0.0316467513714399,  # for x4[14]
    0.0330504134199785,  # for x4[15]
    0.0342550997042261,  # for x4[16]
    0.03526241266015668,  # for x4[17]
    0.0360769896228887,  # for x4[18]
    0.0366986044984561,  # for x4[19]
    0.0371205492698326,  # for x4[20]
    0.0373342287519350,  # for x4[21]
    0.0373610737626790,  # center point (x=0)
)


# ===----------------------------------------------------------------------=== #
# Complete Gauss-Kronrod Rules (for QAGS algo, this is the better format)
# ===----------------------------------------------------------------------=== #

# -----------------------------------------------------------------------------
# GK15: 15-point Gauss-Kronrod (7-point Gauss + 8 Kronrod extensions)
# Standard rule used in QAGS/QAG
# -----------------------------------------------------------------------------
comptime gk15_nodes: StaticTuple[Float64, 8] = StaticTuple[Float64, 8](
    0.0000000000000000,  # 0: center (Gauss)
    0.2077849550078985,  # 1: ± (Kronrod)
    0.4058451513773972,  # 2: ± (Gauss)
    0.5860872354676911,  # 3: ± (Kronrod)
    0.7415311855993944,  # 4: ± (Gauss)
    0.8648644233597691,  # 5: ± (Kronrod)
    0.9491079123427585,  # 6: ± (Gauss)
    0.9914553711208126,  # 7: ± (Kronrod)
)

comptime gk15_kronrod_weights: StaticTuple[Float64, 8] = StaticTuple[
    Float64, 8
](
    0.2094821410847278,  # 0: center
    0.2044329400752989,  # 1: ±0.2077849550078985
    0.1903505780647854,  # 2: ±0.4058451513773972 (Gauss)
    0.1690047266392679,  # 3: ±0.5860872354676911
    0.1406532597155259,  # 4: ±0.7415311855993944 (Gauss)
    0.1047900103222502,  # 5: ±0.8648644233597691
    0.0630920926299786,  # 6: ±0.9491079123427585 (Gauss)
    0.0229353220105292,  # 7: ±0.9914553711208126
)

comptime gk15_gauss_weights: StaticTuple[Float64, 4] = StaticTuple[Float64, 4](
    0.4179591836734694,  # 0: center (0.0) - note: Gauss uses double weight
    0.3818300505051189,  # 2: ±0.4058451513773972
    0.2797053914892767,  # 4: ±0.7415311855993944
    0.1294849661688697,  # 6: ±0.9491079123427585
)

# -----------------------------------------------------------------------------
# GK21: 21-point Gauss-Kronrod (10-point Gauss + 11 Kronrod extensions)
# -----------------------------------------------------------------------------
comptime gk21_nodes: StaticTuple[Float64, 11] = StaticTuple[Float64, 11](
    0.0000000000000000,  # 0: center (Gauss)
    0.1488743389816312,  # 1: ± (Gauss)
    0.2943928627014602,  # 2: ± (Kronrod)
    0.4333953941292472,  # 3: ± (Gauss)
    0.5627571346686047,  # 4: ± (Kronrod)
    0.6794095682990244,  # 5: ± (Gauss)
    0.7808177265864169,  # 6: ± (Kronrod)
    0.8650633666889845,  # 7: ± (Gauss)
    0.9301574913557082,  # 8: ± (Kronrod)
    0.9739065285171717,  # 9: ± (Gauss)
    0.9956571630258081,  # 10: ± (Kronrod)
)

comptime gk21_kronrod_weights: StaticTuple[Float64, 11] = StaticTuple[
    Float64, 11
](
    0.1494455540029169,  # 0: center
    0.1477391049013385,  # 1: ±0.1488743389816312 (Gauss)
    0.1427759385770601,  # 2: ±0.2943928627014602
    0.1347092173114733,  # 3: ±0.4333953941292472 (Gauss)
    0.1234919762620659,  # 4: ±0.5627571346686047
    0.1093871588022976,  # 5: ±0.6794095682990244 (Gauss)
    0.0931254545836976,  # 6: ±0.7808177265864169
    0.0750396748109200,  # 7: ±0.8650633666889845 (Gauss)
    0.0547558965743520,  # 8: ±0.9301574913557082
    0.0325581623079647,  # 9: ±0.9739065285171717 (Gauss)
    0.011694638867371874,  # 10: ±0.9956571630258081
)

comptime gk21_gauss_weights: StaticTuple[Float64, 5] = StaticTuple[Float64, 5](
    0.2955242247147529,  # 1: ±0.1488743389816312
    0.2692667193099964,  # 3: ±0.4333953941292472
    0.2190863625159820,  # 5: ±0.6794095682990244
    0.1494513491505806,  # 7: ±0.8650633666889845
    0.0666713443086881,  # 9: ±0.9739065285171717
)

# -----------------------------------------------------------------------------
# GK43: 43-point Gauss-Kronrod (21-point GK + 22 Kronrod extensions)
# -----------------------------------------------------------------------------
comptime gk43_nodes: StaticTuple[Float64, 22] = StaticTuple[Float64, 22](
    0.0000000000000000,  # 0: center
    0.0746506174613833,  # 1: ± (Kronrod)
    0.1488743389816312,  # 2: ± (from GK21)
    0.2222549197766013,  # 3: ± (Kronrod)
    0.2943928627014602,  # 4: ± (from GK21)
    0.3649016613465808,  # 5: ± (Kronrod)
    0.4333953941292472,  # 6: ± (from GK21)
    0.4994795740710565,  # 7: ± (Kronrod)
    0.5627571346686047,  # 8: ± (from GK21)
    0.6228479705377252,  # 9: ± (Kronrod)
    0.6794095682990244,  # 10: ± (from GK21)
    0.7321483889893050,  # 11: ± (Kronrod)
    0.7808177265864169,  # 12: ± (from GK21)
    0.8251983149831142,  # 13: ± (Kronrod)
    0.8650633666889845,  # 14: ± (from GK21)
    0.9001486957483283,  # 15: ± (Kronrod)
    0.9301574913557082,  # 16: ± (from GK21)
    0.9548079348142663,  # 17: ± (Kronrod)
    0.9739065285171717,  # 18: ± (from GK21)
    0.9874334029080889,  # 19: ± (Kronrod)
    0.9956571630258081,  # 20: ± (from GK21)
    0.9993333609019321,  # 21: ± (Kronrod)
)

comptime gk43_kronrod_weights: StaticTuple[Float64, 22] = StaticTuple[
    Float64, 22
](
    0.0747221475174030,  # 0: center
    0.0745077510141751,  # 1: ±0.0746506174613833
    0.0738701996323940,  # 2: ±0.1488743389816312 (from GK21)
    0.0728244414718332,  # 3: ±0.2222549197766013
    0.0713872672686934,  # 4: ±0.2943928627014602 (from GK21)
    0.0695661979123565,  # 5: ±0.3649016613465808
    0.0673554146094781,  # 6: ±0.4333953941292472 (from GK21)
    0.0647464049514459,  # 7: ±0.4994795740710565
    0.0617449952014426,  # 8: ±0.5627571346686047 (from GK21)
    0.0583793955426193,  # 9: ±0.6228479705377252
    0.0546949020582554,  # 10: ±0.6794095682990244 (from GK21)
    0.0507419396001846,  # 11: ±0.7321483889893050
    0.0465608269104288,  # 12: ±0.7808177265864169 (from GK21)
    0.0421631379351918,  # 13: ±0.8251983149831142
    0.0375228761208695,  # 14: ±0.8650633666889845 (from GK21)
    0.0325974639753457,  # 15: ±0.9001486957483283
    0.0273718905932488,  # 16: ±0.9301574913557082 (from GK21)
    0.0218953638677954,  # 17: ±0.9548079348142663
    0.0162967342896666,  # 18: ±0.9739065285171717 (from GK21)
    0.0107986895858917,  # 19: ±0.9874334029080889
    0.0057685560597698,  # 20: ±0.9956571630258081 (from GK21)
    0.0018444776402124,  # 21: ±0.9993333609019321
)

comptime gk43_gauss21_weights: StaticTuple[Float64, 11] = StaticTuple[
    Float64, 11
](
    0.1494455540029169,  # 0: center (0.0)
    0.1477391049013385,  # 2: ±0.1488743389816312
    0.1427759385770601,  # 4: ±0.2943928627014602
    0.1347092173114733,  # 6: ±0.4333953941292472
    0.1234919762620659,  # 8: ±0.5627571346686047
    0.1093871588022976,  # 10: ±0.6794095682990244
    0.0931254545836976,  # 12: ±0.7808177265864169
    0.0750396748109200,  # 14: ±0.8650633666889845
    0.0547558965743520,  # 16: ±0.9301574913557082
    0.0325581623079647,  # 18: ±0.9739065285171717
    0.011694638867371874,  # 20: ±0.9956571630258081
)

# -----------------------------------------------------------------------------
# GK87: 87-point Gauss-Kronrod (43-point GK + 44 Kronrod extensions)
# -----------------------------------------------------------------------------
comptime gk87_nodes: StaticTuple[Float64, 44] = StaticTuple[Float64, 44](
    0.0000000000000000,  # 0: center
    0.0373521233946199,  # 1: ± (Kronrod)
    0.0746506174613833,  # 2: ± (from GK43)
    0.1118422131799075,  # 3: ± (Kronrod)
    0.1488743389816312,  # 4: ± (from GK43)
    0.1856953965683467,  # 5: ± (Kronrod)
    0.2222549197766013,  # 6: ± (from GK43)
    0.2585035592021616,  # 7: ± (Kronrod)
    0.2943928627014602,  # 8: ± (from GK43)
    0.3298748771061883,  # 9: ± (Kronrod)
    0.3649016613465808,  # 10: ± (from GK43)
    0.3994248478592188,  # 11: ± (Kronrod)
    0.4333953941292472,  # 12: ± (from GK43)
    0.4667636230420228,  # 13: ± (Kronrod)
    0.4994795740710565,  # 14: ± (from GK43)
    0.5314936059708319,  # 15: ± (Kronrod)
    0.5627571346686047,  # 16: ± (from GK43)
    0.5932233740579611,  # 17: ± (Kronrod)
    0.6228479705377252,  # 18: ± (from GK43)
    0.6515894665011779,  # 19: ± (Kronrod)
    0.6794095682990244,  # 20: ± (from GK43)
    0.7062732097873218,  # 21: ± (Kronrod)
    0.7321483889893050,  # 22: ± (from GK43)
    0.7570057306854956,  # 23: ± (Kronrod)
    0.7808177265864169,  # 24: ± (from GK43)
    0.8035576580352310,  # 25: ± (Kronrod)
    0.8251983149831142,  # 26: ± (from GK43)
    0.8457107484624157,  # 27: ± (Kronrod)
    0.8650633666889845,  # 28: ± (from GK43)
    0.8832216577713165,  # 29: ± (Kronrod)
    0.9001486957483283,  # 30: ± (from GK43)
    0.9158064146855072,  # 31: ± (Kronrod)
    0.9301574913557082,  # 32: ± (from GK43)
    0.9431676131336706,  # 33: ± (Kronrod)
    0.9548079348142663,  # 34: ± (from GK43)
    0.9650576238583846,  # 35: ± (Kronrod)
    0.9739065285171717,  # 36: ± (from GK43)
    0.9813581635727128,  # 37: ± (Kronrod)
    0.9874334029080889,  # 38: ± (from GK43)
    0.9921754978606872,  # 39: ± (Kronrod)
    0.9956571630258081,  # 40: ± (from GK43)
    0.9979898959866787,  # 41: ± (Kronrod)
    0.9993333609019321,  # 42: ± (from GK43)
    0.9999029772627292,  # 43: ± (Kronrod)
)

comptime gk87_kronrod_weights: StaticTuple[Float64, 44] = StaticTuple[
    Float64, 44
](
    0.0373610737626790,  # 0: center
    0.0373342287519350,  # 1: ±0.0373521233946199
    0.0372538755030477,  # 2: ±0.0746506174613833 (from GK43)
    0.0371205492698326,  # 3: ±0.1118422131799075
    0.0369350998204279,  # 4: ±0.1488743389816312 (from GK43)
    0.0366986044984561,  # 5: ±0.1856953965683467
    0.0364122207313518,  # 6: ±0.2222549197766013 (from GK43)
    0.0360769896228887,  # 7: ±0.2585035592021616
    0.0356936336394188,  # 8: ±0.2943928627014602 (from GK43)
    0.03526241266015668,  # 9: ±0.3298748771061883
    0.0347830989503651,  # 10: ±0.3649016613465808 (from GK43)
    0.0342550997042261,  # 11: ±0.3994248478592188
    0.0336777073116379,  # 12: ±0.4333953941292472 (from GK43)
    0.0330504134199785,  # 13: ±0.4667636230420228
    0.0323732024672028,  # 14: ±0.4994795740710565 (from GK43)
    0.0316467513714399,  # 15: ±0.5314936059708319
    0.0308724976117134,  # 16: ±0.5627571346686047 (from GK43)
    0.0300525811280927,  # 17: ±0.5932233740579611
    0.0291896977564758,  # 18: ±0.6228479705377252 (from GK43)
    0.0282869107887712,  # 19: ±0.6515894665011779
    0.0273474510500523,  # 20: ±0.6794095682990244 (from GK43)
    0.0263745054148392,  # 21: ±0.7062732097873218
    0.0253709697692538,  # 22: ±0.7321483889893050 (from GK43)
    0.0243391471260008,  # 23: ±0.7570057306854956
    0.0232804135028883,  # 24: ±0.7808177265864169 (from GK43)
    0.0221949359610123,  # 25: ±0.8035576580352310
    0.0210815688892038,  # 26: ±0.8251983149831142 (from GK43)
    0.0199380377864409,  # 27: ±0.8457107484624157
    0.0187614382015628,  # 28: ±0.8650633666889845 (from GK43)
    0.0175489679862432,  # 29: ±0.8832216577713165
    0.0162987316967873,  # 30: ±0.9001486957483283 (from GK43)
    0.0150104473463890,  # 31: ±0.9158064146855072
    0.0136859460227127,  # 32: ±0.9301574913557082 (from GK43)
    0.0123294476522449,  # 33: ±0.9431676131336706
    0.0109476796011189,  # 34: ±0.9548079348142663 (from GK43)
    0.0095499576722016,  # 35: ±0.9650576238583846
    0.0081483773841492,  # 36: ±0.9739065285171717 (from GK43)
    0.0067582900518474,  # 37: ±0.9813581635727128
    0.0053992802193005,  # 38: ±0.9874334029080889 (from GK43)
    0.0040968692827592,  # 39: ±0.9921754978606872
    0.0028848724302115,  # 40: ±0.9956571630258081 (from GK43)
    0.0018071241550579,  # 41: ±0.9979898959866787
    0.0009152833452022,  # 42: ±0.9993333609019321 (from GK43)
    0.0002741455637621,  # 43: ±0.9999029772627292
)

comptime gk87_gauss43_weights: StaticTuple[Float64, 22] = StaticTuple[
    Float64, 22
](
    0.0747221475174030,  # 0: center (0.0)
    0.0745077510141751,  # 2: ±0.0746506174613833
    0.0738701996323940,  # 4: ±0.1488743389816312
    0.0728244414718332,  # 6: ±0.2222549197766013
    0.0713872672686934,  # 8: ±0.2943928627014602
    0.0695661979123565,  # 10: ±0.3649016613465808
    0.0673554146094781,  # 12: ±0.4333953941292472
    0.0647464049514459,  # 14: ±0.4994795740710565
    0.0617449952014426,  # 16: ±0.5627571346686047
    0.0583793955426193,  # 18: ±0.6228479705377252
    0.0546949020582554,  # 20: ±0.6794095682990244
    0.0507419396001846,  # 22: ±0.7321483889893050
    0.0465608269104288,  # 24: ±0.7808177265864169
    0.0421631379351918,  # 26: ±0.8251983149831142
    0.0375228761208695,  # 28: ±0.8650633666889845
    0.0325974639753457,  # 30: ±0.9001486957483283
    0.0273718905932488,  # 32: ±0.9301574913557082
    0.0218953638677954,  # 34: ±0.9548079348142663
    0.0162967342896666,  # 36: ±0.9739065285171717
    0.0107986895858917,  # 38: ±0.9874334029080889
    0.0057685560597698,  # 40: ±0.9956571630258081
    0.0018444776402124,  # 42: ±0.9993333609019321
)


# For each Gauss polynomial P_n the extension Q_(n+1) is monic and
# orthogonal against x^k P_n on [-1, 1] for k = 0, ..., n-1. The combined
# roots give the Kronrod nodes. Weights match the even polynomial moments.
# Generated at 115 decimal digits and rounded to Float64.

# Gauss 15 / Kronrod 31. Nodes start at zero and increase toward one.
comptime gk31_nodes = StaticTuple[Float64, 16](
    0.0,
    0.1011420669187175,
    0.20119409399743451,
    0.29918000715316884,
    0.3941513470775634,
    0.4850818636402397,
    0.5709721726085388,
    0.650996741297417,
    0.7244177313601701,
    0.790418501442466,
    0.8482065834104272,
    0.8972645323440819,
    0.937273392400706,
    0.9677390756791391,
    0.9879925180204854,
    0.9980022986933971,
)

comptime gk31_kronrod_weights = StaticTuple[Float64, 16](
    0.10133000701479154,
    0.10076984552387559,
    0.09917359872179196,
    0.09664272698362368,
    0.09312659817082532,
    0.08856444305621176,
    0.08308050282313302,
    0.07684968075772038,
    0.06985412131872826,
    0.06200956780067064,
    0.05348152469092809,
    0.04458975132476488,
    0.03534636079137585,
    0.02546084732671532,
    0.015007947329316122,
    0.005377479872923349,
)

comptime gk31_gauss_weights = StaticTuple[Float64, 8](
    0.2025782419255613,
    0.19843148532711158,
    0.1861610000155622,
    0.16626920581699392,
    0.13957067792615432,
    0.10715922046717194,
    0.07036604748810812,
    0.03075324199611727,
)


# Gauss 20 / Kronrod 41. Nodes start at zero and increase toward one.
comptime gk41_nodes = StaticTuple[Float64, 21](
    0.0,
    0.07652652113349734,
    0.15260546524092267,
    0.22778585114164507,
    0.301627868114913,
    0.37370608871541955,
    0.4435931752387251,
    0.5108670019508271,
    0.5751404468197103,
    0.636053680726515,
    0.6932376563347514,
    0.7463319064601508,
    0.7950414288375512,
    0.8391169718222188,
    0.878276811252282,
    0.912234428251326,
    0.9408226338317548,
    0.9639719272779138,
    0.9815078774502503,
    0.9931285991850949,
    0.9988590315882777,
)

comptime gk41_kronrod_weights = StaticTuple[Float64, 21](
    0.07660071191799965,
    0.07637786767208074,
    0.07570449768455667,
    0.07458287540049918,
    0.07303069033278667,
    0.07105442355344407,
    0.06864867292852161,
    0.06583459713361842,
    0.06265323755478117,
    0.05911140088063957,
    0.05519510534828599,
    0.05094457392372869,
    0.04643482186749767,
    0.041668873327973685,
    0.036600169758200796,
    0.0312873067770328,
    0.02588213360495116,
    0.020388373461266523,
    0.014626169256971253,
    0.008600269855642943,
    0.0030735837185205317,
)

comptime gk41_gauss_weights = StaticTuple[Float64, 10](
    0.15275338713072584,
    0.14917298647260374,
    0.14209610931838204,
    0.13168863844917664,
    0.11819453196151841,
    0.10193011981724044,
    0.08327674157670475,
    0.06267204833410907,
    0.04060142980038694,
    0.017614007139152118,
)


# Gauss 25 / Kronrod 51. Nodes start at zero and increase toward one.
comptime gk51_nodes = StaticTuple[Float64, 26](
    0.0,
    0.06154448300568508,
    0.1228646926107104,
    0.1837189394210489,
    0.24386688372098844,
    0.30308953893110785,
    0.36117230580938786,
    0.4178853821930377,
    0.473002731445715,
    0.5263252843347191,
    0.577662930241223,
    0.6268100990103174,
    0.6735663684734684,
    0.7177664068130843,
    0.7592592630373576,
    0.7978737979985001,
    0.833442628760834,
    0.8658470652932756,
    0.8949919978782753,
    0.9207471152817016,
    0.9429745712289743,
    0.9616149864258425,
    0.9766639214595175,
    0.9880357945340772,
    0.9955569697904981,
    0.9992621049926098,
)

comptime gk51_kronrod_weights = StaticTuple[Float64, 26](
    0.061580818067832936,
    0.061471189871425316,
    0.061128509717053046,
    0.06053945537604586,
    0.05972034032417406,
    0.058689680022394206,
    0.057437116361567835,
    0.055950811220412316,
    0.05425112988854549,
    0.05236288580640747,
    0.05027767908071567,
    0.04798253713883671,
    0.04550291304992179,
    0.04287284502017005,
    0.04008382550403238,
    0.03711627148341554,
    0.034002130274329335,
    0.030792300167387487,
    0.02747531758785174,
    0.024009945606953215,
    0.020435371145882834,
    0.0168478177091283,
    0.013236229195571676,
    0.009473973386174152,
    0.005561932135356714,
    0.001987383892330316,
)

comptime gk51_gauss_weights = StaticTuple[Float64, 13](
    0.12317605372671545,
    0.12224244299031004,
    0.11945576353578477,
    0.11485825914571164,
    0.10851962447426365,
    0.10053594906705064,
    0.09102826198296365,
    0.08014070033500102,
    0.06803833381235691,
    0.054904695975835194,
    0.040939156701306316,
    0.026354986615032137,
    0.011393798501026288,
)


# Gauss 30 / Kronrod 61. Nodes start at zero and increase toward one.
comptime gk61_nodes = StaticTuple[Float64, 31](
    0.0,
    0.0514718425553177,
    0.10280693796673702,
    0.15386991360858354,
    0.20452511668230988,
    0.25463692616788985,
    0.30407320227362505,
    0.3527047255308781,
    0.4004012548303944,
    0.44703376953808915,
    0.49248046786177857,
    0.5366241481420199,
    0.5793452358263617,
    0.6205261829892429,
    0.6600610641266269,
    0.6978504947933158,
    0.7337900624532268,
    0.7677774321048262,
    0.799727835821839,
    0.8295657623827684,
    0.8572052335460612,
    0.8825605357920527,
    0.9055733076999078,
    0.9262000474292743,
    0.94437444474856,
    0.9600218649683075,
    0.9731163225011262,
    0.9836681232797472,
    0.9916309968704046,
    0.9968934840746495,
    0.9994844100504906,
)

comptime gk61_kronrod_weights = StaticTuple[Float64, 31](
    0.05149472942945157,
    0.05142612853745902,
    0.051221547849258774,
    0.05088179589874961,
    0.05040592140278235,
    0.04979568342707421,
    0.04905543455502978,
    0.04818586175708713,
    0.04718554656929915,
    0.04605923827100699,
    0.04481480013316266,
    0.04345253970135607,
    0.041969810215164244,
    0.040374538951535956,
    0.038678945624727595,
    0.03688236465182123,
    0.034979338028060025,
    0.03298144705748372,
    0.030907257562387762,
    0.02875404876504129,
    0.0265099548823331,
    0.0241911620780806,
    0.021828035821609193,
    0.019414141193942382,
    0.01692088918905327,
    0.014369729507045804,
    0.011823015253496341,
    0.009273279659517764,
    0.0066307039159312926,
    0.003890461127099884,
    0.0013890136986770077,
)

comptime gk61_gauss_weights = StaticTuple[Float64, 15](
    0.10285265289355884,
    0.1017623897484055,
    0.09959342058679527,
    0.09636873717464425,
    0.09212252223778612,
    0.08689978720108298,
    0.08075589522942021,
    0.0737559747377052,
    0.06597422988218049,
    0.057493156217619065,
    0.04840267283059405,
    0.03879919256962705,
    0.02878470788332337,
    0.01846646831109096,
    0.007968192496166605,
)
