# ===----------------------------------------------------------------------=== #
# SciJo: Integrate module for Mojo
# Distributed under the Apache 2.0 License.
# ===----------------------------------------------------------------------=== #
"""ODE Solver Utility (`scijo.integrate.ode_utility`)
=====================================================
Shared infrastructure for `scijo.integrate.solve_ivp`: method coefficient
tables, the `OdeResult` and `OdeSolution` result types, input validation,
initial step selection, the finite-difference Jacobian used by the stiff
solvers, and the trajectory recorder that turns accepted steps into `t_eval`
samples and dense-output segments.

Dense output
------------
Every method describes an accepted step `[t_old, t_new]` by one polynomial
in the normalized time `x = (t - t_old) / h`, `h = t_new - t_old`:

    y(t_old + x h) = y0 + sum_{p=1}^{P} Q[:, p-1] x^p

so `OdeSolution` evaluates all five methods with the same Horner loop.

References
----------
- Dormand, J. R.; Prince, P. J. (1980). "A family of embedded Runge-Kutta
  formulae." J. Comput. Appl. Math. 6(1), 19-26.
- Bogacki, P.; Shampine, L. F. (1989). "A 3(2) pair of Runge-Kutta
  formulas." Appl. Math. Lett. 2(4), 321-325.
- Shampine, L. F. (1986). "Some practical Runge-Kutta formulas." Math.
  Comp. 46(173), 135-150 (RK45 dense output).
- Hairer, E.; Norsett, S. P.; Wanner, G. (1993). "Solving Ordinary
  Differential Equations I: Nonstiff Problems", 2nd ed., Springer:
  section II.4 (initial step size), section II.5 and the DOP853 code
  (8(5,3) pair with 7th-order dense output).
- Hairer, E.; Wanner, G. (1996). "Solving Ordinary Differential Equations
  II: Stiff and Differential-Algebraic Problems", 2nd ed., Springer,
  section IV.8 (RADAU5).
- Shampine, L. F.; Reichelt, M. W. (1997). "The MATLAB ODE Suite." SIAM J.
  Sci. Comput. 18(1), 1-22 (NDF/BDF coefficients, Table 1).
"""

# ===----------------------------------------------------------------------=== #
# Stdlib
# ===----------------------------------------------------------------------=== #
from std.math import (
    isfinite,
    pow,
    sqrt,
)
from std.sys import size_of
from std.utils import StaticTuple
from std.utils.numerics import inf

# ===----------------------------------------------------------------------=== #
# External
# ===----------------------------------------------------------------------=== #
from numojo.core import Shape
from numojo.core.ndarray import NDArray
from numojo.routines.creation import (
    empty,
    zeros,
)

# ===----------------------------------------------------------------------=== #
# SciJo
# ===----------------------------------------------------------------------=== #
from scijo.errors import ScijoError
from scijo.integrate.utility import machine_epsilon

# ===----------------------------------------------------------------------=== #
# Dormand-Prince (RK45) Butcher tableau
# ===----------------------------------------------------------------------=== #
# 7-stage, FSAL (first-same-as-last): the 7th stage derivative at the
# accepted point is exactly the derivative needed as stage 1 of the next
# step, so it is reused rather than recomputed.

comptime RK45_C2: Float64 = 1.0 / 5.0
comptime RK45_C3: Float64 = 3.0 / 10.0
comptime RK45_C4: Float64 = 4.0 / 5.0
comptime RK45_C5: Float64 = 8.0 / 9.0
comptime RK45_C6: Float64 = 1.0
comptime RK45_C7: Float64 = 1.0

comptime RK45_A21: Float64 = 1.0 / 5.0

comptime RK45_A31: Float64 = 3.0 / 40.0
comptime RK45_A32: Float64 = 9.0 / 40.0

comptime RK45_A41: Float64 = 44.0 / 45.0
comptime RK45_A42: Float64 = -56.0 / 15.0
comptime RK45_A43: Float64 = 32.0 / 9.0

comptime RK45_A51: Float64 = 19372.0 / 6561.0
comptime RK45_A52: Float64 = -25360.0 / 2187.0
comptime RK45_A53: Float64 = 64448.0 / 6561.0
comptime RK45_A54: Float64 = -212.0 / 729.0

comptime RK45_A61: Float64 = 9017.0 / 3168.0
comptime RK45_A62: Float64 = -355.0 / 33.0
comptime RK45_A63: Float64 = 46732.0 / 5247.0
comptime RK45_A64: Float64 = 49.0 / 176.0
comptime RK45_A65: Float64 = -5103.0 / 18656.0

comptime RK45_A71: Float64 = 35.0 / 384.0
comptime RK45_A72: Float64 = 0.0
comptime RK45_A73: Float64 = 500.0 / 1113.0
comptime RK45_A74: Float64 = 125.0 / 192.0
comptime RK45_A75: Float64 = -2187.0 / 6784.0
comptime RK45_A76: Float64 = 11.0 / 84.0

# 5th-order solution weights (identical to row 7 of A, by construction).
comptime RK45_B1: Float64 = RK45_A71
comptime RK45_B2: Float64 = RK45_A72
comptime RK45_B3: Float64 = RK45_A73
comptime RK45_B4: Float64 = RK45_A74
comptime RK45_B5: Float64 = RK45_A75
comptime RK45_B6: Float64 = RK45_A76

# Local error weights, `e = b - b*` (b* is the embedded 4th-order solution).
comptime RK45_E1: Float64 = 71.0 / 57600.0
comptime RK45_E2: Float64 = 0.0
comptime RK45_E3: Float64 = -71.0 / 16695.0
comptime RK45_E4: Float64 = 71.0 / 1920.0
comptime RK45_E5: Float64 = -17253.0 / 339200.0
comptime RK45_E6: Float64 = 22.0 / 525.0
comptime RK45_E7: Float64 = -1.0 / 40.0

# Step-size controller constants (Dormand-Prince error order is 4; SciPy's
# own `_ivp/rk.py` uses the same safety/clamp values).
comptime RK45_ERROR_EXPONENT: Float64 = -1.0 / 5.0
comptime RK45_SAFETY: Float64 = 0.9
comptime RK45_MIN_FACTOR: Float64 = 0.2
comptime RK45_MAX_FACTOR: Float64 = 10.0

# Row-major tables of the same tableau for the generic explicit-RK stepper.
comptime RK45_C: StaticTuple[Float64, 6] = StaticTuple[Float64, 6](
    0.0, RK45_C2, RK45_C3, RK45_C4, RK45_C5, RK45_C6
)
comptime RK45_A: StaticTuple[Float64, 36] = StaticTuple[Float64, 36](
    # fmt: off
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    RK45_A21, 0.0, 0.0, 0.0, 0.0, 0.0,
    RK45_A31, RK45_A32, 0.0, 0.0, 0.0, 0.0,
    RK45_A41, RK45_A42, RK45_A43, 0.0, 0.0, 0.0,
    RK45_A51, RK45_A52, RK45_A53, RK45_A54, 0.0, 0.0,
    RK45_A61, RK45_A62, RK45_A63, RK45_A64, RK45_A65, 0.0,
    # fmt: on
)
comptime RK45_B: StaticTuple[Float64, 6] = StaticTuple[Float64, 6](
    RK45_B1, RK45_B2, RK45_B3, RK45_B4, RK45_B5, RK45_B6
)
comptime RK45_E: StaticTuple[Float64, 7] = StaticTuple[Float64, 7](
    RK45_E1, RK45_E2, RK45_E3, RK45_E4, RK45_E5, RK45_E6, RK45_E7
)

# ===----------------------------------------------------------------------=== #
# Bogacki-Shampine (RK23) Butcher tableau
# ===----------------------------------------------------------------------=== #
# Bogacki & Shampine (1989): 4 stages, FSAL, 3rd-order propagated solution
# with an embedded 2nd-order estimate.

comptime RK23_C: StaticTuple[Float64, 3] = StaticTuple[Float64, 3](
    0.0, 1.0 / 2.0, 3.0 / 4.0
)
comptime RK23_A: StaticTuple[Float64, 9] = StaticTuple[Float64, 9](
    # fmt: off
    0.0, 0.0, 0.0,
    1.0 / 2.0, 0.0, 0.0,
    0.0, 3.0 / 4.0, 0.0,
    # fmt: on
)
comptime RK23_B: StaticTuple[Float64, 3] = StaticTuple[Float64, 3](
    2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0
)
# `b - b*` with the embedded 2nd-order weights b* = [7/24, 1/4, 1/3, 1/8].
comptime RK23_E: StaticTuple[Float64, 4] = StaticTuple[Float64, 4](
    -5.0 / 72.0, 1.0 / 12.0, 1.0 / 9.0, -1.0 / 8.0
)
comptime RK23_ERROR_EXPONENT: Float64 = -1.0 / 3.0

# ===----------------------------------------------------------------------=== #
# Dense-output and DOP853 tables
# ===----------------------------------------------------------------------=== #
# RK45_P: Shampine (1986) 4th-order continuous extension of Dormand-Prince.
# RK23_P: the cubic Hermite interpolant through (y_old, f_old, y_new, f_new)
#   written in terms of the stages (Q = h K^T P).
# DOP853_*: Hairer, Norsett & Wanner's DOP853 (HNW I, section II.5 and the
#   dop853.f code), transcribed as float64 literals. Verified here by
#   measured convergence orders: 8 (solution), 6 and 4 (local E5 / E3
#   error estimates), and 8 (local error of the 7th-order dense output).

# Shampine (1986) 4th-order dense output, 7 stages x 4 powers (row-major).
comptime RK45_P: StaticTuple[Float64, 28] = StaticTuple[Float64, 28](
    1.0,
    -2.8535800653862835,
    3.0717434641059005,
    -1.1270175653862835,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    4.023133379230305,
    -6.249321565289,
    2.675424484351598,
    0.0,
    -3.7324019615885042,
    10.068970589843675,
    -5.685526961588504,
    0.0,
    2.5548038301849423,
    -6.399112377351017,
    3.5219323679207912,
    0.0,
    -1.3744241142186024,
    3.272657752246729,
    -1.7672812570757455,
    0.0,
    1.3824689317781436,
    -3.764937863556287,
    2.382468931778144,
)

# Cubic Hermite dense output for Bogacki-Shampine, 4 stages x 3 powers.
comptime RK23_P: StaticTuple[Float64, 12] = StaticTuple[Float64, 12](
    1.0,
    -1.3333333333333333,
    0.5555555555555556,
    0.0,
    1.0,
    -0.6666666666666666,
    0.0,
    1.3333333333333333,
    -0.8888888888888888,
    0.0,
    -1.0,
    1.0,
)

# Nodes c_1..c_16 (12 main stages, 13 = FSAL, 14-16 dense-output stages).
comptime DOP853_C: StaticTuple[Float64, 16] = StaticTuple[Float64, 16](
    0.0,
    0.05260015195876773,
    0.0789002279381516,
    0.1183503419072274,
    0.2816496580927726,
    0.3333333333333333,
    0.25,
    0.3076923076923077,
    0.6512820512820513,
    0.6,
    0.8571428571428571,
    1.0,
    1.0,
    0.1,
    0.2,
    0.7777777777777778,
)

# Stage matrix a_ij, 16 x 16 row-major (strictly lower triangular).
comptime DOP853_A: StaticTuple[Float64, 256] = StaticTuple[Float64, 256](
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.05260015195876773,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0197250569845379,
    0.0591751709536137,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.02958758547680685,
    0.0,
    0.08876275643042054,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.2413651341592667,
    0.0,
    -0.8845494793282861,
    0.924834003261792,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.037037037037037035,
    0.0,
    0.0,
    0.17082860872947386,
    0.12546768756682242,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.037109375,
    0.0,
    0.0,
    0.17025221101954405,
    0.06021653898045596,
    -0.017578125,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.03709200011850479,
    0.0,
    0.0,
    0.17038392571223998,
    0.10726203044637328,
    -0.015319437748624402,
    0.008273789163814023,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.6241109587160757,
    0.0,
    0.0,
    -3.3608926294469414,
    -0.868219346841726,
    27.59209969944671,
    20.154067550477894,
    -43.48988418106996,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.47766253643826434,
    0.0,
    0.0,
    -2.4881146199716677,
    -0.590290826836843,
    21.230051448181193,
    15.279233632882423,
    -33.28821096898486,
    -0.020331201708508627,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    -0.9371424300859873,
    0.0,
    0.0,
    5.186372428844064,
    1.0914373489967295,
    -8.149787010746927,
    -18.52006565999696,
    22.739487099350505,
    2.4936055526796523,
    -3.0467644718982196,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    2.273310147516538,
    0.0,
    0.0,
    -10.53449546673725,
    -2.0008720582248625,
    -17.9589318631188,
    27.94888452941996,
    -2.8589982771350235,
    -8.87285693353063,
    12.360567175794303,
    0.6433927460157636,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.054293734116568765,
    0.0,
    0.0,
    0.0,
    0.0,
    4.450312892752409,
    1.8915178993145003,
    -5.801203960010585,
    0.3111643669578199,
    -0.1521609496625161,
    0.20136540080403034,
    0.04471061572777259,
    0.0,
    0.0,
    0.0,
    0.0,
    0.056167502283047954,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.25350021021662483,
    -0.2462390374708025,
    -0.12419142326381637,
    0.15329179827876568,
    0.00820105229563469,
    0.007567897660545699,
    -0.008298,
    0.0,
    0.0,
    0.0,
    0.03183464816350214,
    0.0,
    0.0,
    0.0,
    0.0,
    0.028300909672366776,
    0.053541988307438566,
    -0.05492374857139099,
    0.0,
    0.0,
    -0.00010834732869724932,
    0.0003825710908356584,
    -0.00034046500868740456,
    0.1413124436746325,
    0.0,
    0.0,
    -0.42889630158379194,
    0.0,
    0.0,
    0.0,
    0.0,
    -4.697621415361164,
    7.683421196062599,
    4.06898981839711,
    0.3567271874552811,
    0.0,
    0.0,
    0.0,
    -0.0013990241651590145,
    2.9475147891527724,
    -9.15095847217987,
    0.0,
)

# 8th-order solution weights b_1..b_12.
comptime DOP853_B: StaticTuple[Float64, 12] = StaticTuple[Float64, 12](
    0.054293734116568765,
    0.0,
    0.0,
    0.0,
    0.0,
    4.450312892752409,
    1.8915178993145003,
    -5.801203960010585,
    0.3111643669578199,
    -0.1521609496625161,
    0.20136540080403034,
    0.04471061572777259,
)

# 3rd-order error weights (13 stages, including FSAL).
comptime DOP853_E3: StaticTuple[Float64, 13] = StaticTuple[Float64, 13](
    -0.18980075407240762,
    0.0,
    0.0,
    0.0,
    0.0,
    4.450312892752409,
    1.8915178993145003,
    -5.801203960010585,
    -0.4226823213237919,
    -0.1521609496625161,
    0.20136540080403034,
    0.02265179219836082,
    0.0,
)

# 5th-order error weights (13 stages, including FSAL).
comptime DOP853_E5: StaticTuple[Float64, 13] = StaticTuple[Float64, 13](
    0.01312004499419488,
    0.0,
    0.0,
    0.0,
    0.0,
    -1.2251564463762044,
    -0.4957589496572502,
    1.6643771824549864,
    -0.35032884874997366,
    0.3341791187130175,
    0.08192320648511571,
    -0.022355307863886294,
    0.0,
)

# Dense-output weights for F[3..6], 4 x 16 row-major.
comptime DOP853_D: StaticTuple[Float64, 64] = StaticTuple[Float64, 64](
    -8.428938276109013,
    0.0,
    0.0,
    0.0,
    0.0,
    0.5667149535193777,
    -3.0689499459498917,
    2.38466765651207,
    2.117034582445028,
    -0.871391583777973,
    2.2404374302607883,
    0.6315787787694688,
    -0.08899033645133331,
    18.148505520854727,
    -9.194632392478356,
    -4.436036387594894,
    10.427508642579134,
    0.0,
    0.0,
    0.0,
    0.0,
    242.28349177525817,
    165.20045171727028,
    -374.5467547226902,
    -22.113666853125306,
    7.733432668472264,
    -30.674084731089398,
    -9.332130526430229,
    15.697238121770845,
    -31.139403219565178,
    -9.35292435884448,
    35.81684148639408,
    19.985053242002433,
    0.0,
    0.0,
    0.0,
    0.0,
    -387.0373087493518,
    -189.17813819516758,
    527.8081592054236,
    -11.57390253995963,
    6.8812326946963,
    -1.0006050966910838,
    0.7777137798053443,
    -2.778205752353508,
    -60.19669523126412,
    84.32040550667716,
    11.99229113618279,
    -25.69393346270375,
    0.0,
    0.0,
    0.0,
    0.0,
    -154.18974869023643,
    -231.5293791760455,
    357.6391179106141,
    93.40532418362432,
    -37.45832313645163,
    104.0996495089623,
    29.8402934266605,
    -43.53345659001114,
    96.32455395918828,
    -39.17726167561544,
    -149.72683625798564,
)

# Transformation T (TI A^-1 T = diag(mu_r, [[a, b], [-b, a]])), row-major.
comptime RADAU_T: StaticTuple[Float64, 9] = StaticTuple[Float64, 9](
    0.09443876248897574,
    -0.14125529502095432,
    0.03002919410514734,
    0.2502131229653337,
    0.20412935229379997,
    -0.38294211275726225,
    1.0,
    0.9999999999999999,
    -0.0,
)

# Inverse transformation TI, row-major.
comptime RADAU_TI: StaticTuple[Float64, 9] = StaticTuple[Float64, 9](
    4.178718591551893,
    0.3276828207610603,
    0.523376445499449,
    -4.178718591551894,
    -0.32768282076106037,
    0.4766235545005511,
    0.5028726349457888,
    -2.5719269498556034,
    0.596039204828225,
)

comptime DOP853_N_STAGES: Int = 12
comptime DOP853_ERROR_EXPONENT: Float64 = -1.0 / 8.0

# Monomial coefficients (powers x^1..x^7) of the nested DOP853 dense-output
# basis: y - y_old = x (F0 + (1-x) (F1 + x (F2 + (1-x) (F3 + x (F4 + (1-x)
# (F5 + x F6)))))), i.e. F_k multiplies
# x, x(1-x), x^2(1-x), x^2(1-x)^2, x^3(1-x)^2, x^3(1-x)^3, x^4(1-x)^3.
comptime DOP853_DENSE_BASIS: StaticTuple[Float64, 49] = StaticTuple[
    Float64, 49
](
    # fmt: off
    1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 1.0, -2.0, 1.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 1.0, -2.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, -3.0, 3.0, -1.0, 0.0,
    0.0, 0.0, 0.0, 1.0, -3.0, 3.0, -1.0,
    # fmt: on
)

# ===----------------------------------------------------------------------=== #
# Radau IIA (order 5) constants
# ===----------------------------------------------------------------------=== #
# Hairer & Wanner (1996) section IV.8. The nodes are the Radau IIA
# collocation points; T / TI block-diagonalize A^{-1} into the real
# eigenvalue RADAU_MU_REAL and the pair RADAU_MU_RE +/- i RADAU_MU_IM.
# T, TI, E and P were re-derived in this project from the collocation
# conditions (A from integrated Lagrange polynomials) and agree with the
# closed forms below and with HW's published values.

comptime RADAU_S6: Float64 = 2.449489742783178098197284
comptime RADAU_C1: Float64 = (4.0 - RADAU_S6) / 10.0
comptime RADAU_C2: Float64 = (4.0 + RADAU_S6) / 10.0
comptime RADAU_C3: Float64 = 1.0
# 3 + 3^(2/3) - 3^(1/3)
comptime RADAU_MU_REAL: Float64 = 3.637834252744495732208418
# 3 + (3^(1/3) - 3^(2/3)) / 2 and (3^(5/6) + 3^(7/6)) / 2; the complex
# system is shifted by MU_RE - i MU_IM in T's sign convention.
comptime RADAU_MU_RE: Float64 = 2.681082873627752133895790
comptime RADAU_MU_IM: Float64 = 3.050430199247410569426377
# Embedded error estimate (HW IV.8 eq. (8.19)-(8.20)) divided by
# gamma0 = 1 / MU_REAL: err = (MU_REAL/h - J)^{-1} (f0 + Z^T E / h).
comptime RADAU_E: StaticTuple[Float64, 3] = StaticTuple[Float64, 3](
    (-13.0 - 7.0 * RADAU_S6) / 3.0,
    (-13.0 + 7.0 * RADAU_S6) / 3.0,
    -1.0 / 3.0,
)
# Collocation polynomial: Q = Z^T P, P = V^{-1} (V[i, p] = c_i^(p+1)),
# stored row-major by stage.
comptime RADAU_P: StaticTuple[Float64, 9] = StaticTuple[Float64, 9](
    13.0 / 3.0 + 7.0 * RADAU_S6 / 3.0,
    -23.0 / 3.0 - 22.0 * RADAU_S6 / 3.0,
    10.0 / 3.0 + 5.0 * RADAU_S6,
    13.0 / 3.0 - 7.0 * RADAU_S6 / 3.0,
    -23.0 / 3.0 + 22.0 * RADAU_S6 / 3.0,
    10.0 / 3.0 - 5.0 * RADAU_S6,
    1.0 / 3.0,
    -8.0 / 3.0,
    10.0 / 3.0,
)
comptime RADAU_NEWTON_MAXITER: Int = 6

# ===----------------------------------------------------------------------=== #
# BDF / NDF constants
# ===----------------------------------------------------------------------=== #
# Shampine & Reichelt (1997), Table 1: NDF kappa for orders 1..5 (kappa_0
# is a placeholder). gamma_k = sum_{j<=k} 1/j.

comptime BDF_MAX_ORDER: Int = 5
comptime BDF_NEWTON_MAXITER: Int = 4
comptime BDF_KAPPA: StaticTuple[Float64, 6] = StaticTuple[Float64, 6](
    0.0, -0.1850, -1.0 / 9.0, -0.0823, -0.0415, 0.0
)

# Controller limits shared by every method (SciPy `_ivp` defaults).
comptime ODE_SAFETY: Float64 = 0.9
comptime ODE_MIN_FACTOR: Float64 = 0.2
comptime ODE_MAX_FACTOR: Float64 = 10.0


# ===----------------------------------------------------------------------=== #
# Cubic Hermite interpolation (kept for callers of `hermite_interp`)
# ===----------------------------------------------------------------------=== #


def hermite_interp[
    dtype: DType
](
    theta: Scalar[dtype],
    h: Scalar[dtype],
    y_old: NDArray[dtype],
    y_new: NDArray[dtype],
    f_old: NDArray[dtype],
    f_new: NDArray[dtype],
) raises -> NDArray[dtype] where dtype.is_floating_point():
    """Interpolates within a step using a cubic Hermite polynomial matching
    `y`/`y'` at both endpoints of the step.

    `solve_ivp` itself now uses each method's own dense output; this helper
    remains available for callers that only hold endpoint data.

    Parameters:
        dtype: The floating-point data type.

    Args:
        theta: Fractional position within the step, in `[0, 1]`.
        h: The step size (`t_new - t_old`).
        y_old: Solution at the start of the step.
        y_new: Solution at the end of the step.
        f_old: `f(t_old, y_old)`.
        f_new: `f(t_new, y_new)`.

    Returns:
        The interpolated solution at `t_old + theta * h`.
    """
    var n = len(y_old)
    var out = empty[dtype](Shape(n))
    var t2 = theta * theta
    var t3 = t2 * theta
    var h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    var h10 = t3 - 2.0 * t2 + theta
    var h01 = -2.0 * t3 + 3.0 * t2
    var h11 = t3 - t2
    for i in range(n):
        out.store(
            i,
            val=h00 * y_old.load(i)
            + h10 * h * f_old.load(i)
            + h01 * y_new.load(i)
            + h11 * h * f_new.load(i),
        )
    return out^


# ===----------------------------------------------------------------------=== #
# Status messages
# ===----------------------------------------------------------------------=== #


def get_ode_error_message(status: Int) -> String:
    """Returns the status message corresponding to a `solve_ivp` status code.

    Args:
        status: Solver status code (`0` = success, `<0` = failure).

    Returns:
        A human-readable description of the status.
    """
    if status == 0:
        return String(
            "The solver successfully reached the end of the integration"
            " interval."
        )
    elif status == -1:
        return String(
            "The solver could not keep local error within tolerance without"
            " the step size underflowing. The problem may be stiffer than"
            " the method can handle, or the tolerances may be too tight."
        )
    elif status == -2:
        return String(
            "The maximum number of steps was reached before the end of the"
            " integration interval. Increase `maxiter` or loosen tolerances."
        )
    elif status == -3:
        return String(
            "A non-finite state, derivative, or Jacobian interrupted"
            " integration."
        )
    else:
        return String("Unknown status code.")


# ===----------------------------------------------------------------------=== #
# Dense output
# ===----------------------------------------------------------------------=== #


struct _DenseSegment[dtype: DType](Copyable, Movable):
    """One accepted step as a polynomial in `x = (t - t_old) / h`.

    Parameters:
        dtype: The floating-point data type.
    """

    var t_old: Scalar[Self.dtype]
    """Start of the step."""
    var t_new: Scalar[Self.dtype]
    """End of the step."""
    var y_old: NDArray[Self.dtype]
    """Constant term of the polynomial (the state at `t_old`), shape `(n,)`."""
    var coeffs: NDArray[Self.dtype]
    """Coefficients of `x^1..x^P`, C-contiguous shape `(n, P)`."""

    def __init__(
        out self,
        t_old: Scalar[Self.dtype],
        t_new: Scalar[Self.dtype],
        var y_old: NDArray[Self.dtype],
        var coeffs: NDArray[Self.dtype],
    ):
        """Assemble a segment.

        Args:
            t_old: Start of the step.
            t_new: End of the step.
            y_old: Constant term, shape `(n,)`.
            coeffs: Monomial coefficients, C-contiguous shape `(n, P)`.
        """
        self.t_old = t_old
        self.t_new = t_new
        self.y_old = y_old^
        self.coeffs = coeffs^

    def eval_into(
        self,
        t: Scalar[Self.dtype],
        mut out: NDArray[Self.dtype],
        offset: Int,
        stride: Int,
    ) raises:
        """Evaluate at time `t` into `out[offset + i * stride]`.

        Args:
            t: Evaluation time (extrapolates outside the step).
            out: Destination buffer (freshly allocated, C-contiguous).
            offset: Index of component 0.
            stride: Distance between consecutive components.
        """
        var h = self.t_new - self.t_old
        var x = (t - self.t_old) / h if h != 0 else Scalar[Self.dtype](0)
        var n = self.y_old.shape[0]
        var order = self.coeffs.shape[1]
        for i in range(n):
            var acc = self.coeffs.unsafe_load(i * order + order - 1)
            for p in range(order - 2, -1, -1):
                acc = acc * x + self.coeffs.unsafe_load(i * order + p)
            out.unsafe_store(
                offset + i * stride, self.y_old.unsafe_load(i) + acc * x
            )


struct OdeSolution[dtype: DType = DType.float64](Copyable, Movable):
    """Continuous dense-output solution returned when `dense_output=True`.

    Holds one polynomial per accepted step. Calling the solution evaluates
    the step containing `t`; times outside `[t_min, t_max]` extrapolate the
    first or last step, as `scipy.integrate.OdeSolution` does.

    Parameters:
        dtype: The floating-point data type.
    """

    var t_min: Scalar[Self.dtype]
    """Smallest time covered by the solution."""
    var t_max: Scalar[Self.dtype]
    """Largest time covered by the solution."""
    var _direction: Scalar[Self.dtype]
    """`+1` for forward integration, `-1` for backward."""
    var _n: Int
    """Number of state components."""
    var _segments: List[_DenseSegment[Self.dtype]]
    """Accepted steps, in integration order."""
    var _y0: NDArray[Self.dtype]
    """Initial state, returned when no step was taken."""

    def __init__(
        out self,
        t0: Scalar[Self.dtype],
        t_end: Scalar[Self.dtype],
        direction: Scalar[Self.dtype],
        var y0: NDArray[Self.dtype],
        var segments: List[_DenseSegment[Self.dtype]],
    ) raises:
        """Assemble a solution from accepted steps.

        Args:
            t0: Initial time.
            t_end: Last time reached.
            direction: `+1` or `-1`.
            y0: Initial state, shape `(n,)`.
            segments: Accepted steps in integration order.
        """
        self.t_min = t0 if t0 < t_end else t_end
        self.t_max = t_end if t0 < t_end else t0
        self._direction = direction
        self._n = y0.shape[0]
        self._y0 = y0^
        self._segments = segments^

    def _eval_into(
        self,
        t: Scalar[Self.dtype],
        mut out: NDArray[Self.dtype],
        offset: Int,
        stride: Int,
    ) raises:
        var count = len(self._segments)
        if count == 0:
            for i in range(self._n):
                out.unsafe_store(offset + i * stride, self._y0.unsafe_load(i))
            return
        # First segment whose end is at or beyond `t` in the integration
        # direction; the last segment extrapolates past the end.
        var lo = 0
        var hi = count - 1
        while lo < hi:
            var mid = (lo + hi) // 2
            if (t - self._segments[mid].t_new) * self._direction <= 0:
                hi = mid
            else:
                lo = mid + 1
        self._segments[lo].eval_into(t, out, offset, stride)

    def __call__(self, t: Scalar[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Evaluate the continuous solution at a single time.

        Args:
            t: Evaluation time.

        Returns:
            The state at `t`, shape `(n,)`.
        """
        var out = zeros[Self.dtype](Shape(self._n))
        self._eval_into(t, out, 0, 1)
        return out^

    def __call__(self, t: NDArray[Self.dtype]) raises -> NDArray[Self.dtype]:
        """Evaluate the continuous solution at a vector of times.

        Args:
            t: Evaluation times, shape `(m,)`.

        Returns:
            States with shape `(n, m)`: column `j` is the state at `t[j]`.

        Raises:
            ScijoError: If `t` is not 1-D.
        """
        if t.ndim != 1:
            raise ScijoError.shape(
                "t expected a 1-D array of times, got ndim=" + String(t.ndim),
                "OdeSolution",
            )
        var m = t.shape[0]
        var out = zeros[Self.dtype](Shape(self._n, m))
        for j in range(m):
            self._eval_into(t.item(j), out, j, m)
        return out^


# ===----------------------------------------------------------------------=== #
# Result type
# ===----------------------------------------------------------------------=== #


struct OdeResult[dtype: DType = DType.float64](Copyable, Movable, Writable):
    """Result structure for initial value problem (ODE) solves.

    Encapsulates the solution trajectory and diagnostic information
    returned by `scijo.integrate.ivp.solve_ivp`.

    Parameters:
        dtype: The floating-point data type. Defaults to DType.float64.
    """

    var t: NDArray[Self.dtype]
    """Output times, of shape `(n_points,)`."""
    var y: NDArray[Self.dtype]
    """Solution values, of shape `(n_states, n_points)`: row `i` is the
    full trajectory of state `i`, column `j` is the state vector at
    `t[j]`."""
    var nfev: Int
    """Number of right-hand-side evaluations used."""
    var njev: Int
    """Number of Jacobian evaluations (0 for explicit Runge-Kutta)."""
    var nlu: Int
    """Number of LU factorizations (0 for explicit Runge-Kutta)."""
    var nsteps: Int
    """Number of steps taken (accepted and rejected)."""
    var success: Bool
    """Whether the solver reached the end of the integration interval."""
    var status: Int
    """Zero on success, -1 on step underflow, -2 on budget exhaustion,
    and -3 on a non-finite state, derivative, or Jacobian."""
    var message: String
    """Human-readable status message."""
    var method: String
    """Canonical name of the method used: `"RK23"`, `"RK45"`, `"DOP853"`,
    `"Radau"`, or `"BDF"`."""
    var sol: Optional[OdeSolution[Self.dtype]]
    """Continuous solution, present only when `dense_output=True`."""

    def __init__(
        out self,
        var t: NDArray[Self.dtype],
        var y: NDArray[Self.dtype],
        nfev: Int,
        nsteps: Int,
        success: Bool,
        status: Int,
        message: String,
        method: String,
        njev: Int = 0,
        nlu: Int = 0,
        var sol: Optional[OdeSolution[Self.dtype]] = None,
    ):
        """Constructs an OdeResult from the outcome of an IVP solve.

        Args:
            t: Output times.
            y: Solution values.
            nfev: Number of right-hand-side evaluations used.
            nsteps: Number of steps taken (accepted and rejected).
            success: Whether the solver reached the end of the interval.
            status: Solver status code.
            message: Human-readable status message.
            method: Name of the method used.
            njev: Number of Jacobian evaluations.
            nlu: Number of LU factorizations.
            sol: Dense-output solution, if requested.
        """
        self.t = t^
        self.y = y^
        self.nfev = nfev
        self.njev = njev
        self.nlu = nlu
        self.nsteps = nsteps
        self.success = success
        self.status = status
        self.message = message
        self.method = method
        self.sol = sol^

    def write_to[W: Writer](self, mut writer: W):
        """Writes a formatted, multi-line report of the result.

        Parameters:
            W: The writer type.

        Args:
            writer: The writer to write the report to.
        """
        try:
            writer.write(
                String(
                    "ODE Solve Result\n"
                    "=================\n"
                    "Status  : {}\n"
                    "Message : {}\n"
                    "Method  : {}\n"
                    "Evals   : {}\n"
                    "Jac evals: {}\n"
                    "LU count: {}\n"
                    "Steps   : {}\n"
                    "t shape : ({},)\n"
                    "y shape : ({}, {})\n"
                ).format(
                    self.status,
                    self.message,
                    self.method,
                    self.nfev,
                    self.njev,
                    self.nlu,
                    self.nsteps,
                    self.t.shape[0],
                    self.y.shape[0],
                    self.y.shape[1],
                )
            )
        except e:
            writer.write("Error displaying OdeResult: " + String(e) + "\n")


# ===----------------------------------------------------------------------=== #
# Shared numerical helpers
# ===----------------------------------------------------------------------=== #


def _all_finite[
    dtype: DType
](values: NDArray[dtype]) raises -> Bool where dtype.is_floating_point():
    for i in range(len(values)):
        if not isfinite(values.load(i)):
            return False
    return True


def _prepare_rhs[
    dtype: DType
](
    mut values: NDArray[dtype], n: Int
) raises -> Bool where dtype.is_floating_point():
    """Check the shape of a callback result, make it contiguous, and report
    whether every entry is finite."""
    if values.ndim != 1 or len(values) != n:
        raise ScijoError.shape(
            "rhs_func must return a vector of length " + String(n),
            "solve_ivp",
        )
    if not values.is_c_contiguous():
        values = values.contiguous()
    return _all_finite(values)


def _select_initial_step[
    dtype: DType,
    F: def(Scalar[dtype], NDArray[dtype]) raises -> NDArray[dtype],
](
    rhs_func: F,
    t0: Scalar[dtype],
    y0: NDArray[dtype],
    f0: NDArray[dtype],
    direction: Scalar[dtype],
    order: Int,
    atol: Scalar[dtype],
    rtol: Scalar[dtype],
    limit: Scalar[dtype],
    mut nfev: Int,
) raises -> Optional[Scalar[dtype]] where dtype.is_floating_point():
    """Estimates an initial step size (Hairer, Norsett & Wanner I, section
    II.4, the algorithm SciPy's `select_initial_step` implements) for a
    method whose error estimator has order `order`. Returns None if the
    trial evaluation is not finite."""
    var n = len(y0)

    var d0_sq: Scalar[dtype] = 0.0
    var d1_sq: Scalar[dtype] = 0.0
    for i in range(n):
        var scale_i = atol + rtol * abs(y0.load(i))
        if scale_i == 0:
            scale_i = rtol
        var r0 = y0.load(i) / scale_i
        var r1 = f0.load(i) / scale_i
        d0_sq += r0 * r0
        d1_sq += r1 * r1
    var d0 = sqrt(d0_sq / Scalar[dtype](n))
    var d1 = sqrt(d1_sq / Scalar[dtype](n))

    var h0: Scalar[dtype]
    if d0 < 1e-5 or d1 < 1e-5:
        h0 = 1e-6
    else:
        h0 = 0.01 * d0 / d1

    h0 = min(h0, limit)
    var y1 = y0 + (direction * h0) * f0
    if not _all_finite(y1):
        return None
    var f1 = rhs_func(t0 + direction * h0, y1)
    nfev += 1
    if not _prepare_rhs(f1, n):
        return None

    var d2_sq: Scalar[dtype] = 0.0
    for i in range(n):
        var scale_i = atol + rtol * abs(y0.load(i))
        if scale_i == 0:
            scale_i = rtol
        var r2 = (f1.load(i) - f0.load(i)) / scale_i
        d2_sq += r2 * r2
    var d2 = sqrt(d2_sq / Scalar[dtype](n)) / h0

    var h1: Scalar[dtype]
    if d1 <= 1e-15 and d2 <= 1e-15:
        var floor_h = h0 * 1e-3
        var floor_lit = Scalar[dtype](1e-6)
        h1 = floor_lit if floor_lit > floor_h else floor_h
    else:
        var dmax = d1 if d1 > d2 else d2
        h1 = pow(0.01 / dmax, Scalar[dtype](1.0 / Float64(order + 1)))

    var h0_100 = 100.0 * h0
    var h_final = h0_100 if h0_100 < h1 else h1
    return direction * h_final


def _num_jac[
    dtype: DType,
    F: def(Scalar[dtype], NDArray[dtype]) raises -> NDArray[dtype],
](
    rhs_func: F,
    t: Scalar[dtype],
    y: NDArray[dtype],
    f: NDArray[dtype],
    atol: Scalar[dtype],
    rtol: Scalar[dtype],
    mut nfev: Int,
) raises -> Optional[NDArray[dtype]] where dtype.is_floating_point():
    """Forward-difference Jacobian `J[i, j] ~ df_i/dy_j` at `(t, y)`.

    Column `j` uses the increment `h_j = sqrt(eps) * max(|y_j|, thresh)`
    with `thresh = atol / rtol`, matching the finite-difference threshold
    convention in `scipy.integrate._ivp.common.num_jac` (Shampine & Reichelt
    1997). `h_j` is rounded so `(y_j + h_j) - y_j` is exact. Costs `n`
    evaluations of `rhs_func`. Returns None if a perturbed evaluation is not
    finite.
    """
    var n = len(y)
    var thresh: Scalar[dtype]
    if rtol > 0:
        thresh = atol / rtol
    else:
        thresh = atol
    if not isfinite(thresh):
        thresh = 1.0
    var root_eps = Scalar[dtype](sqrt(machine_epsilon[dtype]()))
    var J = zeros[dtype](Shape(n, n))
    var y_pert = zeros[dtype](Shape(n))
    for i in range(n):
        y_pert.unsafe_store(i, y.load(i))
    for j in range(n):
        var yj = y.load(j)
        var size = abs(yj) if abs(yj) > thresh else thresh
        if size == 0:
            size = 1.0
        var step = root_eps * size
        var y_step = yj + step
        step = y_step - yj
        if step == 0:
            step = root_eps
            y_step = yj + step
            step = y_step - yj
        y_pert.unsafe_store(j, y_step)
        var fj = rhs_func(t, y_pert)
        nfev += 1
        if not _prepare_rhs(fj, n):
            return None
        y_pert.unsafe_store(j, yj)
        for i in range(n):
            J.unsafe_store(i * n + j, (fj.load(i) - f.load(i)) / step)
    return J^


def _rms_scaled[
    dtype: DType
](values: List[Scalar[dtype]], scale: List[Scalar[dtype]]) -> Scalar[
    dtype
] where dtype.is_floating_point():
    """RMS of `values[k] / scale[k % n]` (SciPy's `norm(x) / sqrt(size)`),
    where `n = len(scale)`. A component with zero scale and nonzero value
    yields infinity."""
    var n = len(scale)
    var total = len(values)
    var acc: Scalar[dtype] = 0
    for k in range(total):
        var s = scale[k % n]
        var v = values[k]
        if s == 0:
            if v != 0:
                return inf[dtype]()
            continue
        var r = v / s
        acc += r * r
    return sqrt(acc / Scalar[dtype](total))


# ===----------------------------------------------------------------------=== #
# Input validation
# ===----------------------------------------------------------------------=== #


struct _IvpSetup[dtype: DType](Movable):
    """Validated `solve_ivp` inputs.

    Parameters:
        dtype: The floating-point data type.
    """

    var t0: Scalar[Self.dtype]
    """Initial time."""
    var tf: Scalar[Self.dtype]
    """Final time."""
    var direction: Scalar[Self.dtype]
    """`+1` forward, `-1` backward."""
    var y: NDArray[Self.dtype]
    """Contiguous copy of `y0`."""
    var has_t_eval: Bool
    """Whether `t_eval` was given."""
    var times: List[Scalar[Self.dtype]]
    """Requested output times (empty without `t_eval`)."""

    def __init__(
        out self,
        t0: Scalar[Self.dtype],
        tf: Scalar[Self.dtype],
        direction: Scalar[Self.dtype],
        var y: NDArray[Self.dtype],
        has_t_eval: Bool,
        var times: List[Scalar[Self.dtype]],
    ):
        """Assemble validated inputs.

        Args:
            t0: Initial time.
            tf: Final time.
            direction: `+1` or `-1`.
            y: Contiguous initial state.
            has_t_eval: Whether `t_eval` was given.
            times: Requested output times.
        """
        self.t0 = t0
        self.tf = tf
        self.direction = direction
        self.y = y^
        self.has_t_eval = has_t_eval
        self.times = times^


def _validate_ivp_inputs[
    dtype: DType
](
    t_span: Tuple[Scalar[dtype], Scalar[dtype]],
    y0: NDArray[dtype],
    t_eval: Optional[NDArray[dtype]],
    atol: Scalar[dtype],
    rtol: Scalar[dtype],
    max_step: Scalar[dtype],
    first_step: Optional[Scalar[dtype]],
    maxiter: Int,
) raises -> _IvpSetup[dtype] where dtype.is_floating_point():
    """Validate every `solve_ivp` input before any callback runs."""
    var t0 = t_span[0]
    var tf = t_span[1]
    var direction: Scalar[dtype] = 1.0 if tf >= t0 else -1.0
    if not isfinite(t0) or not isfinite(tf):
        raise ScijoError.domain(
            "t_span expected finite endpoints, got " + String(t_span),
            "solve_ivp",
        )
    if y0.ndim != 1 or len(y0) == 0:
        raise ScijoError.shape(
            "y0 must be a nonempty vector of finite values", "solve_ivp"
        )
    var y = y0.contiguous()
    if not _all_finite(y):
        raise ScijoError.domain(
            "y0 must be a nonempty vector of finite values", "solve_ivp"
        )
    if not isfinite(atol) or atol < 0:
        raise ScijoError.invalid_argument(
            "atol expected a finite nonnegative tolerance, got " + String(atol),
            "solve_ivp",
        )
    if not isfinite(rtol) or rtol < 0:
        raise ScijoError.invalid_argument(
            "rtol expected a finite nonnegative tolerance, got " + String(rtol),
            "solve_ivp",
        )
    if atol == 0 and rtol == 0:
        raise ScijoError.invalid_argument(
            "atol, rtol expected at least one positive tolerance, got 0, 0",
            "solve_ivp",
        )
    if maxiter <= 0:
        raise ScijoError.invalid_argument(
            "maxiter expected a positive attempt budget, got "
            + String(maxiter),
            "solve_ivp",
        )
    if not isfinite(max_step) or max_step <= 0:
        raise ScijoError.invalid_argument(
            "max_step expected a finite positive step, got " + String(max_step),
            "solve_ivp",
        )
    if first_step and (
        not isfinite(first_step.value()) or first_step.value() <= 0
    ):
        raise ScijoError.invalid_argument(
            "first_step expected a finite positive step, got "
            + String(first_step.value()),
            "solve_ivp",
        )
    var times = List[Scalar[dtype]]()
    if t_eval:
        if t_eval.value().ndim != 1:
            raise ScijoError.shape("t_eval must be a vector", "solve_ivp")
        var previous = t0
        for j in range(len(t_eval.value())):
            var tj = t_eval.value().item(j)
            if (
                not isfinite(tj)
                or (tj - t0) * direction < 0
                or (tj - tf) * direction > 0
            ):
                raise ScijoError.domain(
                    "t_eval expected finite times in t_span, got " + String(tj),
                    "solve_ivp",
                )
            if j > 0 and (tj - previous) * direction <= 0:
                raise ScijoError.invalid_argument(
                    "t_eval expected strictly ordered times in the integration"
                    " direction, got "
                    + String(tj),
                    "solve_ivp",
                )
            previous = tj
            times.append(tj)
    return _IvpSetup[dtype](t0, tf, direction, y^, Bool(t_eval), times^)


# ===----------------------------------------------------------------------=== #
# Trajectory recorder
# ===----------------------------------------------------------------------=== #


struct _OdeRecorder[dtype: DType](Movable):
    """Collects accepted steps into the `OdeResult` trajectory.

    Without `t_eval` it stores every accepted step point. With `t_eval` it
    evaluates each step's dense-output segment at the requested times that
    fall inside the step, into a C-order `(n, capacity)` matrix that grows
    geometrically (so a solve that stops early does not allocate the full
    requested trajectory). With `dense_output` it keeps every segment.

    Parameters:
        dtype: The floating-point data type.
    """

    var n: Int
    """Number of state components."""
    var direction: Scalar[Self.dtype]
    """`+1` forward, `-1` backward."""
    var t0: Scalar[Self.dtype]
    """Initial time."""
    var y0: NDArray[Self.dtype]
    """Initial state."""
    var t_end: Scalar[Self.dtype]
    """Last time reached by an accepted step."""
    var has_t_eval: Bool
    """Whether output is restricted to `times`."""
    var times: List[Scalar[Self.dtype]]
    """Requested output times."""
    var eval_idx: Int
    """Index of the next requested time not yet reached."""
    var eval_capacity: Int
    """Number of columns allocated in `eval_states`."""
    var eval_states: NDArray[Self.dtype]
    """Samples at requested times, C-order `(n, eval_capacity)`."""
    var t_list: List[Scalar[Self.dtype]]
    """Output times."""
    var y_list: List[NDArray[Self.dtype]]
    """States at accepted step points (without `t_eval`)."""
    var dense: Bool
    """Whether to keep every segment for `OdeSolution`."""
    var segments: List[_DenseSegment[Self.dtype]]
    """Kept segments."""

    def __init__(
        out self, setup: _IvpSetup[Self.dtype], dense_output: Bool
    ) raises:
        """Record the initial sample.

        Args:
            setup: Validated inputs.
            dense_output: Whether to keep segments for `OdeSolution`.
        """
        self.n = len(setup.y)
        self.direction = setup.direction
        self.t0 = setup.t0
        self.y0 = setup.y.copy()
        self.t_end = setup.t0
        self.has_t_eval = setup.has_t_eval
        self.times = setup.times.copy()
        self.eval_idx = 0
        self.eval_capacity = 0
        self.t_list = List[Scalar[Self.dtype]]()
        self.y_list = List[NDArray[Self.dtype]]()
        self.dense = dense_output
        self.segments = List[_DenseSegment[Self.dtype]]()
        if self.has_t_eval:
            self.eval_capacity = min(
                len(self.times),
                max(1, 1024 * 1024 // size_of[Scalar[Self.dtype]]() // self.n),
            )
        self.eval_states = empty[Self.dtype](Shape(self.n, self.eval_capacity))
        if not self.has_t_eval:
            self.t_list.append(self.t0)
            self.y_list.append(self.y0.copy())
        elif len(self.times) > 0 and self.times[0] == self.t0:
            self.t_list.append(self.t0)
            for i in range(self.n):
                self.eval_states.store(
                    i * self.eval_capacity, val=self.y0.load(i)
                )
            self.eval_idx = 1

    def wants_segment(self, t_new: Scalar[Self.dtype]) -> Bool:
        """Whether the step ending at `t_new` needs a dense-output segment.

        Args:
            t_new: End of the accepted step.

        Returns:
            True with `dense_output`, or when a requested time lies in the
            step.
        """
        if self.dense:
            return True
        if not self.has_t_eval or self.eval_idx >= len(self.times):
            return False
        return (self.times[self.eval_idx] - t_new) * self.direction <= 0

    def _grow(mut self) raises:
        var total = len(self.times)
        var new_capacity = min(total, 2 * self.eval_capacity)
        if total - new_capacity <= self.eval_capacity // 2:
            new_capacity = total
        self.eval_states = _resize_samples(
            self.eval_states, self.n, self.eval_idx, new_capacity
        )
        self.eval_capacity = new_capacity

    def record(
        mut self,
        t_new: Scalar[Self.dtype],
        y_new: NDArray[Self.dtype],
        var segment: Optional[_DenseSegment[Self.dtype]],
    ) raises:
        """Record an accepted step.

        Args:
            t_new: End of the step.
            y_new: State at `t_new`.
            segment: The step's dense output; required when
                `wants_segment(t_new)` is True.
        """
        self.t_end = t_new
        if self.has_t_eval:
            while self.eval_idx < len(self.times):
                var tj = self.times[self.eval_idx]
                if (tj - t_new) * self.direction > 0:
                    break
                if self.eval_idx == self.eval_capacity:
                    self._grow()
                segment.value().eval_into(
                    tj, self.eval_states, self.eval_idx, self.eval_capacity
                )
                self.t_list.append(tj)
                self.eval_idx += 1
        else:
            self.t_list.append(t_new)
            self.y_list.append(y_new.copy())
        if self.dense:
            self.segments.append(segment.take())

    def finish(
        mut self,
        nfev: Int,
        njev: Int,
        nlu: Int,
        nsteps: Int,
        status: Int,
        method: String,
    ) raises -> OdeResult[Self.dtype]:
        """Pack the reached samples (also on failure) into an `OdeResult`.

        Args:
            nfev: Right-hand-side evaluations.
            njev: Jacobian evaluations.
            nlu: LU factorizations.
            nsteps: Steps attempted.
            status: Solver status code.
            method: Canonical method name.

        Returns:
            The result, with `sol` set when dense output was requested.
        """
        var n = self.n
        var n_out = len(self.t_list)
        var t_out = empty[Self.dtype](Shape(n_out))
        for j in range(n_out):
            t_out.store(j, val=self.t_list[j])
        var y_out: NDArray[Self.dtype]
        if self.has_t_eval:
            if self.eval_capacity == n_out:
                y_out = empty[Self.dtype](Shape(n, 0))
                swap(y_out, self.eval_states)
            else:
                y_out = _resize_samples(self.eval_states, n, n_out, n_out)
        else:
            y_out = empty[Self.dtype](Shape(n, n_out))
            for j in range(n_out):
                for i in range(n):
                    y_out.store(i * n_out + j, val=self.y_list[j].load(i))
        var sol: Optional[OdeSolution[Self.dtype]] = None
        if self.dense:
            var segments = List[_DenseSegment[Self.dtype]]()
            swap(segments, self.segments)
            sol = OdeSolution[Self.dtype](
                self.t0, self.t_end, self.direction, self.y0.copy(), segments^
            )
        return OdeResult[Self.dtype](
            t_out^,
            y_out^,
            nfev,
            nsteps,
            status == 0,
            status,
            get_ode_error_message(status),
            method,
            njev,
            nlu,
            sol^,
        )


def _resize_samples[
    dtype: DType
](
    samples: NDArray[dtype], n: Int, count: Int, new_capacity: Int
) raises -> NDArray[dtype]:
    """Copy reached samples between C-order matrices with different widths."""
    var old_capacity = samples.shape[1]
    var resized = empty[dtype](Shape(n, new_capacity))
    for i in range(n):
        for j in range(count):
            resized.store(
                i * new_capacity + j, val=samples.load(i * old_capacity + j)
            )
    return resized^


# ===----------------------------------------------------------------------=== #
# Stiff-solver helpers
# ===----------------------------------------------------------------------=== #


def _newton_tol[
    dtype: DType
](rtol: Scalar[dtype]) -> Scalar[dtype] where dtype.is_floating_point():
    """Newton stopping tolerance `max(10 eps / rtol, min(0.03, sqrt(rtol)))`
    relative to the error scale (the choice in SciPy's `radau.py` and
    `bdf.py`; the `0.03` cap follows HW IV.8's `kappa * tol` with
    `kappa` between 0.01 and 0.1)."""
    var eps = machine_epsilon[dtype]().cast[dtype]()
    var cap = min(Scalar[dtype](0.03), sqrt(rtol))
    if rtol == 0:
        return cap
    return max(10 * eps / rtol, cap)


def _vector_from[
    dtype: DType
](values: List[Scalar[dtype]]) raises -> NDArray[
    dtype
] where dtype.is_floating_point():
    var out = empty[dtype](Shape(len(values)))
    for i in range(len(values)):
        out.unsafe_store(i, values[i])
    return out^


def _list_from[
    dtype: DType
](values: NDArray[dtype]) raises -> List[
    Scalar[dtype]
] where dtype.is_floating_point():
    var out = List[Scalar[dtype]](capacity=len(values))
    for i in range(len(values)):
        out.append(values.load(i))
    return out^


def _eval_jac[
    dtype: DType,
    F: def(Scalar[dtype], NDArray[dtype]) raises -> NDArray[dtype],
    J: def(Scalar[dtype], NDArray[dtype]) raises -> NDArray[dtype],
    fd: Bool,
](
    rhs_func: F,
    jac: J,
    t: Scalar[dtype],
    y: NDArray[dtype],
    f: NDArray[dtype],
    atol: Scalar[dtype],
    rtol: Scalar[dtype],
    mut nfev: Int,
    mut njev: Int,
) raises -> Optional[List[Scalar[dtype]]] where dtype.is_floating_point():
    """Jacobian at `(t, y)` as a row-major list, from the analytic `jac`
    or by forward differences (`fd=True`, which uses `f = f(t, y)`).
    Returns None if an entry is not finite."""
    var n = len(y)
    var matrix: NDArray[dtype]
    comptime if fd:
        var approx = _num_jac[dtype](rhs_func, t, y, f, atol, rtol, nfev)
        njev += 1
        if not approx:
            return None
        matrix = approx.take()
    else:
        matrix = jac(t, y)
        njev += 1
        if matrix.ndim != 2 or matrix.shape[0] != n or matrix.shape[1] != n:
            raise ScijoError.shape(
                "jac must return an (n, n) matrix with n = " + String(n),
                "solve_ivp",
            )
    var out = List[Scalar[dtype]](capacity=n * n)
    for k in range(n * n):
        var v = matrix.item(k)
        if not isfinite(v):
            return None
        out.append(v)
    return out^


struct _DenseLU[dtype: DType](Movable):
    """LU factorization (partial pivoting) of `alpha I + beta J`.

    A zero pivot marks the factorization unusable (`ok == False`); the
    solvers then treat the Newton iteration as failed and shrink the step.

    Parameters:
        dtype: The floating-point data type.
    """

    var n: Int
    """Matrix order."""
    var lu: List[Scalar[Self.dtype]]
    """Packed `L` (unit diagonal, below) and `U`, row-major."""
    var piv: List[Int]
    """Row `k` was swapped with row `piv[k]` at elimination step `k`."""
    var ok: Bool
    """False if a pivot was zero or not finite."""

    def __init__(
        out self,
        jac: List[Scalar[Self.dtype]],
        n: Int,
        alpha: Scalar[Self.dtype],
        beta: Scalar[Self.dtype],
    ):
        """Factor `alpha I + beta J`.

        Args:
            jac: Row-major Jacobian.
            n: Matrix order.
            alpha: Identity coefficient.
            beta: Jacobian coefficient.
        """
        self.n = n
        self.lu = List[Scalar[Self.dtype]](capacity=n * n)
        for k in range(n * n):
            self.lu.append(beta * jac[k])
        for i in range(n):
            self.lu[i * n + i] += alpha
        self.piv = List[Int](length=n, fill=0)
        self.ok = True
        for k in range(n):
            var p = k
            var best = abs(self.lu[k * n + k])
            for i in range(k + 1, n):
                var v = abs(self.lu[i * n + k])
                if v > best:
                    best = v
                    p = i
            self.piv[k] = p
            if best == 0 or not isfinite(best):
                self.ok = False
                return
            if p != k:
                for j in range(n):
                    var tmp = self.lu[k * n + j]
                    self.lu[k * n + j] = self.lu[p * n + j]
                    self.lu[p * n + j] = tmp
            var pivot = self.lu[k * n + k]
            for i in range(k + 1, n):
                var m = self.lu[i * n + k] / pivot
                self.lu[i * n + k] = m
                if m != 0:
                    for j in range(k + 1, n):
                        self.lu[i * n + j] -= m * self.lu[k * n + j]

    def solve(self, mut b: List[Scalar[Self.dtype]], offset: Int = 0):
        """Overwrite `b[offset : offset + n]` with the solution.

        Args:
            b: Right-hand side storage.
            offset: Start of the right-hand side in `b`.
        """
        var n = self.n
        for k in range(n):
            var p = self.piv[k]
            if p != k:
                var tmp = b[offset + k]
                b[offset + k] = b[offset + p]
                b[offset + p] = tmp
        for i in range(n):
            var acc = b[offset + i]
            for j in range(i):
                acc -= self.lu[i * n + j] * b[offset + j]
            b[offset + i] = acc
        for i in range(n - 1, -1, -1):
            var acc = b[offset + i]
            for j in range(i + 1, n):
                acc -= self.lu[i * n + j] * b[offset + j]
            b[offset + i] = acc / self.lu[i * n + i]
