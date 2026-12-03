"""Validate the NetworkModel → pypowsybl load flow against published IEEE 9-bus results.

The IEEE / WSCC 9-bus, 3-machine system is built as a PECANET
:class:`~pecanet.network.model.NetworkModel`, solved with
:func:`~pecanet.network.powsybl_adapter.run_loadflow` (OpenLoadFlow), and the
solution written onto the model is compared with two public reference solutions:

1. **MATPOWER test suite** — ``lib/t/t_case9_pf.m`` with its stored solution
   ``lib/t/soln9_pf.mat`` (https://github.com/MATPOWER/matpower, BSD-3-Clause).
   This is ``data/case9.m`` with every generator voltage set-point at 1.0 p.u.
   and bus 3 renumbered to 30 (renumbering only, mapped back to ``B3`` here).
   The values below are copied from ``soln9_pf.mat`` (10 decimals). The DC power
   flow of the same case is checked against ``lib/t/soln9_dcpf.mat`` (the
   reference of MATPOWER's ``t_pf_dc.m``).
2. **Anderson & Fouad** — P. M. Anderson, A. A. Fouad, *Power System Control
   and Stability*, chapter 2 nine-bus example (prefault load flow; also reproduced
   as Table 7.1 of Sauer & Pai, *Power System Dynamics and Stability*). This is the
   standard operating point of ``case9.m`` (set-points 1.04 / 1.025 / 1.025 p.u.).
   Published to 3 decimals (p.u.) and 0.1 (degrees, MW, MVAr), in the book's own
   bus numbering (see :data:`AF_TO_CASE9_BUS`).

Modelling notes:

* Network data and bus numbering follow MATPOWER ``case9.m``: buses ``B1``..``B9``,
  all at ``baseKV = 345`` on a 100 MVA base. The three generator step-up
  transformers (case9 branches 1-4, 2-8, 3-6) have nominal ratio (``ratio = 0`` in
  MATPOWER), so in per unit they are pure series reactances; ``case9.m`` itself
  models them as branches between buses of one voltage level, which is exactly
  what a PECANET :class:`~pecanet.network.model.Line` represents.
  Per-unit results do not depend on the chosen kV base.
* Branch data are lumped totals, so every branch is a line of
  :data:`LUMPED_LENGTH_KM` and its per-km parameters equal the totals.
* Generator P limits (``Pmin``/``Pmax``) and Q limits in the MATPOWER files are OPF
  data; a MATPOWER power flow ignores them by default, so they are not modelled.
"""

import math

import pytest

from pecanet.network import Generator, GeneratorUnit, Load, LoadUnit, NetworkModel

# ---------------------------------------------------------------------------
# Network data (MATPOWER data/case9.m)
# ---------------------------------------------------------------------------
BASE_KV = 345.0
BASE_MVA = 100.0
#: Impedance base [Ohm] that converts the per-unit branch data to physical units.
Z_BASE_OHM = BASE_KV ** 2 / BASE_MVA
#: Case data give total branch parameters; a 1 km line makes per-km == total.
LUMPED_LENGTH_KM = 1.0

#: ``(from_bus, to_bus, r_pu, x_pu, b_pu)`` — total series impedance and total
#: line-charging susceptance, in case9.m order.
CASE9_BRANCHES = [
    (1, 4, 0.0, 0.0576, 0.0),
    (4, 5, 0.017, 0.092, 0.158),
    (5, 6, 0.039, 0.17, 0.358),
    (3, 6, 0.0, 0.0586, 0.0),
    (6, 7, 0.0119, 0.1008, 0.209),
    (7, 8, 0.0085, 0.072, 0.149),
    (8, 2, 0.0, 0.0625, 0.0),
    (8, 9, 0.032, 0.161, 0.306),
    (9, 4, 0.01, 0.085, 0.176),
]
#: ``bus: (Pd_MW, Qd_MVAr)``.
CASE9_LOADS = {5: (90.0, 30.0), 7: (100.0, 35.0), 9: (125.0, 50.0)}
#: ``bus: Pg_MW`` of the PV generators (the slack generator's P is solved).
CASE9_PV_GEN_P_MW = {2: 163.0, 3: 85.0}
SLACK_BUS = 1

#: Generator voltage set-points ``bus: Vg_pu``.
CASE9_VG_PU = {1: 1.04, 2: 1.025, 3: 1.025}          # case9.m / Anderson & Fouad
T_CASE9_PF_VG_PU = {1: 1.0, 2: 1.0, 3: 1.0}          # MATPOWER t_case9_pf.m


def bus_name(number: int) -> str:
    """PECANET bus name of case9 bus ``number``."""
    return f"B{number}"


def line_name(from_bus: int, to_bus: int) -> str:
    """PECANET line name of the case9 branch ``from_bus``-``to_bus`` (from-bus = side 1)."""
    return f"L{from_bus}_{to_bus}"


def ieee9_model(vg_pu: dict) -> NetworkModel:
    """Build the 9-bus system of MATPOWER ``case9.m`` with generator set-points ``vg_pu``.

    Generators ``G<bus>`` and loads ``D<bus>`` share one generator type and one
    load type; set-points live on the units.

    Args:
        vg_pu: Voltage set-point [p.u.] per generator bus number (1, 2, 3).

    Returns:
        The unsolved :class:`NetworkModel` (slack bus ``B1``).
    """
    net = NetworkModel("ieee9")
    for number in range(1, 10):
        net.add_bus(bus_name(number), base_kV=BASE_KV, base_MVA=BASE_MVA, is_slack=(number == SLACK_BUS))
    sync_gen = Generator(name="SyncGen")
    p_set = {SLACK_BUS: 0.0, **CASE9_PV_GEN_P_MW}  # slack P is an initial value only
    for number, v in vg_pu.items():
        net.add_generator(bus_name(number), GeneratorUnit(
            name=f"G{number}", generator=sync_gen, p_set_MW=p_set[number], v_set_pu=v))
    const_pq = Load(name="ConstPQ")
    for number, (p, q) in CASE9_LOADS.items():
        net.add_load(bus_name(number), LoadUnit(name=f"D{number}", load=const_pq, p_set_MW=p, q_set_MVAr=q))
    for u, v, r, x, b in CASE9_BRANCHES:
        net.add_line(line_name(u, v), bus_name(u), bus_name(v), length_km=LUMPED_LENGTH_KM,
                     R=r * Z_BASE_OHM, X=x * Z_BASE_OHM, B=b / Z_BASE_OHM)
    return net


# ---------------------------------------------------------------------------
# Reference 1: MATPOWER lib/t/soln9_pf.mat (solution of t_case9_pf.m)
# ---------------------------------------------------------------------------
#: ``bus: (Vm_pu, Va_deg)``.
MATPOWER_BUS = {
    "B1": (1.0, 0.0),
    "B2": (1.0, 9.6687411266),
    "B3": (1.0, 4.7710732372),
    "B4": (0.9870068524, -2.4066439195),
    "B5": (0.9754721771, -4.0172643267),
    "B6": (1.0033754365, 1.9256016868),
    "B7": (0.9856448817, 0.6215445554),
    "B8": (0.9961852458, 3.7991201927),
    "B9": (0.9576210404, -4.3499335766),
}
#: ``unit: (Pg_MW, Qg_MVAr)``.
MATPOWER_GEN = {
    "G1": (71.9547015892, 24.0689577728),
    "G2": (163.0, 14.4601195311),
    "G3": (85.0, -3.6490255342),
}
#: ``line: (Pf_MW, Qf_MVAr, Pt_MW, Qt_MVAr)`` — power entering the branch at each end.
MATPOWER_BRANCH = {
    "L1_4": (71.9547015892, 24.0689577728, -71.9547015892, -20.7530445387),
    "L4_5": (30.7282802797, -0.5858508226, -30.5546855581, -13.6879504994),
    "L5_6": (-59.4453144419, -16.3120495006, 60.8938658328, -12.4274695311),
    "L3_6": (85.0, -3.6490255342, -85.0, 7.8906783512),
    "L6_7": (24.1061341672, 4.5367911799, -24.0106477789, -24.4007624408),
    "L7_8": (-75.9893522211, -10.5992375592, 76.4955643428, 0.2562394697),
    "L8_2": (-163.0, 2.2761898794, 163.0, 14.4601195311),
    "L8_9": (86.5044356572, -2.5324293491, -84.0398868654, -14.2819829878),
    "L9_4": (-40.9601131346, -35.7180170122, 41.2264213095, 21.3388953614),
}

# MATPOWER lib/t/soln9_dcpf.mat (DC solution of t_case9_pf.m): flat 1 p.u.
# voltages, no reactive power, lossless branches (Pt = -Pf); same layout as above.
MATPOWER_DC_BUS = {
    "B1": (1.0, 0.0),
    "B2": (1.0, 9.7960188551),
    "B3": (1.0, 5.0605600451),
    "B4": (1.0, -2.2111587230),
    "B5": (1.0, -3.7380912470),
    "B6": (1.0, 2.2066572676),
    "B7": (1.0, 0.8224410570),
    "B8": (1.0, 3.9590113172),
    "B9": (1.0, -4.0634004908),
}
MATPOWER_DC_GEN = {
    "G1": (67.0, 0.0),
    "G2": (163.0, 0.0),
    "G3": (85.0, 0.0),
}
MATPOWER_DC_BRANCH = {
    "L1_4": (67.0, 0.0, -67.0, 0.0),
    "L4_5": (28.9673913043, 0.0, -28.9673913043, 0.0),
    "L5_6": (-61.0326086957, 0.0, 61.0326086957, 0.0),
    "L3_6": (85.0, 0.0, -85.0, 0.0),
    "L6_7": (23.9673913043, 0.0, -23.9673913043, 0.0),
    "L7_8": (-76.0326086957, 0.0, 76.0326086957, 0.0),
    "L8_2": (-163.0, 0.0, 163.0, 0.0),
    "L8_9": (86.9673913043, 0.0, -86.9673913043, 0.0),
    "L9_4": (-38.0326086957, 0.0, 38.0326086957, 0.0),
}

# ---------------------------------------------------------------------------
# Reference 2: Anderson & Fouad, nine-bus prefault load flow (book numbering)
# ---------------------------------------------------------------------------
#: Book bus number → case9.m bus number (from matching the branch data).
AF_TO_CASE9_BUS = {1: 1, 2: 2, 3: 3, 4: 4, 5: 9, 6: 5, 7: 8, 8: 7, 9: 6}
#: Book bus: ``(V_pu, angle_deg)``.
AF_BUS = {
    1: (1.040, 0.0),
    2: (1.025, 9.3),
    3: (1.025, 4.7),
    4: (1.026, -2.2),
    5: (0.996, -4.0),
    6: (1.013, -3.7),
    7: (1.026, 3.7),
    8: (1.016, 0.7),
    9: (1.032, 2.0),
}
#: Book generator: ``(P_MW, Q_MVAr)``; P of generators 2 and 3 are set-points.
AF_GEN = {1: (71.6, 27.0), 2: (163.0, 6.7), 3: (85.0, -10.9)}

# ---------------------------------------------------------------------------
# Tolerances
# ---------------------------------------------------------------------------
#: MATPOWER's default power-flow termination tolerance (``mpoption pf.tol``) on
#: the per-unit P/Q mismatch; the reference solution is accurate to this level.
MATPOWER_PF_TOL = 1e-8
#: OpenLoadFlow is run with the same per-equation criterion
#: (``newtonRaphsonConvEpsPerEq``) so both solutions are equally converged.
OLF_TIGHT_CONV_EPS_PER_EQ = MATPOWER_PF_TOL
#: OpenLoadFlow's default ``newtonRaphsonConvEpsPerEq`` (used by ``run_loadflow()``).
OLF_DEFAULT_CONV_EPS_PER_EQ = 1e-4
#: A per-unit mismatch maps to a voltage error of the same order through an O(1)
#: p.u. Jacobian; one decade of margin covers that mapping.
TOLERANCE_MARGIN = 10.0


def tolerances(conv_eps: float) -> tuple:
    """Return ``(v_pu, angle_deg, power_MW)`` tolerances for a mismatch criterion ``conv_eps``.

    Angle errors (rad) are of the same order as voltage errors (p.u.); power errors
    scale with the 100 MVA per-unit base used by both MATPOWER and PowSyBl.
    """
    v_tol = TOLERANCE_MARGIN * conv_eps
    return v_tol, math.degrees(v_tol), v_tol * BASE_MVA


#: A DC load flow is one linear solve (no convergence criterion), so it is checked
#: to the precision MATPOWER's ``t_pf_dc.m`` uses for its own reference:
#: ``t_is(..., 6)``, i.e. 6 decimals in p.u., degrees and MW.
MATPOWER_DC_TEST_DECIMALS = 6
DC_TOL = 10.0 ** -MATPOWER_DC_TEST_DECIMALS
DC_TOLERANCES = (DC_TOL, DC_TOL, DC_TOL)

#: The book rounds V to 3 decimals and angles/MW/MVAr to 1 decimal; a correct
#: solution lies within half a unit of the last printed digit.
AF_V_TOL_PU = 0.5e-3
AF_ANGLE_TOL_DEG = 0.5e-1
AF_POWER_TOL_MW = 0.5e-1


@pytest.fixture
def pp():
    """The pypowsybl module, or skip the test when it is not installed."""
    return pytest.importorskip("pypowsybl")


def tight_parameters(pp):
    """Load-flow parameters as built by ``run_loadflow`` but converged to :data:`OLF_TIGHT_CONV_EPS_PER_EQ`."""
    return pp.loadflow.Parameters(
        distributed_slack=False,
        read_slack_bus=True,
        write_slack_bus=False,
        provider_parameters={"newtonRaphsonConvEpsPerEq": str(OLF_TIGHT_CONV_EPS_PER_EQ)},
    )


def assert_matches_matpower(net: NetworkModel, tols: tuple, bus_ref: dict = MATPOWER_BUS,
                            gen_ref: dict = MATPOWER_GEN, branch_ref: dict = MATPOWER_BRANCH) -> None:
    """Compare the solution written onto ``net`` with a MATPOWER reference solution.

    Args:
        net: A solved model built by :func:`ieee9_model`.
        tols: ``(v_pu, angle_deg, power_MW)`` absolute tolerances (see :func:`tolerances`).
        bus_ref: ``bus: (Vm_pu, Va_deg)``; defaults to the AC solution :data:`MATPOWER_BUS`.
        gen_ref: ``unit: (Pg_MW, Qg_MVAr)``; defaults to :data:`MATPOWER_GEN`.
        branch_ref: ``line: (Pf, Qf, Pt, Qt)``; defaults to :data:`MATPOWER_BRANCH`.
    """
    v_tol, angle_tol, p_tol = tols
    for name, (vm, va) in bus_ref.items():
        sol = net.get_bus(name).solution
        assert sol.v_pu == pytest.approx(vm, abs=v_tol), name
        assert sol.angle_deg == pytest.approx(va, abs=angle_tol), name
    units = {u.name: u for u in net.generator_units}
    for name, (pg, qg) in gen_ref.items():
        sol = units[name].solution
        assert sol.p_MW == pytest.approx(pg, abs=p_tol), name
        assert sol.q_MVAr == pytest.approx(qg, abs=p_tol), name
    for name, (pf, qf, pt, qt) in branch_ref.items():
        sol = net.get_line(name).solution
        assert (sol.p1_MW, sol.q1_MVAr, sol.p2_MW, sol.q2_MVAr) == pytest.approx((pf, qf, pt, qt), abs=p_tol), name


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def test_ieee9_model_matches_case9_data():
    net = ieee9_model(CASE9_VG_PU)
    net.validate()
    assert len(net.buses) == 9 and len(net.lines) == len(CASE9_BRANCHES)
    assert [b.name for b in net.slack_buses] == [bus_name(SLACK_BUS)]
    for u, v, r, x, b in CASE9_BRANCHES:
        line = net.get_line(line_name(u, v))
        assert net.line_endpoints(line.name) == (bus_name(u), bus_name(v))
        assert line.series_impedance / Z_BASE_OHM == pytest.approx(complex(r, x))
        assert line.b_total * Z_BASE_OHM == pytest.approx(b)


def test_matches_matpower_t_case9_pf_solution(pp):
    """Every bus voltage, generator injection and branch flow of ``soln9_pf.mat``."""
    net = ieee9_model(T_CASE9_PF_VG_PU)
    result = net.run_loadflow(parameters=tight_parameters(pp))
    assert result.converged
    assert result.reference_bus == bus_name(SLACK_BUS)
    assert_matches_matpower(net, tolerances(OLF_TIGHT_CONV_EPS_PER_EQ))


def test_default_loadflow_matches_matpower_within_default_tolerance(pp):
    """``run_loadflow()`` with its default parameters, checked at OpenLoadFlow's default accuracy."""
    net = ieee9_model(T_CASE9_PF_VG_PU)
    assert net.run_loadflow().converged
    assert_matches_matpower(net, tolerances(OLF_DEFAULT_CONV_EPS_PER_EQ))


def test_dc_loadflow_matches_matpower_soln9_dcpf(pp):
    """``run_loadflow(dc=True)``: angles, slack generation and branch flows of ``soln9_dcpf.mat``.

    Both use the B-θ approximation (branch susceptance ``1/x``, resistance and
    line charging ignored), so the solutions agree to round-off.
    """
    net = ieee9_model(T_CASE9_PF_VG_PU)
    result = net.run_loadflow(dc=True)
    assert result.converged
    assert result.reference_bus == bus_name(SLACK_BUS)
    assert_matches_matpower(net, DC_TOLERANCES, MATPOWER_DC_BUS, MATPOWER_DC_GEN, MATPOWER_DC_BRANCH)


def test_matches_anderson_fouad_published_load_flow(pp):
    """The standard operating point agrees with the book to its printed precision."""
    net = ieee9_model(CASE9_VG_PU)
    assert net.run_loadflow(parameters=tight_parameters(pp)).converged
    for af_bus, (v, angle) in AF_BUS.items():
        sol = net.get_bus(bus_name(AF_TO_CASE9_BUS[af_bus])).solution
        assert sol.v_pu == pytest.approx(v, abs=AF_V_TOL_PU), af_bus
        assert sol.angle_deg == pytest.approx(angle, abs=AF_ANGLE_TOL_DEG), af_bus
    units = {u.name: u for u in net.generator_units}
    for af_bus, (p, q) in AF_GEN.items():
        sol = units[f"G{AF_TO_CASE9_BUS[af_bus]}"].solution
        assert sol.p_MW == pytest.approx(p, abs=AF_POWER_TOL_MW), af_bus
        assert sol.q_MVAr == pytest.approx(q, abs=AF_POWER_TOL_MW), af_bus
