"""Tests for :mod:`pecanet.network.powsybl_adapter` (optional pypowsybl backend).

Tests that need the pypowsybl engine request the ``pp`` fixture, which skips
when the optional dependency is not installed. Pre-flight and helper tests run
everywhere.
"""

import cmath
import logging
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import pecanet
from pecanet.network import (
    powsybl_adapter as adapter,
    BusSolution,
    Generator,
    GeneratorUnit,
    Load,
    LoadUnit,
    NetworkModel,
)

# ---------------------------------------------------------------------------
# Tolerances — all derived from OpenLoadFlow's convergence criterion
# ---------------------------------------------------------------------------
#: OpenLoadFlow stops Newton-Raphson when every equation mismatch (p.u.) is below
#: ``newtonRaphsonConvEpsPerEq``; this is its default value.
OLF_NR_CONV_EPS_PER_EQ = 1e-4
#: A per-equation mismatch maps to a voltage error of the same order through an
#: O(1) p.u. Jacobian; one decade of margin covers that mapping.
TOLERANCE_MARGIN = 10.0
V_TOL_PU = TOLERANCE_MARGIN * OLF_NR_CONV_EPS_PER_EQ
#: Angle errors (rad) are of the same order as voltage errors (p.u.).
ANGLE_TOL_DEG = math.degrees(V_TOL_PU)
#: PowSyBl solves in per-unit on a fixed 100 MVA base.
POWSYBL_BASE_MVA = 100.0
P_TOL_MW = V_TOL_PU * POWSYBL_BASE_MVA

# ---------------------------------------------------------------------------
# Reference cases
# ---------------------------------------------------------------------------
BASE_KV = 110.0
LINE_KM = 10.0
LINE_R_OHM_PER_KM = 0.1
LINE_X_OHM_PER_KM = 0.4
#: Large enough that the line losses of :func:`two_bus_model` (about 1.1 MW)
#: exceed :data:`P_TOL_MW`, so the loss-dependent checks (slack mismatch,
#: slack-generation sharing) can fail.
LOAD_P_MW = 100.0
LOAD_Q_MVAR = 50.0


@pytest.fixture
def pp():
    """The pypowsybl module, or skip the test when it is not installed."""
    return pytest.importorskip("pypowsybl")


def two_bus_model(slack: bool = True, v_pu: float = 1.0) -> NetworkModel:
    """Slack generator at B1, PQ load at B2, one lossy line without charging."""
    net = NetworkModel("two_bus")
    net.add_bus("B1", base_kV=BASE_KV, is_slack=slack)
    net.add_bus("B2", base_kV=BASE_KV)
    net.add_generator("B1", GeneratorUnit(
        name="G1", generator=Generator(name="SlackGen", p_n_MW=LOAD_P_MW, v_n_pu=v_pu)))
    net.add_load("B2", LoadUnit(
        name="Ld1", load=Load(name="PQ", p_n_MW=LOAD_P_MW, q_n_MVAr=LOAD_Q_MVAR)))
    net.add_line("L1", "B1", "B2", length_km=LINE_KM, R=LINE_R_OHM_PER_KM, X=LINE_X_OHM_PER_KM)
    return net


def two_bus_analytical():
    """Closed-form solution of :func:`two_bus_model` → ``(v2_pu, angle2_deg, p_loss_MW)``.

    With line-to-line kV, three-phase MVA and ohms: ``V1 = V2 + Z S* / V2*``.
    Multiplying by ``V2*`` and taking magnitudes gives a quadratic in ``|V2|²``
    whose larger root is the stable high-voltage solution.
    """
    v1 = BASE_KV
    z = complex(LINE_R_OHM_PER_KM * LINE_KM, LINE_X_OHM_PER_KM * LINE_KM)
    s = complex(LOAD_P_MW, LOAD_Q_MVAR)
    zs = z * s.conjugate()
    a = v1 ** 2 - 2 * zs.real
    v2_sq = (a + math.sqrt(a * a - 4 * abs(zs) ** 2)) / 2
    angle2 = -math.degrees(cmath.phase(v2_sq + zs))
    p_loss = z.real * abs(s) ** 2 / v2_sq
    return math.sqrt(v2_sq) / BASE_KV, angle2, p_loss


THREE_BUS_LINES = {  # name: (from, to, km, R Ohm/km, X Ohm/km, B S/km)
    "L12": ("B1", "B2", 20.0, 0.1, 0.4, 3e-6),
    "L13": ("B1", "B3", 30.0, 0.1, 0.4, 3e-6),
    "L23": ("B2", "B3", 15.0, 0.1, 0.4, 3e-6),
}


def three_bus_model() -> NetworkModel:
    """Meshed 3-bus case with line charging, a PV slack, a PQ generator and two loads."""
    net = NetworkModel("three_bus")
    for name in ("B1", "B2", "B3"):
        net.add_bus(name, base_kV=BASE_KV, is_slack=(name == "B1"))
    net.add_generator("B1", GeneratorUnit(name="G1", generator=Generator(name="PV", p_n_MW=30.0, v_n_pu=1.02)))
    net.add_generator("B2", GeneratorUnit(name="G2", generator=Generator(name="PQ_gen", p_n_MW=15.0, q_n_MVAr=5.0)))
    net.add_load("B2", LoadUnit(name="Ld2", load=Load(name="PQ", p_n_MW=25.0, q_n_MVAr=10.0)))
    net.add_load("B3", LoadUnit(name="Ld3", load=Load(name="PQ2", p_n_MW=30.0, q_n_MVAr=15.0)))
    for name, (u, v, km, r, x, b) in THREE_BUS_LINES.items():
        net.add_line(name, u, v, length_km=km, R=r, X=x, B=b)
    return net


def mirror_three_bus(pp):
    """Build :func:`three_bus_model` by hand with the pypowsybl API (no adapter)."""
    net = pp.network.create_empty("mirror")
    for name in ("B1", "B2", "B3"):
        net.create_substations(id=f"S_{name}")
        net.create_voltage_levels(id=f"VL_{name}", substation_id=f"S_{name}",
                                  topology_kind="BUS_BREAKER", nominal_v=BASE_KV)
        net.create_buses(id=name, voltage_level_id=f"VL_{name}")
    for name, (u, v, km, r, x, b) in THREE_BUS_LINES.items():
        net.create_lines(id=name, voltage_level1_id=f"VL_{u}", bus1_id=u, voltage_level2_id=f"VL_{v}", bus2_id=v,
                         r=r * km, x=x * km, g1=0.0, b1=b * km / 2, g2=0.0, b2=b * km / 2)
    net.create_generators(id="G1", voltage_level_id="VL_B1", bus_id="B1", target_p=30.0, target_q=0.0,
                          target_v=1.02 * BASE_KV, voltage_regulator_on=True, min_p=0.0, max_p=130.0)
    net.create_generators(id="G2", voltage_level_id="VL_B2", bus_id="B2", target_p=15.0, target_q=5.0,
                          target_v=BASE_KV, voltage_regulator_on=False, min_p=0.0, max_p=115.0)
    net.create_loads(id="Ld2", voltage_level_id="VL_B2", bus_id="B2", p0=25.0, q0=10.0)
    net.create_loads(id="Ld3", voltage_level_id="VL_B3", bus_id="B3", p0=30.0, q0=15.0)
    bus_view = net.get_bus_breaker_view_buses().loc["B1", "bus_id"]
    net.create_extensions("slackTerminal", voltage_level_id="VL_B1", bus_id=bus_view)
    return net


def two_island_model() -> NetworkModel:
    """Two electrically separate islands, each with its own slack generator and load."""
    net = two_bus_model()
    net.add_bus("B3", base_kV=BASE_KV, is_slack=True)
    net.add_bus("B4", base_kV=BASE_KV)
    net.add_generator("B3", GeneratorUnit(name="G3", generator=Generator(name="SlackGen2", p_n_MW=10.0, v_n_pu=1.0)))
    net.add_load("B4", LoadUnit(name="Ld4", load=Load(name="PQ4", p_n_MW=10.0, q_n_MVAr=5.0)))
    net.add_line("L2", "B3", "B4", length_km=LINE_KM, R=LINE_R_OHM_PER_KM, X=LINE_X_OHM_PER_KM)
    return net


# ---------------------------------------------------------------------------
# Tests that run without pypowsybl
# ---------------------------------------------------------------------------
def test_missing_pypowsybl_raises_actionable_importerror(monkeypatch):
    monkeypatch.setitem(sys.modules, "pypowsybl", None)  # makes `import pypowsybl` fail
    with pytest.raises(ImportError, match=r"pip install -e .*powsybl"):
        adapter.to_powsybl(two_bus_model())
    with pytest.raises(ImportError, match="powsybl"):
        adapter.run_loadflow(two_bus_model())


def test_package_does_not_import_pypowsybl():
    """Importing pecanet must not pull in the optional backend (fresh interpreter)."""
    # The child must import the same pecanet as this process, whatever the working directory.
    package_parent = str(Path(pecanet.__file__).resolve().parent.parent)
    python_path = os.pathsep.join(filter(None, [package_parent, os.environ.get("PYTHONPATH")]))
    code = "import sys, pecanet; assert 'pypowsybl' not in sys.modules, 'pypowsybl was imported'"
    subprocess.run([sys.executable, "-c", code], check=True, env={**os.environ, "PYTHONPATH": python_path})


def test_synthetic_ids_are_deterministic():
    net = two_bus_model()
    bus = net.get_bus("B1")
    assert adapter.substation_id(bus) == adapter.substation_id("B1") == "S_B1"
    assert adapter.voltage_level_id(bus) == adapter.voltage_level_id("B1") == "VL_B1"


def test_generator_limits_explicit_win_and_defaults_bracket_setpoint():
    net = two_bus_model()
    bus = net.get_bus("B1")
    unit = bus.generators[0]
    assert adapter.generator_limits(unit, bus) == (0.0, LOAD_P_MW + bus.base_MVA)
    unit.p_set_MW = -5.0  # absorbing unit: the default range still contains the set-point
    assert adapter.generator_limits(unit, bus) == (-5.0, bus.base_MVA)
    unit.generator.p_min_MW = -10.0
    unit.generator.p_max_MW = 50.0
    assert adapter.generator_limits(unit, bus) == (-10.0, 50.0)


def test_preflight_rejects_empty_model():
    with pytest.raises(ValueError, match="no buses"):
        adapter._check_loadflow_ready(NetworkModel("empty"))


def test_preflight_rejects_iidm_id_collisions():
    net = two_bus_model()
    net.add_load("B2", LoadUnit(name="L1", load=Load(name="PQx", p_n_MW=1.0)))  # same name as the line
    with pytest.raises(ValueError, match="IIDM id 'L1' is used by both line 'L1' and load unit 'L1'"):
        adapter._check_loadflow_ready(net)

    net = two_bus_model()
    net.add_bus("VL_B1", base_kV=BASE_KV)  # clashes with the synthetic voltage level of B1
    with pytest.raises(ValueError, match="IIDM id 'VL_B1'"):
        adapter._check_loadflow_ready(net)


def test_preflight_rejects_missing_setpoints():
    net = two_bus_model()
    net.add_generator("B2", GeneratorUnit(name="G2", generator=Generator(name="NoP")))
    net.add_load("B2", LoadUnit(name="Ld2", load=Load(name="NoP_load")))
    with pytest.raises(ValueError) as excinfo:
        adapter._check_loadflow_ready(net)
    message = str(excinfo.value)
    assert "generator unit 'G2' has no active-power set-point" in message
    assert "load unit 'Ld2' has no active-power set-point" in message


def test_preflight_rejects_setpoint_outside_explicit_limits():
    net = two_bus_model()
    unit = net.get_bus("B1").generators[0]
    unit.generator.p_max_MW = LOAD_P_MW / 2
    with pytest.raises(ValueError, match="exceeds p_max_MW"):
        adapter._check_loadflow_ready(net)
    unit.generator.p_max_MW = None
    unit.generator.p_min_MW = LOAD_P_MW * 2
    with pytest.raises(ValueError, match="below p_min_MW"):
        adapter._check_loadflow_ready(net)


def test_preflight_rejects_different_voltage_setpoints_on_one_bus():
    net = two_bus_model()
    # 0.5 % apart: OpenLoadFlow would keep G1's target and drop G1b's without a warning
    second = net.add_generator("B1", GeneratorUnit(
        name="G1b", generator=Generator(name="SG2", p_n_MW=5.0), v_set_pu=1.005))
    with pytest.raises(ValueError, match=r"bus 'B1' has voltage-regulating generator units with different "
                                         r"voltage set-points \(G1: 1.0 p.u., G1b: 1.005 p.u.\)"):
        adapter._check_loadflow_ready(net)
    second.v_set_pu = 1.0 + 1e-12  # equal up to round-off: one set-point
    adapter._check_loadflow_ready(net)


def test_preflight_rejects_two_slacks_in_one_component():
    net = two_bus_model()
    net.get_bus("B2").is_slack = True
    with pytest.raises(ValueError, match="same connected component"):
        adapter._check_loadflow_ready(net)
    # one slack per island is fine
    adapter._check_loadflow_ready(two_island_model())


def test_preflight_rejects_slack_bus_without_equipment():
    net = two_bus_model()
    net.add_bus("B3", base_kV=BASE_KV, is_slack=True)  # no line, generator or load
    with pytest.raises(ValueError, match="slack bus 'B3' has no line, generator or load attached"):
        adapter._check_loadflow_ready(net)


def test_preflight_warns_without_slack_or_regulation(caplog):
    net = two_bus_model(slack=False)
    with caplog.at_level(logging.WARNING, logger=adapter.logger.name):
        adapter._check_loadflow_ready(net)
    assert "has no slack bus" in caplog.text

    caplog.clear()
    net = two_bus_model()
    net.get_bus("B1").generators[0].generator.v_n_pu = None  # slack bus without voltage regulation
    with caplog.at_level(logging.WARNING, logger=adapter.logger.name):
        adapter._check_loadflow_ready(net)
    assert "no voltage-regulating generator" in caplog.text


# ---------------------------------------------------------------------------
# Export structure
# ---------------------------------------------------------------------------
def test_to_powsybl_structure(pp):
    model = three_bus_model()
    net = adapter.to_powsybl(model)

    vls = net.get_voltage_levels()
    assert sorted(vls.index) == ["VL_B1", "VL_B2", "VL_B3"]
    assert (vls["nominal_v"] == BASE_KV).all()
    assert (vls["substation_id"].values == ["S_B1", "S_B2", "S_B3"]).all()
    assert sorted(net.get_bus_breaker_view_buses().index) == ["B1", "B2", "B3"]

    lines = net.get_lines()
    for name, (u, v, km, r, x, b) in THREE_BUS_LINES.items():
        row = lines.loc[name]
        assert row["r"] == pytest.approx(r * km)
        assert row["x"] == pytest.approx(x * km)
        assert row["b1"] == pytest.approx(b * km / 2) and row["b2"] == pytest.approx(b * km / 2)
        assert row["g1"] == 0.0 and row["g2"] == 0.0
        assert row["voltage_level1_id"] == f"VL_{u}" and row["voltage_level2_id"] == f"VL_{v}"

    gens = net.get_generators()
    assert gens.loc["G1", "voltage_regulator_on"] and gens.loc["G1", "target_v"] == pytest.approx(1.02 * BASE_KV)
    assert gens.loc["G1", "target_p"] == 30.0 and gens.loc["G1", "max_p"] == 30.0 + 100.0
    assert not gens.loc["G2", "voltage_regulator_on"]
    assert gens.loc["G2", "target_q"] == 5.0 and gens.loc["G2", "target_v"] == BASE_KV  # placeholder
    assert gens.loc["G2", "bus_id"] == net.get_bus_breaker_view_buses().loc["B2", "bus_id"]

    loads = net.get_loads()
    assert loads.loc["Ld3", "p0"] == 30.0 and loads.loc["Ld3", "q0"] == 15.0

    slack = net.get_extensions("slackTerminal")
    assert list(slack.index) == ["VL_B1"]
    assert slack.loc["VL_B1", "bus_id"] == adapter.bus_view_ids(net).loc["B1"]


def test_to_powsybl_unspecified_q_defaults_to_zero(pp):
    model = two_bus_model()
    model.get_bus("B2").loads[0].load.q_n_MVAr = None
    model.add_generator("B2", GeneratorUnit(name="G2", generator=Generator(name="PQg", p_n_MW=1.0)))
    net = adapter.to_powsybl(model)
    assert net.get_loads().loc["Ld1", "q0"] == adapter.UNSPECIFIED_Q_MVAR
    assert net.get_generators().loc["G2", "target_q"] == adapter.UNSPECIFIED_Q_MVAR


def test_slack_bus_needs_equipment_to_be_pinned(pp):
    model = two_bus_model()
    model.add_bus("B3", base_kV=BASE_KV, is_slack=True)
    with pytest.raises(ValueError, match="slack bus 'B3' has no line, generator or load attached"):
        adapter.to_powsybl(model)  # used to fail inside pypowsybl when pinning the slack
    model.add_load("B3", LoadUnit(name="Ld3", load=Load(name="PQ3", p_n_MW=1.0)))  # any equipment will do
    slack = adapter.to_powsybl(model).get_extensions("slackTerminal")
    assert sorted(slack.index) == ["VL_B1", "VL_B3"]


def test_to_powsybl_without_lines_or_units(pp):
    model = NetworkModel("lonely")
    model.add_bus("B1", base_kV=BASE_KV)
    net = adapter.to_powsybl(model)
    assert list(net.get_bus_breaker_view_buses().index) == ["B1"]
    assert net.get_lines().empty and net.get_generators().empty and net.get_loads().empty


# ---------------------------------------------------------------------------
# Load flow
# ---------------------------------------------------------------------------
def test_run_loadflow_two_bus_analytical(pp):
    model = two_bus_model()
    result = adapter.run_loadflow(model)
    v2_pu, angle2_deg, p_loss = two_bus_analytical()
    assert p_loss > P_TOL_MW  # otherwise the loss checks below could not fail

    assert result.converged and result.status == "CONVERGED"
    assert result.reference_bus == "B1" and result.slack_buses == ["B1"]
    # Generation was set to the load, so the single slack bus is left with the losses.
    assert result.slack_mismatch_MW == pytest.approx(p_loss, abs=P_TOL_MW)
    assert result.buses.loc["B1", "v_pu"] == pytest.approx(1.0, abs=V_TOL_PU)
    assert result.buses.loc["B1", "angle_deg"] == pytest.approx(0.0, abs=ANGLE_TOL_DEG)
    assert result.buses.loc["B2", "v_pu"] == pytest.approx(v2_pu, abs=V_TOL_PU)
    assert result.buses.loc["B2", "angle_deg"] == pytest.approx(angle2_deg, abs=ANGLE_TOL_DEG)
    assert result.lines.loc["L1", "p1_MW"] == pytest.approx(LOAD_P_MW + p_loss, abs=P_TOL_MW)
    assert result.lines.loc["L1", "p2_MW"] == pytest.approx(-LOAD_P_MW, abs=P_TOL_MW)
    assert result.lines.loc["L1", "q2_MVAr"] == pytest.approx(-LOAD_Q_MVAR, abs=P_TOL_MW)
    assert result.lines.loc["L1", "p_loss_MW"] == pytest.approx(p_loss, abs=P_TOL_MW)


def test_run_loadflow_writes_solution_and_frames(pp):
    model = two_bus_model()
    result = adapter.run_loadflow(model)
    v2_pu, angle2_deg, p_loss = two_bus_analytical()

    assert list(result.buses.index) == ["B1", "B2"] and list(result.lines.index) == ["L1"]
    assert list(result.generators.index) == ["G1"] and list(result.loads.index) == ["Ld1"]
    assert result.generators.loc["G1", "p_MW"] == pytest.approx(LOAD_P_MW + p_loss, abs=P_TOL_MW)  # generation positive
    assert result.generators.loc["G1", "q_MVAr"] > 0
    assert result.loads.loc["Ld1", "p_MW"] == pytest.approx(LOAD_P_MW, abs=P_TOL_MW)  # consumption positive
    assert result.loads.loc["Ld1", "q_MVAr"] == pytest.approx(LOAD_Q_MVAR, abs=P_TOL_MW)

    b2 = model.get_bus("B2")
    assert b2.solution.v_pu == pytest.approx(v2_pu, abs=V_TOL_PU)
    assert b2.solution.v_kV == pytest.approx(v2_pu * BASE_KV, abs=V_TOL_PU * BASE_KV)
    assert b2.solution.angle_deg == pytest.approx(angle2_deg, abs=ANGLE_TOL_DEG)
    assert model.get_line("L1").solution.p_loss_MW == pytest.approx(p_loss, abs=P_TOL_MW)
    assert model.get_bus("B1").generators[0].solution.p_MW == pytest.approx(LOAD_P_MW + p_loss, abs=P_TOL_MW)
    assert b2.loads[0].solution.q_MVAr == pytest.approx(LOAD_Q_MVAR, abs=P_TOL_MW)
    # solved values survive a serialization round trip
    restored = NetworkModel.from_dict(model.to_dict())
    assert restored.get_bus("B2").solution == b2.solution


def test_write_results_false_leaves_model_untouched(pp):
    model = two_bus_model()
    stale = BusSolution(v_pu=0.5, angle_deg=1.0, v_kV=55.0)
    model.get_bus("B2").solution = stale
    result = adapter.run_loadflow(model, write_results=False)
    assert result.converged
    assert model.get_bus("B2").solution is stale
    assert model.get_line("L1").solution is None


def test_run_loadflow_replaces_previous_solution(pp):
    model = two_bus_model()
    adapter.run_loadflow(model)
    first = model.get_bus("B2").solution.v_pu
    model.get_bus("B2").loads[0].p_set_MW = 2 * LOAD_P_MW
    adapter.run_loadflow(model)
    assert model.get_bus("B2").solution.v_pu < first


#: A load this large on a 110 kV line (thermal limit of a few hundred MW) has no
#: power-flow solution, so Newton-Raphson must diverge.
IMPOSSIBLE_LOAD_MW = 100 * LOAD_P_MW * POWSYBL_BASE_MVA


def test_result_frames_keep_their_columns_when_empty(pp):
    model = NetworkModel("lonely")
    model.add_bus("B1", base_kV=BASE_KV)  # no lines, generators or loads
    result = adapter.run_loadflow(model, write_results=False)
    expected = {
        "lines": ("line", ["p1_MW", "q1_MVAr", "p2_MW", "q2_MVAr", "p_loss_MW"]),
        "generators": ("unit", ["p_MW", "q_MVAr"]),
        "loads": ("unit", ["p_MW", "q_MVAr"]),
    }
    for frame_name, (index_name, columns) in expected.items():
        frame = getattr(result, frame_name)
        assert frame.empty and frame.index.name == index_name and list(frame.columns) == columns, frame_name
        assert all(dtype == np.float64 for dtype in frame.dtypes), frame_name


def test_non_converged_run_leaves_no_solution(pp):
    model = two_bus_model()
    model.get_bus("B2").loads[0].p_set_MW = IMPOSSIBLE_LOAD_MW
    result = adapter.run_loadflow(model)
    assert not result.converged and result.status != "CONVERGED"
    assert all(b.solution is None for b in model.buses)
    assert model.get_line("L1").solution is None
    assert list(result.buses.index) == ["B1", "B2"]  # diagnostics still available


def test_run_loadflow_dc(pp):
    model = two_bus_model()
    result = adapter.run_loadflow(model, dc=True)
    assert result.converged
    assert result.lines.loc["L1", "p1_MW"] == pytest.approx(LOAD_P_MW, abs=P_TOL_MW)
    assert result.lines.loc["L1", "p_loss_MW"] == pytest.approx(0.0, abs=P_TOL_MW)
    assert model.get_bus("B2").solution.angle_deg < 0
    # DC assumptions replace the NaN magnitudes / reactive powers of solved elements
    assert model.get_bus("B2").solution.v_pu == adapter.DC_FLAT_VOLTAGE_PU
    assert model.get_bus("B2").solution.v_kV == adapter.DC_FLAT_VOLTAGE_PU * BASE_KV
    assert model.get_line("L1").solution.q1_MVAr == adapter.DC_REACTIVE_POWER_MVAR
    assert model.get_bus("B1").generators[0].solution.p_MW == pytest.approx(LOAD_P_MW, abs=P_TOL_MW)
    assert model.get_bus("B1").generators[0].solution.q_MVAr == adapter.DC_REACTIVE_POWER_MVAR
    assert model.get_bus("B2").loads[0].solution.q_MVAr == adapter.DC_REACTIVE_POWER_MVAR


def test_slack_generation_includes_losses(pp):
    """The slack generator supplies load + losses, split by max_p when the bus has several units."""
    model = two_bus_model()
    model.add_generator("B1", GeneratorUnit(
        name="G1b", generator=Generator(name="Peaker", p_n_MW=0.0, p_min_MW=0.0, p_max_MW=100.0)))
    model.get_bus("B1").generators[0].generator.p_min_MW = 0.0
    model.get_bus("B1").generators[0].generator.p_max_MW = 300.0  # 3:1 participation vs the peaker
    result = adapter.run_loadflow(model)
    assert result.converged
    _, _, p_loss = two_bus_analytical()
    assert result.generators["p_MW"].sum() == pytest.approx(LOAD_P_MW + p_loss, abs=P_TOL_MW)
    assert result.generators.loc["G1", "p_MW"] == pytest.approx(LOAD_P_MW + 0.75 * p_loss, abs=P_TOL_MW)
    assert result.generators.loc["G1b", "p_MW"] == pytest.approx(0.25 * p_loss, abs=P_TOL_MW)


def test_run_loadflow_mirror_build_three_bus(pp):
    model = three_bus_model()
    result = adapter.run_loadflow(model)
    assert result.converged

    mirror = mirror_three_bus(pp)
    mirror_results = pp.loadflow.run_ac(
        mirror, parameters=pp.loadflow.Parameters(distributed_slack=False, read_slack_bus=True, write_slack_bus=False))
    assert mirror_results[0].status.name == "CONVERGED"
    mirror_buses = mirror.get_bus_breaker_view_buses()
    mirror_lines = mirror.get_lines()
    for name in ("B1", "B2", "B3"):
        assert result.buses.loc[name, "v_kV"] == pytest.approx(mirror_buses.loc[name, "v_mag"], abs=V_TOL_PU * BASE_KV)
        assert result.buses.loc[name, "angle_deg"] == pytest.approx(mirror_buses.loc[name, "v_angle"], abs=ANGLE_TOL_DEG)
    for name in THREE_BUS_LINES:
        assert result.lines.loc[name, "p1_MW"] == pytest.approx(mirror_lines.loc[name, "p1"], abs=P_TOL_MW)
        assert result.lines.loc[name, "q2_MVAr"] == pytest.approx(mirror_lines.loc[name, "q2"], abs=P_TOL_MW)
    # power balance: generation = load + losses
    losses = result.lines["p_loss_MW"].sum()
    assert result.generators["p_MW"].sum() == pytest.approx(result.loads["p_MW"].sum() + losses, abs=P_TOL_MW)
    assert result.generators.loc["G2", "p_MW"] == pytest.approx(15.0, abs=P_TOL_MW)  # PQ unit holds its set-point


def test_no_slack_lets_openloadflow_choose(pp, caplog):
    model = two_bus_model(slack=False)
    with caplog.at_level(logging.WARNING, logger=adapter.logger.name):
        result = adapter.run_loadflow(model)
    assert "has no slack bus" in caplog.text
    assert result.converged
    assert result.slack_buses and set(result.slack_buses) <= {"B1", "B2"}
    assert result.reference_bus in {"B1", "B2"}


def test_islands_main_component_only_vs_all_components(pp):
    model = two_island_model()
    result = adapter.run_loadflow(model)
    assert result.converged and result.slack_buses == ["B1"]
    assert np.isnan(result.buses.loc["B4", "v_pu"])
    assert model.get_bus("B2").solution is not None
    assert model.get_bus("B4").solution is None and model.get_line("L2").solution is None
    assert model.get_bus("B4").loads[0].solution is None

    result = adapter.run_loadflow(model, all_components=True)
    assert result.converged and sorted(result.slack_buses) == ["B1", "B3"]
    assert len(result.components) == 2
    assert result.generators.loc["G3", "p_MW"] > 10.0  # island slack supplies its own losses
    assert model.get_bus("B4").solution is not None and model.get_line("L2").solution is not None
    assert result.lines.loc["L2", "p2_MW"] == pytest.approx(-10.0, abs=P_TOL_MW)


def test_uncalculated_island_does_not_discard_the_solved_one(pp):
    model = two_bus_model()
    model.add_bus("B3", base_kV=BASE_KV)
    model.add_bus("B4", base_kV=BASE_KV)
    model.add_load("B4", LoadUnit(name="Ld4", load=Load(name="PQ4", p_n_MW=1.0)))  # no generation in this island
    model.add_line("L2", "B3", "B4", length_km=LINE_KM, R=LINE_R_OHM_PER_KM, X=LINE_X_OHM_PER_KM)
    result = adapter.run_loadflow(model, all_components=True)
    assert [c.status.name for c in result.components] == ["CONVERGED", adapter.NOT_CALCULATED_STATUS]
    assert result.converged
    assert model.get_bus("B2").solution is not None and model.get_line("L1").solution is not None
    assert model.get_bus("B4").solution is None and model.get_line("L2").solution is None
    assert model.get_bus("B4").loads[0].solution is None


def test_run_without_any_calculated_component_is_not_converged(pp):
    model = NetworkModel("no_generation")
    model.add_bus("B1", base_kV=BASE_KV, is_slack=True)
    model.add_bus("B2", base_kV=BASE_KV)
    model.add_load("B2", LoadUnit(name="Ld1", load=Load(name="PQ", p_n_MW=LOAD_P_MW)))
    model.add_line("L1", "B1", "B2", length_km=LINE_KM, R=LINE_R_OHM_PER_KM, X=LINE_X_OHM_PER_KM)
    result = adapter.run_loadflow(model)
    assert [c.status.name for c in result.components] == [adapter.NOT_CALCULATED_STATUS]
    assert not result.converged
    assert all(b.solution is None for b in model.buses)


def test_user_parameters_are_used_as_is(pp):
    model = two_bus_model()
    params = pp.loadflow.Parameters(distributed_slack=True, read_slack_bus=True, write_slack_bus=False)
    result = adapter.run_loadflow(model, parameters=params)
    assert result.converged


def test_networkmodel_convenience_methods(pp):
    model = two_bus_model()
    net = model.to_powsybl()
    assert list(net.get_bus_breaker_view_buses().index) == ["B1", "B2"]
    result = model.run_loadflow(dc=True)
    assert result.converged and model.get_line("L1").solution is not None
    model.clear_solution()
    assert model.get_line("L1").solution is None
