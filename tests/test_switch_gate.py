"""Gate control of PowerSwitch from the control port.

A PowerSwitch with a ``control_port_name`` is gate-driven: the control OutPort of
that name drives its gate, one signal per phase, and a phase is closed while its
gate signal is above GATE_THRESHOLD (0.5). The gate signals are inputs of the
electrical ODE (after the source values, with zero columns in B and D): SystemODE
wires them to the OutPorts like any other ElectricalODE input, and ElectricalODE.update() sets
the switch positions from them. The engine updates the ODE at every step end and
at every breakpoint, so a gate
driven by a Step or a FixedPWM switches exactly at its edges, and the responses
below match their piecewise analytic solutions to solver precision.
"""

import numpy as np
import pytest

from pecanet.electrical.components import GATE_THRESHOLD
from pecanet.electrical import (
    Capacitor,
    Diode,
    Inductor,
    PowerSwitch,
    Resistor,
    VoltageSource,
    Voltmeter,
    component_from_dict,
    ElectricalODE,
    ElectricalModel,
)
from pecanet.control import Constant, FixedPWM, InPort, Mux, OutPort, Step
from pecanet.system import SystemODE, System
from pecanet.engine import Engine, EngineSettings
from pecanet.electrical.schema import ElectricalModelSchema
from pecanet.electrical.sim_info import ElectricalSimInfo

V_SRC = 5.0   # source voltage (V)
R1 = 1.0      # series resistor (Ohm)
C1 = 0.1      # capacitor (F)
TAU = R1 * C1  # RC time constant (s)
TOL = 1e-8    # comparison tolerance; the runs use rel_tol 1e-10 and abs_tol 1e-12
SOLVERS = ["RK45", "DOP853", "Radau", "BDF", "LSODA"]


def _tight_settings(solver: str = "RK45", max_step_size: float = 0.25) -> EngineSettings:
    """Tight tolerances, so that any switching delay shows far above TOL."""
    return EngineSettings(solver=solver, rel_tol=1e-10, abs_tol=1e-12, max_step_size=max_step_size)


def _repeated_times(t):
    """Time stamps recorded twice (left and right limit of a topology change)."""
    t = np.asarray(t)
    return t[1:][np.diff(t) == 0.0]


def _switch(n_phases: int = 1, **kwargs) -> PowerSwitch:
    """A PowerSwitch 'S1' with sim info for ``n_phases`` phases (all open)."""
    switch = PowerSwitch("S1", **kwargs)
    switch.set_sim_info(ElectricalSimInfo(name="S1", path=("test",), n_phases=n_phases, control_value=False))
    return switch


def _fan_out_model(n_phases: int, switches: dict) -> ElectricalModel:
    """V1 feeds one branch per switch: S_k -- R_S_k to ground, with a voltmeter VM_S_k across R_S_k.

    ``switches`` maps the switch names to their PowerSwitch keyword arguments; a
    voltmeter reads the source voltage while its switch is closed and 0 while it
    is open.
    """
    model = ElectricalModel("fan", n_phases=n_phases)
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", control_port_name="V_port"), p=1, n=0)
    for node, (name, kwargs) in enumerate(switches.items(), start=2):
        model.add_component(PowerSwitch(name, **kwargs), p=1, n=node)
        model.add_component(Resistor(f"R_{name}", 1.0), p=node, n=0)
        model.add_component(Voltmeter(name=f"VM_{name}"), p=node, n=0)
    return model


def _rc_switch_system(name: str, n_phases: int, levels) -> System:
    """V1 -- S1 -- R1 -- C1 -- gnd; V1 is a Constant (one level per phase), S1 is gated by the OutPort 'S1_gate'.

    The caller connects the gate source to ``OutPort("S1_gate")``.
    """
    system = System(name, electrical_model=ElectricalModel(f"{name}_elec", n_phases=n_phases))
    system.add_node(0, is_ground=True)
    system.add_component(VoltageSource("V1", control_port_name="V_port"), p=1, n=0)
    system.add_component(PowerSwitch("S1", control_port_name="S1_gate"), p=1, n=2)
    system.add_component(Resistor("R1", R1), p=2, n=3)
    system.add_component(Capacitor("C1", C1), p=3, n=0)
    value = float(levels[0]) if n_phases == 1 else np.asarray(levels, dtype=float)
    system.connect(Constant("v_ref", value).out[0], OutPort("V_port").inp[0])
    return system


def _unported_gate_system(name: str) -> System:
    """V1 (fixed) -- S1 -- R1 with S1 gated by the port 'S1_gate', which the control model lacks."""
    system = System(name)
    system.add_node(0, is_ground=True)
    system.add_component(VoltageSource("V1", voltage=1.0), p=1, n=0)
    system.add_component(PowerSwitch("S1", control_port_name="S1_gate"), p=1, n=2)
    system.add_component(Resistor("R1", 1.0), p=2, n=0)
    return system


def _freewheeling_current(t, v, r, inductance, duty, frequency):
    """Inductor current of the PWM-switched R-L branch with a freewheeling diode, from i_L(0) = 0.

    In every period S1 is closed for ``duty / frequency`` (i_L relaxes towards
    v / r) and open for the rest (i_L decays through the diode), both with time
    constant L / R.
    """
    tau, period = inductance / r, 1.0 / frequency
    out = np.empty(len(t))
    for j, t_j in enumerate(t):
        i, k = 0.0, 0
        while True:
            on_end = (k + duty) * period
            if t_j <= on_end:
                i = v / r + (i - v / r) * np.exp(-(t_j - k * period) / tau)
                break
            i = v / r + (i - v / r) * np.exp(-duty * period / tau)
            if t_j <= (k + 1) * period:
                i *= np.exp(-(t_j - on_end) / tau)
                break
            i *= np.exp(-(1.0 - duty) * period / tau)
            k += 1
        out[j] = i
    return out


# ---------------------------------------------------------------------------
# PowerSwitch
# ---------------------------------------------------------------------------


def test_power_switch_is_either_time_driven_or_gate_driven():
    """Exactly one of switch_time and control_port_name, also when a switch is deserialized."""
    with pytest.raises(ValueError, match="'S1': either switch_time or control_port_name must be provided"):
        PowerSwitch("S1")
    with pytest.raises(ValueError, match="'S1': control_port_name cannot be combined with switch_time"):
        PowerSwitch("S1", 1.0, control_port_name="S1_gate")
    with pytest.raises(ValueError, match="'S1': either switch_time or control_port_name must be provided"):
        component_from_dict({"type": "PowerSwitch", "name": "S1"})

    assert PowerSwitch("S1", control_port_name="S1_gate").is_gate_driven
    assert not PowerSwitch("S1", 0.5).is_gate_driven


@pytest.mark.parametrize(
    "kwargs, field, value, accepted",
    [
        ({"switch_time": 1.0}, "switch_time", 2.0, True),  # another switch time
        ({"switch_time": 1.0}, "control_port_name", "S1_gate", False),  # both set
        ({"switch_time": 1.0}, "switch_time", None, False),  # neither set
        ({"control_port_name": "S1_gate"}, "control_port_name", "S1_gate2", True),  # another gate port
        ({"control_port_name": "S1_gate"}, "switch_time", 2.0, False),  # both set
        ({"control_port_name": "S1_gate"}, "control_port_name", None, False),  # neither set
    ],
)
def test_assignment_keeps_the_switch_drive(kwargs, field, value, accepted):
    """An assignment that would set both or neither of switch_time and control_port_name raises; the switch is unchanged."""
    switch = PowerSwitch("S1", **kwargs)
    before = (switch.switch_time, switch.control_port_name)
    if accepted:
        setattr(switch, field, value)
        assert getattr(switch, field) == value
        return
    with pytest.raises(ValueError, match=rf"'S1': cannot set {field} to .*the kind of drive is fixed"):
        setattr(switch, field, value)
    assert (switch.switch_time, switch.control_port_name) == before


def test_gate_driven_switch_round_trips_through_serialization():
    """A gate-driven switch is serialized without switch_time, which the wire format allows."""
    model = _fan_out_model(1, {"S1": {"control_port_name": "S1_gate"}, "S2": {"switch_time": 0.5}})
    data = model.model_dump()
    ElectricalModelSchema.model_validate(data)

    gated, timed = ElectricalModel.from_dict(data).components.switches
    assert gated.is_gate_driven and gated.control_port_name == "S1_gate" and gated.switch_time is None
    assert not timed.is_gate_driven and timed.switch_time == 0.5


def test_gate_closes_the_phases_whose_signal_is_above_the_threshold():
    """Each phase follows its own gate signal: closed above 0.5, open otherwise, at any time."""
    switch = _switch(3, control_port_name="S1_gate")
    assert GATE_THRESHOLD == 0.5

    assert switch.position(0.0, [0.0, 0.7, GATE_THRESHOLD]).tolist() == [False, True, False]
    assert switch.position(123.0, [1.0, 1.0, 1.0]).tolist() == [True, True, True]
    # Rounding noise on the logical levels 0 and 1 does not toggle a phase
    assert switch.position(0.0, [1.0 - 1e-15, 1e-15, -1e-15]).tolist() == [True, False, False]
    # position() has no side effects: ElectricalODE sets the positions
    assert switch.get_control_value().tolist() == [False, False, False]


def test_gate_signal_must_hold_one_number_per_phase():
    """A gate-driven switch needs its gate signal: one value per phase, no NaN."""
    switch = _switch(3, control_port_name="S1_gate")
    with pytest.raises(ValueError, match=r"'S1' is gate-driven \(control port 'S1_gate'\) and needs a gate signal"):
        switch.position(0.0)
    with pytest.raises(ValueError, match=r"'S1': gate signal needs one value per phase \(3\), got 2"):
        switch.position(0.0, [1.0, 0.0])
    with pytest.raises(ValueError, match="'S1': gate signal is NaN"):
        switch.position(0.0, [1.0, np.nan, 0.0])


def test_switch_positions_are_a_vector_per_phase():
    """Like a diode, a switch has one position per phase; each phase is a short or an open circuit."""
    switch = _switch(3, switch_time=1.0)
    switch.set_control_value([True, False, True])

    assert switch.get_control_value().tolist() == [True, False, True]
    assert [switch.is_short_circuit(phase) for phase in range(3)] == [True, False, True]
    assert [switch.is_open_circuit(phase) for phase in range(3)] == [False, True, False]
    assert not switch.is_short_circuit() and not switch.is_open_circuit()
    a_v, a_i, a_der = switch.coefficients()
    np.testing.assert_array_equal(a_v, np.diag([1.0, 0.0, 1.0]))  # closed phases: v = 0
    np.testing.assert_array_equal(a_i, np.diag([0.0, 1.0, 0.0]))  # open phase: i = 0
    assert not np.any(a_der)

    switch.set_control_value(1)  # a scalar sets every phase
    assert switch.get_control_value().tolist() == [True, True, True]
    with pytest.raises(ValueError, match=r"PowerSwitch 'S1': control value needs one mode per phase \(3\)"):
        switch.set_control_value([True, False])


def test_gate_driven_switch_has_no_switching_time():
    """A gate-driven switch switches with its gate; the gate's sampling times are the breakpoints."""
    assert PowerSwitch("S1", control_port_name="S1_gate").switching_t.size == 0


# ---------------------------------------------------------------------------
# ElectricalODE
# ---------------------------------------------------------------------------


def test_elec_ode_inputs_end_with_the_gates_of_the_gate_driven_switches():
    """ElectricalODE.inputs: the source values, then one gate input per gate-driven switch and phase."""
    model = _fan_out_model(
        2,
        {
            "S1": {"switch_time": 1.0},
            "S2": {"control_port_name": "S2_gate"},
            "S3": {"control_port_name": "S3_gate"},
        },
    )
    ode = ElectricalODE(model)
    ode.initialize()

    assert ode.inputs.names == ["V1", "S2", "S3"]  # the time-driven S1 has no input
    assert ode.inputs.idx == [[0, 1], [2, 3], [4, 5]]
    assert ode.inputs.labels[1:] == [["fan__S2__g_a(t)", "fan__S2__g_b(t)"], ["fan__S3__g_a(t)", "fan__S3__g_b(t)"]]
    assert [str(var) for var in ode.input_vars[2:]] == ["fan__S2__g_a(t)", "fan__S2__g_b(t)", "fan__S3__g_a(t)", "fan__S3__g_b(t)"]
    # The gates enter no circuit equation: zero columns in B and D (here no states) and in the IO system
    _, B, _, D = ode.state_space
    assert B.shape == (0, 6) and D.shape == (6, 6)
    assert not np.any(D[:, 2:])
    assert list(ode.io_system.input_labels) == [label for labels in ode.inputs.labels for label in labels]


def test_elec_ode_update_takes_the_switch_positions_from_the_gate_inputs():
    """update(t, x, u): gate-driven switches follow their gate inputs in u, time-driven ones their switch_time."""
    model = _fan_out_model(2, {"S1": {"control_port_name": "S1_gate"}, "S2": {"switch_time": 1.0}})
    ode = ElectricalODE(model)
    ode.initialize()
    gated, timed = model.components.switches
    x = np.zeros(0)

    u = np.array([3.0, 4.0, 0.9, 0.1])  # V1 per phase, then the gate of S1 per phase
    assert ode.update(0.0, x, u) is True
    assert gated.get_control_value().tolist() == [True, False]
    assert timed.get_control_value().tolist() == [False, False]
    # Outputs VM_S1 (a, b), VM_S2 (a, b): the source voltage behind a closed phase, 0 behind an open one
    np.testing.assert_allclose(ode.state_space[3] @ u, [3.0, 0.0, 0.0, 0.0], atol=1e-12)

    assert ode.update(0.5, x, np.array([3.0, 4.0, 0.8, 0.0])) is False  # same positions: same topology

    u = np.array([3.0, 4.0, 0.2, 0.6])
    assert ode.update(1.0, x, u) is True
    assert gated.get_control_value().tolist() == [False, True]
    assert timed.get_control_value().tolist() == [True, True]
    np.testing.assert_allclose(ode.state_space[3] @ u, [0.0, 4.0, 3.0, 4.0], atol=1e-12)
    assert len(ode.switchmap) == 3  # all open (compiled by initialize()) and the two topologies set here


def test_elec_ode_update_needs_one_value_per_input():
    """With gate-driven switches, update() reads the gates from u, so u must hold every input."""
    model = _fan_out_model(2, {"S1": {"control_port_name": "S1_gate"}})
    ode = ElectricalODE(model)
    ode.initialize()
    x = np.zeros(0)

    with pytest.raises(ValueError, match="Input value count 2 != input count 4"):
        ode.update(0.0, x, np.array([3.0, 4.0]))
    # Explicit positions (one per switch: a scalar or one entry per phase) override the gates
    ode.update(0.0, x, np.array([3.0, 4.0, 0.0, 0.0]), sw=[[False, True]])
    assert model.components.switches[0].get_control_value().tolist() == [False, True]


# ---------------------------------------------------------------------------
# System, SystemODE and Engine
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver", SOLVERS)
def test_step_gate_closes_the_switch_exactly_at_the_step(solver):
    """V1 -- S1 -- R1 -- C1 with a Step on the gate: S1 closes exactly at the Step's t0."""
    t_on = 0.3137
    system = _rc_switch_system("gate_step", 1, [V_SRC])
    system.connect(Step("gate", t0=t_on).out[0], OutPort("S1_gate").inp[0])
    engine = Engine(system)
    engine.initialize()
    engine.settings = _tight_settings(solver)

    assert engine.all_switching_t(0.0, 1.0).size == 0  # no switch time of its own ...
    assert list(engine.breakpoints(0.0, 1.0)) == [t_on]  # ... but the Step edge is a breakpoint
    result = engine.run_simulation(t_span=(0.0, 1.0))

    assert result["success"] is True
    t, v_c = result["t"], result["y"][0]
    assert list(_repeated_times(t)) == [t_on]
    assert result["switchmap_size"] == 2
    expected = np.where(t <= t_on, 0.0, V_SRC * (1.0 - np.exp(-(t - t_on) / TAU)))
    assert np.max(np.abs(v_c - expected)) < TOL


def test_pwm_gate_with_freewheeling_diode_matches_the_analytic_current():
    """V1 -- S1 -- L1 -- R1 with D1 from ground: a FixedPWM gate switches S1 exactly at its edges.

    While S1 is closed, i_L relaxes towards V/R; when S1 opens, D1 takes over the
    inductor current in the same update (a switch toggle re-decides the diode
    modes), so no diode event is located and no state jumps.
    """
    v, r, inductance, duty, frequency, n_periods = 10.0, 2.0, 5e-3, 0.3, 1e3, 5
    system = System("pwm_rl")
    system.add_node(0, is_ground=True)
    system.add_component(VoltageSource("V1", control_port_name="V_port"), p=1, n=0)
    system.add_component(PowerSwitch("S1", control_port_name="S1_gate"), p=1, n=2)
    system.add_component(Diode("D1"), p=0, n=2)
    system.add_component(Inductor("L1", inductance), p=2, n=3)
    system.add_component(Resistor("R1", r), p=3, n=0)
    system.connect(Constant("v_ref", v).out[0], OutPort("V_port").inp[0])
    system.connect(FixedPWM("pwm", duty_cycle=duty, frequency=frequency).out[0], OutPort("S1_gate").inp[0])
    engine = Engine(system)
    engine.initialize()
    engine.settings = _tight_settings(max_step_size=1e-4)

    t_end = n_periods / frequency
    result = engine.run_simulation(t_span=(0.0, t_end))

    assert result["success"] is True
    assert len(result["t_events"]) == 0
    t, i_l = result["t"], result["y"][0]
    # Every PWM edge after t0 toggles S1, including the rising edge at t_end
    edges = sorted([k / frequency for k in range(1, n_periods + 1)] + [(k + duty) / frequency for k in range(n_periods)])
    assert np.allclose(_repeated_times(t), edges, rtol=0.0, atol=1e-15)
    assert np.max(np.abs(i_l - _freewheeling_current(t, v, r, inductance, duty, frequency))) < TOL


def test_per_phase_gates_close_each_phase_at_its_own_time():
    """Two-phase V1 -- S1 -- R1 -- C1: a Mux of two Steps gates each phase of S1 separately."""
    t_a, t_b = 0.2, 0.45
    system = _rc_switch_system("gate_phases", 2, [V_SRC, 2.0 * V_SRC])
    mux = Mux("gate_mux", n_inports=2)
    system.connect(Step("gate_a", t0=t_a).out[0], mux.inp[0])
    system.connect(Step("gate_b", t0=t_b).out[0], mux.inp[1])
    system.connect(mux.out[0], OutPort("S1_gate").inp[0])
    engine = Engine(system)
    engine.initialize()
    engine.settings = _tight_settings()

    result = engine.run_simulation(t_span=(0.0, 1.0))

    assert result["success"] is True
    t = result["t"]
    assert list(_repeated_times(t)) == [t_a, t_b]
    assert result["switchmap_size"] == 3  # both phases open, phase a closed, both closed
    for phase, (level, t_on) in enumerate([(V_SRC, t_a), (2.0 * V_SRC, t_b)]):
        expected = np.where(t <= t_on, 0.0, level * (1.0 - np.exp(-(t - t_on) / TAU)))
        assert np.max(np.abs(result["y"][phase] - expected)) < TOL


def test_gate_needs_one_signal_per_phase_of_the_switch():
    """The gate OutPort of a three-phase switch carries three signals: a scalar gate does not fit."""
    system = _rc_switch_system("gate_scalar", 3, [V_SRC] * 3)
    system.connect(Step("gate", t0=0.1).out[0], OutPort("S1_gate").inp[0])

    with pytest.raises(AssertionError, match=r"block 'S1_gate' at index 0: expected \(3,\), got \(1,\)"):
        Engine(system).initialize()


def test_gate_port_must_be_an_outport_of_the_control_model():
    """System.initialize() rejects a gate port that is missing or not an OutPort."""
    with pytest.raises(KeyError, match=r"S1_gate \(components: S1\)"):
        _unported_gate_system("gate_missing").initialize()

    system = _unported_gate_system("gate_inport")
    system.control_model.add(InPort("S1_gate"))
    with pytest.raises(TypeError, match=r"S1_gate \(component: S1, expected: OutPort, block: InPort\)"):
        system.initialize()


def test_system_ode_wires_the_gate_like_any_electrical_input():
    """SystemODE needs the gate OutPort like the port of any other electrical input, also without System.initialize()."""
    with pytest.raises(KeyError, match="Control output 'S1_gate' not found in control ODE outputs"):
        SystemODE(_unported_gate_system("gate_system_ode")).initialize()
