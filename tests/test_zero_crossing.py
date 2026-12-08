"""Zero-crossing (event) detection for diode commutations in Engine.solve_ode.

The engine locates the instant at which a diode slack (ElectricalODE.diode_event_values)
crosses zero on the solver's dense output, truncates the step there, decides the
new conduction modes just past the root and restarts the solver. These tests
cover the engine machinery on a duck-typed ODE, the diode slack definition on
small circuits, and end-to-end commutations on half-wave and full-bridge
rectifiers, where every commutation satisfies an exact analytic condition.
"""

import json
import logging
from math import cos, exp, pi, sin

import numpy as np
import pytest
from scipy.optimize import brentq

from pecanet.electrical import (
    Capacitor,
    Diode,
    Inductor,
    Resistor,
    VoltageSource,
    ElectricalModel,
    ElectricalODE,
)
from pecanet.control import CosineSource, OutPort, ControlModel
from pecanet.engine import Engine, EngineSettings
from pecanet.io import ParserJson


# ---------------------------------------------------------------------------
# Engine machinery on a duck-typed ODE (no circuit)
# ---------------------------------------------------------------------------


class _RampODE:
    """Scalar ODE with one event: ``x' = +1`` until ``x`` reaches 0.5, then ``x' = -1``.

    The event function is the consistency slack ``0.5 - x`` of mode 0; in mode 1 it
    is a positive constant (the mode never ends).
    """

    event_names = ["x_half"]

    def __init__(self):
        self.initialized = True
        self.mode = 0
        self.update_calls = []

    def initialize(self):
        """Nothing to build."""
        self.initialized = True

    @property
    def x_init(self):
        """Start at x = 0."""
        return [0.0]

    def evaluate_sources(self, t):
        """No sources."""
        return []

    def dynamics(self, t, x):
        """Ramp up in mode 0, ramp down in mode 1."""
        return np.array([1.0 if self.mode == 0 else -1.0])

    def output(self, t, x, u):
        """Single output: the state itself."""
        return np.array([x[0]])

    def update(self, t, x, u):
        """Latch into mode 1 once the probe state is beyond 0.5."""
        self.update_calls.append((t, float(x[0])))
        new_mode = 1 if (self.mode == 1 or x[0] > 0.5) else 0
        changed = new_mode != self.mode
        self.mode = new_mode
        return changed

    def event_values(self, t, x, u):
        """Slack of the current mode."""
        if self.mode == 0:
            return np.array([0.5 - x[0]])
        return np.array([1.0])


class _ChatteringODE(_RampODE):
    """Sliding mode: both modes are inconsistent on the other side of x = 0.5.

    Mode 0 ramps up with slack ``0.5 - x``; mode 1 ramps down with slack
    ``x - 0.5``. Every restart crosses again at the same instant.
    """

    def update(self, t, x, u):
        self.update_calls.append((t, float(x[0])))
        new_mode = 1 if x[0] > 0.5 else 0
        changed = new_mode != self.mode
        self.mode = new_mode
        return changed

    def event_values(self, t, x, u):
        if self.mode == 0:
            return np.array([0.5 - x[0]])
        return np.array([x[0] - 0.5])


class _StubbornODE(_RampODE):
    """The slack crosses zero but ``update()`` never changes the mode."""

    def update(self, t, x, u):
        self.update_calls.append((t, float(x[0])))
        return False


def _fake_engine():
    """Engine instance whose model is irrelevant (solve_ode only needs settings)."""
    engine = Engine.__new__(Engine)
    engine.settings = EngineSettings()
    return engine


def test_event_is_located_to_root_precision_and_solver_restarts():
    """The ramp crossing at t = 0.5 is located exactly and both limits are recorded."""
    engine = _fake_engine()
    engine.settings.max_step_size = 0.3  # steps straddle the crossing by a wide margin
    ode = _RampODE()
    result = engine.solve_ode(ode, (0.0, 1.0))

    assert result["success"] is True
    assert result["event_names"] == ["x_half"]
    assert len(result["t_events"]) == 1
    t_e = result["t_events"][0]
    assert abs(t_e - 0.5) < 1e-12
    assert result["event_idx"][0].tolist() == [0]

    t = result["t"]
    x = result["y"][0]
    assert np.all(np.diff(t) >= 0.0)
    rows = np.flatnonzero(t == t_e)
    assert rows.size == 2, "left and right limit are recorded at the event"
    assert np.allclose(x[rows], 0.5, atol=1e-12)
    # No overshoot of the old mode past the event is recorded
    assert x.max() <= 0.5 + 1e-12
    # Mode 1 ramps down from the event: x(1) = 0.5 - 0.5
    assert abs(x[-1] - 0.0) < 1e-9
    # The mode was decided past the root, where the slack is unambiguously negative:
    # the first update() call beyond 0.5 is the probe, just after t_e
    probe_t, probe_x = next((t_u, x_u) for t_u, x_u in ode.update_calls if x_u > 0.5)
    assert t_e < probe_t < t_e + 0.1 * engine.settings.max_step_size


def test_sliding_mode_is_integrated_at_step_resolution(caplog):
    """Modes that alternate at one instant are stepped through instead of looping forever.

    Both vector fields point at x = 0.5, so no consistent mode exists on the
    surface. The engine integrates one step in the current mode whenever the
    same event repeats at an instant, which keeps the state within one step of
    the surface (a Filippov-like chatter) and makes time advance.
    """
    engine = _fake_engine()
    engine.settings.max_step_size = 0.3
    with caplog.at_level(logging.INFO):
        result = engine.solve_ode(_ChatteringODE(), (0.0, 1.0))
    assert result["success"] is True
    t = result["t"]
    x = result["y"][0]
    assert t[-1] >= 1.0
    assert len(result["t_events"]) > 2
    after = x[t > 0.5 + 1e-9]
    assert after.size > 0
    assert np.max(np.abs(after - 0.5)) <= engine.settings.max_step_size
    assert any("Sliding mode" in rec.message for rec in caplog.records)


def test_crossing_without_mode_change_falls_back_to_plain_step(caplog):
    """When update() keeps the mode the step is accepted as is and an info message is logged."""
    engine = _fake_engine()
    engine.settings.max_step_size = 0.3
    with caplog.at_level(logging.INFO):
        result = engine.solve_ode(_StubbornODE(), (0.0, 1.0))
    assert result["success"] is True
    assert len(result["t_events"]) == 0
    assert abs(result["y"][0][-1] - 1.0) < 1e-9
    assert any("did not change the mode" in rec.message for rec in caplog.records)


def test_event_detection_can_be_switched_off():
    """With event_detection off the mode still flips, but only at a step end."""
    engine = _fake_engine()
    engine.settings.max_step_size = 0.3
    engine.settings.event_detection = False
    result = engine.solve_ode(_RampODE(), (0.0, 1.0))
    assert result["success"] is True
    assert len(result["t_events"]) == 0
    t = result["t"]
    x = result["y"][0]
    # The flip happens at the end of the step that crossed 0.5, with two rows there
    duplicates = t[1:][np.diff(t) == 0.0]
    assert duplicates.size == 1
    assert duplicates[0] > 0.5
    assert x.max() > 0.5 + 1e-3


# ---------------------------------------------------------------------------
# Diode slack definition on small circuits
# ---------------------------------------------------------------------------


def _vrd_engine(v_input: float):
    """Voltage source, 1 Ohm resistor and a diode in series (no states)."""
    model = ElectricalModel("vrd")
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=v_input), [1, 0])
    model.add_component(Resistor("R1", 1.0), [1, 2])
    model.add_component(Diode("D1"), [2, 0])
    model.initialize()
    engine = Engine(model)
    engine.initialize(initial_conditions=None, initial_inputs=np.array([v_input]))
    return engine


def test_blocking_diode_slack_changes_sign_with_its_bias():
    """A blocking diode's slack is positive while reverse biased, negative once forward biased.

    The sign decides the mode and locates the commutation; the magnitude is the
    reverse voltage of the shunt model, scaled by that model's shunt resistance.
    """
    engine = _vrd_engine(-5.0)
    ode: ElectricalODE = engine.electrical_ode
    diode = engine.electrical_model.components.diodes[0]
    assert ode.event_names == ["D1"]
    assert diode.get_control_value().tolist() == [False]
    x = np.zeros(0)
    g = ode.event_values(0.0, x, np.array([-5.0]))
    assert g.shape == (1,)
    assert g[0] > 0.0
    g = ode.event_values(0.0, x, np.array([5.0]))
    assert g[0] < 0.0


def test_conducting_diode_slack_is_its_current():
    """Conducting and forward biased: slack = i_D = v/R exactly (the shunt carries nothing)."""
    engine = _vrd_engine(5.0)
    ode: ElectricalODE = engine.electrical_ode
    diode = engine.electrical_model.components.diodes[0]
    assert diode.get_control_value().tolist() == [True]
    g = ode.event_values(0.0, np.zeros(0), np.array([5.0]))
    assert g[0] == pytest.approx(5.0, rel=1e-9)
    # Reverse bias while conducting: negative current, the mode must end
    g = ode.event_values(0.0, np.zeros(0), np.array([-5.0]))
    assert g[0] == pytest.approx(-5.0, rel=1e-9)


def test_update_redefines_the_slack():
    """After update() flips the diode the slack is evaluated in the new mode."""
    engine = _vrd_engine(-5.0)
    ode: ElectricalODE = engine.electrical_ode
    assert ode.event_values(0.0, np.zeros(0), np.array([5.0]))[0] < 0.0
    assert ode.update(0.0, np.zeros(0), np.array([5.0])) is True
    assert engine.electrical_model.components.diodes[0].get_control_value().tolist() == [True]
    assert ode.event_values(0.0, np.zeros(0), np.array([5.0]))[0] == pytest.approx(5.0, rel=1e-9)


def _vvrd_ode():
    """Two opposing 1 V sources, a 1 Ohm resistor and a diode in series (no states).

    The diode sees the difference ``V1 - V2`` of two inputs of order 1 V, so a
    forward bias of one ulp of 1 V is within the rounding of that difference.
    """
    model = ElectricalModel("vvrd")
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=1.0), [1, 0])
    model.add_component(VoltageSource("V2", voltage=1.0), [1, 2])
    model.add_component(Resistor("R1", 1.0), [2, 3])
    model.add_component(Diode("D1"), [3, 0])
    model.initialize()
    ode = ElectricalODE(model)
    ode.initialize(initial_input_values=np.array([1.0, 1.0]))
    return ode, model.components.diodes[0]


def test_slack_within_rounding_keeps_the_mode_and_beyond_rounding_flips_it():
    """The mode changes for a forward bias beyond the rounding of the slack, and only then.

    One ulp of the 1 V inputs is within the rounding of ``V1 - V2``, so the
    blocking mode is still consistent and is kept. 1e-12 V is far beyond that
    rounding and turns the diode on, with the 1e-12 A it then carries.
    """
    ode, diode = _vvrd_ode()
    x = np.zeros(0)
    assert ode.update(0.0, x, np.array([1.0, 1.001])) is True     # first update: reverse biased
    assert diode.get_control_value().tolist() == [False]
    one_ulp = np.array([np.nextafter(1.0, 2.0), 1.0])
    assert ode.diode_event_values(x, one_ulp)[0] < 0.0
    assert ode.update(0.0, x, one_ulp) is False
    assert diode.get_control_value().tolist() == [False]
    forward = np.array([1.0 + 1e-12, 1.0])
    assert ode.update(0.0, x, forward) is True
    assert diode.get_control_value().tolist() == [True]
    assert ode.diode_event_values(x, forward)[0] == pytest.approx(1e-12, rel=1e-3)


def _bridge_lc_ode():
    """ElectricalODE of a bridge into R1 (1 kOhm) || (L1 -> C1), the validation rectifier's power stage.

    R1 sits across the bridge output, the 2.3 mH choke L1 leads to the 10 mF C1.
    """
    model = ElectricalModel("bridge_lc")
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource(name="Vac", voltage=0.0), p=1, n=2)
    model.add_component(Diode(name="D1"), p=1, n=3)
    model.add_component(Diode(name="D2"), p=2, n=3)
    model.add_component(Diode(name="D3"), p=0, n=1)
    model.add_component(Diode(name="D4"), p=0, n=2)
    model.add_component(Inductor(name="L1", inductance=0.0023), p=3, n=4)
    model.add_component(Resistor(name="R1", resistance=1000.0), p=3, n=0)
    model.add_component(Capacitor(name="C1", capacitance=1e-2), p=4, n=0)
    ode = ElectricalODE(model)
    ode.initialize()
    return ode, model


def test_bridge_turns_on_at_a_forward_bias_far_below_event_tol():
    """A forward bias of 2e-7 V across the bridge turns D1 and D4 on.

    The pair then carries a current far below any fixed resolution: a fixed LCP
    resolution of 1e-8 A zeroed it and left the pair blocking at a reverse
    voltage of -2e-7 V, a mode that contradicts its own slack. The assertion is
    the committed mode; the current the pair carries scales with the shunt
    resistance of the LCP model.
    """
    ode, model = _bridge_lc_ode()
    x = np.zeros(len(ode.state_vars))  # no choke current
    u = np.array([4e-7])               # V_ac forward biases D1 and D4 by 2e-7 V each
    assert ode.update(0.0, x, u) is True
    assert {diode.name for diode in model.components.diodes if diode.get_control_value()} == {"D1", "D4"}
    assert np.all(ode.diode_event_values(x, u) >= 0.0)


def test_rounding_tie_keeps_the_current_mode():
    """Diodes whose current and reverse voltage are both zero keep their mode.

    At zero source voltage and zero choke current every slack of the bridge is
    exactly zero, so conducting and blocking are both consistent. The LCP returns
    the trivial all-blocking solution; the conducting pair keeps conducting
    instead of switching on the strength of a zero.
    """
    ode, model = _bridge_lc_ode()
    for diode in model.components.diodes:
        diode.set_control_value(diode.name in ("D1", "D4"))
    x = np.zeros(len(ode.state_vars))
    ode.update(0.0, x, np.zeros(1))  # first update: the LCP decides
    assert {diode.name for diode in model.components.diodes if diode.get_control_value()} == {"D1", "D4"}


def test_lcp_solves_only_when_the_committed_modes_no_longer_fit(monkeypatch):
    """Ordinary update() calls keep the diode modes without solving the LCP.

    Circuit: V1 -> S1 -> R1 -> D1 -> ground. Every call tests the committed modes
    against the original model, a few matrix-vector products on cached maps: here
    on every call, because the open switch cuts the diode's branch off, so its
    shunt slack is identically zero and the entry is a tie throughout. The LCP
    itself is only solved when the committed modes no longer fit the original
    model: when the switch closes and when the source reverses while the diode
    conducts.
    """
    from pecanet.electrical import PowerSwitch
    from pecanet.electrical import ode as ode_module

    model = ElectricalModel("vsrd")
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=5.0), [1, 0])
    model.add_component(PowerSwitch("S1", switch_time=1.0), [1, 2])
    model.add_component(Resistor("R1", 1.0), [2, 3])
    model.add_component(Diode("D1"), [3, 0])
    model.initialize()
    ode = ElectricalODE(model)
    ode.initialize(initial_input_values=np.array([5.0]))

    solves = []
    original = ode_module.LCP.solve

    def counting(self, *args, **kwargs):
        solves.append(args)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ode_module.LCP, "solve", counting)
    x = np.zeros(0)
    u = np.array([5.0])
    diode = model.components.diodes[0]

    assert ode.update(0.0, x, u, sw=[0]) is True          # first update: the modes already fit
    assert len(solves) == 0
    assert ode.update(0.1, x, u, sw=[0]) is False         # ordinary step: no LCP
    assert ode.update(0.2, x, u, sw=[0]) is False
    assert len(solves) == 0
    assert ode.update(1.0, x, u, sw=[1]) is True          # switch toggled: LCP, diode turns on
    assert len(solves) == 1
    assert diode.get_control_value().tolist() == [True]
    assert ode.update(1.1, x, u, sw=[1]) is False         # ordinary step: no LCP
    assert len(solves) == 1
    assert ode.update(1.2, x, np.array([-5.0]), sw=[1]) is True   # slack < 0: LCP, diode turns off
    assert len(solves) == 2
    assert diode.get_control_value().tolist() == [False]


def test_lcp_count_in_a_run_equals_the_located_events(monkeypatch):
    """Over a whole run the LCP is solved once per located event, and not at the start.

    At the start the modes the SystemODE initialized its ElectricalODE with
    already fit the original model at ``(t0, x0, u0)``, so they are kept without
    solving the LCP; every located event is a mode that no longer fits.
    """
    from pecanet.electrical import ode as ode_module

    em, cm = _halfwave_rc_models()
    engine = Engine(em, cm)
    engine.initialize()
    engine.settings.max_step_size = 1e-3

    solves = []
    original = ode_module.LCP.solve

    def counting(self, *args, **kwargs):
        solves.append(args)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ode_module.LCP, "solve", counting)
    result = engine.run_simulation(t_span=(0.0, 0.1))
    assert result["success"] is True
    # Nine commutations after t = 0 (see test_halfwave_rectifier_commutations_are_exact)
    assert len(result["t_events"][result["t_events"] > 0.0]) == 9
    assert len(result["t"]) > 100
    assert len(solves) == len(result["t_events"])


def test_circuit_without_diodes_has_no_events():
    """An RLC circuit declares no event functions."""
    with open("test_data/test_rlc.json", "r") as f:
        graph, _ = ParserJson().parse(json.load(f))
    ode = ElectricalODE(ElectricalModel("rlc", graph))
    ode.initialize()
    assert ode.event_names == []
    g = ode.event_values(0.0, np.zeros(len(ode.state_vars)), np.zeros(len(ode.input_vars)))
    assert g.shape == (0,)


# ---------------------------------------------------------------------------
# End-to-end: rectifiers driven by a sine source
# ---------------------------------------------------------------------------

_F_GRID = 50.0


def _sine_control(port_name: str, amplitude: float = 1.0) -> ControlModel:
    """Control model driving ``port_name`` with ``amplitude * sin(2 pi f t)``."""
    cm = ControlModel(f"{port_name}_ctrl")
    src = CosineSource(name="src", amplitude=amplitude, omega=2 * pi * _F_GRID, phase=-pi / 2)
    port = OutPort(name=port_name)
    cm.add_block([src, port])
    cm.connect(from_block=src, from_outport=0, to_block=port, to_inport=0)
    return cm


def _halfwave_rc_models(R_s=1.0, C=1e-3, R_load=10.0):
    """sin(2 pi 50 t) -> D1 -> Rs -> (C1 || Rl) -> ground; one state v_C."""
    em = ElectricalModel("halfwave")
    em.add_node(0, is_ground=True)
    v = VoltageSource(name="Vac", voltage=0.0)
    v.control_port_name = "Vac_port"
    em.add_component(v, p=1, n=0)
    em.add_component(Diode(name="D1"), p=1, n=2)
    em.add_component(Resistor(name="Rs", resistance=R_s), p=2, n=3)
    em.add_component(Capacitor(name="C1", capacitance=C), p=3, n=0)
    em.add_component(Resistor(name="Rl", resistance=R_load), p=3, n=0)
    return em, _sine_control("Vac_port")


def _bridge_rc_models(R_s=1.0, C=1e-3, R_load=10.0):
    """Full bridge D1..D4 fed by sin(2 pi 50 t), series Rs into C1 || Rl (damped, no sliding regime)."""
    em = ElectricalModel("bridge")
    em.add_node(0, is_ground=True)
    v = VoltageSource(name="Vac", voltage=0.0)
    v.control_port_name = "Vac_port"
    em.add_component(v, p=1, n=2)
    em.add_component(Diode(name="D1"), p=1, n=3)
    em.add_component(Diode(name="D2"), p=2, n=3)
    em.add_component(Diode(name="D3"), p=0, n=1)
    em.add_component(Diode(name="D4"), p=0, n=2)
    em.add_component(Resistor(name="Rs", resistance=R_s), p=3, n=4)
    em.add_component(Capacitor(name="C1", capacitance=C), p=4, n=0)
    em.add_component(Resistor(name="Rl", resistance=R_load), p=4, n=0)
    return em, _sine_control("Vac_port")


def _bridge_rc_commutation_instants(R_s=1.0, C=1e-3, R_load=10.0, amplitude=1.0, f=_F_GRID):
    """Turn-on and turn-off instant of :func:`_bridge_rc_models` in one half wave of its steady state.

    With ideal diodes the rectified bridge is a two-interval linear circuit, and
    both commutations of a half wave are at ``|v_in| = v_C``: the blocking pair
    becomes forward biased where ``|v_in|`` rises to ``v_C``, and the conducting
    pair's current ``(|v_in| - v_C) / R_s`` reaches zero where ``|v_in|`` falls
    back to it. Over a half wave ``|v_in| = amplitude sin(w t)``, so each interval
    has a closed-form solution::

        conducting:  v_C' = -a v_C + b sin(w t),  a = 1/(R_s C) + 1/(R_load C),
                                                  b = amplitude / (R_s C)
        blocking:    v_C' = -v_C / (R_load C)

    Two unknowns remain, the instants themselves: ``t_off`` is the root of
    ``v_C - |v_in|`` of the conducting solution started at ``t_on``, and the
    blocking decay from ``t_off`` to ``t_on + T/2`` has to return to
    ``|v_in|(t_on)``, since the steady state repeats every half wave. Both are
    solved to machine precision with Brent's method.

    Args:
        R_s: Series resistance in Ohm.
        C: Filter capacitance in F.
        R_load: Load resistance in Ohm.
        amplitude: Source amplitude in V.
        f: Source frequency in Hz.

    Returns:
        ``(t_on, t_off)`` in seconds, in the first positive half wave.
    """
    w = 2 * pi * f
    half = 1.0 / (2 * f)
    a = 1.0 / (R_s * C) + 1.0 / (R_load * C)
    b = amplitude / (R_s * C)
    den = a * a + w * w

    def v_in(t):
        """Rectified source voltage in the first positive half wave."""
        return amplitude * sin(w * t)

    def v_conducting(t, t_on):
        """v_C at t, conducting since t_on, where v_C(t_on) = v_in(t_on)."""
        decay = exp(-a * (t - t_on))
        forced = b * ((a * sin(w * t) - w * cos(w * t))
                      - decay * (a * sin(w * t_on) - w * cos(w * t_on))) / den
        return decay * v_in(t_on) + forced

    def t_off_of(t_on):
        """The instant in (t_on, T/2) where the conducting pair's current reaches zero."""
        return brentq(lambda t: v_conducting(t, t_on) - v_in(t), t_on + half * 1e-6, half, xtol=1e-15)

    def periodicity(t_on):
        """v_C after the blocking decay less v_in at the next turn-on; zero in the steady state."""
        t_off = t_off_of(t_on)
        return v_conducting(t_off, t_on) * exp(-(t_on + half - t_off) / (R_load * C)) - v_in(t_on)

    t_on = brentq(periodicity, half * 1e-6, half / 2.0, xtol=1e-15)
    return t_on, t_off_of(t_on)


def _run(models, t_end: float, event_detection: bool = True, max_step: float = 1e-3):
    """Initialize an Engine on ``models`` and run it to ``t_end``."""
    em, cm = models
    engine = Engine(em, cm)
    engine.initialize()
    engine.settings.max_step_size = max_step
    engine.settings.event_detection = event_detection
    result = engine.run_simulation(t_span=(0.0, t_end))
    assert result["success"] is True
    return engine, result


def _state_at_events(result, state_row: int):
    """Value of state ``state_row`` at the left-limit row of every event."""
    t = result["t"]
    values = []
    for t_e in result["t_events"]:
        rows = np.flatnonzero(t == t_e)
        assert rows.size == 2, "two rows (left/right limit) per event"
        values.append(result["y"][state_row][rows[0]])
    return np.asarray(values)


def test_halfwave_rectifier_commutations_are_exact():
    """Every commutation of the R-C half-wave rectifier happens where v_in = v_C.

    Turn-on: the blocking diode becomes forward biased when v_in rises above v_C.
    Turn-off: the diode current (v_in - v_C) / Rs falls to zero when v_in drops
    below v_C. Both are the root of v_in(t) - v_C(t), which the event location
    must hit to root-finder precision although the solver steps are 1 ms.
    """
    engine, result = _run(_halfwave_rc_models(), t_end=0.1)
    assert result["event_names"] == ["D1"]
    t_events = result["t_events"]
    # Turn-on at t = 0, where v_in rises from zero, then two commutations per
    # period. In floating point cos(-pi/2) is 6e-17 V, so the first update already
    # finds the diode forward biased and turns it on; with a source that is exactly
    # zero at t = 0 the turn-on would be a located event there instead.
    assert len(t_events[t_events > 0.0]) == 2 * 4 + 1
    assert result["y"][-1][np.flatnonzero(result["t"] > 0.0)[0]] > 0.0  # conducting from t = 0
    assert np.all(np.diff(t_events) > 0)
    assert all(idx.tolist() == [0] for idx in result["event_idx"])

    v_c = _state_at_events(result, state_row=-1)  # electrical state is last
    v_in = np.sin(2 * pi * _F_GRID * t_events)
    assert np.max(np.abs(v_in - v_c)) < 1e-12

    assert np.all(np.diff(result["t"]) >= 0.0)
    assert result["y"][-1].min() >= -engine.settings.effective_event_tol


def test_halfwave_rectifier_without_events_lags_by_a_step():
    """Without event detection the diode flips at step ends, i.e. away from v_in = v_C."""
    engine, result = _run(_halfwave_rc_models(), t_end=0.1, event_detection=False)
    assert len(result["t_events"]) == 0
    t = result["t"]
    duplicates = t[1:][np.diff(t) == 0.0]  # topology changes still record two rows
    assert duplicates.size >= 8
    v_in = np.sin(2 * pi * _F_GRID * duplicates)
    v_c = np.array([result["y"][-1][np.flatnonzero(t == te)[0]] for te in duplicates])
    # Flips happen up to one step late, so the residual is of order dv/dt * max_step
    assert np.max(np.abs(v_in - v_c)) > 1e-4


def test_bridge_rectifier_commutes_in_pairs_at_the_analytic_instants():
    """Diode pairs of the damped bridge commute simultaneously, at the instants of the ideal circuit.

    The run has to reproduce the analytic steady-state instants
    (:func:`_bridge_rc_commutation_instants`) although its solver steps are 1 ms.
    Four commutations per period and five periods in 0.1 s make 20, of which the
    turn-on at t = 0 is applied by the first update (``sin`` rises from zero
    there) and the other 19 are located. C1 charges from zero over the first
    period, so the comparison starts with the second.

    Each threshold is moved by the leakage of the LCP model's blocking pair,
    ``v_C / R_shunt`` through the 1 Ohm series resistor or about 8e-6 V, hence by
    that voltage over the slope of the switching function: 2.5e-8 s at the turn-on
    (321 V/s) and 1.4e-7 s at the turn-off (90 V/s). Without event location the
    instants would be up to a whole step late.
    """
    engine, result = _run(_bridge_rc_models(), t_end=0.1)
    names = result["event_names"]
    assert sorted(names) == ["D1", "D2", "D3", "D4"]
    t_events = result["t_events"]
    assert np.all(np.diff(t_events) > 0)
    assert len(t_events[t_events > 0.0]) == 19
    # The 20th commutation is the turn-on at t = 0: conducting from the first step
    assert result["y"][-1][np.flatnonzero(result["t"] > 0.0)[0]] > 0.0

    pairs = {frozenset({"D1", "D4"}), frozenset({"D2", "D3"})}
    for idx in result["event_idx"]:
        assert frozenset(names[i] for i in idx) in pairs

    t_on, t_off = _bridge_rc_commutation_instants()
    half = 1.0 / (2 * _F_GRID)
    k = np.arange(1, round(0.1 / half) + 1)
    expected = np.sort(np.concatenate([t_on + k * half, t_off + k * half]))
    steady = 1.0 / _F_GRID  # the first period charges C1 from zero
    expected = expected[(expected > steady) & (expected < 0.1)]
    np.testing.assert_allclose(t_events[t_events > steady], expected, atol=1e-6)
    assert result["y"][-1].min() >= -engine.settings.effective_event_tol


def test_bridge_rectifier_events_beat_plain_stepping():
    """The event-located coarse run matches a fine run; the plain coarse run does not."""
    _, fine = _run(_bridge_rc_models(), t_end=0.06, max_step=1e-5)
    _, coarse_events = _run(_bridge_rc_models(), t_end=0.06, max_step=1e-3)
    _, coarse_plain = _run(_bridge_rc_models(), t_end=0.06, max_step=1e-3, event_detection=False)

    def _rmse(res):
        grid = fine["t"]
        order = np.argsort(res["t"], kind="stable")
        interp = np.interp(grid, res["t"][order], res["y"][-1][order])
        return float(np.sqrt(np.mean((interp - fine["y"][-1]) ** 2)))

    rmse_events = _rmse(coarse_events)
    rmse_plain = _rmse(coarse_plain)
    # Measured: about 5e-3 V with events against 2.4e-2 V without (a factor 4.9)
    assert rmse_events < 0.5 * rmse_plain


def test_system_ode_event_values_match_electrical_slack():
    """SystemODE splits the state/input like update() and forwards the diode slack."""
    engine, result = _run(_halfwave_rc_models(), t_end=0.01)
    system_ode = engine.system_ode
    assert system_ode.event_names == ["D1"]
    t = 0.004
    x = result["y"][:, np.searchsorted(result["t"], t)]
    u = system_ode.evaluate_sources(t)
    g = system_ode.event_values(t, x, u)
    x_elec, u_elec, _, _ = system_ode._child_io(t, x, u)
    elec = [ode for ode in system_ode.odes if isinstance(ode, ElectricalODE)][0]
    assert g.shape == (1,)
    assert g[0] == pytest.approx(elec.diode_event_values(x_elec, u_elec)[0])


def test_time_based_switch_records_both_limits():
    """A time-based switch is not an event function but still restarts the solver with two rows."""
    with open("test_data/engine_switch_meters.json", "r") as f:
        graph, control_graph = ParserJson().parse(json.load(f))
    engine = Engine(ElectricalModel("sw", graph), ControlModel("sw_ctrl", control_graph))
    engine.initialize()
    result = engine.run_simulation(t_span=(0, 1.5))
    assert result["success"] is True
    assert result["switchmap_size"] == 2
    assert len(result["t_events"]) == 0
    t = result["t"]
    assert np.count_nonzero(np.diff(t) == 0.0) == 1
