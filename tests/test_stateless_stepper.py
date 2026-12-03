"""Models without states: outputs recorded at the fixed times t0 + k * max_step_size.

A model without states has nothing to integrate, and scipy's OdeSolver.step()
goes straight to t_bound when there are no states, so a purely resistive circuit
was recorded at t0 and t_end only (plus its breakpoints): outputs that vary with
time through the sources were not sampled in between. Engine.solve_ode steps
such a model to the fixed times t0 + k * max_step_size instead
(_StatelessStepper); events, topology changes and breakpoints add their rows
without shifting these times. The outputs are algebraic functions of the
sources, so they match their analytic values at every row to rounding.
"""

from math import pi
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import OdeSolver

from pecanet.electrical import Ammeter, Diode, Resistor, VoltageSource, Voltmeter, ElectricalModel
from pecanet.control import CosineSource, OutPort, Step, ControlModel
from pecanet.engine import Engine, EngineSettings
from pecanet.engine.engine import _StatelessStepper

R1 = 1.0          # upper divider resistor (Ohm)
R2 = 3.0          # lower divider resistor (Ohm)
V_AMP = 10.0      # source amplitude (V)
MAX_STEP = 1e-3   # settings.max_step_size: the time between two recorded rows (s)
TOL = 1e-12       # the outputs are algebraic in the sources: exact to rounding
SOLVERS = ["RK45", "RK23", "DOP853", "Radau", "BDF", "LSODA"]


def _source_engine(source_block, *, diode=False, solver="RK45"):
    """A stateless circuit with V1 driven by ``source_block``.

    Divider (default): V1 -- Am -- R1 -- R2 -- gnd, voltmeter Vm across R2.
    ``diode=True``: half-wave rectifier V1 -- D1 -- R1 -- gnd, voltmeter Vm across R1.
    """
    em = ElectricalModel("stateless")
    em.add_node(0, is_ground=True)
    em.add_component(VoltageSource("V1", control_port_name="V_port"), p=1, n=0)
    if diode:
        em.add_component(Diode("D1"), p=1, n=2)
        em.add_component(Resistor("R1", R1), p=2, n=0)
        em.add_component(Voltmeter(name="Vm"), p=2, n=0)
    else:
        em.add_component(Ammeter(name="Am"), p=1, n=2)
        em.add_component(Resistor("R1", R1), p=2, n=3)
        em.add_component(Resistor("R2", R2), p=3, n=0)
        em.add_component(Voltmeter(name="Vm"), p=3, n=0)
    cm = ControlModel("stateless_ctrl")
    port = OutPort("V_port")
    cm.add(source_block, port)
    cm.connect(source_block, 0, port, 0)
    engine = Engine(em, cm)
    engine.settings = EngineSettings(solver=solver, max_step_size=MAX_STEP)
    engine.initialize()
    return engine


def _repeated_times(t):
    """Time stamps recorded twice (left and right limit of a jump)."""
    t = np.asarray(t)
    return t[1:][np.diff(t) == 0.0]


@pytest.mark.parametrize("solver", SOLVERS)
def test_stateless_divider_is_recorded_every_max_step_and_matches_the_analytic_outputs(solver):
    """A resistive divider fed by a 1 Hz sine: a row every max_step_size, exact at every row.

    Without states there is nothing to integrate, so the solver setting does not
    matter. Before the fixed steps, the run had two rows (t = 0 and t = 1, where
    the sine is zero), so the outputs in between were never sampled.
    """
    engine = _source_engine(CosineSource("V_src", amplitude=V_AMP, omega=2 * pi, phase=-pi / 2), solver=solver)
    result = engine.run_simulation(t_span=(0.0, 1.0))

    assert result["success"] is True
    t = result["t"]
    np.testing.assert_allclose(t, np.arange(1001) * MAX_STEP, rtol=0.0, atol=TOL)
    assert result["y"].shape == (0, t.size)
    v_src = V_AMP * np.sin(2 * pi * t)
    v_out = result["data"]["stateless__Vm__v"].to_numpy()
    i_out = result["data"]["stateless__Am__i"].to_numpy()
    assert np.max(np.abs(v_out - v_src * R2 / (R1 + R2))) < TOL
    assert np.max(np.abs(i_out - v_src / (R1 + R2))) < TOL


def test_stateless_step_times_are_not_shifted_by_a_breakpoint_between_them():
    """A Step at t_s between two step times: two rows at t_s, then the steps go on at t0 + k * MAX_STEP."""
    t_s = 10.5 * MAX_STEP
    engine = _source_engine(Step("V_step", t0=t_s, initial_value=1.0, final_value=2.0))
    result = engine.run_simulation(t_span=(0.0, 20 * MAX_STEP))

    assert result["success"] is True
    t = result["t"]
    v_out = result["data"]["stateless__Vm__v"].to_numpy()
    assert list(_repeated_times(t)) == [t_s]
    np.testing.assert_allclose(t[t != t_s], np.arange(21) * MAX_STEP, rtol=0.0, atol=TOL)
    expected = np.where(t < t_s, 1.0, 2.0) * R2 / (R1 + R2)
    expected[np.flatnonzero(t == t_s)[0]] = 1.0 * R2 / (R1 + R2)  # left limit of the step
    assert np.max(np.abs(v_out - expected)) < TOL


def test_stateless_step_times_are_not_shifted_by_located_diode_events():
    """Half-wave rectifier: the commutations are located between step times, and the rows at t0 + k * MAX_STEP stay.

    The source 10 sin(w (t - t_d)) is negative at t = 0, so D1 turns on at t_d and
    commutates every half period after that; the output is max(v, 0) at every row.
    """
    w, t_d = 2 * pi * 50.0, 0.25 * MAX_STEP
    engine = _source_engine(CosineSource("V_src", amplitude=V_AMP, omega=w, phase=-pi / 2 - w * t_d), diode=True)
    result = engine.run_simulation(t_span=(0.0, 40 * MAX_STEP))

    assert result["success"] is True
    t = result["t"]
    v_out = result["data"]["stateless__Vm__v"].to_numpy()
    t_events = t_d + np.arange(4) * 0.01
    np.testing.assert_allclose(result["t_events"], t_events, rtol=0.0, atol=TOL)
    np.testing.assert_allclose(_repeated_times(t), t_events, rtol=0.0, atol=TOL)
    at_step_times = np.abs(t / MAX_STEP - np.round(t / MAX_STEP)) < 1e-9
    np.testing.assert_allclose(t[at_step_times], np.arange(41) * MAX_STEP, rtol=0.0, atol=TOL)
    assert t.size == 41 + 2 * t_events.size  # rows at the step times, plus both limits of every event
    assert np.max(np.abs(v_out - np.maximum(V_AMP * np.sin(w * (t - t_d)), 0.0))) < 1e-9


# ---------------------------------------------------------------------------
# solve_ode on a duck-typed ODE without states
# ---------------------------------------------------------------------------


class _ClockODE:
    """ODE without states whose only output is the time at which it is evaluated."""

    event_names: list = []

    def __init__(self):
        self.initialized = True

    def initialize(self):
        """Nothing to build."""
        self.initialized = True

    @property
    def x_init(self):
        """No states."""
        return []

    def evaluate_sources(self, t):
        """No sources."""
        return []

    def dynamics(self, t, x):
        """Nothing to integrate."""
        return np.empty(0)

    def output(self, t, x, u):
        """The evaluation time."""
        return np.array([t])

    def update(self, t, x, u):
        """No modes."""
        return False


def _bare_engine(**settings):
    """Engine without models (solve_ode only needs settings)."""
    engine = Engine.__new__(Engine)
    engine.settings = EngineSettings(**settings)
    return engine


@pytest.mark.parametrize(
    "t_span, max_step_size, expected",
    [
        # The step times start at t0; the last step ends at t_end, between two step times.
        ((0.25, 0.2605), 1e-3, list(0.25 + np.arange(11) * 1e-3) + [0.2605]),
        # A max_step_size longer than the span leaves t0 and t_end.
        ((0.0, 0.5), 1.0, [0.0, 0.5]),
        # A step time within rounding of t_end is t_end: no step of a few ulps.
        ((0.0, 0.003 + 1e-17), 1e-3, [0.0, 0.001, 0.002, 0.003 + 1e-17]),
    ],
)
def test_solve_ode_steps_a_stateless_ode_at_fixed_times(t_span, max_step_size, expected):
    """Rows at t0 + k * max_step_size and at t_end, each with the outputs at its own time."""
    result = _bare_engine(max_step_size=max_step_size).solve_ode(_ClockODE(), t_span)

    assert result["success"] is True
    assert result["message"] == "finished"
    t = result["t"]
    assert t.size == len(expected)
    np.testing.assert_allclose(t, expected, rtol=0.0, atol=1e-15)
    assert t[0] == t_span[0] and t[-1] == t_span[1]
    np.testing.assert_array_equal(result["out"][:, 1], t)


def test_make_solver_uses_the_stateless_stepper_only_without_states():
    """With states the configured scipy solver integrates as before; without, the stateless stepper."""
    engine = _bare_engine(solver="LSODA", max_step_size=0.25)
    ode = SimpleNamespace(dynamics=lambda t, x: np.zeros_like(x))

    assert isinstance(engine._make_solver(ode, 0.0, np.zeros(1), 1.0), OdeSolver)
    stepper = engine._make_solver(ode, 0.6, np.empty(0), 1.0, run_t0=0.1)
    assert isinstance(stepper, _StatelessStepper)
    times = []
    while stepper.status == "running":
        stepper.step()
        times.append(stepper.t)
    # A restart at 0.6 keeps the step times of the run that started at 0.1: 0.1 + k * 0.25.
    np.testing.assert_allclose(times, [0.85, 1.0], rtol=0.0, atol=1e-15)
