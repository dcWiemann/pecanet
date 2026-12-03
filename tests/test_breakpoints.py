"""Solver breakpoints: switch times of power switches and sampling times of control blocks.

Engine.run_simulation() stops the solver exactly at Engine.breakpoints(): the
switch_time of every PowerSwitch (Engine.all_switching_t) and the sampling times
of the control blocks (Engine.all_sampling_t), e.g. the t0 of a Step and the
edges of a FixedPWM. Between two breakpoints the model is evaluated one-sidedly,
so a jump on a breakpoint acts exactly there, and at a breakpoint the topology
of the next segment is decided at its right limit. The responses below therefore
match their piecewise analytic solutions to solver precision.
"""

import numpy as np
import pytest

from pecanet.electrical import (
    Capacitor,
    Diode,
    Inductor,
    PowerSwitch,
    Resistor,
    VoltageSource,
    Voltmeter,
    ElectricalModel,
)
from pecanet.control import Constant, FixedPWM, OutPort, Step, ControlModel
from pecanet.engine import Engine, EngineSettings

V_SRC = 5.0   # source voltage (V)
R1 = 1.0      # series resistor (Ohm)
C1 = 0.1      # capacitor (F); tau = R1 * C1 = 0.1 s
TOL = 1e-8    # comparison tolerance; the runs use rel_tol 1e-10 and abs_tol 1e-12
SOLVERS = ["RK45", "DOP853", "Radau", "BDF", "LSODA"]


def _tight_settings(solver: str = "RK45") -> EngineSettings:
    """Tight tolerances, so that any switching delay shows far above TOL.

    The maximum step is longer than the gaps between the breakpoints, so a solver
    that did not stop at them would step across them.
    """
    return EngineSettings(solver=solver, rel_tol=1e-10, abs_tol=1e-12, max_step_size=0.25)


def _rc_response(t, edges, levels, tau=R1 * C1):
    """Capacitor voltage of an RC low-pass driven by a piecewise-constant voltage.

    The drive is ``levels[i]`` from ``edges[i]`` on (``edges[0]`` is the start of the
    run, where ``v_C = 0``), so ``v_C`` relaxes towards ``levels[i]`` with time
    constant ``tau`` on each interval.
    """
    t = np.asarray(t, dtype=float)
    out = np.empty_like(t)
    for j, t_j in enumerate(t):
        v = 0.0
        for i, level in enumerate(levels):
            start = edges[i]
            end = edges[i + 1] if i + 1 < len(edges) else np.inf
            if t_j <= start:
                break
            v = level + (v - level) * np.exp(-(min(t_j, end) - start) / tau)
        out[j] = v
    return out


def _repeated_times(t):
    """Time stamps recorded twice (left and right limit of a jump)."""
    t = np.asarray(t)
    return t[1:][np.diff(t) == 0.0]


def _source_rc_engine(source_block, capacitance=C1):
    """V1 -- R1 -- C1 -- gnd with V1 driven by ``source_block`` and a voltmeter across V1."""
    em = ElectricalModel("rc_src")
    em.add_node(0, is_ground=True)
    em.add_component(VoltageSource("V1", control_port_name="V_port"), p=1, n=0)
    em.add_component(Resistor("R1", R1), p=1, n=2)
    em.add_component(Capacitor("C1", capacitance), p=2, n=0)
    em.add_component(Voltmeter(name="VM_src"), p=1, n=0)
    cm = ControlModel("rc_src_ctrl")
    port = OutPort("V_port")
    cm.add(source_block, port)
    cm.connect(source_block, 0, port, 0)
    engine = Engine(em, cm)
    engine.initialize()
    engine.settings = _tight_settings()
    return engine


# ---------------------------------------------------------------------------
# Collecting the switch times
# ---------------------------------------------------------------------------


def test_power_switch_switching_t():
    """A switch closes at its switch_time, also for a switch_time of 0 (at t = 0)."""
    assert np.array_equal(PowerSwitch("S1", switch_time=0.3).switching_t, [0.3])
    zero = PowerSwitch("S2", switch_time=0.0)
    assert np.array_equal(zero.switching_t, [0.0])
    assert zero.position(0.0).all() and not zero.position(-1e-9).any()


def _switch_model(*switch_times):
    """V1 -- R1 -- node 2, with one switch from node 2 to ground per switch time."""
    em = ElectricalModel("switches")
    em.add_node(0, is_ground=True)
    em.add_component(VoltageSource("V1", voltage=1.0), p=1, n=0)
    em.add_component(Resistor("R1", 1.0), p=1, n=2)
    for i, switch_time in enumerate(switch_times):
        em.add_component(PowerSwitch(f"S{i}", switch_time=switch_time), p=2, n=0)
    return em


def test_all_switching_t_collects_switch_times_in_span():
    """Sorted, unique, inclusive span (a switch_time of 0 is in a span from 0); times outside the span drop out."""
    engine = Engine(_switch_model(0.7, 0.3, 1.5, 0.3, 0.0, 1.0))
    assert np.array_equal(engine.all_switching_t(0.0, 1.0), [0.0, 0.3, 0.7, 1.0])
    assert np.array_equal(engine.all_switching_t(0.3, 0.6), [0.3])
    assert engine.all_switching_t(0.4, 0.6).size == 0
    with pytest.raises(ValueError):
        engine.all_switching_t(1.0, 0.0)


def test_all_switching_t_empty_without_switches():
    engine = Engine(_switch_model())
    points = engine.all_switching_t(0.0, 1.0)
    assert isinstance(points, np.ndarray)
    assert points.size == 0


def test_breakpoints_are_sampling_and_switching_times():
    """Engine.breakpoints() is the sorted union of all_sampling_t() and all_switching_t()."""
    cm = ControlModel("bp_ctrl")
    cm.add_block(Step("st", t0=0.2))
    cm.add_block(Constant("k", 1.0, sampling_t=[0.3, 0.9]))
    engine = Engine(_switch_model(0.3, 0.5), cm)
    assert np.array_equal(engine.breakpoints(0.0, 1.0), [0.2, 0.3, 0.5, 0.9])


# ---------------------------------------------------------------------------
# Switch times, sampling times and their one-sided limits in simulations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver", SOLVERS)
def test_time_driven_switch_closes_exactly_at_switch_time(solver):
    """V1 -- S1 -- R1 -- C1: the solver stops at switch_time and the switch closes exactly there."""
    t_s = 0.3137
    em = ElectricalModel("rc_switch")
    em.add_node(0, is_ground=True)
    em.add_component(VoltageSource("V1", voltage=V_SRC), p=1, n=0)
    em.add_component(PowerSwitch("S1", switch_time=t_s), p=1, n=2)
    em.add_component(Resistor("R1", R1), p=2, n=3)
    em.add_component(Capacitor("C1", C1), p=3, n=0)
    engine = Engine(em)
    engine.initialize()
    engine.settings = _tight_settings(solver)

    result = engine.run_simulation(t_span=(0.0, 1.0))

    assert result["success"] is True
    t, v_c = result["t"], result["y"][0]
    assert list(_repeated_times(t)) == [t_s]
    assert np.max(np.abs(v_c - _rc_response(t, [0.0, t_s], [0.0, V_SRC]))) < TOL


@pytest.mark.parametrize("t0", [0.0, -0.3])
def test_switch_time_zero_closes_the_switch_at_t_zero(t0):
    """V1 -- S1 -- R1 -- C1 with switch_time 0: closed from the first row of a run from 0, exactly at 0 otherwise."""
    em = ElectricalModel("rc_switch_zero")
    em.add_node(0, is_ground=True)
    em.add_component(VoltageSource("V1", voltage=V_SRC), p=1, n=0)
    em.add_component(PowerSwitch("S1", switch_time=0.0), p=1, n=2)
    em.add_component(Resistor("R1", R1), p=2, n=3)
    em.add_component(Capacitor("C1", C1), p=3, n=0)
    engine = Engine(em)
    engine.initialize()
    engine.settings = _tight_settings()

    result = engine.run_simulation(t_span=(t0, 1.0))

    assert result["success"] is True
    t, v_c = result["t"], result["y"][0]
    # A run from 0 starts closed (no second row); a run from t0 < 0 switches at the breakpoint 0
    assert list(_repeated_times(t)) == ([] if t0 == 0.0 else [0.0])
    assert np.max(np.abs(v_c - _rc_response(t, [t0, 0.0], [0.0, V_SRC]))) < TOL


def test_step_source_jumps_exactly_at_its_sampling_time():
    """A Step-driven source jumps at t0: one row before and one after the jump, exact response."""
    engine = _source_rc_engine(Step("v_step", t0=0.2, initial_value=0.0, final_value=V_SRC))
    result = engine.run_simulation(t_span=(0.0, 1.0))

    assert result["success"] is True
    t, v_c = result["t"], result["y"][0]
    v_src = result["data"]["rc_src__VM_src__v"].to_numpy()
    assert list(_repeated_times(t)) == [0.2]
    assert v_src[t == 0.2] == pytest.approx([0.0, V_SRC], abs=1e-12)
    assert np.max(np.abs(v_c - _rc_response(t, [0.0, 0.2], [0.0, V_SRC]))) < TOL


def test_fixed_pwm_source_edges_act_exactly_at_their_sampling_times():
    """Every FixedPWM edge is a breakpoint, including t0 and t_end; the response is exact.

    The falling edges (k + 0.3) / 10 are computed twice in floating point, by
    all_sampling_t and by FixedPWM's own phase test, and can round to either side
    of each other: the one-sided evaluation makes each edge act exactly at its
    breakpoint anyway.
    """
    duty, frequency, c = 0.3, 10.0, 0.05
    engine = _source_rc_engine(FixedPWM("pwm", duty_cycle=duty, frequency=frequency), capacitance=c)
    result = engine.run_simulation(t_span=(0.0, 0.5))

    assert result["success"] is True
    t, v_c = result["t"], result["y"][0]
    v_src = result["data"]["rc_src__VM_src__v"].to_numpy()
    edges = sorted([k / frequency for k in range(5)] + [(k + duty) / frequency for k in range(5)])
    levels = [1.0 if i % 2 == 0 else 0.0 for i in range(len(edges))]  # FixedPWM switches 1 / 0
    assert np.allclose(_repeated_times(t), edges[1:] + [0.5], rtol=0.0, atol=1e-15)
    assert np.max(np.abs(v_c - _rc_response(t, edges, levels, tau=R1 * c))) < TOL
    # The rising edge at t0 is a breakpoint: row 0 carries its right limit.
    assert v_src[0] == pytest.approx(1.0)
    # So is the rising edge at t_end: its left limit, then its right limit.
    assert v_src[-2:] == pytest.approx([0.0, 1.0])


def test_switch_time_turns_a_diode_on_exactly_at_the_breakpoint():
    """V1 -- S1 -- D1 -- R1 -- L1: the diode starts conducting when the switch closes.

    At the breakpoint the switch toggles at the right limit and the diode modes of
    the new topology are decided there, so i_L(t) = V/R (1 - exp(-(t - t_s) R/L)).
    """
    t_s, inductance = 0.25, 0.1
    em = ElectricalModel("rl_diode_switch")
    em.add_node(0, is_ground=True)
    em.add_component(VoltageSource("V1", voltage=V_SRC), p=1, n=0)
    em.add_component(PowerSwitch("S1", switch_time=t_s), p=1, n=2)
    em.add_component(Diode("D1"), p=2, n=3)
    em.add_component(Resistor("R1", R1), p=3, n=4)
    em.add_component(Inductor("L1", inductance), p=4, n=0)
    engine = Engine(em)
    engine.initialize()
    engine.settings = _tight_settings()

    result = engine.run_simulation(t_span=(0.0, 1.0))

    assert result["success"] is True
    t, i_l = result["t"], result["y"][0]
    expected = np.where(t < t_s, 0.0, V_SRC / R1 * (1.0 - np.exp(-(t - t_s) * R1 / inductance)))
    assert t_s in t
    assert np.max(np.abs(i_l - expected)) < TOL


# ---------------------------------------------------------------------------
# solve_ode on duck-typed ODEs
# ---------------------------------------------------------------------------


class _JumpODE:
    """Scalar ODE ``x' = +1`` up to t = 0.3 and ``x' = -1`` after: a jump in time.

    ``closed_left`` puts t = 0.3 itself on the left side (``t <= 0.3``), the other
    convention on the right (``t < 0.3``); with 0.3 as a breakpoint either one
    gives x(t) = t, then 0.6 - t. ``update`` records the times it is called at.
    """

    event_names: list = []

    def __init__(self, closed_left: bool):
        self.initialized = True
        self.closed_left = closed_left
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
        """Slope +1 before the jump, -1 after."""
        before = t <= 0.3 if self.closed_left else t < 0.3
        return np.array([1.0 if before else -1.0])

    def output(self, t, x, u):
        """The state itself."""
        return np.array([x[0]])

    def update(self, t, x, u):
        """No modes; record the evaluation time."""
        self.update_calls.append(float(t))
        return False


def _bare_engine(**settings):
    """Engine without models (solve_ode only needs settings)."""
    engine = Engine.__new__(Engine)
    engine.settings = EngineSettings(**settings)
    return engine


@pytest.mark.parametrize("solver", ["RK45", "LSODA"])
@pytest.mark.parametrize("closed_left", [True, False])
def test_solver_stops_at_breakpoint_and_evaluates_one_sided(closed_left, solver):
    """The jump acts exactly at the breakpoint, whichever side the ODE puts t = 0.3 on."""
    engine = _bare_engine(solver=solver, max_step_size=0.25)  # steps would straddle 0.3
    ode = _JumpODE(closed_left)
    result = engine.solve_ode(ode, (0.0, 1.0), breakpoints=[0.3, 1.7])

    t, x = result["t"], result["y"][0]
    assert result["success"] is True
    assert 0.3 in t
    assert np.max(np.abs(x - np.where(t <= 0.3, t, 0.6 - t))) < 1e-12
    # The topology after the breakpoint is decided just right of it.
    right_limit = [t_c for t_c in ode.update_calls if 0.3 < t_c < 0.3 + 1e-12]
    assert len(right_limit) == 1
    # Nothing jumps in the outputs, so the breakpoint is recorded once.
    assert list(_repeated_times(t)) == []


def test_solve_ode_without_breakpoints_is_unsegmented():
    """Without breakpoints solve_ode integrates the span in one segment, as before."""
    engine = _bare_engine(max_step_size=0.25)
    ode = _JumpODE(closed_left=False)
    result = engine.solve_ode(ode, (0.0, 1.0))
    assert result["success"] is True
    assert 0.3 not in result["t"]
    assert not [t_c for t_c in ode.update_calls if 0.3 < t_c < 0.3 + 1e-12]


class _StateEventODE:
    """``x' = 1`` from ``x = 0`` with one state event at ``x = x_root`` (so at ``t = x_root``).

    The event function of mode 0 is the steep slack ``slope (x_root - x)``; in mode
    1 it is a positive constant. ``update`` flips to mode 1 once ``x`` is past
    ``x_root``.
    """

    event_names = ["flip"]

    def __init__(self, x_root: float, slope: float = 1e14):
        self.initialized = True
        self.x_root = x_root
        self.slope = slope
        self.mode = 0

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
        """Constant slope."""
        return np.array([1.0])

    def output(self, t, x, u):
        """The mode, so that the flip shows in the outputs."""
        return np.array([float(self.mode)])

    def update(self, t, x, u):
        """Latch into mode 1 once the state is past the root."""
        new_mode = 1 if (self.mode == 1 or x[0] > self.x_root) else 0
        changed = new_mode != self.mode
        self.mode = new_mode
        return changed

    def event_values(self, t, x, u):
        """Slack of the current mode."""
        if self.mode == 0:
            return np.array([self.slope * (self.x_root - x[0])])
        return np.array([1.0])


def test_event_one_ulp_before_a_breakpoint_takes_place_at_the_breakpoint(monkeypatch):
    """An event within the same-instant window of a breakpoint is not followed by a sliver segment.

    LSODA cannot start on an interval of one or two ulps ("Unexpected istate in
    LSODA"), so restarting the solver at an event located one ulp before the
    breakpoint would end the run. Such a root is rare, so the root finder is made
    to return it: the event is recorded where it was located and the run
    continues from the breakpoint.
    """
    t_b = 0.5
    t_e = float(np.nextafter(t_b, -np.inf))
    locate_event = Engine._locate_event.__func__

    def locate_one_ulp_before_the_breakpoint(cls, event_fn, sol, *args):
        _, _, fired = locate_event(cls, event_fn, sol, *args)
        return t_e, np.array(sol(t_e), dtype=float), fired

    monkeypatch.setattr(Engine, "_locate_event", classmethod(locate_one_ulp_before_the_breakpoint))
    engine = _bare_engine(solver="LSODA", max_step_size=0.25)
    result = engine.solve_ode(_StateEventODE(t_b - 1e-6), (0.0, 1.0), breakpoints=[t_b])

    assert result["success"] is True, result["message"]
    assert list(result["t_events"]) == [t_e]
    assert result["t"][-1] == 1.0
    assert result["y"][0][-1] == pytest.approx(1.0, abs=1e-9)


def test_split_breakpoints_groups_points_within_rounding():
    """Points that close count as one instant; boundary points mark t0 / t_end."""
    w = Engine._same_instant_window
    t0_right, stops = Engine._split_breakpoints(
        [0.5 + 1e-15, 0.0, 0.5, 1.0, -0.5, 2.0, np.nan, np.inf, 1e-17], 0.0, 1.0
    )
    assert t0_right == 1e-17 + w(1e-17)
    assert [stop.t for stop in stops] == [0.5, 1.0]
    assert stops[0].t_left == 0.5 - w(0.5)
    assert stops[0].t_right == 0.5 + 1e-15 + w(0.5 + 1e-15)
    assert stops[1].t_left == 1.0 - w(1.0)
    assert Engine._split_breakpoints(None, 0.0, 1.0) == (None, [])
    assert Engine._split_breakpoints([], 0.0, 1.0) == (None, [])
    # Breakpoints a hair apart beyond the merge distance stay separate instants.
    _, stops = Engine._split_breakpoints([0.3, 0.3 + 1e-12], 0.0, 1.0)
    assert [stop.t for stop in stops] == [0.3, 0.3 + 1e-12]
    assert stops[0].t_right < stops[1].t_left
