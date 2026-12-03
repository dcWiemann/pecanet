import logging
from typing import Any, Callable, List, NamedTuple, Optional, Sequence, Tuple, Union
import networkx as nx
from scipy.integrate import RK45, RK23, DOP853, Radau, BDF, LSODA
from scipy.optimize import brentq
import numpy as np
import pandas as pd
from pecanet.electrical.ode import ElectricalODE
from pecanet.electrical.model import ElectricalModel
from pecanet.engine.settings import EngineSettings
from pecanet.control.model import ControlModel
from pecanet.system.ode import SystemODE
from pecanet.system.model import System
from pecanet.base.ode import ODE
from pecanet.base.operating_point import OperatingPoint

_EPS = float(np.finfo(float).eps)

# The post-event mode is decided where every fired slack is at least this fraction of
# event_tol below zero (see Engine._probe_update).
_PROBE_MARGIN_FRACTION = 0.1

# Breakpoints closer together than this many same-instant windows count as one
# instant (see Engine._split_breakpoints). Dimensionless: the unit is one window,
# Engine._same_instant_window(t) = 64 EPS (1 + |t|) seconds, so the merge distance
# is 256 EPS (1 + |t|) s (5.7e-14 s at t = 0, 1.1e-13 s at t = 1 s). More than
# two windows keep the one-sided evaluation times of neighbouring instants apart;
# the rest is margin.
_BREAKPOINT_MERGE_WINDOWS = 4.0


class _Breakpoint(NamedTuple):
    """An instant at which ``Engine.solve_ode`` stops the solver exactly.

    Attributes:
        t: Time at which the solver stops and is restarted.
        t_left: Latest time at which the ODE is evaluated in the segment that
            ends at ``t`` (its left limit).
        t_right: Earliest time at which the ODE is evaluated in the segment that
            starts at ``t`` (its right limit).
    """

    t: float
    t_left: float
    t_right: float


class _Trajectory:
    """Growable record of a solution: time, state and output rows plus located events.

    The buffers start at a 2x estimate of the number of steps and double when
    full, which amortises reallocation to O(log n) over a run. :meth:`results`
    trims them to the recorded length, so the returned arrays are sized exactly.
    """

    def __init__(self, n_steps_est: int, n_states: int, n_outputs: int):
        """Allocate buffers for ``n_steps_est`` rows of ``n_states`` states and ``n_outputs`` outputs."""
        self._t = np.empty(n_steps_est, dtype=float)
        self._x = np.empty((n_steps_est, n_states), dtype=float)
        self._y = np.empty((n_steps_est, n_outputs), dtype=float)
        self._k = 0  # write index
        self.t_events: List[float] = []
        self.event_idx: List[np.ndarray] = []

    def record(self, t: float, x: np.ndarray, y: np.ndarray) -> None:
        """Append one row of time, state and (pre-computed) outputs."""
        if self._k >= self._t.shape[0]:
            self._grow()
        self._t[self._k] = t
        self._x[self._k] = x
        self._y[self._k] = y
        self._k += 1

    def add_event(self, t_e: float, fired: np.ndarray) -> None:
        """Register a located event at ``t_e`` with the indices of the functions that fired."""
        self.t_events.append(float(t_e))
        self.event_idx.append(np.asarray(fired, dtype=int))

    def _grow(self) -> None:
        """Double the buffer capacity."""
        extra = max(1, self._t.shape[0])
        self._t = np.concatenate([self._t, np.empty(extra, dtype=float)])
        self._x = np.vstack([self._x, np.empty((extra, self._x.shape[1]), dtype=float)])
        self._y = np.vstack([self._y, np.empty((extra, self._y.shape[1]), dtype=float)])

    def results(
        self, output_labels: List[str], event_names: List[str], success: bool, message: str
    ) -> dict:
        """Trim the buffers and assemble the result dictionary of ``Engine.solve_ode``.

        Args:
            output_labels: Column labels for the outputs; replaced by ``out_<i>``
                when their number does not match the recorded outputs.
            event_names: Names of the ODE event functions.
            success: Whether the integration completed.
            message: Solver status or failure message.
        """
        t_arr = self._t[:self._k]
        x_arr = self._x[:self._k].T    # (n_states, n_steps)
        y_arr = self._y[:self._k]      # (n_steps, n_outputs)
        n_outputs = y_arr.shape[1]

        out_data: Optional[np.ndarray] = None
        data: Optional[pd.DataFrame] = None
        if n_outputs > 0:
            out_data = np.column_stack([t_arr, y_arr])  # (n_steps, n_outputs+1)
            labels = list(output_labels)
            if len(labels) != n_outputs:
                labels = [f"out_{i}" for i in range(n_outputs)]
            data = pd.DataFrame(out_data, columns=["t"] + labels)

        return {
            't': t_arr,
            'y': x_arr,
            'out': out_data,
            'data': data,
            't_events': np.asarray(self.t_events, dtype=float),
            'event_idx': list(self.event_idx),
            'event_names': list(event_names),
            'success': success,
            'message': message,
        }


class _StatelessStepper:
    """Stand-in for a scipy ``OdeSolver`` on an ODE without states: steps that end at fixed times.

    scipy's ``OdeSolver.step()`` goes straight to ``t_bound`` when there are no
    states, so a stateless run (e.g. a purely resistive circuit) would record its
    outputs only at the ends of the solver segments, and outputs that vary with
    time through the sources would not be sampled in between. This stepper ends
    its steps at the fixed times ``run_t0 + k * step_size`` (``k`` integer)
    instead, the last one at ``t_bound``. The times are counted from the start of
    the run (``run_t0``), not from the start of this stepper (``t0``), so a restart
    at another time (an event, a topology change or a breakpoint) does not shift
    them. A step time within one ``Engine._same_instant_window`` after the step
    start is skipped, and one within that window before ``t_bound`` is replaced by
    ``t_bound``, so that no step is only a few ulps long.

    It provides the part of the ``OdeSolver`` interface that ``Engine.solve_ode``
    uses: ``t``, ``t_old``, ``t_bound``, ``y`` (empty), ``status`` (``'running'``
    until ``t_bound`` is reached, then ``'finished'``), :meth:`step` and
    :meth:`dense_output`.
    """

    def __init__(self, t0: float, t_bound: float, run_t0: float, step_size: float):
        """Start at ``t0``; the steps end at ``run_t0 + k * step_size`` and the last one at ``t_bound``."""
        self.t = float(t0)
        self.t_old: Optional[float] = None
        self.t_bound = float(t_bound)
        self.y = np.empty(0, dtype=float)
        self.status = 'running'
        self._run_t0 = float(run_t0)
        self._step_size = float(step_size)

    def step(self) -> None:
        """Advance to the next time ``run_t0 + k * step_size``, or to ``t_bound`` when that comes first.

        Returns:
            None, the message of a successful ``OdeSolver.step()``.

        Raises:
            RuntimeError: If ``t_bound`` has already been reached.
        """
        if self.status != 'running':
            raise RuntimeError("Attempt to step on a finished solver.")
        t_min = self.t + Engine._same_instant_window(self.t)
        k = np.floor((t_min - self._run_t0) / self._step_size) + 1.0
        t_next = self._run_t0 + k * self._step_size
        if t_next <= t_min:  # the quotient was rounded below an integer
            t_next = self._run_t0 + (k + 1.0) * self._step_size
        if t_next >= self.t_bound - Engine._same_instant_window(self.t_bound):
            t_next = self.t_bound
        self.t_old, self.t = self.t, float(t_next)
        if self.t >= self.t_bound:
            self.status = 'finished'
        return None

    def dense_output(self) -> Callable[[float], np.ndarray]:
        """Interpolant over the last step: the (empty) state at any time.

        Raises:
            RuntimeError: If no step has been taken yet.
        """
        if self.t_old is None:
            raise RuntimeError("Dense output is available after a successful step was made.")
        y = self.y
        return lambda t: y


class Engine:
    """
    Class for handling circuit simulation using a System or electrical/control models.

    This class takes a System (preferred) or builds one from ElectricalModel/ControlModel inputs.
    """

    def __init__(
        self,
        electrical_model: Union[System, ElectricalModel],
        control_model: Optional[Union[ControlModel, nx.MultiDiGraph]] = None,
    ):
        """
        Initialize the Engine class.

        Args:
            electrical_model: System instance or ElectricalModel representing the circuit.
            control_model: ControlModel or MultiDiGraph for the control layer when passing an ElectricalModel.
        """
        if isinstance(electrical_model, System):
            if control_model is not None:
                raise TypeError("control_model must be None when a System is provided")
            self.system = electrical_model
        else:
            if isinstance(control_model, nx.MultiDiGraph):
                control_model = ControlModel(name=f"{electrical_model.name}_control", graph=control_model)
            elif control_model is None:
                control_model = ControlModel(name=f"{electrical_model.name}_control")
            self.system = System(name="system", control_model=control_model, electrical_model=electrical_model)

        self.electrical_model = self.system.electrical_model
        self.control_model = self.system.control_model
        self.graph = self.electrical_model.graph  # Keep reference to graph for compatibility

        # Simulation settings
        self.settings = EngineSettings()
        # Ground node reference
        self.ground_node = None
        self.initialized = False

        self._input_function = None
        self._elec_input_port_names = []
        self._elec_port_names = []

    def initialize(self, initial_conditions=None, initial_inputs=None) -> None:
        """
        Initialize all variables needed for simulation.
        This method should be called before running any simulation.
        Creates a SystemODE wrapper for the control and electrical models.

        Args:
            initial_conditions: Initial state values for the diode mode decision
            initial_inputs: Initial input values for the diode mode decision
        """

        self.system.initialize()
        self._elec_input_port_names = list(self.system._elec_input_port_names)
        self._elec_port_names = list(self.system._elec_port_names)

        self._compile_elec_input_function(self._elec_input_port_names)

        # Create ODE system from electrical model
        self.electrical_ode = ElectricalODE(self.electrical_model)
        self.electrical_ode.initialize(initial_conditions, initial_inputs)
        self.system_ode = SystemODE(self.system)

        # SystemODE is initialized lazily (in solve_ode / run_simulation):
        # building the coupled IO system requires python-control state-space
        # construction, which fails for input-less single-state circuits that
        # are otherwise valid for analysis (e.g. the diode mode decision).

        # Set initialized flag to True
        self.initialized = True

    def _compile_elec_input_function(self, port_order: List[str]) -> None:
        """Compile control input function for the provided port order."""
        if not port_order:
            return
        if len(port_order) != len(self.electrical_model.components.input_items):
            raise ValueError(
                "Control input ports must match electrical input items. "
                f"Expected {len(self.electrical_model.components.input_items)} ports, got {len(port_order)}."
            )
        self.control_input_function = self.control_model.compile_input_function(port_order)
        logging.debug(f"Control input function compiled with port order: {port_order}")

    def run_simulation(self, t_span, initial_conditions=None):
        """Run the coupled control/electrical simulation using solve_ode.

        Solver selection, step sizes, tolerances and event detection are
        configured via ``self.settings`` (EngineSettings). Switch and diode
        handling is delegated to the ODE update step performed inside solve_ode;
        diode commutations are located as zero crossings inside a step when
        ``settings.event_detection`` is on. The solver stops exactly at the
        :meth:`breakpoints` of the span (the sampling times of the control
        blocks, e.g. Step and FixedPWM edges, and the switch times of the power
        switches), where switches toggle and sources jump (see solve_ode). A
        gate-driven power switch follows the value of its control OutPort
        wherever the ODE is updated: at every step end and at every breakpoint,
        so a gate driven by a Step or a FixedPWM switches exactly at its edges. A
        system without states (e.g. a purely resistive circuit) is stepped to the
        fixed times ``t_start + k * settings.max_step_size`` instead of by a scipy
        solver, so its outputs are recorded at each of these times (see solve_ode).

        Args:
            t_span: Tuple (t_start, t_end) for simulation time span, or t_end
                alone (t_start = 0)
            initial_conditions: Initial state vector for the coupled system (defaults to
                the SystemODE's x_init, joined from the x_init lists of the models)

        Returns:
            Dictionary with 't', 'y', 'out', 'data', 'success', 'message',
            't_events', 'event_idx', 'event_names' (see solve_ode for details)
            and 'switchmap_size'

        Raises:
            ValueError: If the engine is not initialized or t_end < t_start.
        """
        if not self.initialized:
            raise ValueError("Engine must be initialized before running simulation")
        t0, t_end = self._parse_t_span(t_span)

        op_init = None
        if initial_conditions is not None:
            if not self.system_ode.initialized:
                self.system_ode.initialize()
            state_names = [str(name) for name in self.system_ode.io_system.state_labels]
            values = np.asarray(initial_conditions, dtype=float).reshape(-1)
            if values.size != len(state_names):
                raise ValueError(
                    f"Expected {len(state_names)} initial state values, got {values.size}"
                )
            op_init = OperatingPoint(state_names=state_names)
            op_init.state_values = [float(value) for value in values]

        result = self.solve_ode(
            self.system_ode, (t0, t_end), op_init, breakpoints=self.breakpoints(t0, t_end)
        )
        result['switchmap_size'] = self._get_switchmap_size()
        return result

    def _get_switchmap_size(self) -> int:
        """Return the size of the active electrical switchmap cache."""
        if self.system_ode is not None and self.system_ode.odes:
            for ode in self.system_ode.odes:
                if isinstance(ode, ElectricalODE):
                    return len(ode.switchmap)
        if self.electrical_ode is None:
            return 0
        return len(self.electrical_ode.switchmap)

    def all_sampling_t(self, t_start: float, t_end: float) -> np.ndarray:
        """Collect the sampling time points of all control blocks in [t_start, t_end].

        Each block contributes the explicit points in ``sampling_t``. When a
        block also defines ``sampling_period``, sampling happens periodically
        with that period centered around each point in ``sampling_t`` (anchored
        at t=0 when ``sampling_t`` is None).

        Args:
            t_start: Start of the time span (inclusive).
            t_end: End of the time span (inclusive).

        Returns:
            Sorted 1-D array of unique sampling time points within the span.
        """
        t_start = float(t_start)
        t_end = float(t_end)
        if t_end < t_start:
            raise ValueError(f"t_end ({t_end}) must be >= t_start ({t_start})")

        parts: List[np.ndarray] = []
        for block in self.control_model.blocks:
            if block.sampling_period is None:
                if block.sampling_t is not None:
                    parts.append(block.sampling_t)
                continue
            period = block.sampling_period
            anchors = block.sampling_t if block.sampling_t is not None else np.array([0.0])
            for anchor in anchors:
                # Tolerate float noise in the division so grid points landing
                # exactly on the span boundaries are not dropped.
                k_min = int(np.ceil((t_start - anchor) / period - 1e-9))
                k_max = int(np.floor((t_end - anchor) / period + 1e-9))
                if k_max < k_min:
                    continue
                parts.append(anchor + np.arange(k_min, k_max + 1, dtype=float) * period)

        if not parts:
            return np.empty(0, dtype=float)

        points = np.unique(np.concatenate(parts))
        tol = 1e-9 * max(abs(t_start), abs(t_end), 1.0)
        points = points[(points >= t_start - tol) & (points <= t_end + tol)]
        return np.unique(np.clip(points, t_start, t_end))

    def all_switching_t(self, t_start: float, t_end: float) -> np.ndarray:
        """Collect the switching time points of all power switches in [t_start, t_end].

        The electrical counterpart of :meth:`all_sampling_t`: each switch
        contributes the time points at which it changes position by itself
        (``PowerSwitch.switching_t``, i.e. the ``switch_time`` of a time-driven
        switch). A gate-driven switch contributes none: it switches when its gate
        signal does, and the sampling times of the control blocks that produce
        the gate are in :meth:`all_sampling_t`.

        Args:
            t_start: Start of the time span (inclusive).
            t_end: End of the time span (inclusive).

        Returns:
            Sorted 1-D array of unique switching time points within the span.

        Raises:
            ValueError: If ``t_end < t_start``.
        """
        t_start = float(t_start)
        t_end = float(t_end)
        if t_end < t_start:
            raise ValueError(f"t_end ({t_end}) must be >= t_start ({t_start})")

        parts = [switch.switching_t for switch in self.electrical_model.components.switches]
        if not parts:
            return np.empty(0, dtype=float)
        points = np.unique(np.concatenate(parts))
        return points[(points >= t_start) & (points <= t_end)]

    def breakpoints(self, t_start: float, t_end: float) -> np.ndarray:
        """Time points in [t_start, t_end] at which :meth:`run_simulation` stops the solver exactly.

        The union of the sampling times of the control blocks
        (:meth:`all_sampling_t`) and the switch times of the power switches
        (:meth:`all_switching_t`): the instants at which a source or the circuit
        topology can jump in time. :meth:`solve_ode` describes how a breakpoint
        is handled.

        Args:
            t_start: Start of the time span (inclusive).
            t_end: End of the time span (inclusive).

        Returns:
            Sorted 1-D array of unique breakpoints within the span.

        Raises:
            ValueError: If ``t_end < t_start``.
        """
        return np.union1d(self.all_sampling_t(t_start, t_end), self.all_switching_t(t_start, t_end))

    @staticmethod
    def _parse_t_span(t_span: Union[float, Tuple[float, float], List[float]]) -> Tuple[float, float]:
        """Return ``(t0, t_end)`` from a float ``t_end`` (``t0 = 0``) or a ``(t0, t_end)`` pair."""
        if isinstance(t_span, (int, float)):
            return 0.0, float(t_span)
        return float(t_span[0]), float(t_span[1])

    # ------------------------------------------------------------------
    # solve_ode helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _output_labels(ode: ODE, output_indices: Optional[np.ndarray]) -> List[str]:
        """Labels of the recorded outputs, taken from the ODE's IO system.

        Returns an empty list when the IO system carries no labels or the
        system-output filter does not fit them; the caller then falls back to
        generic ``out_<i>`` names.
        """
        io_sys = getattr(ode, 'io_system', None)
        labels: List[str] = []
        if io_sys is not None:
            raw_labels = getattr(io_sys, 'output_labels', None)
            if raw_labels:
                labels = [str(lbl) for lbl in raw_labels]
        if labels and output_indices is not None:
            if int(output_indices.max(initial=-1)) < len(labels):
                labels = [labels[i] for i in output_indices]
            else:
                labels = []
        return labels

    def _make_solver(
        self,
        ode: ODE,
        t0: float,
        x0: np.ndarray,
        t_end: float,
        first_step: Optional[float] = None,
        t_lo: float = -np.inf,
        t_hi: float = np.inf,
        run_t0: Optional[float] = None,
    ):
        """Instantiate the configured scipy ``OdeSolver`` (or, without states, a ``_StatelessStepper``) at ``(t0, x0)``.

        Used for the initial solver and for every restart after a topology
        change or at a breakpoint: scipy solvers keep step-size history, the last
        derivative (FSAL) and, for Radau/BDF, a Jacobian, all of which are invalid
        once the right-hand side changes discontinuously.

        An ODE without states has nothing to integrate, and a scipy solver would
        take a single step to ``t_end``. It gets a :class:`_StatelessStepper`
        instead, whose steps end at the fixed times
        ``run_t0 + k * settings.max_step_size``; the solver choice,
        ``rel_tol``/``abs_tol`` as integration tolerances and ``first_step`` do not
        apply to it.

        Args:
            ode: ODE providing ``dynamics(t, x)``.
            t0: Start time of this solver: the start of the run or a restart time.
            x0: Start state.
            t_end: Integration bound; the solver stops exactly there (the end of
                the run or the next breakpoint).
            first_step: Optional initial step; ``None`` lets scipy choose. A zero
                value is treated as None and a value longer than the remaining span
                is clipped, both of which scipy would otherwise reject.
            t_lo, t_hi: Bounds of the time passed to ``ode.dynamics`` (the
                solver's own time is unchanged). Inside a segment between two
                breakpoints they make the right-hand side the one-sided
                continuation of that segment (see :meth:`solve_ode`); the
                defaults pass the time through.
            run_t0: Start time of the run (the ``t0`` of :meth:`solve_ode`). The
                steps of an ODE without states end at
                ``run_t0 + k * settings.max_step_size``, so a restart at ``t0``
                does not shift them. None takes ``t0``.
        """
        if np.size(x0) == 0:
            return _StatelessStepper(
                t0, t_end, t0 if run_t0 is None else run_t0, self.settings.max_step_size
            )
        solver_classes = {
            'RK45': RK45,
            'RK23': RK23,
            'DOP853': DOP853,
            'Radau': Radau,
            'BDF': BDF,
            'LSODA': LSODA,
        }
        solver_cls = solver_classes[self.settings.solver]
        span = float(t_end) - float(t0)
        if not first_step or span <= 0.0:
            first_step = None
        else:
            first_step = min(float(first_step), span)
        if t_lo == -np.inf and t_hi == np.inf:
            fun = lambda t, x: ode.dynamics(t, x)
        else:
            fun = lambda t, x: ode.dynamics(min(max(t, t_lo), t_hi), x)
        return solver_cls(
            fun,
            t0,
            x0,
            t_end,
            max_step=self.settings.max_step_size,
            rtol=self.settings.rel_tol,
            atol=self.settings.abs_tol,
            first_step=first_step,
        )

    @staticmethod
    def _same_instant_window(t: float) -> float:
        """Time window (s) within which two located roots count as the same instant.

        A root found by ``brentq`` with ``xtol = rtol = 4 EPS`` is accurate to
        ``4 EPS (1 + |t|)``; two independently located roots of the same crossing
        can therefore differ by twice that. The window is eight times the
        combined accuracy, ``64 EPS (1 + |t|)`` seconds, which is still far below
        any physical time scale (1.4e-14 s at t = 0, 2.8e-14 s at t = 1 s).

        It is also the distance from a breakpoint at which the ODE is evaluated
        for the one-sided limits there (:meth:`_split_breakpoints`): a source
        edge on a breakpoint is computed in floating point twice, as the
        breakpoint (e.g. ``all_sampling_t`` builds FixedPWM edges as
        ``anchor + k * period``) and by the block's own edge test, and the window
        must exceed the difference. For a Step and a ``switch_time`` it is zero
        (the breakpoint is the float the block compares against); for FixedPWM it
        was measured at no more than ``5 EPS (1 + |t|)`` (about 240,000 edges,
        7 Hz to 20 kHz, runs up to 1e4 s), about a thirteenth of the window.
        """
        return 64.0 * _EPS * (1.0 + abs(float(t)))

    @classmethod
    def _split_breakpoints(
        cls, breakpoints: Optional[Sequence[float]], t0: float, t_end: float
    ) -> Tuple[Optional[float], List[_Breakpoint]]:
        """Group the breakpoints of a run into the instants at which the solver stops.

        Non-finite points and points outside ``[t0, t_end]`` are dropped.
        Consecutive points closer together than ``_BREAKPOINT_MERGE_WINDOWS``
        (4) same-instant windows (:meth:`_same_instant_window`, so
        ``256 EPS (1 + |t|)`` seconds) form one instant, so
        that the one-sided evaluation times of neighbouring instants never
        overlap: the solver stops at the first point of the group, the segment
        before it is evaluated up to one window before that point and the
        segment after it from one window after the last point on, so every jump
        of the group acts at the stop. A group within the merge distance of
        ``t0`` or ``t_end`` is that boundary.

        Args:
            breakpoints: Times at which the right-hand side or the topology may
                jump; None for none.
            t0: Start of the run.
            t_end: End of the run.

        Returns:
            ``(t0_right, stops)``: the earliest evaluation time of the first
            segment when ``t0`` is a breakpoint (None otherwise), and the instants
            in ``(t0, t_end]`` in ascending order, the last one at ``t_end`` when
            ``t_end`` is a breakpoint.
        """
        if breakpoints is None:
            return None, []
        points = np.asarray(breakpoints, dtype=float).reshape(-1)
        points = np.sort(points[np.isfinite(points)])

        def merge_distance(t: float) -> float:
            """Distance below which two breakpoints count as one instant."""
            return _BREAKPOINT_MERGE_WINDOWS * cls._same_instant_window(t)

        groups: List[List[float]] = []
        for point in points:
            point = float(point)
            if point < t0 - merge_distance(t0) or point > t_end + merge_distance(t_end):
                continue
            if groups and point - groups[-1][-1] <= merge_distance(point):
                groups[-1].append(point)
            else:
                groups.append([point])

        def left(t: float) -> float:
            """Left-limit evaluation time of a jump at ``t``."""
            return t - cls._same_instant_window(t)

        def right(t: float) -> float:
            """Right-limit evaluation time of a jump at ``t``."""
            return t + cls._same_instant_window(t)

        t0_right: Optional[float] = None
        stops: List[_Breakpoint] = []
        for group in groups:
            first, last = group[0], group[-1]
            if first - t0 <= merge_distance(t0):
                t0_right = right(max(last, t0))
            elif t_end - last <= merge_distance(t_end):
                stops.append(_Breakpoint(t_end, left(min(first, t_end)), right(max(last, t_end))))
            else:
                stops.append(_Breakpoint(first, left(first), right(last)))
        return t0_right, stops

    @staticmethod
    def _find_crossings(
        g_old: np.ndarray, g_new: np.ndarray, pending: np.ndarray, tol: float
    ) -> np.ndarray:
        """Indices of event functions that crossed below ``-tol`` during a step.

        A crossing requires ``g_new < -tol`` (strict, so a slack resting exactly
        at zero never re-fires) and either a start value ``g_old >= -tol`` or
        membership in ``pending``: functions found inconsistent right after the
        previous event are allowed to fire again and are located at the step
        start.
        """
        g_old = np.asarray(g_old, dtype=float)
        g_new = np.asarray(g_new, dtype=float)
        if g_new.size == 0:
            return np.empty(0, dtype=int)
        crossed = g_new < -tol
        mask = crossed & (g_old >= -tol)
        if pending.size:
            mask[pending] |= crossed[pending]
        return np.flatnonzero(mask)

    @classmethod
    def _locate_event(
        cls,
        event_fn: Callable[[float], np.ndarray],
        sol: Callable[[float], np.ndarray],
        t_old: float,
        t_new: float,
        g_old: np.ndarray,
        active: np.ndarray,
        tol: float,
    ) -> Tuple[float, np.ndarray, np.ndarray]:
        """Locate the earliest zero crossing among ``active`` on the dense output.

        Each active function with a positive start value is bracketed on
        ``[t_old, t_new]`` and solved with ``brentq`` to machine precision
        (``xtol = rtol = 4 EPS``, scipy's own choice for ``solve_ivp`` events). A
        function that is already at or below zero at the step start
        (``g_old <= tol``, a pending function, or an interpolant such as LSODA's
        that does not reproduce ``y_old`` exactly) is located at ``t_old``; one
        whose interpolated value at ``t_new`` is not negative cannot be bracketed
        and is located at ``t_new``. Event vectors are memoized per time point
        within the call: the bracket endpoints are shared by all active functions
        and evaluated again by ``brentq`` itself.

        Args:
            event_fn: ``t -> event vector`` evaluated on the interpolant.
            sol: Dense output of the step, ``t -> x``.
            t_old, t_new: Step boundaries.
            g_old: Event values at ``t_old``.
            active: Indices of the functions that crossed.
            tol: Crossing threshold.

        Returns:
            ``(t_e, x_e, fired)``: the earliest root, the interpolated state there
            and the active indices whose roots lie within
            :meth:`_same_instant_window` of it (simultaneous events, e.g. the
            diode pairs of a bridge).
        """
        memo: dict = {}

        def g(t: float) -> np.ndarray:
            """Event vector at ``t``, evaluated once per time point."""
            values = memo.get(t)
            if values is None:
                values = memo[t] = event_fn(t)
            return values

        roots = np.empty(active.size, dtype=float)
        for j, k in enumerate(active):
            k = int(k)
            if g_old[k] <= tol:
                roots[j] = t_old
                continue
            f = lambda t, k=k: float(g(t)[k])
            if f(t_old) <= 0.0:
                roots[j] = t_old
            elif f(t_new) >= 0.0:
                roots[j] = t_new
            else:
                roots[j] = brentq(f, t_old, t_new, xtol=4 * _EPS, rtol=4 * _EPS)
        t_e = float(roots.min())
        fired = active[np.abs(roots - t_e) <= cls._same_instant_window(t_e)]
        x_e = np.array(sol(t_e), dtype=float)
        return t_e, x_e, fired

    @classmethod
    def _is_sliding(
        cls,
        t_e: float,
        fired: np.ndarray,
        last_t_e: Optional[float],
        fired_at_instant: List[frozenset],
        n_events: int,
    ) -> bool:
        """Detect a sliding mode from events that repeat at one instant.

        Right after an event the new modes may already be inconsistent (an
        induced flip, e.g. the second diode pair of a bridge), so a *different*
        set of functions is allowed to fire again at the same instant: that is
        the event iteration. When a set that already fired at this instant fires
        again, the modes alternate on the switching surface and no consistent
        mode exists there (a sliding mode); the caller then integrates one step
        before re-deciding. The number of distinct sets per instant is capped by
        ``n_events`` because a convergent iteration flips each function at most
        once. ``fired_at_instant`` is updated in place.
        """
        fired_set = frozenset(int(i) for i in fired)
        same_instant = last_t_e is not None and abs(t_e - last_t_e) <= cls._same_instant_window(t_e)
        if not same_instant:
            fired_at_instant.clear()
            fired_at_instant.append(fired_set)
            return False
        if fired_set in fired_at_instant or len(fired_at_instant) >= max(n_events, 1):
            fired_at_instant.clear()
            return True
        fired_at_instant.append(fired_set)
        return False

    @staticmethod
    def _probe_update(
        ode: ODE,
        sol: Callable[[float], np.ndarray],
        t_e: float,
        t_new: float,
        g_new: np.ndarray,
        fired: np.ndarray,
        margin: float,
        clock: Optional[Callable[[float], float]] = None,
    ) -> bool:
        """Decide the post-event topology at a point just past the root.

        At the root itself the crossing slack is zero and both modes are
        consistent, so the mode is decided where every fired slack is at least
        ``margin`` below zero. The diode LCP resolves any slack beyond its
        rounding allowance, which is far below ``event_tol``; the margin is
        nevertheless a fraction of ``event_tol`` (``_PROBE_MARGIN_FRACTION``)
        rather than the rounding allowance itself, because an offset that small
        can fall below the time resolution at the root and below the rounding of
        the interpolated state. The time offset follows from the secant slope
        between the root (slack 0) and the step end (slack ``g_new``), aiming at
        twice the margin so that rounding cannot leave the slack short of it::

            delta_k = 2 * margin * (t_new - t_e) / |g_new[k]|

        and the largest ``delta_k`` over the fired functions is used, capped at
        ``t_new`` because the interpolant is undefined beyond the step. Since
        ``|g_new| >= event_tol`` and ``margin = 0.1 event_tol``, the probe lies
        within a fifth of the interval from the root, and much closer for any
        crossing that is not grazing. The probe is verified on the interpolant;
        if a slack is not yet past the margin there (slack nonlinear within the
        step), or ``update()`` does not change the mode at the probe, the step end
        itself, where the crossing was detected, is used instead.

        Args:
            clock: Maps a solver time to the time at which the ODE is evaluated
                (the one-sided segment clock of :meth:`solve_ode`); identity when
                None. The state is always taken from ``sol`` at the solver time.

        Returns:
            True when ``ode.update()`` reported a topology change.
        """
        at = clock if clock is not None else (lambda t: t)
        span = float(t_new) - float(t_e)
        t_p = float(t_new)
        if span > 0.0 and fired.size:
            slopes = np.abs(np.asarray(g_new, dtype=float)[fired]) / span
            slope_min = float(slopes.min())
            if slope_min > 0.0:
                t_p = min(float(t_e) + 2.0 * margin / slope_min, float(t_new))

        def _update_at(t: float) -> bool:
            x = np.array(sol(t), dtype=float)
            t_eval = at(t)
            return bool(ode.update(t_eval, x, ode.evaluate_sources(t_eval)))

        if t_p < t_new:
            x_p = np.array(sol(t_p), dtype=float)
            t_p_eval = at(t_p)
            g_p = np.asarray(ode.event_values(t_p_eval, x_p, ode.evaluate_sources(t_p_eval)), dtype=float)
            if np.all(g_p[fired] <= -margin) and _update_at(t_p):
                return True
            logging.debug("Event probe at t=%.17g did not settle the mode; using the step end", t_p)
        return _update_at(t_new)

    def solve_ode(
        self,
        ode: ODE,
        t_span: Union[float, Tuple[float, float], List[float]],
        op_init: Optional[OperatingPoint] = None,
        breakpoints: Optional[Sequence[float]] = None,
    ) -> dict:
        """Solve an ODE system using scipy's OdeSolver interface.

        ``breakpoints`` are instants at which the right-hand side or the
        topology jumps in time (:meth:`run_simulation` passes :meth:`breakpoints`:
        the sampling times of the control blocks, e.g. Step and FixedPWM edges,
        and the switch times of the power switches). The span is integrated
        segment by segment between them: the solver stops exactly at each
        breakpoint and is restarted there. Inside a segment the ODE is evaluated
        as the one-sided continuation of that segment: the time passed to the ODE
        is kept at least one :meth:`_same_instant_window` inside the breakpoints
        that bound the segment, so a jump on a breakpoint acts exactly there,
        whichever side of the edge the source puts the breakpoint itself and
        however the edge time rounds. At a breakpoint the row of the ending
        segment (left limit) is recorded, ``ode.update()`` decides the topology
        of the next segment at the right limit (where a switch whose switch time
        is the breakpoint has toggled, and a gate-driven switch whose gate signal
        jumps there follows it), and a second row with the same time stamp
        records the right limit when the topology or the outputs changed there. A
        breakpoint at ``t_end`` is handled the same way, without a restart.
        Breakpoints closer together than a few same-instant windows count as one
        instant (:meth:`_split_breakpoints`), and a located event within one
        window of the breakpoint that ends its segment takes place at that
        breakpoint.

        After each accepted step the ODE model is updated via ``ode.update()``
        so that topology changes (switch and diode commutations) are reflected
        before the solver advances. With ``settings.event_detection`` the event
        functions of the ODE (``ode.event_values``, diode slacks that are
        non-negative while the current conduction modes are valid) are checked
        after every step; a crossing is located on the solver's dense output to
        root-finder precision (``_locate_event``), the step is truncated there,
        the post-event topology is decided just past the root (``_probe_update``)
        and the solver is restarted from the event point. If ``update()`` keeps
        the mode both there and at the step end, the step is accepted as is and
        any later mode change happens at a step end, as without event detection
        (for diodes this needs a failed LCP solve: ElectricalODE re-decides the modes as
        soon as a slack is negative beyond its rounding allowance). Modes that
        keep alternating at one instant (a sliding mode, see ``_is_sliding``) are
        integrated one step at a time in whichever mode is current. Every
        topology change, located or not, restarts the solver because scipy
        solvers carry step history that is invalid across a discontinuity. Two
        rows are recorded at a switching instant: the outputs before and after
        the change.

        An ODE without states (e.g. a purely resistive circuit) has nothing to
        integrate, and a scipy solver would take a single step across each
        segment, so its outputs would only be recorded at ``t0``, ``t_end`` and
        the breakpoints. It is stepped to the fixed times
        ``t0 + k * settings.max_step_size`` instead (:class:`_StatelessStepper`,
        see :meth:`_make_solver`): a row is recorded at each of these times, and
        the rows of events, topology changes and breakpoints come in addition
        without shifting them. An ODE with states is integrated by the scipy
        solver.

        Args:
            ode: An ODE object providing the dynamics to integrate.
            t_span: Either a float (interpreted as t_end with t0=0) or a
                tuple/list of two floats (t0, t_end).
            op_init: Optional OperatingPoint for initial conditions. If None,
                uses ode.x_init.
            breakpoints: Optional times at which the solver must stop exactly;
                non-finite points and points outside the span are ignored. None
                (the default) and an empty sequence integrate the span in one
                segment.

        Returns:
            Dictionary with keys:
                ``'t'``      – 1-D time array of shape (n_steps,)
                ``'y'``      – state array of shape (n_states, n_steps)
                ``'out'``    – output array of shape (n_steps, n_outputs+1)
                               where column 0 is time, or None when there are
                               no outputs
                ``'data'``   – labelled pandas DataFrame (time + outputs) or
                               None when there are no outputs
                ``'t_events'``    – 1-D array of located event times
                ``'event_idx'``   – list (aligned with ``t_events``) of int arrays
                                    with the indices of the event functions that
                                    fired, into ``event_names``
                ``'event_names'`` – names of the ODE event functions (diode names
                                    for electrical systems)
                ``'success'``  – True when integration completed, False when
                               the solver failed (partial trajectory returned)
                ``'message'``  – solver status or failure message
        """
        t0, t_end = self._parse_t_span(t_span)

        if not ode.initialized:
            ode.initialize()

        # Determine initial state vector
        if op_init is not None:
            x0 = np.array(op_init.state_values, dtype=float)
        else:
            x0 = np.array(ode.x_init, dtype=float)

        # Tolerances (see EngineSettings)
        event_tol = float(self.settings.effective_event_tol)
        probe_margin = _PROBE_MARGIN_FRACTION * event_tol
        # ElectricalODE checks at every switching that no state jumps; a state the new
        # topology forces to zero must be zero to the resolution of the states.
        for child in getattr(ode, "odes", None) or [ode]:
            if isinstance(child, ElectricalODE):
                child.continuity_atol = float(self.settings.abs_tol)

        event_names = [str(name) for name in getattr(ode, "event_names", [])]
        events_on = (
            bool(self.settings.event_detection)
            and hasattr(ode, "event_values")
            and len(event_names) > 0
        )
        no_events = np.empty(0, dtype=float)

        # Restrict recorded outputs to the system-declared ones when the ODE
        # distinguishes them from internal feedback signals.
        output_indices = getattr(ode, 'system_output_indices', None)
        if output_indices is not None:
            output_indices = np.asarray(output_indices, dtype=int)

        def _outputs(t: float, x: np.ndarray, u: Any) -> np.ndarray:
            """Evaluate the ODE outputs at time t, filtered to system outputs."""
            y = np.asarray(ode.output(t, x, u), dtype=float).flatten()
            return y[output_indices] if output_indices is not None else y

        def _events(t: float, x: np.ndarray, u: Any) -> np.ndarray:
            """Evaluate the ODE event functions, or an empty vector with events off."""
            if not events_on:
                return no_events
            return np.asarray(ode.event_values(t, x, u), dtype=float).reshape(-1)

        # Segments between breakpoints. The solver integrates the current segment
        # up to seg_end, the breakpoint stops[k] that ends it (t_end once all
        # breakpoints are passed), and the ODE is evaluated at times clamped to
        # [seg_lo, seg_hi], the one-sided limits of the breakpoints that bound
        # the segment (infinite where a bound is no breakpoint).
        t0_right, stops = self._split_breakpoints(breakpoints, t0, t_end)
        k = 0
        seg_lo = t0_right if t0_right is not None else -np.inf
        seg_end = stops[0].t if stops else t_end
        seg_hi = stops[0].t_left if stops else np.inf

        def _at(t: float) -> float:
            """Time at which the ODE is evaluated for the solver time t in the current segment."""
            return min(max(t, seg_lo), seg_hi)

        # Settle the initial topology before the first row is recorded, so that
        # row 0 carries the outputs of the mode the LCP chooses at (t0, x0, u0)
        # (at the right limit when t0 is a breakpoint).
        t0_eval = _at(t0)
        u0 = ode.evaluate_sources(t0_eval)
        ode.update(t0_eval, x0, u0)
        y0 = _outputs(t0_eval, x0, u0)

        total_time = max(float(t_end - t0), 0.0)
        n_steps_est = max(1, 2 * int(np.ceil(total_time / self.settings.max_step_size)) + 1 + 2 * len(stops))
        traj = _Trajectory(n_steps_est, x0.size, y0.size)
        traj.record(t0, x0, y0)

        g_old = _events(t0_eval, x0, u0)
        pending = np.empty(0, dtype=int)
        solver = self._make_solver(
            ode, t0, x0, seg_end, first_step=self.settings.init_step_size, t_lo=seg_lo, t_hi=seg_hi,
            run_t0=t0,
        )
        last_t_e: Optional[float] = None
        fired_at_instant: List[frozenset] = []

        # Time-stepping loop
        while solver.t < t_end:
            t_old = float(solver.t)
            message = solver.step()

            if solver.status == 'failed':
                logging.error(f"ODE solver failed at time {solver.t}: {message}")
                return traj.results(
                    self._output_labels(ode, output_indices), event_names,
                    success=False, message=f"ODE solver failed at time {solver.t}: {message}",
                )

            t_new = float(solver.t)
            x_new = solver.y
            t_new_eval = _at(t_new)
            u_new = ode.evaluate_sources(t_new_eval)
            g_new = _events(t_new_eval, x_new, u_new)
            active = self._find_crossings(g_old, g_new, pending, event_tol)
            pending = np.empty(0, dtype=int)
            # The solver stops exactly at seg_end; a breakpoint there is handled
            # below, once the step (and any event in it) has been recorded.
            at_breakpoint = k < len(stops) and t_new >= seg_end

            if active.size:
                sol = solver.dense_output()
                t_e, x_e, fired = self._locate_event(
                    lambda t: _events(_at(t), np.array(sol(t), dtype=float), ode.evaluate_sources(_at(t))),
                    sol, t_old, t_new, g_old, active, event_tol,
                )
                fired_names = [event_names[int(i)] if int(i) < len(event_names) else int(i) for i in fired]
                if self._is_sliding(t_e, fired, last_t_e, fired_at_instant, len(event_names)):
                    # Both modes are inconsistent on the switching surface, so the
                    # same functions keep firing at one instant. Integrate one step
                    # in the current modes and let its end re-decide; the chatter
                    # then resolves at step-length resolution.
                    logging.info(
                        "Sliding mode of %s at t=%.9g: integrating one step before re-deciding",
                        fired_names, t_e,
                    )
                    active = np.empty(0, dtype=int)

            if active.size:
                t_e_eval = _at(t_e)
                u_e = ode.evaluate_sources(t_e_eval)
                # An event at the step start re-uses the row already recorded there
                # (same state, same topology) instead of adding a third copy.
                y_before = _outputs(t_e_eval, x_e, u_e) if t_e > t_old else None
                if not self._probe_update(ode, sol, t_e, t_new, g_new, fired, probe_margin, clock=_at):
                    # update() keeps the mode at the probe and at the step end
                    # although a slack crossed (for diodes: a failed LCP solve).
                    # Accept the step; a later step end applies any mode change,
                    # as without events.
                    logging.info(
                        "Event of %s located at t=%.9g did not change the mode; "
                        "the step is accepted as is",
                        fired_names, t_e,
                    )
                    x_last, y_last = x_new, _outputs(t_new_eval, x_new, u_new)
                    traj.record(t_new, x_last, y_last)
                    g_old = g_new
                    if not at_breakpoint:
                        continue
                else:
                    if y_before is not None:
                        traj.record(t_e, x_e, y_before)            # left limit (old topology)
                    x_last, y_last = x_e, _outputs(t_e_eval, x_e, u_e)
                    traj.record(t_e, x_last, y_last)               # right limit (new topology)
                    traj.add_event(t_e, fired)
                    last_t_e = t_e
                    g_old = _events(t_e_eval, x_e, u_e)
                    # Functions still inconsistent in the new mode fire at the same
                    # instant on the next step (event iteration).
                    pending = np.flatnonzero(g_old < -event_tol)
                    # An event within the same-instant window of the breakpoint that
                    # ends the segment takes place at that breakpoint: the sliver of
                    # the segment after it is not integrated (LSODA cannot start on
                    # an interval of a few ulps).
                    at_breakpoint = k < len(stops) and seg_end - t_e <= self._same_instant_window(seg_end)
                    if not at_breakpoint:
                        if t_e < seg_end:
                            solver = self._make_solver(
                                ode, t_e, x_e, seg_end, t_lo=seg_lo, t_hi=seg_hi, run_t0=t0
                            )
                        continue
            else:
                x_last, y_last = x_new, _outputs(t_new_eval, x_new, u_new)
                traj.record(t_new, x_last, y_last)
                if not at_breakpoint:
                    if ode.update(t_new_eval, x_new, u_new):
                        # Topology change that was not located as an event (a
                        # time-based switch without a breakpoint, a gate that
                        # crossed its threshold inside the step, a grazing diode
                        # commutation, or events off): restart.
                        traj.record(t_new, x_new, _outputs(t_new_eval, x_new, u_new))
                        solver = self._make_solver(
                            ode, t_new, x_new, seg_end, t_lo=seg_lo, t_hi=seg_hi, run_t0=t0
                        )
                        g_old = _events(t_new_eval, x_new, u_new)
                    else:
                        g_old = g_new
                    continue

            # Breakpoint at seg_end, whose left limit has been recorded: decide the
            # topology of the next segment at the right limit, record that as a
            # second row when anything changed, and restart the solver there.
            stop = stops[k]
            u_b = ode.evaluate_sources(stop.t_right)
            changed = ode.update(stop.t_right, x_last, u_b)
            y_b = _outputs(stop.t_right, x_last, u_b)
            if changed or not np.array_equal(y_b, y_last):
                traj.record(stop.t, x_last, y_b)
            if stop.t >= t_end:
                break
            k += 1
            seg_lo = stop.t_right
            seg_end = stops[k].t if k < len(stops) else t_end
            seg_hi = stops[k].t_left if k < len(stops) else np.inf
            solver = self._make_solver(
                ode, stop.t, x_last, seg_end, t_lo=seg_lo, t_hi=seg_hi, run_t0=t0
            )
            g_old = _events(stop.t_right, x_last, u_b)
            pending = np.flatnonzero(g_old < -event_tol)

        return traj.results(
            self._output_labels(ode, output_indices), event_names,
            success=True, message=solver.status,
        )
