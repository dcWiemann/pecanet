from typing import Dict, List, Any, NamedTuple, Sequence, Tuple, Optional
import itertools
import logging

import control
import numpy as np
import sympy
from sympy.abc import t as time_symbol

from pecanet.electrical.components import Capacitor, Diode, Inductor, PowerSwitch, Resistor, Source
from pecanet.electrical.sanity_checker import CircuitSanityChecker, StateDependencies
from pecanet.electrical.tableau import (
    COMPONENT,
    CURRENT,
    CUTSET,
    CYCLE,
    DERIVATIVE,
    KCL,
    KVL,
    NODE_VOLTAGE,
    QUANTITY_KIND,
    REFERENCE,
    VOLTAGE,
    CircuitTableau,
    TableauEquation,
    TableauSolution,
    TableauVariable,
    symbolic_rows,
)
from pecanet.electrical.model import ElectricalModel
from pecanet.electrical.lcp import LCP, mode_rounding_band, rounding_bound
from pecanet.base.ode import ODE
from pecanet.base.var_list import ODEVarList

# Tie entries whose mode combinations are searched exhaustively against the
# original model (:meth:`ElectricalODE._feasible_tie_modes`). Each combination
# costs one tableau solve, cached per topology, so the search is bounded: a
# three-phase bridge has six diode entries and ties all of them at rest, which
# 2**6 combinations still cover. Beyond that only the committed modes, the LCP
# candidate and the uniform alternatives are tried.
MAX_EXHAUSTIVE_TIE_ENTRIES = 6


class _ModeFeasibility(NamedTuple):
    """Affine tests of one diode mode combination against the original model.

    The LCP is formulated on the shunt model, which gives every diode a defined
    voltage but cannot decide a tie: a diode that carries an inductor's only
    current path sees ``w = R_shunt (i_D - i_L) = 0`` for every source value,
    because its shunt resistor carries the inductor current. The original model
    does decide it, because the combination's own topology adds the equations the
    combination implies (the cut-off inductor's ``i_L = 0``, hence
    ``der(i_L) = 0`` and ``v_L = 0``, which puts the whole source voltage across
    the diode). Its tableau is solved once per combination and cached, so testing
    a combination at a point is a few matrix-vector products
    (:meth:`ElectricalODE._mode_feasible`).

    All maps take ``[x_I; u_c]``: the independent states of the combination and
    the circuit inputs (the inputs without the gate inputs).

    Attributes:
        solvable: False when the combination cannot be committed at all: its
            topology fails the sanity checks, or its equations do not determine
            what the ODE needs (the state derivatives, the outputs and the
            dependent states), as for two antiparallel diodes conducting, whose
            current split is open. The other fields are then empty and the
            combination is never feasible.
        independent: Boolean mask over the state entries, True for the states the
            combination leaves independent.
        implied: Equations ``K [x_I; u_c] = 0`` the topology imposes on the known
            values, e.g. ``I1 = 0`` for a current source that blocking diodes cut
            off (``TableauSolution.implied``).
        dependent_rows: Value of each dependent state entry, one row per entry.
        dependent_idx: Indices of those entries in the state vector.
        current_rows: Diode current ``i_D`` of every diode entry, one row each.
        voltage_rows: Diode voltage ``v_D`` of every diode entry, one row each.
        current_undetermined: Per diode entry, True where the equations leave
            ``i_D`` open, e.g. the current split of two conducting diodes in
            parallel.
        voltage_undetermined: Per diode entry, True where they leave ``v_D`` open,
            e.g. the voltage split of two blocking diodes in series.
    """

    solvable: bool
    independent: np.ndarray
    implied: np.ndarray
    dependent_rows: np.ndarray
    dependent_idx: np.ndarray
    current_rows: np.ndarray
    voltage_rows: np.ndarray
    current_undetermined: np.ndarray
    voltage_undetermined: np.ndarray


class _Topology(NamedTuple):
    """Equations of one topology (switch positions and diode modes), cached in ``ElectricalODE.switchmap``.

    Attributes:
        key: Packed switch positions and diode modes (``ElectricalODE._mode_key``).
        state_space: ``(A, B, C, D)`` over all state entries; the columns of the
            dependent states are zero (they follow from the independent ones).
        dependent: Boolean mask over the state entries: the dependent inductor
            currents and capacitor voltages
            (:meth:`CircuitSanityChecker.get_state_dependencies`).
        projection: Matrix ``P`` with ``x = P x`` for states consistent with the
            inductor cut sets and capacitor loops: unit rows for the independent
            states, the dependency on the independent ones for the dependent
            states; ``None`` without dependent states.
    """

    key: int
    state_space: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    dependent: np.ndarray
    projection: Optional[np.ndarray]


class _DiodeLCP(NamedTuple):
    """Diode LCP of one switch topology, from the tableau of the shunt model.

    With the diode currents ``z = i_D`` and reverse voltages ``w = -v_D``, one
    entry per diode and phase (diode-major)::

        w      = M z + Q [x; u]        the LCP, q = Q [x; u]
        der(x) = E z + F [x; u]        state derivatives of the shunt model

    (:meth:`ElectricalODE._compile_diode_lcp`).

    Attributes:
        M: LCP matrix.
        Q: Map of ``q``.
        Q_abs: ``|Q|``, the term magnitudes of ``q`` for its rounding allowance.
        E: ``der(x)`` per diode current (zero rows where ``dx_known`` is False).
        F: ``der(x)`` per state and input (zero rows where ``dx_known`` is False).
        dx_known: Per state entry, whether the shunt model determines its
            derivative.
        n_states: Number of states.
        n_inputs: Number of inputs.
    """

    M: np.ndarray
    Q: np.ndarray
    Q_abs: np.ndarray
    E: np.ndarray
    F: np.ndarray
    dx_known: np.ndarray
    n_states: int
    n_inputs: int


class ElectricalODE(ODE):
    """ODE system of an electrical circuit.

    The circuit equations are assembled numerically in the circuit tableau
    ``T z = 0`` (:meth:`assemble_tableau`, see
    :mod:`~pecanet.electrical.tableau`) over all circuit variables
    ``z = [v_n; v_m; i_m; der(x)]``. Solving it for everything except the states
    ``x`` and inputs ``u`` gives, per switch and diode topology::

        der(x) = A x + B u
        y      = C x + D u

    (:meth:`compute_state_space`). The symbolic equations can be rendered from
    the matrices for debugging (:meth:`symbolic_tableau_equations`,
    :meth:`symbolic_circuit_solution`, :meth:`symbolic_derivatives`,
    :meth:`symbolic_outputs`).

    A topology is a combination of switch positions and diode modes. Every phase
    of a switch has its own position (a switch entry) and every phase of a diode
    its own conduction mode (a diode entry); the diode LCP decides all diode
    entries at once (:meth:`detect_diode_states`). A time-driven switch takes its
    position from its ``switch_time``, a gate-driven switch from its gate signals.
    The gate signals are inputs of this ODE like the source values (entries of
    ``u``, after the source values, see :meth:`_build_inputs`), but they enter no
    circuit equation: they select the topology in :meth:`update`, and their
    columns of ``B``, ``D`` and of the diode LCP's ``Q`` and ``F`` are zero. The
    state, input and output order of all matrices is that of the variable lists
    :meth:`initialize` builds from the model.

    A topology can make states dependent: inductor currents (an inductor without
    current path, inductors in series) follow from the independent ones through
    the KCL of their cut sets, capacitor voltages (a short-circuited capacitor,
    capacitors in parallel) through the KVL of their loops. They are no states
    of its equations. :meth:`update` raises when a switching would make such a
    state jump (:meth:`_check_state_continuity`).

    Attributes:
        switchmap: Equations per topology (``_Topology``: state-space matrices,
            dependent states).
        lcp_switchmap: Diode LCP per switch topology (``_DiodeLCP``, see
            :meth:`compute_diode_lcp_matrices`).
        state_space: ``(A, B, C, D)`` of the topology set by the last
            :meth:`initialize` or :meth:`update`.
        dependent_states: Names of the dependent states of that topology (the
            component name, with the phase name in a multi-phase model, e.g.
            ``L2`` or ``L2[a]``).
        continuity_atol: Absolute tolerance (A or V) of the states: the resolution
            they are integrated to. The state continuity check at a switching
            (:meth:`_check_state_continuity`) and the diode mode decision
            (:meth:`_mode_feasible`, whose dependent-state and sign tests allow at
            least this much, since a diode current and a dependent state are
            states) always read this attribute. Its default ``0.0`` accepts no
            deviation at all, so a frozen state the integrator left a residue away
            from zero then reads as a real current; ``Engine.solve_ode`` overwrites
            it with the engine's ``abs_tol`` before every run, so in an engine
            simulation the engine's ``abs_tol`` applies. Set it yourself when
            calling :meth:`update` without the engine.
    """
    def __init__(self, electrical_model: ElectricalModel):
        super().__init__(electrical_model)
        self.electrical_model = electrical_model
        self.initialized = False
        self.switchmap: Dict[int, _Topology] = {}
        # Diode LCP per switch topology
        self.lcp_switchmap: Dict[int, _DiodeLCP] = {}
        # Set by initialize() once the state, input and output lists are built
        self._varlists_ready = False
        self.state_space: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
        # Shunt model of the diode LCP (diodes with parallel resistors), built on first use
        self.shunt_model: Optional[ElectricalModel] = None
        self._last_switchmap_key = None
        self.dependent_states: List[str] = []
        # Tolerance of the state continuity check; Engine.solve_ode sets it to its abs_tol
        self.continuity_atol = 0.0
        # Equations of the current topology (set by initialize() and update())
        self._topology: Optional[_Topology] = None
        # Memos of the last numeric LCP evaluation and of the last diode slack: the
        # engine evaluates the slack and then update() at the same point, which
        # would otherwise evaluate the compiled M/q and the slack twice per step.
        self._lcp_memo: Optional[Tuple[Tuple, np.ndarray, np.ndarray]] = None
        self._slack_memo: Optional[Tuple[Tuple, np.ndarray]] = None
        # Index arrays of the slack closed form per conduction mode (keyed by the
        # bytes of the conducting mask): conducting and blocking indices plus the
        # row/column gathers of M[C,C] and M[B,C]. Filled on first use.
        self._slack_index_cache: Dict[bytes, Tuple[np.ndarray, np.ndarray, Tuple, Tuple]] = {}
        # Slack maps of a conduction mode per switch topology and mode
        # (:meth:`_mode_map`). Filled on first use.
        self._mode_map_cache: Dict[Tuple[int, bytes], Tuple[np.ndarray, np.ndarray]] = {}
        # Feasibility tests of a diode mode combination against the original model,
        # per topology key (:meth:`_mode_feasibility`). Filled on first use.
        self._feasibility_cache: Dict[int, "_ModeFeasibility"] = {}
        # Diode and switch lists of the model, cached by initialize(): the model's
        # ``components`` property resolves pydantic private attributes on every
        # access, which is measurable on the per-step and per-event paths.
        self._diodes: Optional[List[Any]] = None
        self._switches: Optional[List[Any]] = None
        # Built by initialize() from the input list: the number of inputs, the
        # indices of the circuit inputs (the source values, see _ode_columns) and,
        # per switch of the cached switch list, the indices of its gate inputs in
        # u (None for a time-driven switch).
        self._n_inputs = 0
        self._circuit_input_idx: np.ndarray = np.zeros(0, dtype=int)
        self._switch_gate_idx: Optional[List[Optional[np.ndarray]]] = None

    @property
    def state_vars(self):
        """State variables derived from the ElectricalODE states list."""
        if self._states is None:
            self._build_states()
        state_vars = []
        for state_item in self.states.items:
            if hasattr(state_item, "state_var"):
                state_vars.extend(self._flatten_phase_items(state_item.state_var))
        return state_vars

    @property
    def input_vars(self):
        """Input variables derived from the ElectricalODE inputs list."""
        if self._inputs is None:
            self._build_inputs()
        input_vars = []
        for input_item in self.inputs.items:
            if hasattr(input_item, "input_var"):
                input_vars.extend(self._flatten_phase_items(input_item.input_var))
        return input_vars

    @property
    def output_vars(self):
        """Output variables derived from the ElectricalODE outputs list."""
        if self._outputs is None:
            self._build_outputs()
        output_vars = []
        for output_item in self.outputs.items:
            if hasattr(output_item, "output_var"):
                output_vars.extend(self._flatten_phase_items(output_item.output_var))
        return output_vars

    @property
    def x_init(self) -> List[float]:
        """Initial values of the ODE states, one per state: the electrical model's ``x_init``.

        The electrical model lists them in the order of its component VarList,
        which is the order of this ODE's states (see :meth:`_build_states`).

        Raises:
            RuntimeError: If :meth:`initialize` has not built the states list.
            ValueError: If the number of values differs from the number of states.
        """
        self._require_varlists()
        return self._check_x_init(self.electrical_model.x_init)

    def _build_io_system(
        self,
        A: np.ndarray,
        B: np.ndarray,
        C: np.ndarray,
        D: np.ndarray,
    ) -> control.StateSpace:
        """Create a state-space IO system from the provided matrices."""
        sys_name = getattr(self.electrical_model, "name", None)
        if sys_name:
            return control.ss(A, B, C, D, name=sys_name)
        return control.ss(A, B, C, D)

    @property
    def io_system(self) -> control.InputOutputSystem:
        """Return the cached state-space IO system for the electrical model.

        When building the IO system, input/output/state labels are assigned from
        the ElectricalODE VarList metadata to keep them aligned with model variables.
        """
        if self._io_system is None:
            if not self.initialized:
                self.initialize()
            self._io_system = self._build_io_system(*self.state_space)
            self._set_io_system_labels(self._io_system)
        return self._io_system

    @io_system.setter
    def io_system(self, io_system: Optional[control.InputOutputSystem]) -> None:
        """Set the cached state-space IO system for the electrical model."""
        self._io_system = io_system

    def initialize(self, initial_state_values=None, initial_input_values=None):
        """Initialize the ODE: variable lists, diode modes and the state-space model.

        Builds the input, state and output lists (from the model's VarLists; they
        define the order of all matrices), decides the initial diode modes with the
        diode LCP at the initial states and inputs, runs the topology sanity checks
        and computes the state-space matrices of the resulting topology
        (:attr:`state_space`).

        The state continuity is not checked here: the switches are open at
        initialization, and their positions at the start time are only known in
        the first :meth:`update`, which checks it.

        Args:
            initial_state_values: States for the diode mode decision; defaults to
                :attr:`x_init` (the electrical model's ``x_init``).
            initial_input_values: Inputs for the diode mode decision; defaults to
                zeros.

        Raises:
            ValueError: If the circuit equations cannot be solved or no
                consistent diode modes exist at the initialization point.
        """
        # Initialize the electrical graph first
        if not self.electrical_model.initialized:
            self.electrical_model.initialize()
        self._build_inputs()
        self._build_states()
        self._build_outputs()
        self._varlists_ready = True
        # Reset the topology caches before the diode mode detection below fills
        # them: the diode LCP compiled there (lcp_switchmap, one tableau solve
        # per switch topology) depends only on the shunt model and the fixed
        # state/input order, so it stays valid for the initialized ODE and is kept.
        self.switchmap = {}
        self.lcp_switchmap = {}
        self._lcp_memo = None
        self._slack_memo = None
        self._slack_index_cache = {}
        self._mode_map_cache = {}
        self._feasibility_cache = {}
        self._last_switchmap_key = None
        self._topology = None
        self.shunt_model = None
        components = self.electrical_model.components
        self._diodes = list(components.diodes)
        self._switches = list(components.switches)
        input_entries = self._ode_entries(self.inputs)
        self._n_inputs = len(input_entries)
        self._circuit_input_idx = np.array(
            [index for item, _, index in input_entries if not self._is_gate_input(item)], dtype=int
        )
        input_idx = self.inputs.name_to_idx_map
        self._switch_gate_idx = [
            np.atleast_1d(np.asarray(input_idx[switch.name], dtype=int)) if switch.is_gate_driven else None
            for switch in self._switches
        ]

        state_vals = np.asarray(
            initial_state_values if initial_state_values is not None else self.x_init, dtype=float
        )
        input_vals = (
            initial_input_values
            if initial_input_values is not None
            else np.zeros(len(self._ode_entries(self.inputs)))
        )
        input_vals = np.asarray(input_vals, dtype=float)

        # Initialize diode modes if we have diodes
        if self._diodes:
            self._initialize_diode_modes(self.detect_diode_states(state_vals, input_vals))

        self._commit_topology(self._topology_of_current_modes())
        self._io_system = None

        self.initialized = True

    def _build_inputs(self) -> None:
        """Build the list of input variables for the ODE system.

        First the source values, the inputs of the circuit equations: the sources
        driven by control ports, then the fixed sources. Then the gate signals of
        the gate-driven switches, in the order of the model's switch list, one per
        phase (``PowerSwitch.input_var``); they select the topology
        (:meth:`update`) and enter no circuit equation.
        """
        self._inputs = None  # Reset to trigger fresh ODEVarList creation
        global_input_idx = 0
        # First add electrical inputs that are connected to control outputs
        for input_item in self.electrical_model.inports:
            input_vars = self._flatten_phase_items(input_item.input_var)
            for var in input_vars:
                self.inputs.extend_var(input_item, global_input_idx, str(var))
                global_input_idx += 1
        # Then add any remaining electrical inputs that are not connected to control outputs
        for source in self.electrical_model.sources:
            input_vars = self._flatten_phase_items(source.input_var)
            for var in input_vars:
                self.inputs.extend_var(source, global_input_idx, str(var))
                global_input_idx += 1
        # Last the gate signals of the gate-driven switches
        for switch in self.electrical_model.components.switches:
            for var in switch.input_var:  # empty for a time-driven switch
                self.inputs.extend_var(switch, global_input_idx, str(var))
                global_input_idx += 1

    @staticmethod
    def _is_gate_input(item: Any) -> bool:
        """Whether an item of the input list is a gate-driven switch (its entries are gate inputs, no circuit inputs)."""
        return isinstance(item, PowerSwitch)

    def _build_outputs(self) -> None:
        """Build the list of output variables for the ODE system."""
        self._outputs = None  # Reset to trigger fresh ODEVarList creation
        global_output_idx = 0
        for output_item in self.electrical_model.components.output_items:
            output_vars = self._flatten_phase_items(output_item.output_var)
            for var in output_vars:
                self.outputs.extend_var(output_item, global_output_idx, str(var))
                global_output_idx += 1

    def _build_states(self) -> None:
        """Build the list of state variables for the ODE system."""
        self._states = None  # Reset to trigger fresh ODEVarList creation
        global_state_idx = 0
        for state_item in self.electrical_model.components.state_items:
            state_vars = self._flatten_phase_items(state_item.state_var)
            for var in state_vars:
                self.states.extend_var(state_item, global_state_idx, str(var))
                global_state_idx += 1

    def _run_sanity_checks(self) -> StateDependencies:
        """Run the circuit topology sanity checks of the current modes.

        Returns:
            The dependent states of the topology
            (``CircuitSanityChecker.get_state_dependencies``).

        Raises:
            CircuitTopologyError: If the topology has errors.
        """
        logging.info("Running circuit topology sanity checks...")

        checker = CircuitSanityChecker(self.electrical_model)

        try:
            result = checker.check_all(raise_on_error=True)

            if result["warnings"]:
                logging.warning("Circuit topology warnings detected:")
                for warning in result["warnings"]:
                    logging.warning(f"  - {warning}")

            dependencies = checker.get_state_dependencies()
            logging.info("Circuit topology sanity checks passed")

        except Exception:
            checker.log_results()
            logging.error("Circuit topology sanity checks failed - cannot proceed with simulation")
            raise

        if any(dependencies.dependent):
            n_phases = self.electrical_model.n_phases
            state_items = self.electrical_model.components.state_items
            dependent_states = [
                f"{state_items[entry // n_phases].name}[{entry % n_phases}]"
                for entry, flag in enumerate(dependencies.dependent)
                if flag
            ]
            logging.info(f"Dependent states: {dependent_states}")
        return dependencies

    def _current_dependencies(self) -> StateDependencies:
        """Dependent states of the current modes (see :meth:`_run_sanity_checks`), without the error checks."""
        return CircuitSanityChecker(self.electrical_model).get_state_dependencies()

    def _check_state_continuity(self, t: float, x: np.ndarray, topology: _Topology) -> None:
        """Check that a switching does not make a state jump.

        A dependent state of the new topology must already have the value its
        cut sets or loops give from the independent states (``x = P x``,
        ``_Topology.projection``): zero for an inductor without current path or
        a short-circuited capacitor, the current of the other inductor for two
        inductors in series, the voltage of the other capacitor for two
        capacitors in parallel. Otherwise the switching is a discontinuity of the
        state, e.g. a switch opening an inductor branch under current, putting
        two inductors with different currents in series, closing across a
        charged capacitor or connecting two capacitors with different voltages.

        Args:
            t: Time of the switching.
            x: State values in ODE state order.
            topology: Topology after the switching.

        Raises:
            ValueError: Naming the state that would jump.
            TypeError: If a dependent state is neither an inductor current nor a
                capacitor voltage (the sanity checker marks no other states).
        """
        if topology.projection is None:
            return
        x = np.asarray(x, dtype=float).reshape(-1)
        names = self._state_entry_names()
        target = topology.projection @ x
        for item, phase, index in self._ode_entries(self.states):
            if not topology.dependent[index] or abs(x[index] - target[index]) <= self.continuity_atol:
                continue
            if isinstance(item, Inductor):
                symbol, unit, quantity = "i", "A", "current"
                no_path, relation = "has no current path", "KCL of its cut set"
            elif isinstance(item, Capacitor):
                symbol, unit, quantity = "v", "V", "voltage"
                no_path, relation = "is short-circuited", "KVL of its loop"
            else:
                raise TypeError(
                    f"{type(item).__name__} '{item.name}' has a dependent state, but only inductor "
                    "currents and capacitor voltages can be dependent"
                )
            terms = [
                f"{'+' if coefficient > 0 else '-'} {symbol}({names[source]})"
                for source, coefficient in enumerate(topology.projection[index])
                if coefficient != 0.0
            ]
            if not terms:
                cause = f"{no_path} in the new topology, which forces its {quantity} to 0 {unit}"
            else:
                cause = (
                    f"is a dependent state in the new topology ({relation}), which forces its {quantity} to "
                    f"{' '.join(terms).lstrip('+ ')} = {target[index]:g} {unit}"
                )
            raise ValueError(
                f"State discontinuity at t={t:g}: {type(item).__name__} '{item.name}' (phase {phase}) {cause}, "
                f"but it is {x[index]:g} {unit}"
            )

    def _flatten_phase_items(self, items: List[Any]) -> List[Any]:
        """Flatten per-phase lists into a single list ordered by item then phase."""
        flattened: List[Any] = []
        for item in items:
            if isinstance(item, list):
                flattened.extend(item)
            else:
                flattened.append(item)
        return flattened

    @staticmethod
    def _pack_modes(modes: Any) -> int:
        """Pack an ordered iterable of 0/1 switch or diode entries (positions, modes) into an integer bitmask.

        Bit ``i`` corresponds to ``modes[i]`` (any truthy/int value sets the bit,
        matching the ``bool(mode)`` coercion used when applying modes). An empty
        iterable packs to ``0``. This yields a compact cache key whose hash/compare
        cost is O(1) instead of the per-element cost of a tuple of ints.

        The encoding relies on a stable ordering, which holds for an initialized
        model (switch/diode order follows the fixed graph edge order and is
        memoized). It must not be used across models with added components.
        """
        if isinstance(modes, np.ndarray):
            if modes.size == 0:
                return 0
            return int.from_bytes(np.packbits(modes.astype(bool, copy=False), bitorder="little").tobytes(), "little")
        mask = 0
        for i, mode in enumerate(modes):
            if int(mode):
                mask |= 1 << i
        return mask

    @staticmethod
    def _values_key(values: Optional[Any]) -> bytes:
        """Memo key of a numeric state or input vector: its float64 bytes.

        Cheaper than a tuple of Python floats. ``None`` and an empty vector share
        the empty key; ``-0.0`` and ``0.0`` give different keys, which only costs a
        memo miss.
        """
        if values is None:
            return b""
        return np.asarray(values, dtype=float).tobytes()

    def _diode_components(self) -> List[Any]:
        """Diodes of the model, from the list cached by :meth:`initialize` when available."""
        if self._diodes is None:
            return self.electrical_model.components.diodes
        return self._diodes

    def _diode_modes(self) -> np.ndarray:
        """Conduction modes of all diode entries as one boolean vector (diode-major, then phase)."""
        diodes = self._diode_components()
        if not diodes:
            return np.zeros(0, dtype=bool)
        return np.concatenate([diode.get_control_value() for diode in diodes])

    def _set_diode_modes(self, modes: np.ndarray) -> None:
        """Set the conduction modes of all diode entries (the vector of :meth:`_diode_modes`)."""
        n_phases = self.electrical_model.n_phases
        for diode, diode_modes in zip(self._diode_components(), np.asarray(modes, dtype=bool).reshape(-1, n_phases)):
            diode.set_control_value(diode_modes)

    def _entry_names(self, entries: Sequence[Tuple[Any, int]]) -> List[str]:
        """Names of ``(component, phase)`` entries: the component name, with the phase name in a multi-phase model (``L1[a]``)."""
        model = self.electrical_model
        if model.n_phases == 1:
            return [item.name for item, _ in entries]
        phase_names = [name or str(phase) for phase, name in enumerate(model.phase_names)]
        return [f"{item.name}[{phase_names[phase]}]" for item, phase in entries]

    def _diode_entry_names(self) -> List[str]:
        """Name of every diode entry (diode-major, then phase), see :meth:`_entry_names`."""
        n_phases = self.electrical_model.n_phases
        return self._entry_names([(diode, phase) for diode in self._diode_components() for phase in range(n_phases)])

    def _state_entry_names(self) -> List[str]:
        """Name of every state entry in ODE state order, see :meth:`_entry_names`."""
        return self._entry_names([(item, phase) for item, phase, _ in self._ode_entries(self.states)])

    def _switch_positions(self) -> np.ndarray:
        """Positions of all switch entries as one boolean vector (switch-major, then phase; True = closed)."""
        switches = self._switch_components()
        if not switches:
            return np.zeros(0, dtype=bool)
        return np.concatenate([switch.get_control_value() for switch in switches])

    def _switch_mask(self) -> int:
        """Packed positions of the switch entries (:meth:`_switch_positions`, :meth:`_pack_modes`)."""
        if not self._switch_components():
            return 0  # fast path: the diode slack evaluates this on every call
        return self._pack_modes(self._switch_positions())

    def _switch_mask_of(self, key: int) -> int:
        """Switch positions packed in a topology key (:meth:`_mode_key`)."""
        return key >> (len(self._diode_components()) * self.electrical_model.n_phases)

    def _switch_components(self) -> List[Any]:
        """Switches of the model, from the list cached by :meth:`initialize` when available."""
        if self._switches is None:
            return self.electrical_model.components.switches
        return self._switches

    def _flatten_ode_labels(self, labels: List[Any]) -> List[str]:
        """Flatten ODEVarList labels into a list of strings."""
        flattened = self._flatten_phase_items(labels)
        return [str(label) for label in flattened]

    def _set_io_system_labels(self, io_system: control.InputOutputSystem) -> None:
        """Assign IO system labels from ElectricalODE input/output/state metadata."""
        input_labels = self._flatten_ode_labels(self.inputs.labels)
        output_labels = self._flatten_ode_labels(self.outputs.labels)
        state_labels = self._flatten_ode_labels(self.states.labels)

        if io_system.ninputs is not None and len(input_labels) == io_system.ninputs:
            io_system.set_inputs(input_labels)
        if io_system.noutputs is not None and len(output_labels) == io_system.noutputs:
            io_system.set_outputs(output_labels)
        if io_system.nstates is not None and len(state_labels) == io_system.nstates:
            io_system.set_states(state_labels)

    def _update_ode(
        self,
        t: float,
        x: np.ndarray,
        u: np.ndarray,
        sw: Optional[Sequence[Any]] = None,
    ) -> Tuple:
        """Update the switch positions and diode modes; return the matrices plus a change flag.

        Sets the switches, re-decides the diode modes when needed
        (:meth:`_diode_modes_need_lcp`), takes the equations of the resulting
        topology (:meth:`_topology_of_current_modes`) and, at the first update and
        whenever a switch entry toggled, checks that the switching does not make a
        state jump (:meth:`_check_state_continuity`).

        Args:
            t: Time (s).
            x: State values in ``state_vars`` order.
            u: Input values in ``input_vars`` order.
            sw: One position per switch, in the order of the model's switch list:
                a scalar (0/1 or bool, the same in every phase) or a vector with
                one entry per phase (True = closed).

        Raises:
            ValueError: If the number of positions does not match the switches, the
                topology has no solution, no consistent diode modes exist, or a
                state would jump.
        """
        if not self.initialized:
            raise ValueError("ODE system must be initialized before _update_ode")

        switch_positions = [] if sw is None else list(sw)
        switches = self._switch_components()
        if switches:
            if len(switch_positions) != len(switches):
                raise ValueError(f"Switch position count {len(switch_positions)} != switch count {len(switches)}")
            for switch, position in zip(switches, switch_positions):
                switch.set_control_value(position)
        elif switch_positions:
            raise ValueError("Switch positions provided but no switches are defined in the model")

        switch_mask = self._switch_mask()
        previous = self._topology if self._last_switchmap_key is not None else None
        if self._diode_components() and self._diode_modes_need_lcp(switch_mask, x, u):
            self.update_diode_states(x, u)

        topology = self._topology_of_current_modes(self._mode_key(switch_mask=switch_mask))
        if previous is None or self._switch_mask_of(previous.key) != switch_mask:
            self._check_state_continuity(t, x, topology)

        has_changed = topology.key != self._last_switchmap_key
        self._last_switchmap_key = topology.key
        self._commit_topology(topology)
        return (*topology.state_space, has_changed)

    def _mode_key(self, diode_modes: Optional[np.ndarray] = None, switch_mask: Optional[int] = None) -> int:
        """Topology key of the current switch positions and diode modes.

        Packs the switch positions (one bit per switch entry, i.e. per switch and
        phase) and the diode modes (one bit per diode entry, i.e. per diode and
        phase) into a single integer (O(1) hash/compare): diode bits occupy the
        low positions and switch bits are shifted above them. The number of diode
        entries is fixed for an initialized model, so the split is unambiguous and
        collision-free.

        Args:
            diode_modes: The current diode modes (:meth:`_diode_modes`), if already at hand.
            switch_mask: The current switch positions (:meth:`_switch_mask`), if already at hand.
        """
        if diode_modes is None:
            diode_modes = self._diode_modes()
        if switch_mask is None:
            switch_mask = self._switch_mask()
        return (switch_mask << diode_modes.size) | self._pack_modes(diode_modes)

    def _topology_of_current_modes(self, key: Optional[int] = None) -> _Topology:
        """Equations of the current switch positions and diode modes.

        Compiled on first use (:meth:`_compile_topology`) and cached in
        :attr:`switchmap`.

        Args:
            key: The current topology key (:meth:`_mode_key`), if already at hand.
        """
        if key is None:
            key = self._mode_key()
        topology = self.switchmap.get(key)
        if topology is None:
            logging.debug(f"Computing new state-space model for topology key {key}")
            topology = self._compile_topology(key)
            self.switchmap[key] = topology
        return topology

    def _commit_topology(self, topology: _Topology) -> None:
        """Make ``topology`` the current one (:attr:`state_space`, :attr:`dependent_states`)."""
        if topology is self._topology:
            return
        self._topology = topology
        self.state_space = topology.state_space
        names = self._state_entry_names()
        self.dependent_states = [names[index] for index in np.flatnonzero(topology.dependent)]

    def _current_topology(self, key: Optional[int] = None) -> Optional[_Topology]:
        """The equations of the current modes, or ``None`` if they were not committed yet.

        Args:
            key: The current topology key (:meth:`_mode_key`), if already at hand.
        """
        topology = self._topology
        if topology is None or topology.key != (self._mode_key() if key is None else key):
            return None
        return topology

    def _compile_topology(self, key: int) -> _Topology:
        """Sanity-check and solve the circuit equations of the current modes.

        Args:
            key: Topology key of the current modes (:meth:`_mode_key`).

        Raises:
            CircuitTopologyError: If the topology has errors.
            ValueError: If the circuit equations do not determine the model.
        """
        dependencies = self._run_sanity_checks()
        tableau, solution, _, independent = self._solve_tableau(dependencies=dependencies)
        return _Topology(
            key,
            self._state_space_of(tableau, solution, independent),
            ~independent,
            self._dependency_projection(dependencies),
        )

    def _dependency_projection(self, dependencies: StateDependencies) -> Optional[np.ndarray]:
        """Projection ``P`` onto the states consistent with the cut sets and loops (``x = P x``).

        The inductor cut sets (KCL of the islands) and capacitor loops (KVL)
        (:class:`StateDependencies`) read ``B_D x_D + B_I x_I = 0`` for the
        dependent (``D``) and independent (``I``) states. ``B_D`` is square and
        regular: one cut set per dependent inductor (a spanning forest of the
        merged islands) and one loop per dependent capacitor (a link of the
        capacitor forest). So ``x_D = -B_D^-1 B_I x_I``; the coefficients are
        integers (KCL and KVL of a graph) and are rounded to them.

        Args:
            dependencies: Dependent states of the topology.

        Returns:
            ``P`` (unit rows for the independent states), or ``None`` without
            dependent states.
        """
        dependent = np.asarray(dependencies.dependent, dtype=bool)
        if not dependent.any():
            return None
        index = {(item.name, phase): position for item, phase, position in self._ode_entries(self.states)}
        equations = list(dependencies.cut_sets) + list(dependencies.cycles)
        rows = np.zeros((len(equations), dependent.size), dtype=float)
        for row, equation in enumerate(equations):
            for name, coefficient in equation.coefficients.items():
                rows[row, index[(name, equation.phase)]] = coefficient
        dependent_idx = np.flatnonzero(dependent)
        independent_idx = np.flatnonzero(~dependent)
        coefficients = -np.linalg.solve(rows[:, dependent_idx], rows[:, independent_idx])
        integers = np.round(coefficients)
        if np.any(np.abs(coefficients - integers) > rounding_bound(1.0 + np.abs(coefficients), rows.shape[0])):
            raise RuntimeError(f"Cut sets and loops give non-integer dependencies (inconsistent):\n{coefficients}")
        projection = np.eye(dependent.size)
        projection[dependent_idx] = 0.0
        projection[np.ix_(dependent_idx, independent_idx)] = integers
        return projection

    def _diode_modes_need_lcp(self, switch_mask: int, x: np.ndarray, u: np.ndarray) -> bool:
        """Whether the diode modes have to be decided at this point.

        The decision is needed on the first update of a run, after a switch
        toggled (``M`` and ``q`` change with the switch topology), and whenever a
        diode slack is not positive beyond its rounding allowance
        (:meth:`diode_event_values`, :meth:`_event_rounding_band`):

        - a slack below ``-band`` reports an inconsistent mode (the engine's probe
          just past a located zero crossing, or a step end past a crossing that
          was not located);
        - a slack within ``band`` of zero is a tie, which the LCP does not decide
          and which :meth:`_resolve_mode_ties` settles against the original model.
          A diode that carries an inductor's only current path is such a tie at
          every point of the blocking interval (its shunt slack is identically
          zero), so its mode is re-tested on every step and turns on at the step
          whose source voltage makes blocking inconsistent.

        On every other step the slack check, one matrix-vector product on the
        cached slack map, replaces the decision: the current modes are still the
        LCP solution.
        """
        if self._last_switchmap_key is None:
            return True
        if self._switch_mask_of(self._last_switchmap_key) != switch_mask:
            return True
        slack = self.diode_event_values(x, u)
        return bool(np.any(slack <= self._event_rounding_band(x, u, slack)))

    def _event_rounding_band(self, x: np.ndarray, u: np.ndarray, slack: np.ndarray) -> np.ndarray:
        """Rounding allowance of each entry of :meth:`diode_event_values` at ``(x, u)``.

        Args:
            x: State values in ``state_vars`` order.
            u: Input values in ``input_vars`` order.
            slack: The event values at ``(x, u)``.
        """
        x_projected = self._projected_state(x)
        M, _ = self.compute_diode_lcp_matrices(x_projected, u)
        return self._slack_rounding_band(x_projected, u, np.asarray(M, dtype=float), self._diode_modes(), slack)

    def update(
        self,
        t: float,
        x: np.ndarray,
        u: np.ndarray,
        sw: Optional[Sequence[Any]] = None,
    ) -> bool:
        """Update the IO system for the current switch positions and diode modes and report changes.

        When ``sw`` is None, the switch positions at time ``t`` are taken from
        :meth:`switch_positions`: a time-driven switch from its switch_time, a
        gate-driven switch from its gate inputs in ``u``. Diode modes are
        decided by the LCP only when they can change (first update, switch
        toggled, or a diode slack negative beyond its rounding allowance; see
        :meth:`_diode_modes_need_lcp`); on an ordinary step the current modes are
        kept. This call also redefines the event functions: the diode slacks
        returned by :meth:`event_values` are evaluated in the modes and switch
        topology set here, so the engine re-evaluates them after every call that
        reports a change.

        Args:
            t: Time (s).
            x: State values in ``state_vars`` order.
            u: Input values in ``input_vars`` order: the source values, then the
                gate signals of the gate-driven switches.
            sw: Explicit switch positions, one per switch in the order of the
                model's switch list (a scalar for all phases or one entry per
                phase, True = closed); overrides the switch times and the gates.

        Raises:
            ValueError: If a switching would make a state jump
                (:meth:`_check_state_continuity`), no consistent diode modes exist,
                the circuit equations of the topology cannot be solved, or the
                model has gate-driven switches and ``u`` does not hold one value
                per input.
            CircuitTopologyError: If the topology fails the sanity checks.
        """
        if sw is None and self._switch_components():
            sw = self.switch_positions(t, u)
        A_num, B_num, C_num, D_num, has_changed = self._update_ode(t, x, u, sw)
        # The IO system is a pure function of (A, B, C, D) and labels, so it only
        # needs rebuilding when the topology actually changed. On an unchanged step
        # the cached matrices (and thus the IO system) are identical, so we skip
        # the expensive control.ss(...) reconstruction and label reset.
        if has_changed or self._io_system is None:
            self._io_system = self._build_io_system(A_num, B_num, C_num, D_num)
            self._set_io_system_labels(self._io_system)
        return has_changed

    def switch_positions(self, t: float, u: Optional[np.ndarray] = None) -> List[np.ndarray]:
        """Position of every switch at time ``t``, in the order of the model's switch list.

        A time-driven switch is closed in every phase from its switch_time on; a
        gate-driven switch is closed in the phases whose gate input in ``u`` is
        above ``GATE_THRESHOLD`` (``PowerSwitch.position``). The switches are not
        set.

        Args:
            t: Time (s).
            u: Input values in ``input_vars`` order (the gate inputs follow the
                source values); required when the model has gate-driven switches.

        Returns:
            One read-only boolean vector per switch, one entry per phase (True =
            closed).

        Raises:
            RuntimeError: If :meth:`initialize` has not built the input list.
            ValueError: If the model has gate-driven switches and ``u`` is None or
                does not hold one value per input.
        """
        self._require_varlists()
        values = None
        if any(idx is not None for idx in self._switch_gate_idx):
            if u is None:
                raise ValueError("The gate-driven switches need their gate inputs: pass the input values u")
            values = np.asarray(u, dtype=float).reshape(-1)
            if values.size != self._n_inputs:
                raise ValueError(f"Input value count {values.size} != input count {self._n_inputs}")
        return [
            switch.position(t) if idx is None else switch.position(t, values[idx])
            for switch, idx in zip(self._switch_components(), self._switch_gate_idx)
        ]

    @property
    def event_names(self) -> List[str]:
        """Names of the event functions: one per diode entry (:meth:`_diode_entry_names`)."""
        return self._diode_entry_names()

    def event_values(self, t: float, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Evaluate the electrical event functions at ``(t, x, u)``.

        Only diode commutations are modelled as events; see
        :meth:`diode_event_values` for the definition. Switch commutations are
        applied in :meth:`update`: a time-driven switch toggles at its switch time,
        a gate-driven switch when its gate signal crosses the threshold. The
        engine calls :meth:`update` at every step end and stops the solver exactly
        at the switch times and at the sampling times of the control blocks
        (``Engine.breakpoints``), e.g. the FixedPWM edges that drive a gate; a gate
        that crosses at any other time takes effect at the end of the step that
        crossed it.
        """
        return self.diode_event_values(x, u)

    def diode_event_values(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Complementary LCP slack of every diode entry in its current conduction mode.

        The diode LCP is ``w = -v_D = M i_D + q`` with ``i_D >= 0``, ``w >= 0`` and
        ``w . i_D = 0``, one entry per diode and phase
        (:meth:`compute_diode_lcp_matrices`). Fixing the current modes (``C``
        conducting, ``B`` blocking) means ``w_C = 0`` and ``i_B = 0``, which leaves
        the currents of the conducting entries and the reverse voltages of the
        blocking ones as one affine map of the states and inputs
        (:meth:`_mode_map`), so evaluating all of them is one matrix-vector
        product on the cached map.

        The event function of entry ``k`` is the LCP variable its current mode
        requires to be non-negative: the current ``i_D`` (A) of a conducting entry,
        so that it turns off at ``i_D <= 0``, and the reverse voltage ``w = -v_D``
        (V) of a blocking one, so that it turns on at ``v_D > 0``. They are kept
        in these natural units, so that the engine's crossing threshold
        (``event_tol``, by default ``abs_tol``, which scipy likewise applies to
        current and voltage states alike) treats them like states. (Dividing the
        voltage by the diode's self-impedance to obtain a current would shrink it
        by the 1e5 Ohm shunt factor in bridges and delay detection by
        milliseconds.) All entries are ``>= 0`` exactly as long as the current mode
        set is an LCP solution; the first entry to cross below zero marks the
        instant at which the modes have to change. Because it is built from the
        same shunt model and matrices as the mode detection, and :meth:`update`
        re-decides the modes as soon as an entry is not positive beyond its
        rounding allowance (:meth:`_diode_modes_need_lcp`), an event located on
        this function is always one that :meth:`update` acts on, and the located
        root is the shunt-model root the LCP flips on.

        An entry the shunt model leaves identically zero (a diode that carries an
        inductor's only current path: ``w = R_shunt (i_D - i_L)`` with ``i_L``
        held at zero by the blocking topology) has no crossing to locate. It is a
        tie at every point instead, which :meth:`_diode_modes_need_lcp` turns into
        a mode decision on every step.

        Args:
            x: State values in ``state_vars`` order.
            u: Input values in ``input_vars`` order (electrical inputs only).

        Returns:
            Array of shape ``(n_diode_entries,)`` in :attr:`event_names` order;
            empty when the circuit has no diodes.
        """
        if not self._diode_components():
            return np.empty(0, dtype=float)

        conducting = self._diode_modes()
        switch_mask = self._switch_mask()
        lcp = self._lcp_matrices(switch_mask)
        args = self._lcp_arg_values(lcp.n_states, lcp.n_inputs, self._projected_state(x), u)
        # The engine evaluates the slack at a step end and update() re-checks it at
        # the same point to decide whether the modes need deciding: memoize the last value.
        memo_key = (switch_mask, conducting.tobytes(), self._values_key(args))
        if self._slack_memo is not None and self._slack_memo[0] == memo_key:
            return self._slack_memo[1].copy()

        g = self._mode_map(switch_mask, conducting)[0] @ args
        self._slack_memo = (memo_key, g)
        return g.copy()

    def _projected_state(self, x: np.ndarray) -> np.ndarray:
        """The states projected onto the committed topology's own constraint, ``x = P x``.

        ``P`` is the topology's :attr:`_Topology.projection`, the identity wherever
        every state is independent, so this returns ``x`` unchanged unless the
        topology makes a state dependent. The diode LCP and the shunt slack are
        evaluated on these values, for the following reason.

        A dependent state entered the committed topology at the value its cut sets
        or loops give (to within :attr:`continuity_atol`, see
        :meth:`_check_state_continuity`), and the topology holds it there
        (``der(x) = 0`` for a frozen state), so the integrator keeps whatever
        residue it entered with. The shunt model reads such a residue as a diode
        voltage of ``R_shunt i_L``: a cut-off inductor current of 1e-17 A becomes a
        reverse voltage of 1e-12 V, which is far beyond the rounding allowance of
        the shunt slack and would report a healthy blocking diode for the rest of
        the interval, whatever the source does. Applying the topology's own
        algebraic constraint to its own states (``x = P x``) removes that residue
        before the slack and the LCP are evaluated.

        This is a constraint of the committed topology on its states, not a
        decision about the diode modes: the mode decision tests the states as they
        are, against the original model (:meth:`_mode_feasible`), so a state that
        has really left the constraint changes the mode instead of being projected
        onto it.

        It applies to the topology committed by the last :meth:`update` of a run,
        in which the states evolved. Before the first update the states come from
        outside (initial values, an operating point) and are taken as given.

        Args:
            x: State values in ODE state order.
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        topology = self._topology if self._last_switchmap_key is not None else None
        if topology is None or topology.projection is None or x.size != topology.projection.shape[0]:
            return x
        return topology.projection @ x

    def _mode_map(self, switch_mask: int, conducting: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Slack of a conduction mode as one affine map of ``[x; u]``.

        Fixing the mode (``C`` conducting, ``B`` blocking) in the diode LCP
        ``w = M z + q`` with ``q = Q [x; u]`` means ``w_C = 0`` and ``z_B = 0``,
        which leaves the closed form of :meth:`diode_event_values` as a map of the
        states and inputs::

            i_C = -M[C,C]^-1 Q_C [x; u]
            w_B = (Q_B - M[B,C] M[C,C]^-1 Q_C) [x; u]

        so evaluating the slack of all entries is one matrix-vector product.
        Cached per switch topology and conduction mode.

        Args:
            switch_mask: Switch topology (:meth:`_switch_mask`).
            conducting: Boolean conduction mode per diode entry.

        Returns:
            Tuple of the map ``G`` (one row per diode entry, one column per state
            and input) and the magnitudes ``G_abs`` of the terms its rows were
            computed from (for the rounding allowance).
        """
        conducting = np.asarray(conducting, dtype=bool)
        key = (switch_mask, conducting.tobytes())
        cached = self._mode_map_cache.get(key)
        if cached is not None:
            return cached
        lcp = self._lcp_matrices(switch_mask)
        idx_c = np.flatnonzero(conducting)
        idx_b = np.flatnonzero(~conducting)
        G = np.zeros_like(lcp.Q)
        G_abs = np.zeros_like(lcp.Q_abs)
        G[idx_b] = lcp.Q[idx_b]
        G_abs[idx_b] = lcp.Q_abs[idx_b]
        if idx_c.size:
            M_cc = lcp.M[np.ix_(idx_c, idx_c)]
            try:
                Z = np.linalg.solve(M_cc, lcp.Q[idx_c])
            except np.linalg.LinAlgError:
                logging.debug("Singular conducting-diode block in the diode LCP; using least squares")
                Z = np.linalg.lstsq(M_cc, lcp.Q[idx_c], rcond=None)[0]
            G[idx_c] = -Z
            G_abs[idx_c] = np.abs(Z)
            if idx_b.size:
                M_bc = lcp.M[np.ix_(idx_b, idx_c)]
                G[idx_b] -= M_bc @ Z
                G_abs[idx_b] += np.abs(M_bc) @ np.abs(Z)
        self._mode_map_cache[key] = (G, G_abs)
        return G, G_abs

    def _mode_slack(self, M: np.ndarray, q: np.ndarray, conducting: np.ndarray) -> np.ndarray:
        """Closed-form slack of a conduction mode (see :meth:`diode_event_values`).

        Args:
            M: Numeric LCP matrix at the point of interest.
            q: Numeric LCP vector at the point of interest.
            conducting: Boolean conduction mode, one entry per LCP entry.

        Returns:
            Currents of the conducting entries (A) and reverse voltages of the
            blocking ones (V), in entry order.
        """
        conducting = np.asarray(conducting, dtype=bool)
        mode_key = conducting.tobytes()
        index = self._slack_index_cache.get(mode_key)
        if index is None:
            idx_c = np.flatnonzero(conducting)
            idx_b = np.flatnonzero(~conducting)
            index = (idx_c, idx_b, np.ix_(idx_c, idx_c), np.ix_(idx_b, idx_c))
            self._slack_index_cache[mode_key] = index
        idx_c, idx_b, ix_cc, ix_bc = index

        g = np.empty(conducting.size, dtype=float)
        if idx_c.size:
            M_cc = M[ix_cc]
            try:
                i_c = np.linalg.solve(M_cc, -q[idx_c])
            except np.linalg.LinAlgError:
                logging.debug("Singular conducting-diode block in the diode LCP; using least squares")
                i_c = np.linalg.lstsq(M_cc, -q[idx_c], rcond=None)[0]
            g[idx_c] = i_c
        else:
            i_c = np.empty(0, dtype=float)
        if idx_b.size:
            g[idx_b] = M[ix_bc] @ i_c + q[idx_b]
        return g

    def _slack_rounding_band(
        self, x: np.ndarray, u: np.ndarray, M: np.ndarray, conducting: np.ndarray, slack: np.ndarray
    ) -> np.ndarray:
        """Rounding allowance of each slack entry of a conduction mode at ``(x, u)``.

        A slack entry within this allowance of zero cannot be told apart from zero.
        The slack is computed from the states and inputs through ``q`` (term
        magnitudes from :meth:`_q_rounding_scale`) and the closed form of
        :meth:`_mode_slack`; :func:`~pecanet.electrical.lcp.mode_rounding_band`
        propagates the rounding of both.

        Args:
            x: State values in ``state_vars`` order.
            u: Input values in ``input_vars`` order.
            M: Numeric diode LCP matrix at ``(x, u)``.
            conducting: Boolean conduction mode per diode entry.
            slack: Slack of that mode (:meth:`_mode_slack`).

        Returns:
            Allowance per diode entry, in A for conducting and in V for blocking ones.
        """
        q_scale, n_q_terms = self._q_rounding_scale(x, u)
        return mode_rounding_band(M, conducting, slack, q_scale, len(slack) + n_q_terms)

    def _resolve_mode_ties(
        self,
        x: np.ndarray,
        x_projected: np.ndarray,
        u: np.ndarray,
        M: np.ndarray,
        q: np.ndarray,
        candidate: np.ndarray,
        current: np.ndarray,
    ) -> np.ndarray:
        """Final conduction modes from the LCP solution: ties are decided against the original model.

        An entry whose slack in the candidate mode is within its rounding
        allowance of zero (a tie) has a current and a reverse voltage that are
        both indistinguishable from zero. The LCP solution is then degenerate in
        that entry: it satisfies the equations of both modes (``v_D = 0`` and
        ``i_D = 0``), so it does not decide the mode, even where it is unique
        (e.g. at ``x = 0, u = 0``, where ``q = 0``). The shunt model cannot decide
        it either: a diode that carries an inductor's only current path sees
        ``w = R_shunt (i_D - i_L) = 0`` for every source value, because its shunt
        resistor carries the inductor current.

        The original model does. Substituting the tie's modes into it brings in
        the equations that combination implies, which the LCP's own model does not
        have: for a source in series with a diode and an inductor at ``i_L = 0``,
        blocking cuts the inductor off, so ``der(i_L) = 0``, ``v_L = 0`` and
        ``v_D = v_in`` — a contradiction with ``v_D <= 0`` as soon as the source
        turns positive, which leaves conducting (``v_D = 0``, ``i_D = i_L = 0``) as
        the only mode that fits. The tie entries therefore take the first
        combination that fits the original model
        (:meth:`_feasible_tie_modes`, :meth:`_mode_feasible`), the committed modes
        first so that nothing moves on rounding alone.

        The candidate is checked the same way at zero order: a candidate that
        violates its own slack beyond rounding is no LCP solution.

        Args:
            x: State values in ``state_vars`` order, as they are.
            x_projected: The same states projected onto the committed topology's
                constraint (:meth:`_projected_state`), which the slack and its
                allowance use.
            u: Input values in ``input_vars`` order.
            M: Numeric diode LCP matrix at ``(x_projected, u)``.
            q: Numeric diode LCP vector at ``(x_projected, u)``.
            candidate: Conduction mode of the LCP solution (positive currents).
            current: Conduction mode before the decision.

        Returns:
            Boolean conduction mode per diode entry.

        Raises:
            ValueError: If the candidate violates its slack beyond rounding; the
                message names the diode entries.
        """
        slack = self._mode_slack(M, q, candidate)
        band = self._slack_rounding_band(x_projected, u, M, candidate, slack)
        if np.any(slack < -band):
            names = self._diode_entry_names()
            violated = [
                f"{names[i]} ({'current' if candidate[i] else 'reverse voltage'} {slack[i]:.3g})"
                for i in np.flatnonzero(slack < -band)
            ]
            raise ValueError(f"No consistent diode modes: the LCP solution violates {violated} beyond rounding")
        ties = slack <= band
        if not np.any(ties):
            return candidate
        return self._feasible_tie_modes(x, u, candidate, current, ties)

    def _feasible_tie_modes(
        self,
        x: np.ndarray,
        u: np.ndarray,
        candidate: np.ndarray,
        current: np.ndarray,
        ties: np.ndarray,
    ) -> np.ndarray:
        """First mode combination of the tie entries that fits the original model.

        The entries outside ``ties`` keep the candidate's modes. At a tie both
        modes of an entry are consistent with the LCP, and more than one
        combination can fit the original model (a diode at zero current fits
        ``i_D >= 0`` conducting and ``v_D <= 0`` blocking whenever its reverse
        voltage is negative), so the order of the attempts is the preference:

        1. the committed modes, so that nothing moves on rounding alone;
        2. the combinations of the tie entries by rising number of conducting
           entries, so that a tie conducts only where no combination with fewer
           conducting ties fits. A three-phase diode whose phases see
           ``[+3, -3, +3] V`` at zero current is decided here: all blocking fails
           on phases a and c, one conducting tie fails on the other forward phase,
           and the first combination that fits is a and c conducting with b
           blocking.

        The combinations are enumerated while there are at most
        ``MAX_EXHAUSTIVE_TIE_ENTRIES`` tie entries; beyond that only the uniform
        alternatives (all blocking, the candidate, all conducting) follow the
        committed modes. The first combination :meth:`_mode_feasible` accepts is
        returned. If none is accepted the candidate is returned unchanged, and
        compiling its topology reports the error.

        Args:
            x: State values in ``state_vars`` order.
            u: Input values in ``input_vars`` order.
            candidate: Conduction mode of the LCP solution.
            current: Conduction mode before the decision.
            ties: Entries whose mode the LCP does not decide.

        Returns:
            Boolean conduction mode per diode entry.
        """
        candidate = np.asarray(candidate, dtype=bool)
        attempts = [np.where(ties, current, candidate)]
        tie_rows = np.flatnonzero(ties)
        if tie_rows.size <= MAX_EXHAUSTIVE_TIE_ENTRIES:
            for combination in sorted(itertools.product([False, True], repeat=tie_rows.size), key=sum):
                modes = candidate.copy()
                modes[tie_rows] = combination
                attempts.append(modes)
        else:
            attempts += [np.where(ties, False, candidate), candidate, np.where(ties, True, candidate)]
        names = self._diode_entry_names()
        seen = set()
        for modes in attempts:
            modes = np.asarray(modes, dtype=bool)
            key = modes.tobytes()
            if key in seen:
                continue
            seen.add(key)
            if self._mode_feasible(modes, x, u):
                logging.debug(
                    "Tie entries "
                    f"{[f'{names[row]}: {bool(modes[row])}' for row in tie_rows]} "
                    "fit the original model"
                )
                return modes
        logging.debug(
            f"No mode of the tie entries {[names[row] for row in tie_rows]} fits the original model; "
            "keeping the LCP candidate"
        )
        return candidate

    def _mode_feasible(self, modes: np.ndarray, x: np.ndarray, u: np.ndarray) -> bool:
        """Whether the diode mode combination ``modes`` fits the original model at ``(x, u)``.

        The combination is feasible when its own topology has a circuit solution,
        the states and inputs satisfy the equations that topology imposes on them
        (a dependent state must follow from the independent ones, e.g. ``i_L = 0``
        for an inductor that blocking diodes cut off, and an implied equation such
        as ``I1 = 0`` for a cut-off current source must hold), and every diode
        entry satisfies the sign condition of its mode: ``i_D >= 0`` conducting,
        ``v_D <= 0`` blocking. An entry whose quantity the equations leave open
        (the voltage split of blocking diodes in series, the current split of
        conducting diodes in parallel) imposes no condition.

        Every comparison carries the rounding allowance of the terms the value was
        computed from (:func:`~pecanet.electrical.lcp.rounding_bound`), so a value
        that cannot be told apart from zero in double precision satisfies either
        sign, and at least :attr:`continuity_atol`, the resolution of the states.
        Both are needed: a diode current and a dependent state are states, which
        carry the integrator's resolution, so a frozen inductor current the
        integrator left a residue away from zero stays consistent with
        ``i_L = 0`` and with ``i_D >= 0``, and a deviation
        :meth:`_check_state_continuity` accepts as continuous cannot flip a diode
        here.

        Args:
            modes: Boolean conduction mode per diode entry.
            x: State values in ``state_vars`` order.
            u: Input values in ``input_vars`` order.
        """
        modes = np.asarray(modes, dtype=bool)
        feasibility = self._mode_feasibility(modes)
        if not feasibility.solvable:
            return False
        n_states = feasibility.independent.size
        values = self._lcp_arg_values(n_states, self._n_inputs, x, u)
        args = np.concatenate(
            [values[:n_states][feasibility.independent], values[n_states:][self._circuit_input_idx]]
        )
        args_abs = np.abs(args)
        n_terms = args.size + 1

        implied = feasibility.implied
        if implied.size and np.any(
            np.abs(implied @ args) > rounding_bound(np.abs(implied) @ args_abs, n_terms)
        ):
            return False

        if feasibility.dependent_idx.size:
            rows = feasibility.dependent_rows
            actual = values[:n_states][feasibility.dependent_idx]
            scale = np.abs(rows) @ args_abs + np.abs(actual)
            # The same tolerance as the continuity check (:meth:`_check_state_continuity`):
            # a deviation it accepts as continuous must not flip a diode here either.
            tolerance = np.maximum(rounding_bound(scale, n_terms + 1), self.continuity_atol)
            if np.any(np.abs(rows @ args - actual) > tolerance):
                return False

        rows = np.where(modes[:, None], feasibility.current_rows, feasibility.voltage_rows)
        undetermined = np.where(modes, feasibility.current_undetermined, feasibility.voltage_undetermined)
        # Conducting entries need i_D >= 0, blocking ones v_D <= 0, i.e. -v_D >= 0.
        # The diode current of a conducting entry is a state or a combination of
        # states (the current of the inductors in its branch), so it carries the
        # integrator's resolution: the sign tests allow at least continuity_atol,
        # the same threshold the engine applies to the diode slacks themselves
        # (``event_tol``, by default ``abs_tol``).
        signed = np.where(modes, 1.0, -1.0) * (rows @ args)
        allowance = np.maximum(rounding_bound(np.abs(rows) @ args_abs, n_terms), self.continuity_atol)
        return bool(np.all(undetermined | (signed >= -allowance)))

    def _mode_feasibility(self, modes: np.ndarray) -> _ModeFeasibility:
        """Cached feasibility maps of a diode mode combination (:class:`_ModeFeasibility`).

        The diode modes of the model are restored afterwards.

        Args:
            modes: Boolean conduction mode per diode entry.
        """
        key = self._mode_key(np.asarray(modes, dtype=bool))
        cached = self._feasibility_cache.get(key)
        if cached is not None:
            return cached
        saved = self._diode_modes()
        self._set_diode_modes(modes)
        try:
            feasibility = self._solve_mode_feasibility()
        finally:
            self._set_diode_modes(saved)
        self._feasibility_cache[key] = feasibility
        return feasibility

    def _solve_mode_feasibility(self) -> _ModeFeasibility:
        """Solve the original model's tableau of the current modes for the feasibility maps.

        Returns:
            The :class:`_ModeFeasibility` of the current switch positions and
            diode modes; ``solvable`` is False when the topology fails the sanity
            checks or its tableau does not determine what the ODE needs.
        """
        n_phases = self.electrical_model.n_phases
        entries = [(diode.name, phase) for diode in self._diode_components() for phase in range(n_phases)]
        empty_rows = np.zeros((len(entries), 0), dtype=float)
        empty_flags = np.zeros(len(entries), dtype=bool)
        unsolvable = _ModeFeasibility(
            False,
            np.zeros(0, dtype=bool),
            np.zeros((0, 0), dtype=float),
            np.zeros((0, 0), dtype=float),
            np.zeros(0, dtype=int),
            empty_rows,
            empty_rows,
            empty_flags,
            empty_flags,
        )
        checker = CircuitSanityChecker(self.electrical_model)
        if checker.check_all(raise_on_error=False)["errors"]:
            return unsolvable
        try:
            # The same requirements as :meth:`_compile_topology` (the state
            # derivatives, the outputs and the dependent states): a combination
            # whose equations do not determine them cannot be committed, e.g. two
            # antiparallel diodes conducting, whose current split is open.
            tableau, solution, _, independent = self._solve_tableau(
                dependencies=checker.get_state_dependencies()
            )
        except (ValueError, RuntimeError) as exc:
            logging.debug(f"Mode combination has no circuit solution: {exc}")
            return unsolvable

        state_cols = self._ode_columns(tableau, "state")
        dependent_idx = np.flatnonzero(~independent)
        current_cols = [tableau.column(CURRENT, name, phase) for name, phase in entries]
        voltage_cols = [tableau.column(VOLTAGE, name, phase) for name, phase in entries]
        return _ModeFeasibility(
            True,
            independent,
            solution.implied,
            solution.G[[state_cols[index] for index in dependent_idx]],
            dependent_idx,
            solution.G[current_cols],
            solution.G[voltage_cols],
            solution.undetermined[current_cols],
            solution.undetermined[voltage_cols],
        )

    def _initialize_diode_modes(self, modes: Sequence[Any]) -> None:
        """Set the conduction modes of the diodes.

        Args:
            modes: Per diode (``components.diodes`` order) its modes: one boolean
                per phase, or one boolean for all phases.
        """
        diodes = self._diode_components()
        if len(modes) != len(diodes):
            raise ValueError(f"Conduction mode count {len(modes)} != diode count {len(diodes)}")
        for diode, diode_modes in zip(diodes, modes):
            diode.set_control_value(diode_modes)
            logging.debug(f"Set diode {diode.name}: conducting {diode.get_control_value().tolist()}")

    # ------------------------------------------------------------------
    # Circuit tableau: assembly and numeric solve
    # ------------------------------------------------------------------

    @staticmethod
    def _ode_entries(varlist: ODEVarList) -> List[Tuple[Any, int, int]]:
        """Scalar entries ``(item, phase, index)`` of an ODE VarList, sorted by their ODE index.

        ``index`` is the position of the entry in the ODE's state, input or output
        vector; ``phase`` its phase within the item.
        """
        entries = []
        for item, idx in zip(varlist.items, varlist.idx):
            indices = idx if isinstance(idx, list) else [idx]
            for phase, global_idx in enumerate(indices):
                entries.append((item, phase, int(global_idx)))
        entries.sort(key=lambda entry: entry[2])
        return entries

    def _ode_columns(self, tableau: CircuitTableau, role: str) -> List[int]:
        """Tableau columns of the ODE states, inputs or outputs, in ODE order.

        The gate inputs of the gate-driven switches have no tableau column (they
        select the topology): for ``"input"`` the columns are those of the circuit
        inputs, the entries ``_circuit_input_idx`` of ``u``.

        Args:
            tableau: The tableau to look the columns up in.
            role: ``"state"``, ``"input"`` or ``"output"``; the column of an item is
                the variable its ``<role>_quantity`` names.

        Raises:
            ValueError: If an item does not declare its ``<role>_quantity``.
        """
        varlist = {"state": self.states, "input": self.inputs, "output": self.outputs}[role]
        columns = []
        for item, phase, _ in self._ode_entries(varlist):
            if role == "input" and self._is_gate_input(item):
                continue
            quantity = getattr(item, f"{role}_quantity")
            if quantity not in QUANTITY_KIND:
                raise ValueError(
                    f"{type(item).__name__} '{item.name}' is used as {role} but does not declare "
                    f"its {role}_quantity ('v' or 'i')"
                )
            columns.append(tableau.column(QUANTITY_KIND[quantity], item.name, phase))
        return columns

    def _derivative_columns(self, tableau: CircuitTableau) -> List[int]:
        """Tableau columns of the state derivatives ``der(x)``, in ODE state order."""
        return [tableau.column(DERIVATIVE, item.name, phase) for item, phase, _ in self._ode_entries(self.states)]

    def assemble_tableau(
        self,
        model: Optional[ElectricalModel] = None,
        free_components: Sequence[str] = (),
        dependencies: Optional[StateDependencies] = None,
    ) -> CircuitTableau:
        """Assemble the tableau matrix ``T`` of the circuit in its current switch positions and diode modes.

        ``T z = 0`` over ``z = [v_n; v_m; i_m; der(x)]`` (columns in this order:
        node voltages of the non-ground junctions, component voltages, component
        currents, derivatives of the component states; each per phase, items in
        model order) with the rows::

            B_G i_m = 0                             KCL, per non-ground junction
            B_G^T v_n - v_m = 0                     KVL, per component
            a_v v_m + a_i i_m + a_der der(x) = 0    per component with an equation

        ``B_G`` is the incidence matrix without the ground rows (ground voltage
        is 0) and ``(a_v, a_i, a_der)`` are the component coefficients
        (``Component.coefficients()``). Sources have no equation row: their value
        is an input.

        Three topology fixes keep ``T`` regular. All are per phase, because a
        diode has a conduction mode per phase:

        - Islands (node sets without a current-carrying path to ground, e.g.
          behind an open switch or a blocking diode): the KCL row of one
          reference node per island (the smallest node id) is replaced by
          ``v_n = 0``. The island's KCL rows are linearly dependent because its
          boundary components carry no current, so this fixes the otherwise
          undetermined island potential.
        - Inductor cut sets (``dependencies.cut_sets``, from the sanity checker):
          the KCL of an island that only inductors leave holds inductor currents
          only, so it makes one of them dependent. The solve takes the dependent
          currents as unknowns (:meth:`_solve_tableau`), which that KCL then
          determines, and the derivative of the KCL, ``sum(c_L der(i_L)) = 0``, is
          an extra row: it determines the voltage split between the inductors
          (for an inductor without current path, ``der(i_L) = 0``).
        - Capacitor loops (``dependencies.cycles``): the KVL of a loop of
          capacitors (and short circuits) holds capacitor voltages only, so it
          makes one of them dependent. The solve takes the dependent voltages as
          unknowns, which the KVL rows determine, and the derivative of the loop's
          KVL, ``sum(c_C der(v_C)) = 0``, is an extra row: it determines the
          current split between the capacitors (for a short-circuited capacitor,
          ``der(v_C) = 0``).

        Args:
            model: Electrical model to assemble; defaults to this ODE's model.
            free_components: Names of components that get no equation row (their
                current or voltage is fixed externally), e.g. the diodes of the
                LCP shunt model.
            dependencies: Dependent states of the topology
                (``CircuitSanityChecker.get_state_dependencies``): one extra row
                per inductor cut set and per capacitor loop; ``None`` for none.

        Returns:
            The tableau with labelled columns and rows.
        """
        model = model if model is not None else self.electrical_model
        n_p = model.n_phases  # phases per junction and component: every block below has n_p entries per item
        identity = np.eye(n_p)  # expands a scalar incidence entry to a phase-by-phase block (np.kron)
        junctions = model.junctions.items
        components = model.components.items
        incidence = model.compute_incidence_matrix()  # B_G, shape (n_junctions, n_components)
        free = set(free_components)

        # Item indices (positions in ``junctions`` resp. ``components``):
        # junctions with a voltage variable (the ground voltage is 0, not a variable)
        non_ground = [idx for idx, junction in enumerate(junctions) if not junction.is_ground]
        # components with states, i.e. with a der(x) block: the model's state items,
        # the same list (and order) the ODE states and the dependency masks follow
        state_items = model.components.states_idx
        # components with an equation row: all except sources and free components
        eq_items = [
            idx for idx, component in enumerate(components)
            if not isinstance(component, Source) and component.name not in free
        ]

        # Columns
        variables: List[TableauVariable] = []
        for idx in non_ground:
            junction = junctions[idx]
            for phase, name in enumerate(junction.voltage_var_names()):
                variables.append(TableauVariable(NODE_VOLTAGE, str(junction.name), phase, name))
        for suffix, kind in QUANTITY_KIND.items():
            for component in components:
                for phase, name in enumerate(component.var_names(suffix)):
                    variables.append(TableauVariable(kind, component.name, phase, name))
        for idx in state_items:
            component = components[idx]
            for phase, name in enumerate(component.var_names(component.state_quantity)):
                variables.append(TableauVariable(DERIVATIVE, component.name, phase, f"der({name})"))

        # Column layout of z = [v_n; v_m; i_m; der(x)]:
        n_vn = len(non_ground) * n_p  # number of node-voltage columns v_n (one per non-ground junction and phase)
        n_c = len(components) * n_p  # number of component-voltage columns v_m, equal to that of the currents i_m
        off_vm = n_vn  # first column of v_m (v_n starts at column 0)
        off_im = off_vm + n_c  # first column of i_m
        off_dx = off_im + n_c  # first column of der(x), one per state component and phase
        n_vars = len(variables)  # number of columns: n_vn + 2 * n_c + number of der(x) columns

        # Rows: KCL (one per non-ground junction and phase, as many as v_n columns: n_vn),
        # KVL (one per component and phase, as many as v_m columns: n_c), component equations
        b_red = incidence[non_ground, :]  # reduced incidence matrix: B_G without the ground rows
        n_comp_eq = len(eq_items) * n_p  # number of component-equation rows (one per eq_items component and phase)
        n_rows = n_vn + n_c + n_comp_eq  # KCL rows + KVL rows + component-equation rows
        T = np.zeros((n_rows, n_vars), dtype=float)
        equations: List[TableauEquation] = []
        # KCL: B_G i_m = 0
        T[:n_vn, off_im:off_dx] = np.kron(b_red, identity)
        equations.extend(
            TableauEquation(KCL, str(junctions[idx].name), phase) for idx in non_ground for phase in range(n_p)
        )
        # KVL: B_G^T v_n - v_m = 0
        T[n_vn:n_vn + n_c, :n_vn] = np.kron(b_red.T, identity)
        T[n_vn:n_vn + n_c, off_vm:off_im] = -np.eye(n_c)
        equations.extend(TableauEquation(KVL, component.name, phase) for component in components for phase in range(n_p))
        # Components: a_v v_m + a_i i_m + a_der der(x) = 0
        # component index -> position of its block among the der(x) columns
        state_position = {idx: pos for pos, idx in enumerate(state_items)}
        row = n_vn + n_c  # first component row (after the KCL and KVL rows)
        for idx in eq_items:
            component = components[idx]
            a_v, a_i, a_der = component.coefficients()
            rows = slice(row, row + n_p)  # the component's equation rows, one per phase
            T[rows, off_vm + idx * n_p:off_vm + (idx + 1) * n_p] = a_v
            T[rows, off_im + idx * n_p:off_im + (idx + 1) * n_p] = a_i
            if idx in state_position:
                start = off_dx + state_position[idx] * n_p  # the component's first der(x) column
                T[rows, start:start + n_p] = a_der
            elif np.any(a_der):
                raise ValueError(f"Component '{component.name}' has no states but a nonzero a_der coefficient")
            equations.extend(TableauEquation(COMPONENT, component.name, phase) for phase in range(n_p))
            row += n_p

        tableau = CircuitTableau(T, variables, equations)

        # Islands: replace the KCL row of each island's reference node by v_n = 0 (per phase)
        for reference, phase in self._island_reference_nodes(model):
            kcl_row = equations.index(TableauEquation(KCL, str(reference), phase))
            T[kcl_row, :] = 0.0
            T[kcl_row, tableau.column(NODE_VOLTAGE, str(reference), phase)] = 1.0
            equations[kcl_row] = TableauEquation(REFERENCE, str(reference), phase)
            logging.debug(f"Tableau: island reference node {reference} (phase {phase}) set to 0 V")

        extra_rows = []
        if dependencies is not None:
            # Inductor cut sets: the derivative of each independent island's KCL
            for cut_set in dependencies.cut_sets:
                extra = np.zeros(n_vars, dtype=float)
                for name, coefficient in cut_set.coefficients.items():
                    extra[tableau.column(DERIVATIVE, name, cut_set.phase)] = coefficient
                extra_rows.append(extra)
                equations.append(TableauEquation(CUTSET, str(cut_set.nodes[0]), cut_set.phase))
            # Capacitor loops: the derivative of each loop's KVL
            for cycle in dependencies.cycles:
                extra = np.zeros(n_vars, dtype=float)
                for name, coefficient in cycle.coefficients.items():
                    extra[tableau.column(DERIVATIVE, name, cycle.phase)] = coefficient
                extra_rows.append(extra)
                equations.append(TableauEquation(CYCLE, cycle.dependent, cycle.phase))
        if extra_rows:
            tableau = CircuitTableau(np.vstack([T] + extra_rows), variables, equations)

        return tableau

    def _island_reference_nodes(self, model: ElectricalModel) -> List[Tuple[Any, int]]:
        """Reference node (smallest node id) and phase of every island of ``model`` in its current modes.

        Islands are found per phase (a diode has a mode per phase); phases whose
        components are in the same modes share the search.

        Returns:
            One ``(node, phase)`` pair per island and phase.
        """
        checker = CircuitSanityChecker(model)
        references: List[Tuple[Any, int]] = []
        for phase, phases in checker.phase_groups():
            islands = checker.detect_islands(phase)
            if islands:
                logging.debug(f"Detected {len(islands)} electrical island(s) in phases {phases}")
            references.extend((sorted(island["nodes"])[0], p) for island in islands for p in phases)
        return references

    def compute_state_space(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """State-space matrices of the circuit in its current switch positions and diode modes.

        Solves the tableau (:meth:`assemble_tableau`) for all variables except the
        states and inputs, ``z = G [x; u]``, and takes the rows of the state
        derivatives and outputs::

            der(x) = [A, B] [x; u]
            y      = [C, D] [x; u]

        The columns of ``B`` and ``D`` of the gate inputs are zero (they enter no
        circuit equation). The dependent states are derived from the current
        modes, so the result does not depend on earlier calls.
        The columns of the dependent states are zero: they follow from the
        independent states (``x_D = P x``, see ``_Topology.projection``), and
        their rows are the derivatives that follow from those of the independent
        ones. It does not change :attr:`state_space`, which :meth:`initialize` and
        :meth:`update` set.

        Returns:
            Tuple ``(A, B, C, D)`` of numpy arrays in ODE state, input and output
            order.

        Raises:
            ValueError: If the circuit equations do not determine the state
                derivatives and outputs.
            RuntimeError: If :meth:`initialize` has not built the variable lists.
        """
        tableau, solution, _, independent = self._solve_tableau()
        return self._state_space_of(tableau, solution, independent)

    def _state_space_of(
        self, tableau: CircuitTableau, solution: TableauSolution, independent: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``(A, B, C, D)`` from the solved tableau (rows of ``der(x)`` and ``y`` of ``z = G [x_I; u_c]``).

        Args:
            tableau: The solved tableau.
            solution: Its solution over the independent states ``x_I`` and the
                circuit inputs ``u_c`` (:meth:`_solve_tableau`).
            independent: Boolean mask of the independent state entries; the
                columns of ``A`` and ``C`` of the other (dependent) entries are zero,
                and so are the columns of ``B`` and ``D`` of the gate inputs.
        """
        n_independent = int(np.count_nonzero(independent))
        dx = solution.G[self._derivative_columns(tableau)]
        y = solution.G[self._ode_columns(tableau, "output")]
        A = np.zeros((independent.size, independent.size), dtype=float)
        A[:, independent] = dx[:, :n_independent]
        C = np.zeros((y.shape[0], independent.size), dtype=float)
        C[:, independent] = y[:, :n_independent]
        B = np.zeros((independent.size, self._n_inputs), dtype=float)
        B[:, self._circuit_input_idx] = dx[:, n_independent:]
        D = np.zeros((y.shape[0], self._n_inputs), dtype=float)
        D[:, self._circuit_input_idx] = y[:, n_independent:]
        return A, B, C, D

    def _solve_tableau(
        self,
        required: Optional[Sequence[Tuple[str, str, int]]] = None,
        dependencies: Optional[StateDependencies] = None,
    ) -> Tuple[CircuitTableau, TableauSolution, List[int], np.ndarray]:
        """Assemble and solve the tableau of the current topology for the independent states and inputs.

        The dependent states are unknowns, determined by the KCL of their cut
        sets and the KVL of their loops (:meth:`assemble_tableau`).

        Args:
            required: Variables ``(kind, owner, phase)`` that must be determined;
                ``None`` requires the state derivatives, the outputs and the
                dependent states.
            dependencies: Dependent states; ``None`` derives them from the
                current modes.

        Returns:
            Tuple of the tableau, its solution (``z = G [x_I; u_c]``, ``u_c`` the
            circuit inputs: the inputs without the gate inputs), the columns of
            ``[x_I; u_c]`` and the boolean mask of the independent state entries.

        Raises:
            RuntimeError: If :meth:`initialize` has not built the variable lists.
        """
        self._require_varlists()
        if dependencies is None:
            dependencies = self._current_dependencies()
        tableau = self.assemble_tableau(dependencies=dependencies)
        independent = ~np.asarray(dependencies.dependent, dtype=bool)
        state_cols = self._ode_columns(tableau, "state")
        known = [col for col, keep in zip(state_cols, independent) if keep] + self._ode_columns(tableau, "input")
        if required is None:
            dependent_cols = [col for col, keep in zip(state_cols, independent) if not keep]
            required_cols = self._derivative_columns(tableau) + self._ode_columns(tableau, "output") + dependent_cols
        else:
            required_cols = [tableau.column(*variable) for variable in required]
        solution = tableau.solve(known, required=required_cols)
        return tableau, solution, known, independent

    def _require_varlists(self) -> None:
        """Raise unless :meth:`initialize` has built the state, input and output lists.

        These lists (built from the model's VarLists) define the order of the
        states, inputs and outputs in every matrix; nothing else may define it.

        Raises:
            RuntimeError: If :meth:`initialize` has not run.
        """
        if not self._varlists_ready:
            raise RuntimeError(
                f"ElectricalODE of model '{self.electrical_model.name}' is not initialized: call initialize() first "
                "(it builds the state, input and output lists that define the order of the matrices)"
            )

    # ------------------------------------------------------------------
    # Symbolic views of the matrices (debugging and study only)
    # ------------------------------------------------------------------

    def _variable_symbols(self, tableau: CircuitTableau, model: Optional[ElectricalModel] = None) -> List[Any]:
        """Sympy object of every column of ``tableau``, in column order.

        The objects are the ones the junctions and components define
        (``voltage_var``, ``current_var``; time functions for states and source
        values), so the symbolic views share symbols with the rest of the model;
        ``der(x)`` is ``Derivative(state_var, t)``.

        Args:
            tableau: A tableau of ``model`` (:meth:`assemble_tableau`).
            model: Electrical model of the tableau; defaults to this ODE's model.
        """
        model = model if model is not None else self.electrical_model
        components = model.components.name_to_item_map
        junctions = model.junctions.name_to_item_map
        symbols = []
        for var in tableau.variables:
            if var.kind == NODE_VOLTAGE:
                symbols.append(junctions[var.owner].voltage_var[var.phase])
            elif var.kind == VOLTAGE:
                symbols.append(components[var.owner].voltage_var[var.phase])
            elif var.kind == CURRENT:
                symbols.append(components[var.owner].current_var[var.phase])
            else:
                symbols.append(sympy.Derivative(components[var.owner].state_var[var.phase], time_symbol))
        return symbols

    def symbolic_tableau_equations(self) -> List[Tuple[str, Any]]:
        """The tableau equations of the current topology as sympy expressions (for debugging).

        Returns:
            One ``(label, expr)`` per tableau row, standing for ``expr = 0``; the
            label names the equation (e.g. ``"KCL 1[0]"``, ``"KVL R1[0]"``).
        """
        tableau = self.assemble_tableau(dependencies=self._current_dependencies())
        expressions = tableau.symbolic_equations(self._variable_symbols(tableau))
        return [(equation.label, expr) for equation, expr in zip(tableau.equations, expressions)]

    def _symbolic_rows(self, columns_of: str) -> Tuple[List[Any], List[Any]]:
        """Solve the current topology and render selected rows of ``z = G [x; u]`` symbolically.

        Args:
            columns_of: ``"derivatives"`` (``der(x)``), ``"outputs"`` (``y``) or
                ``"solution"`` (every determined variable that is neither a state,
                an input nor a derivative).

        Returns:
            Tuple of the sympy objects of the selected variables and their
            expressions in the states and inputs.
        """
        tableau, solution, known, _ = self._solve_tableau()
        symbols = self._variable_symbols(tableau)
        if columns_of == "derivatives":
            columns = self._derivative_columns(tableau)
        elif columns_of == "outputs":
            columns = self._ode_columns(tableau, "output")
        else:
            known_set = set(known)
            columns = [
                col for col, var in enumerate(tableau.variables)
                if col not in known_set and var.kind != DERIVATIVE and not solution.undetermined[col]
            ]
        variables = [symbols[col] for col in columns]
        return variables, symbolic_rows(solution.G[columns], [symbols[col] for col in known])

    def symbolic_circuit_solution(self) -> Dict[Any, Any]:
        """Every solved circuit variable as a sympy expression in the states and inputs (for debugging).

        Returns:
            Dict mapping the node voltages, component voltages and component
            currents that are neither states nor inputs to their expressions in
            ``x`` and ``u``, rendered from the solved tableau of the current
            topology. Variables the circuit leaves undetermined (e.g. the current
            split between closed parallel switches) are left out.
        """
        variables, expressions = self._symbolic_rows("solution")
        return dict(zip(variables, expressions))

    def symbolic_derivatives(self) -> List[Any]:
        """``der(x) = A x + B u`` of the current topology as sympy equations (for debugging).

        Returns:
            One ``sympy.Eq(Derivative(x_k, t), rhs)`` per state, in ODE state order.
        """
        derivatives, expressions = self._symbolic_rows("derivatives")
        return [sympy.Eq(lhs, rhs) for lhs, rhs in zip(derivatives, expressions)]

    def symbolic_outputs(self) -> List[Any]:
        """``y = C x + D u`` of the current topology as sympy equations (for debugging).

        Returns:
            One ``sympy.Eq(y_k, rhs)`` per output, in ODE output order.
        """
        outputs, expressions = self._symbolic_rows("outputs")
        return [sympy.Eq(lhs, rhs) for lhs, rhs in zip(outputs, expressions)]

    def _add_shunt_resistors_to_diodes(self, R_shunt: float) -> ElectricalModel:
        """Copy of the model with a shunt resistor in parallel to every diode, for the diode LCP.

        The conduction modes of the diodes are not determined yet here: the LCP
        solves ``-v_D = M i_D + q`` for them. In the copy's tableau the diodes are
        therefore free components whose currents are the LCP unknowns, neither
        blocking nor conducting. Their control value is set to False only so that
        the copy's topology analysis (dependent states, islands) does not count
        them as short circuits; the shunt resistors carry the connectivity.

        Args:
            R_shunt: Resistance value of the shunt resistors in ohms

        Returns:
            ElectricalModel: New electrical model with shunt resistors added in parallel to diodes,
            with the same name, phases and reference frame as the original (so that its
            variables match the original model's).
        """
        # Create a new electrical model with the same graph structure
        import copy
        model = self.electrical_model
        shunt_model = ElectricalModel(
            name=f"{model.name}",  # use the same name to match variable names of original model
            graph=copy.deepcopy(model.graph),
            n_phases=model.n_phases,
            ref_frame=model.ref_frame,
            w_n=model.w_n,
            phase_names=list(model.phase_names),
        )

        # Collect all edges with diodes first to avoid "dictionary changed size during iteration"
        diode_edges = []
        for source_node, target_node, edge_data in shunt_model.graph.edges(data=True):
            component = edge_data.get('component')
            if isinstance(component, Diode):
                diode_edges.append((source_node, target_node, component))

        # Now add shunt resistors for each diode
        for source_node, target_node, component in diode_edges:
            resistor_id = f"{component.name}_shunt"
            shunt_resistor = Resistor(name=resistor_id, resistance=R_shunt)
            shunt_model.add_component(shunt_resistor, p=source_node, n=target_node)
            logging.debug(f"Added shunt resistor {resistor_id} with R={R_shunt}Ω across diode {component.name}")

        shunt_model.initialize()
        for diode in shunt_model.components.diodes:
            diode.set_control_value(False)
        return shunt_model

    def compute_diode_lcp_matrices(self, state_values: np.ndarray, input_values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute Linear Complementarity Problem matrices for the diode mode decision.

        Formulates the diode problem as: -v_D = M*i_D + q
        where -v_D is the vector of negative diode voltages, i_D is the vector of diode currents,
        M is the diode impedance matrix, and q is the offset vector. There is one
        entry per diode and phase (diode-major, :meth:`_diode_entry_names`): every
        phase of a diode has its own conduction mode.

        LCP constraints: -v_D ≥ 0, i_D ≥ 0, (-v_D)·i_D = 0
        - Blocking: -v_D > 0 (i.e., v_D < 0, reverse bias), i_D = 0
        - Conducting: -v_D = 0 (i.e., v_D = 0, forward bias), i_D > 0

        ``M`` and ``q = Q [x; u]`` come from the tableau of the shunt model (each
        diode with a parallel resistor, :meth:`_add_shunt_resistors_to_diodes`)
        in the current switch topology, solved with the diode currents, states
        and inputs as known variables (:meth:`_compile_diode_lcp`). They are
        computed once per switch topology and cached in ``lcp_switchmap``.

        Args:
            state_values: Current values of state variables (inductor currents, capacitor voltages)
            input_values: Current values of input variables (source values)

        Returns:
            Tuple[np.ndarray, np.ndarray]: (M matrix, q vector) for LCP formulation
            -v_D = M*i_D + q, evaluated numerically at the given state/input values.

        Raises:
            RuntimeError: If :meth:`initialize` has not built the variable lists.
        """
        if not self._diode_components():
            # No diodes in circuit, return empty matrices
            return np.zeros((0, 0)), np.zeros(0)

        switch_mask = self._switch_mask()
        lcp = self._lcp_matrices(switch_mask)
        memo_key = (switch_mask, self._values_key(state_values), self._values_key(input_values))
        if self._lcp_memo is not None and self._lcp_memo[0] == memo_key:
            return self._lcp_memo[1].copy(), self._lcp_memo[2].copy()
        args = self._lcp_arg_values(lcp.n_states, lcp.n_inputs, state_values, input_values)
        q_numeric = lcp.Q @ args
        self._lcp_memo = (memo_key, lcp.M, q_numeric)
        return lcp.M.copy(), q_numeric.copy()

    def _lcp_matrices(self, switch_mask: Optional[int] = None) -> _DiodeLCP:
        """Cached diode LCP of a switch topology (:meth:`_compile_diode_lcp`).

        Args:
            switch_mask: Packed switch positions; defaults to the current ones.
        """
        if switch_mask is None:
            switch_mask = self._switch_mask()
        cached = self.lcp_switchmap.get(switch_mask)
        if cached is None:
            cached = self._compile_diode_lcp()
            self.lcp_switchmap[switch_mask] = cached
        return cached

    def _compile_diode_lcp(self) -> _DiodeLCP:
        """Diode LCP of the current switch topology from the shunt-model tableau.

        Assembles the tableau of the shunt model with the diodes as free
        components (no equation row: their currents are the LCP variables) and
        solves it with the diode currents of every phase, the states and the
        inputs as known variables. The diode voltages then read
        ``v_D = H_i i_D + H_xu [x; u]``, so that ``M = -H_i`` and ``Q = -H_xu``; the
        rows of the state derivatives give ``E`` and ``F`` (:class:`_DiodeLCP`). The
        state and input columns are those of this ODE's variable lists, built by
        :meth:`initialize` from the model; the columns of the gate inputs are zero.

        Returns:
            The :class:`_DiodeLCP` of the current switch positions.

        Raises:
            RuntimeError: If :meth:`initialize` has not built the variable lists.
        """
        self._require_varlists()
        diodes = self._diode_components()
        diode_names = [diode.name for diode in diodes]
        if self.shunt_model is None:
            logging.debug("LCP: Building shunt model (first call)")
            self.shunt_model = self._add_shunt_resistors_to_diodes(R_shunt=1e5)
        # The shunt model holds copies of the switches: give them the current positions.
        switch_positions = {switch.name: switch.get_control_value() for switch in self._switch_components()}
        for switch in self.shunt_model.components.switches:
            switch.set_control_value(switch_positions[switch.name])

        dependencies = CircuitSanityChecker(self.shunt_model).get_state_dependencies()
        tableau = self.assemble_tableau(self.shunt_model, free_components=diode_names, dependencies=dependencies)

        n_phases = self.shunt_model.n_phases
        current_cols = [tableau.column(CURRENT, name, phase) for name in diode_names for phase in range(n_phases)]
        voltage_cols = [tableau.column(VOLTAGE, name, phase) for name in diode_names for phase in range(n_phases)]
        # The dependency mask follows the shunt model's VarList: map it to this
        # ODE's states by name.
        shunt_items = self.shunt_model.components.state_items
        dependent_entries = {
            (shunt_items[entry // n_phases].name, entry % n_phases)
            for entry, flag in enumerate(dependencies.dependent)
            if flag
        }
        independent = np.array(
            [(item.name, phase) not in dependent_entries for item, phase, _ in self._ode_entries(self.states)],
            dtype=bool,
        )
        state_cols = [col for col, keep in zip(self._ode_columns(tableau, "state"), independent) if keep]
        input_cols = self._ode_columns(tableau, "input")
        derivative_cols = self._derivative_columns(tableau)
        solution = tableau.solve(current_cols + state_cols + input_cols, required=voltage_cols)

        # Columns of [z; x_I; u_c] in the solution; the full maps take [x; u] with
        # zero columns for the states that are dependent in the shunt model and for
        # the gate inputs.
        n_entries, n_states, n_inputs = len(current_cols), independent.size, self._n_inputs
        full_columns = np.concatenate([np.flatnonzero(independent), n_states + self._circuit_input_idx])
        H = solution.G[voltage_cols]
        M = -H[:, :n_entries]
        Q = np.zeros((n_entries, n_states + n_inputs), dtype=float)
        Q[:, full_columns] = -H[:, n_entries:]
        dx_known = ~solution.undetermined[derivative_cols]
        D = solution.G[derivative_cols] * dx_known[:, None]
        F = np.zeros((n_states, n_states + n_inputs), dtype=float)
        F[:, full_columns] = D[:, n_entries:]
        logging.debug(f"LCP: M =\n{M}\nLCP: Q =\n{Q}")
        return _DiodeLCP(M, Q, np.abs(Q), D[:, :n_entries], F, dx_known, n_states, n_inputs
        )

    @staticmethod
    def _lcp_arg_values(
        n_states: int,
        n_inputs: int,
        state_values: Optional[np.ndarray],
        input_values: Optional[np.ndarray],
    ) -> np.ndarray:
        """Vector ``[x; u]`` the LCP vector ``q = Q [x; u]`` is computed from.

        Missing trailing values are padded with zeros (initialization may pass partial
        vectors); extra values are ignored.
        """
        args = np.zeros(n_states + n_inputs, dtype=float)
        if state_values is not None:
            values = np.asarray(state_values, dtype=float).reshape(-1)[:n_states]
            args[:values.size] = values
        if input_values is not None:
            values = np.asarray(input_values, dtype=float).reshape(-1)[:n_inputs]
            args[n_states:n_states + values.size] = values
        return args

    def _q_rounding_scale(self, state_values: np.ndarray, input_values: np.ndarray) -> Tuple[np.ndarray, int]:
        """Magnitude of the terms each entry of ``q`` is computed from, at ``(x, u)``.

        ``q = Q [x; u]`` is evaluated from the states and inputs, so its rounding error
        is relative to ``|Q| |(x, u)|``, not to ``|q|``: near a commutation ``q`` is a
        small difference of large terms. Requires the LCP matrices of the current
        switch topology (:meth:`compute_diode_lcp_matrices`).

        The states and inputs themselves count as exact: the rounding with which a
        source computed its value is relative to the source's own terms (its
        amplitude and argument), which are not known here. A source that is zero by
        construction but evaluates to a rounding-level value is therefore a real bias
        for the mode decision. ``cos(-pi/2)`` and ``cos(pi/2)`` are both ``+6e-17``,
        so at t = 0 a diode driven by ``sin`` is turned on in the first update, and
        one driven by ``-sin`` is turned on there and off again by an event located
        at t = 0, without effect on the states.

        Returns:
            Tuple of the magnitudes (V, one per diode entry) and the number of terms
            (states, inputs and a constant part, which is zero for a linear
            circuit but kept in the count).
        """
        lcp = self.lcp_switchmap[self._switch_mask()]
        arg_values = self._lcp_arg_values(lcp.n_states, lcp.n_inputs, state_values, input_values)
        scale = lcp.Q_abs @ np.abs(arg_values)
        return scale, arg_values.size + 1

    def detect_diode_states(self, state_values: np.ndarray, input_values: np.ndarray) -> List[np.ndarray]:
        """Decide the conduction modes of all diodes with the diode LCP (:meth:`_detect_diode_states_lcp`).

        Args:
            state_values: Current values of state variables
            input_values: Current values of input variables

        Returns:
            Per diode (``components.diodes`` order) its conduction modes: a boolean
            vector with one entry per phase (True = conducting).

        Raises:
            ValueError: If no consistent diode modes exist at ``(x, u)``; the
                message names the diodes.
        """
        diodes = self._diode_components()
        logging.debug(f"Detect diode modes: {len(diodes)} diodes")
        if not diodes:
            return []
        for diode in diodes:
            logging.debug(f"  Diode {diode.name}: currently conducting {diode.get_control_value().tolist()}")

        modes = self._detect_diode_states_lcp(state_values, input_values)
        logging.debug(f"LCP result: {modes.tolist()}")

        # For debugging (leave me here): run iterative method
        # iterative_result = self._detect_diode_states_iterative(state_values, input_values)
        # logging.info(f"Iterative result: {iterative_result}")

        return [diode_modes.copy() for diode_modes in modes.reshape(len(diodes), -1)]

    def _detect_diode_states_lcp(self, state_values: np.ndarray, input_values: np.ndarray) -> np.ndarray:
        """Decide the diode modes with the Linear Complementarity Problem, one entry per diode and phase.

        Solves the LCP: -v_D = M*i_D + q with complementarity constraints:
        - -v_D >= 0, i_D >= 0, (-v_D) * i_D = 0
        - If -v_D > 0: diode is reverse-biased (blocking), i_D = 0
        - If i_D > 0: diode is forward-biased (conducting), -v_D = 0

        The original model decides, the LCP proposes. The committed modes are
        tested against the original model first (:meth:`_mode_feasible`) and kept
        when they still fit it, so that neither a rounding-level residue on a
        frozen state nor the shunt model's own view can move them: the shunt model
        reads a cut-off inductor's residue as a forward current of
        ``R_shunt i_L``, while the original model holds that state at the value its
        cut set gives. Only when the committed modes no longer fit is the LCP
        solved: an entry conducts when its current in the solution is positive
        beyond rounding, and entries whose current and reverse voltage are both
        within rounding of zero (ties) are decided against the original model too
        (:meth:`_resolve_mode_ties`).

        Args:
            state_values: Current values of state variables
            input_values: Current values of input variables

        Returns:
            Boolean conduction mode per diode entry.

        Raises:
            ValueError: If the LCP has no solution (no consistent diode modes), e.g.
                a diode forward-biased by a voltage source directly across it; the
                message names the diode entries (:meth:`_infeasible_diodes`).
        """
        current = self._diode_modes()
        if self._mode_feasible(current, state_values, input_values):
            logging.debug("The committed diode modes still fit the original model; keeping them")
            return current

        projected_values = self._projected_state(state_values)
        M_np, q_np = self.compute_diode_lcp_matrices(projected_values, input_values)
        M_np = np.asarray(M_np, dtype=float)
        q_np = np.asarray(q_np, dtype=float).flatten()

        try:
            w, z, info = LCP(M_np, q_np, z_init=current).solve()
        except RuntimeError as exc:
            raise ValueError(
                f"No consistent diode modes: {self._infeasible_diodes(M_np, q_np, projected_values, input_values)} "
                f"(diode LCP solver: {exc})"
            ) from exc

        # Interpret solution: z represents diode currents. The solver returns values
        # within its rounding allowance as exact zeros, so a positive z is a current;
        # ties within rounding are decided against the original model.
        conducting = self._resolve_mode_ties(
            state_values, projected_values, input_values, M_np, q_np, z > 0.0, current
        )

        logging.debug(f"LCP solver converged in {info['pivots']} pivots")
        for name, is_conducting, z_val, w_val in zip(self._diode_entry_names(), conducting, z, w):
            logging.debug(
                f"  {name}: {'CONDUCTING' if is_conducting else 'BLOCKING'} (i_D={z_val:.6e}, -v_D={w_val:.6e})"
            )
        return conducting

    def _infeasible_diodes(
        self, M: np.ndarray, q: np.ndarray, state_values: np.ndarray, input_values: np.ndarray
    ) -> str:
        """Describe the diode entries that make the diode LCP solver fail (best effort).

        A diode entry that is forward-biased with all diodes blocking (``q_i < 0``)
        but whose voltage does not depend on its own current (``M_ii`` within
        rounding of zero, e.g. a voltage source directly across it) can neither
        block nor conduct. Without such an entry the solver may also have failed on
        a solvable LCP; the forward-biased entries are named then.

        Returns:
            A sentence naming the diode entries.
        """
        names = self._diode_entry_names()
        q_scale, n_terms = self._q_rounding_scale(state_values, input_values)
        forward = q < -rounding_bound(q_scale, n_terms)
        diagonal = np.abs(np.diag(M))
        stuck = forward & (diagonal <= rounding_bound(np.abs(M).max(initial=0.0), M.shape[0]))
        if stuck.any():
            return f"diode(s) {[name for name, flag in zip(names, stuck) if flag]} can neither conduct nor block at this operating point"
        return f"no mode found for the diodes forward-biased with all diodes blocking: {[name for name, flag in zip(names, forward) if flag]}"

    def _detect_diode_states_iterative(self, state_values: np.ndarray, input_values: np.ndarray) -> List[bool]:
        """Decide the diode modes by exhaustive search through all mode combinations (debugging aid).

        For every combination of diode entry modes (diode and phase) the tableau
        is solved at the given states and inputs, with the dependent states of
        that combination, and the solution is checked for consistency: the states
        and inputs must satisfy the equations the combination implies for them (a
        dependent state must follow from the independent ones, e.g. ``i_L = 0``
        for an inductor that blocking diodes cut off, ``v_C = 0`` for a capacitor
        that conducting diodes short-circuit), conducting entries need ``i_D >= 0`` and
        blocking ones ``v_D <= 0``. The feasibility of all combinations is logged
        and the diode modes are restored afterwards.

        Args:
            state_values: Current values of state variables
            input_values: Current values of input variables

        Returns:
            First feasible combination (True = conducting, one entry per diode
            entry), or all blocking if none is feasible.
        """
        diodes = self._diode_components()
        if not diodes:
            return []
        n_phases = self.electrical_model.n_phases
        n_entries = len(diodes) * n_phases
        n_states = len(self._ode_entries(self.states))
        n_inputs = len(self._ode_entries(self.inputs))
        if state_values is None or len(state_values) != n_states:
            logging.error(f"Invalid state_values: expected {n_states} values")
            return [False] * n_entries
        if input_values is None or len(input_values) != n_inputs:
            logging.error(f"Invalid input_values: expected {n_inputs} values")
            return [False] * n_entries
        state_values = np.asarray(state_values, dtype=float)
        input_values = np.asarray(input_values, dtype=float)

        original_modes = self._diode_modes()
        entries = [(diode.name, phase) for diode in diodes for phase in range(n_phases)]
        names = self._diode_entry_names()
        diode_variables = [(kind, name, phase) for name, phase in entries for kind in (CURRENT, VOLTAGE)]
        results = {}
        try:
            for combination in itertools.product([True, False], repeat=n_entries):
                self._set_diode_modes(np.array(combination, dtype=bool))
                try:
                    tableau, solution, _, independent = self._solve_tableau(required=diode_variables)
                except ValueError as exc:
                    results[combination] = f"unsolvable ({exc})"
                    continue
                known_values = np.concatenate([state_values[independent], input_values])
                implied = solution.implied
                residual = np.abs(implied @ known_values)
                inconsistent = np.any(residual > rounding_bound(np.abs(implied) @ np.abs(known_values), known_values.size))
                state_cols = self._ode_columns(tableau, "state")
                dependent_rows = solution.G[[state_cols[i] for i in np.flatnonzero(~independent)]]
                if dependent_rows.size:
                    actual = state_values[~independent]
                    scale = np.abs(dependent_rows) @ np.abs(known_values) + np.abs(actual)
                    deviation = np.abs(dependent_rows @ known_values - actual)
                    inconsistent = inconsistent or np.any(deviation > rounding_bound(scale, known_values.size + 1))
                if inconsistent:
                    results[combination] = "inconsistent with the states and inputs"
                    continue
                z = solution.G @ known_values
                reasons = []
                for (name, phase), label, is_conducting in zip(entries, names, combination):
                    i_diode = z[tableau.column(CURRENT, name, phase)]
                    v_diode = z[tableau.column(VOLTAGE, name, phase)]
                    if is_conducting and i_diode < 0.0:
                        reasons.append(f"{label}: conducting with negative current {i_diode:.6e}")
                    if not is_conducting and v_diode > 0.0:
                        reasons.append(f"{label}: blocking with positive voltage {v_diode:.6e}")
                results[combination] = "; ".join(reasons) if reasons else "feasible"
        finally:
            self._set_diode_modes(original_modes)

        logging.info(f"EXHAUSTIVE SEARCH RESULTS: {len(results)} combinations")
        for combination, result in results.items():
            logging.info(f"{combination} -> {result}")
        feasible = [combination for combination, result in results.items() if result == "feasible"]
        if feasible:
            return list(feasible[0])
        logging.warning("No feasible combination found! Returning all blocking as fallback.")
        return [False] * n_entries

    def update_diode_states(
        self, state_values: np.ndarray, input_values: np.ndarray
    ) -> Tuple[List[np.ndarray], bool]:
        """Update the conduction modes of all diodes from the LCP at ``(x, u)``.

        Args:
            state_values: Current values of state variables
            input_values: Current values of input variables

        Returns:
            Tuple of the new modes (per diode, ``components.diodes`` order, one
            boolean per phase) and whether any diode entry changed mode.
            ``([], False)`` without diodes.

        Raises:
            ValueError: If no consistent diode modes exist (see
                :meth:`detect_diode_states`).
        """
        diodes = self._diode_components()
        if not diodes:
            return [], False

        new_modes = self.detect_diode_states(state_values, input_values)
        changed = False
        for diode, modes in zip(diodes, new_modes):
            if not np.array_equal(diode.get_control_value(), modes):
                diode.set_control_value(modes)
                changed = True
                logging.debug(f"Diode {diode.name}: conducting {modes.tolist()}")
        return new_modes, changed
