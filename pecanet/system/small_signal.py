from collections import Counter
from typing import Dict, List, Optional

import control
import numpy as np

from pecanet.control.model import ControlModel
from pecanet.system.ode import SystemODE
from pecanet.control.ode import ControlODE
from pecanet.electrical.ode import ElectricalODE
from pecanet.electrical.model import ElectricalModel
from pecanet.base.operating_point import OperatingPoint
from pecanet.system.model import System


class SmallSignalModel:
    def __init__(
        self,
        control_model: ControlModel,
        electrical_model: Optional[ElectricalModel] = None,
    ):
        """Initialize the small-signal model with control/electrical models.

        Args:
            control_model: ControlModel used for linearization.
            electrical_model: Optional ElectricalModel associated with the control model. When
                provided, linearization uses a SystemODE of control + electrical models.
        """
        self.control_model = control_model
        self.electrical_model = electrical_model
        self.ode: Optional[object] = None
        self.io_system: Optional[control.InputOutputSystem] = None
        self.operating_point: Optional[OperatingPoint] = None
        self.initialized = False

    @staticmethod
    def _coerce_names(values, fallback: List[str]) -> List[str]:
        """Coerce a value or iterable into a list of string names."""
        if values is None:
            return list(fallback)
        ids = getattr(values, "ids", None)
        if ids is not None:
            return [str(name) for name in ids]
        if isinstance(values, (list, tuple, np.ndarray)):
            return [str(name) for name in values]
        return [str(values)]

    @staticmethod
    def _default_names(count: Optional[int], prefix: str) -> List[str]:
        """Generate default names for a given count and prefix."""
        if not count:
            return []
        if count == 1:
            return [prefix]
        return [f"{prefix}{idx}" for idx in range(1, int(count) + 1)]

    @classmethod
    def _ensure_length(
        cls,
        names: List[str],
        labels: Optional[List[str]],
        expected_len: Optional[int],
        prefix: str,
    ) -> List[str]:
        """Ensure names match an expected length, else fall back to labels/defaults."""
        if expected_len is None:
            return list(names)
        expected = int(expected_len)
        if len(names) == expected:
            return list(names)
        label_list = [str(label) for label in (labels or [])]
        if label_list and len(label_list) == expected:
            return label_list
        return cls._default_names(expected, prefix)

    @staticmethod
    def _vector_from_labels(labels, values_map, kind) -> np.ndarray:
        """Build a vector by mapping values to the provided label ordering."""
        label_list = [str(label) for label in labels]
        counts = Counter(label_list)
        offsets = {name: 0 for name in counts}
        vec = np.zeros(len(label_list), dtype=float)
        for idx, name in enumerate(label_list):
            if name not in values_map:
                raise ValueError(f"Operating point missing {kind} '{name}'")
            value = values_map[name]
            if value is None:
                raise ValueError(f"Operating point missing {kind} value for '{name}'")
            flat = np.asarray(value, dtype=float).reshape(-1)
            if flat.size == 1:
                vec[idx] = float(flat[0])
                offsets[name] += 1
                continue
            expected = counts[name]
            if flat.size != expected:
                raise ValueError(
                    f"Operating point {kind} '{name}' expects {expected} values, got {flat.size}"
                )
            pos = offsets[name]
            if pos >= flat.size:
                raise ValueError(
                    f"Operating point {kind} '{name}' has too few values"
                )
            vec[idx] = float(flat[pos])
            offsets[name] += 1
        return vec

    @staticmethod
    def _copy_io_system_labels(
        source: control.InputOutputSystem,
        target: control.InputOutputSystem,
    ) -> None:
        """Copy input, output, and state labels between compatible IO systems."""
        label_specs = (
            ("input_labels", "ninputs", target.set_inputs),
            ("output_labels", "noutputs", target.set_outputs),
            ("state_labels", "nstates", target.set_states),
        )
        for label_attr, count_attr, setter in label_specs:
            labels = [str(label) for label in (getattr(source, label_attr, []) or [])]
            expected = getattr(target, count_attr, None)
            if expected is not None and labels and len(labels) == int(expected):
                setter(labels)

    def initialize(self) -> None:
        """Initialize the ODE wrapper and operating point metadata.

        For coupled control/electrical models, the system name is generated with a
        single underscore separator to satisfy model naming rules.
        """
        if self.electrical_model is None:
            self.control_model.initialize()
            self.ode = ControlODE(self.control_model)
        elif self.control_model is None:
            self.electrical_model.initialize()
            self.ode = ElectricalODE(self.electrical_model)
        else:
            system_name = f"{self.control_model.name}_{self.electrical_model.name}"
            system = System(
                name=system_name,
                control_model=self.control_model,
                electrical_model=self.electrical_model,
            )
            self.ode = SystemODE(system)
            self.ode.initialize()

        fallback_inputs = []
        fallback_states = []
        if self.control_model is not None:
            fallback_inputs = [str(block.name) for block in self.control_model.blocks.system_inputs]
            fallback_states = [str(block.name) for block in self.control_model.blocks.state_items]
        if self.electrical_model is not None:
            elec_state_vars = getattr(self.electrical_model.components, "state_vars", []) or []
            fallback_states.extend([str(var) for var in elec_state_vars])

        sys = self._get_io_system()
        self.io_system = sys
        sys_input_labels = list(getattr(sys, "input_labels", []) or [])
        sys_state_labels = list(getattr(sys, "state_labels", []) or [])

        if sys_input_labels:
            input_names = [str(label) for label in sys_input_labels]
        else:
            input_names = self._coerce_names(getattr(self.control_model, "inports", None), fallback_inputs)

        state_names = self._coerce_names(getattr(self.control_model, "states", None), fallback_states)

        input_names = self._ensure_length(
            input_names,
            sys_input_labels,
            getattr(sys, "ninputs", None),
            "u",
        )
        state_expected = getattr(sys, "nstates", None)
        if state_expected is not None:
            expected = int(state_expected)
            if len(state_names) != expected:
                if sys_state_labels and len(sys_state_labels) == expected:
                    state_names = [str(label) for label in sys_state_labels]
                else:
                    state_names = self._default_names(expected, "x")

        if self.operating_point is None: # do not overwrite if already set by find_steady_state
            self.operating_point = OperatingPoint(
                input_names=input_names,
                state_names=state_names,
            )
        self.initialized = True

    def _get_io_system(self) -> control.InputOutputSystem:
        """Return the InputOutputSystem used for linearization (lazy initialize)."""
        if self.ode is None:
            raise ValueError("SmallSignalModel is not initialized")
        if isinstance(self.ode, SystemODE):
            if self.ode.io_system is None:
                return self.ode.interconnect()
            return self.ode.io_system
        if isinstance(self.ode, ControlODE):
            return self.ode.overall_io_system
        raise TypeError("SmallSignalModel requires a ControlODE or SystemODE backend")

    def set_op(self, inputs: Dict[str, float], states: Dict[str, float]) -> None:
        """Set the operating point inputs and states."""
        if not self.initialized:
            self.initialize()
        if self.operating_point is None:
            raise ValueError("Operating point is not initialized")
        self.operating_point.set_inputs(inputs)
        self.operating_point.set_states(states)

    def get_op(self):
        if not self.initialized:
            self.initialize()
        if self.operating_point is None:
            raise ValueError("Operating point is not initialized")
        return self.operating_point

    def find_steady_state(
        self,
        inputs: Dict[str, float],
        state_names: Optional[List[str]] = None,
    ) -> OperatingPoint:
        """Find the steady-state operating point for constant input values.

        Args:
            inputs: Mapping from input names to steady-state values. Inputs are
                treated as fixed at the operating point.
            state_names: Optional list of state names whose derivatives should be
                constrained to zero. If provided, any remaining states are held at
                their initial values. If None, all state derivatives are constrained.

        Returns:
            OperatingPoint containing the steady-state inputs and states.
        """
        if not self.initialized:
            self.initialize()
        if self.operating_point is None:
            raise ValueError("Operating point is not initialized")

        sys = self._get_io_system()

        inputs_map = {str(name): value for name, value in inputs.items()}
        sys_input_labels = list(getattr(sys, "input_labels", []) or [])
        sys_state_labels = list(getattr(sys, "state_labels", []) or [])
        input_order = sys_input_labels or list(self.operating_point.input_names)

        if not input_order:
            if inputs_map:
                raise ValueError("System has no inputs; input values were provided")
            u0 = np.zeros(0, dtype=float)
        else:
            u0 = self._vector_from_labels(input_order, inputs_map, "input")

        ninputs = getattr(sys, "ninputs", None)
        if ninputs is not None and u0.size != int(ninputs):
            raise ValueError(f"Operating point input length {u0.size} != system ninputs {ninputs}")

        x0 = None
        if self.operating_point.state_values and all(
            value is not None for value in self.operating_point.state_values
        ):
            x0 = np.asarray(self.operating_point.state_values, dtype=float).reshape(-1)

        nstates = getattr(sys, "nstates", None)
        if x0 is None:
            if nstates is None:
                if sys_state_labels:
                    nstates = len(sys_state_labels)
                else:
                    nstates = len(self.operating_point.state_names)
            x0 = np.zeros(int(nstates or 0), dtype=float)
        elif nstates is not None and x0.size != int(nstates):
            x0 = np.zeros(int(nstates), dtype=float)

        deriv_indices = None
        input_indices = None
        state_indices = None
        if state_names is not None:
            requested_states = self._coerce_names(state_names, [])
            if x0.size == 0:
                if requested_states:
                    raise ValueError("State names were provided but system has no states")
                deriv_indices = []
            else:
                state_order = self._ensure_length(
                    [str(label) for label in sys_state_labels],
                    self.operating_point.state_names,
                    int(x0.size),
                    "x",
                )
                state_order = [str(name) for name in state_order]
                missing = [name for name in requested_states if name not in state_order]
                if missing:
                    missing_list = ", ".join(missing)
                    raise ValueError(
                        "Unknown state names for steady-state search: "
                        f"{missing_list}"
                    )
                requested_set = set(requested_states)
                deriv_indices = [
                    idx for idx, label in enumerate(state_order) if label in requested_set
                ]
            input_count = int(ninputs) if ninputs is not None else int(u0.size)
            input_indices = list(range(input_count)) if input_count else []
            state_count = int(nstates) if nstates is not None else int(x0.size)
            if state_count:
                if deriv_indices:
                    deriv_set = set(deriv_indices)
                    state_indices = [
                        idx for idx in range(state_count) if idx not in deriv_set
                    ]
                else:
                    state_indices = list(range(state_count))
            else:
                state_indices = []

        find_op = getattr(sys, "find_operating_point", None)
        if callable(find_op) and deriv_indices is None:
            op = find_op(x0, u0)
        else:
            op = control.find_operating_point(
                sys,
                x0,
                u0,
                deriv_indices=deriv_indices,
                input_indices=input_indices,
                state_indices=state_indices,
            )

        if hasattr(op, "states"):
            x_ss = op.states
            u_ss = op.inputs
        else:
            x_ss = op[0]
            if isinstance(op, (list, tuple)) and len(op) > 1 and op[1] is not None:
                u_ss = op[1]
            else:
                u_ss = u0

        if x_ss is None:
            x_ss = x0
        if u_ss is None:
            u_ss = u0

        x_ss = np.asarray(x_ss, dtype=float).ravel()
        u_ss = np.asarray(u_ss, dtype=float).ravel()

        input_count = int(ninputs) if ninputs is not None else int(u_ss.size)
        state_count = int(nstates) if nstates is not None else int(x_ss.size)

        input_names = self._ensure_length(
            sys_input_labels,
            self.operating_point.input_names,
            input_count,
            "u",
        )
        resolved_state_names = self._ensure_length(
            sys_state_labels,
            self.operating_point.state_names,
            state_count,
            "x",
        )

        op_point = OperatingPoint(
            input_names=list(input_names),
            state_names=list(resolved_state_names),
        )
        op_point.input_values = [float(val) for val in u_ss]
        op_point.state_values = [float(val) for val in x_ss]
        self.operating_point = op_point
        return op_point

    def linearize(self, operating_point: Optional[OperatingPoint] = None) -> control.StateSpace:
        """Linearize the model around the provided operating point.

        Args:
            operating_point: OperatingPoint to linearize around. If None or falsy,
                defaults to this instance's operating_point.

        Returns:
            A control.StateSpace linearized about the operating point.

        Raises:
            TypeError: If the underlying model cannot be wrapped by ControlODE or SystemODE.
            ValueError: If operating point values are missing or dimension mismatches occur.
        """
        self.initialize()
        if not operating_point:
            if self.operating_point is None:
                raise ValueError("Operating point is not initialized")
            operating_point = self.operating_point

        sys = self._get_io_system()

        def vector_from_order(values, names, kind):
            vec = []
            for name, value in zip(names, values):
                if value is None:
                    raise ValueError(f"Operating point missing {kind} value for '{name}'")
                flat = np.asarray(value, dtype=float).reshape(-1)
                vec.extend(flat.tolist())
            return np.asarray(vec, dtype=float)

        ninputs = getattr(sys, "ninputs", None)
        if ninputs is None or ninputs == 0:
            u0 = np.zeros(0, dtype=float)
        else:
            input_labels = list(getattr(sys, "input_labels", []) or [])
            inputs_map = operating_point.get_inputs()
            if input_labels:
                u0 = self._vector_from_labels(input_labels, inputs_map, "input")
            else:
                u0 = vector_from_order(
                    operating_point.input_values,
                    operating_point.input_names,
                    "input",
                )

        if ninputs is not None and u0.size != int(ninputs):
            raise ValueError(f"Operating point input length {u0.size} != system ninputs {ninputs}")

        nstates = getattr(sys, "nstates", None)
        if nstates is None or nstates == 0:
            x0 = np.zeros(0, dtype=float)
        else:
            state_labels = list(getattr(sys, "state_labels", []) or [])
            states_map = operating_point.get_states()
            if state_labels and all(label in states_map for label in state_labels):
                x0 = self._vector_from_labels(state_labels, states_map, "state")
            else:
                x0 = vector_from_order(
                    operating_point.state_values,
                    operating_point.state_names,
                    "state",
                )

        if nstates is not None and x0.size != int(nstates):
            raise ValueError(f"Operating point state length {x0.size} != system nstates {nstates}")

        self.io_system = control.linearize(sys, x0, u0)
        ode_io_system = getattr(self.ode, "io_system", None)
        if ode_io_system is not None:
            self._copy_io_system_labels(ode_io_system, self.io_system)
        return self.io_system
