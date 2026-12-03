import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from pecanet.control.blocks import ControlSource, InPort, OutPort
from pecanet.control.model import ControlModel
from pecanet.electrical.model import ElectricalModel
from pecanet.electrical.components import Source
from pecanet.system.model import System
from pecanet.control.ode import ControlODE
from pecanet.electrical.ode import ElectricalODE
from pecanet.base.ode import ODE


class SystemODE(ODE):
    """ODE of a :class:`System`: the ODEs of its control and electrical models, coupled into one.

    SystemODE is to a System what :class:`ControlODE` is to a ControlModel and
    :class:`ElectricalODE` to an ElectricalModel. :meth:`initialize` creates the child
    ODEs (:attr:`odes`: the ControlODE of the control model, then the ElectricalODE of the
    electrical model), and :meth:`interconnect` couples their python-control IO
    systems into one, :attr:`io_system`, by port name: each electrical input with
    a ``control_port_name`` (a controlled source, a switch gate) is driven by the
    control OutPort of that name, and each electrical output with a
    ``control_port_name`` (e.g. a meter) feeds the control InPort of that name.

    "Coupled" in this module refers to that interconnected system: its states are
    the control states followed by the electrical states, and its inputs are the
    sources of the System (``system.sources``: the control sources and the
    electrical sources without a control port), sampled with
    :meth:`evaluate_sources`. :meth:`update` and :meth:`event_values` split the
    coupled state and input into those of the child ODEs (:meth:`_child_io`).
    """

    def __init__(self, system: System):
        """Initialize with the System whose control and electrical models are to be coupled.

        Args:
            system: System containing the control and electrical models.
        """
        super().__init__((system.control_model, system.electrical_model))
        self.system = system
        self.control_model = system.control_model
        self.electrical_model = system.electrical_model
        self.models_ordered = [self.control_model, self.electrical_model]
        self.odes: List[ODE] = []
        self.syslist: List[Any] = []
        self.initialized = False
        self._connections: Optional[List[List[Tuple[int, int]]]] = None
        self._M_c2e_model_inp: Optional[np.ndarray] = None
        self._M_e2c: Optional[np.ndarray] = None
        self._M_src2e: Optional[np.ndarray] = None
        self._M_src2c: Optional[np.ndarray] = None
        self._interconnect_connections: Optional[List[List[Tuple[int, int]]]] = None
        self._interconnect_inplist_idx: Optional[List[Tuple[int, int]]] = None
        self._interconnect_outlist_idx: Optional[List[Tuple[int, int]]] = None
        self._interconnect_input_names: Optional[List[str]] = None
        self._interconnect_output_names: Optional[List[str]] = None
        self._interconnect_sys_name: Optional[str] = None
        self.sys_out_to_elec_out: List[int] = []
        self.sys_out_to_ctrl_out: List[int] = []
        self.sys_states_to_elec_states: List[int] = []
        self.sys_states_to_ctrl_states: List[int] = []
        # Memo of the last _child_io() evaluation: the engine evaluates the event
        # functions and then update() at the same point, which would otherwise
        # evaluate the coupled outputs twice per step. Invalidated by interconnect().
        self._child_io_memo: Optional[Tuple[Tuple, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = None
        # Event names of the child ODEs, cached on first access once the children
        # exist: they are fixed for initialized models and were rebuilt from the
        # component lists on every event evaluation.
        self._event_names: Optional[List[str]] = None

    def initialize(self, *, build_io_system: bool = True) -> List[ODE]:
        """Initialize models, sync interface port shapes, and cache ODE metadata.

        This ensures the electrical model is initialized first, then applies
        phase-sized shapes to matching control inports/outports before
        initializing the control model.

        Args:
            build_io_system: When True (default), build the coupled IO system.

        Returns:
            List[ODE]: Ordered list of ODE wrappers aligned with models_ordered.
                Also updates syslist with each ODE's io_system in the same order
                and precomputes interconnection fields for interconnect().
        """
        self.initialized = False
        self.electrical_model.initialize()
        try:
            n_phases = int(self.electrical_model.n_phases)
        except (TypeError, ValueError):
            raise TypeError("electrical_model.n_phases must be an integer") from None
        if n_phases < 1:
            raise ValueError("electrical_model.n_phases must be >= 1")

        ctrl_inports = {port.name for port in self.control_model.blocks.inports}
        ctrl_outports = {port.name for port in self.control_model.blocks.outports}
        if ctrl_inports or ctrl_outports:
            for component in self.electrical_model.components.items:
                port_name = getattr(component, "control_port_name", None)
                if not port_name:
                    continue
                port_name = str(port_name)
                if port_name in ctrl_inports:
                    self.control_model.set_inport_shape(port_name, n_phases)
                elif port_name in ctrl_outports:
                    self.control_model.set_outport_shape(port_name, n_phases)
        self.control_model.initialize()
        odes: List[ODE] = []
        for model in self.models_ordered:
            if isinstance(model, ControlModel):
                odes.append(ControlODE(model))
            elif isinstance(model, ElectricalModel):
                odes.append(ElectricalODE(model))
            else:
                raise TypeError(
                    f"Unsupported model type '{type(model).__name__}' for SystemODE initialize"
                )
        self.odes = odes
        self._event_names = None  # the child ODEs were rebuilt
        self._build_interconnection_fields()
        if build_io_system:
            self.interconnect()
        self.initialized = True
        return odes

    def _get_input_items(self, model: Any) -> List[Any]:
        """Return the input items for a supported model."""
        if isinstance(model, ControlModel):
            return model.blocks.inports
        if isinstance(model, ElectricalModel):
            return model.components.input_items
        raise TypeError(
            f"Unsupported model type '{type(model).__name__}' for input items"
        )

    def _get_output_items(self, model: Any) -> List[Any]:
        """Return the output items for a supported model."""
        if isinstance(model, ControlModel):
            return model.blocks.outports
        if isinstance(model, ElectricalModel):
            return model.components.output_items
        raise TypeError(
            f"Unsupported model type '{type(model).__name__}' for output items"
        )

    def _resolve_port_name(self, item: Any) -> Optional[str]:
        """Return the control port name for an electrical component, or None."""
        if isinstance(item, (InPort, OutPort)):
            return str(item.name)
        if hasattr(item, "control_port_name"):
            port_name = getattr(item, "control_port_name", None)
            return str(port_name) if port_name else None
        return None

    def _get_idx_by_port_name(self, item_list: List[Any], port_name: str) -> Optional[int]:
        """Return index of item matching port_name or None if not found."""
        if not port_name:
            raise ValueError("port_name must be a non-empty string")
        for idx, item in enumerate(item_list):
            item_port_name = self._resolve_port_name(item)
            if item_port_name == port_name:
                return idx
        return None

    def _infer_item_size(self, item: Any) -> int:
        """Infer the flattened size for an item when VarList sizing is unavailable."""
        for attr in ("input_var", "output_var", "voltage_var", "current_var"):
            if not hasattr(item, attr):
                continue
            try:
                values = getattr(item, attr)
            except Exception:
                continue
            try:
                size = len(values)
            except TypeError:
                continue
            if size > 0:
                return int(size)
        return 1

    def _varlist_item_sizes(self, varlist: "ODEVarList") -> Dict[str, int]:
        """Return a mapping of item name -> flattened size from an ODEVarList."""
        sizes: Dict[str, int] = {}
        for item, idx in zip(varlist.items, varlist.idx):
            if isinstance(idx, (list, tuple, np.ndarray)):
                size = len(idx)
            else:
                size = 1
            sizes[str(item.name)] = int(size)
        return sizes

    def _resolve_item_sizes(self, items: List[Any], size_map: Dict[str, int]) -> List[int]:
        """Resolve per-item sizes using a size map with item-specific fallbacks."""
        sizes: List[int] = []
        for item in items:
            name = str(getattr(item, "name", ""))
            size = size_map.get(name)
            if size is None:
                size = self._infer_item_size(item)
            sizes.append(int(size))
        return sizes

    def _build_selection_matrix(
        self,
        input_items: List[Any],
        output_items: List[Any],
        *,
        input_sizes: Optional[Sequence[int]] = None,
        output_sizes: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """Build a binary selection matrix by matching port names.

        An input item without a port name matches the same item among the
        output items: a fixed electrical source (no control port) is both a
        global source and an input of the electrical ODE.

        Args:
            input_items: Items receiving signals (rows).
            output_items: Items providing signals (columns).
            input_sizes: Flattened sizes per input item, aligned with input_items.
            output_sizes: Flattened sizes per output item, aligned with output_items.

        Returns:
            Selection matrix with identity blocks where port names (or, for
            items without one, the items themselves) match and zeros
            elsewhere. Rows/columns are expanded per item size.
        """
        input_sizes = list(input_sizes or [1] * len(input_items))
        output_sizes = list(output_sizes or [1] * len(output_items))

        if len(input_sizes) != len(input_items):
            raise ValueError("input_sizes length must match input_items length")
        if len(output_sizes) != len(output_items):
            raise ValueError("output_sizes length must match output_items length")

        if not input_items or not output_items:
            return np.zeros((sum(input_sizes), sum(output_sizes)), dtype=float)

        port_map: Dict[str, int] = {}
        item_map: Dict[int, int] = {}
        for idx, item in enumerate(output_items):
            item_map.setdefault(id(item), idx)
            port_name = self._resolve_port_name(item)
            if not port_name:
                continue
            if port_name in port_map:
                raise ValueError(f"Duplicate port name '{port_name}' in output items")
            port_map[port_name] = idx

        row_offsets = np.cumsum([0] + input_sizes[:-1])
        col_offsets = np.cumsum([0] + output_sizes[:-1])
        matrix = np.zeros((sum(input_sizes), sum(output_sizes)), dtype=float)
        for row_idx, item in enumerate(input_items):
            port_name = self._resolve_port_name(item)
            col_idx = port_map.get(port_name) if port_name else item_map.get(id(item))
            if col_idx is not None:
                in_size = int(input_sizes[row_idx])
                out_size = int(output_sizes[col_idx])
                if in_size != out_size:
                    raise ValueError(
                        f"Port '{port_name or getattr(item, 'name', '?')}' size mismatch: "
                        f"input={in_size}, output={out_size}"
                    )
                r0 = int(row_offsets[row_idx])
                c0 = int(col_offsets[col_idx])
                matrix[r0:r0 + in_size, c0:c0 + out_size] = np.eye(in_size, dtype=float)
        return matrix

    def _interface_connections(self, models: List[Any]) -> List[List[Tuple[int, int]]]:
        """Build inter-model connections by matching port names across two models."""
        if len(models) != 2:
            raise ValueError("SystemODE requires exactly two models for interface connections")
        model_a, model_b = models
        a_inputs = self._get_input_items(model_a)
        a_outputs = self._get_output_items(model_a)
        b_inputs = self._get_input_items(model_b)
        b_outputs = self._get_output_items(model_b)

        connections: List[List[Tuple[int, int]]] = []

        # A.out -> B.in
        for idx_in_b, b_item in enumerate(b_inputs):
            port_name = self._resolve_port_name(b_item)
            idx_out_a = self._get_idx_by_port_name(a_outputs, port_name) if port_name else None
            if idx_out_a is None:
                continue
            connections.append([(1, idx_in_b), (0, idx_out_a)])

        # B.out -> A.in
        for idx_in_a, a_item in enumerate(a_inputs):
            port_name = self._resolve_port_name(a_item)
            idx_out_b = self._get_idx_by_port_name(b_outputs, port_name) if port_name else None
            if idx_out_b is None:
                continue
            connections.append([(0, idx_in_a), (1, idx_out_b)])

        self._connections = connections
        return connections

    def _resolve_io_systems(self) -> Tuple[Any, Any, int, int]:
        """Resolve control/electrical IO systems and their indices.

        Returns:
            Tuple containing (control_io_system, electrical_io_system,
            control_index, electrical_index).
        """
        if not self.odes:
            raise ValueError("SystemODE must be initialized before resolving IO systems")

        self.syslist = [ode.io_system for ode in self.odes]
        if len(self.syslist) != 2:
            raise ValueError("SystemODE requires exactly two IO systems to interconnect")

        ctrl_sys = None
        elec_sys = None
        ctrl_sys_idx = None
        elec_sys_idx = None
        for idx, ode in enumerate(self.odes):
            if isinstance(ode, ControlODE):
                ctrl_sys = ode.io_system
                ctrl_sys_idx = idx
            elif isinstance(ode, ElectricalODE):
                elec_sys = ode.io_system
                elec_sys_idx = idx

        if ctrl_sys is None or elec_sys is None:
            raise ValueError("SystemODE requires exactly one control and one electrical IO system")

        if ctrl_sys_idx is None or elec_sys_idx is None:
            raise ValueError("SystemODE could not determine subsystem indices for interconnection")

        return ctrl_sys, elec_sys, int(ctrl_sys_idx), int(elec_sys_idx)

    @property
    def connections(self) -> List[List[Tuple[int, int]]]:
        """Return cached interface connections (compute if missing)."""
        if self._connections is None:
            self._connections = self._interface_connections(self.models_ordered)
        return self._connections

    def M_c2e_model_inp(self) -> np.ndarray:
        """Selection matrix from control outputs to electrical inputs.

        Returns:
            Matrix M with shape (sum(n_e_inputs_sizes), sum(n_c_out_sizes))
            such that u_e = M @ y_c. Each matched port uses an identity block
            sized to the flattened port shape.
        """
        if self._M_c2e_model_inp is None:
            _, _, ctrl_sys_idx, elec_sys_idx = self._resolve_io_systems()
            elec_inputs = self.odes[elec_sys_idx].inputs
            ctrl_outputs = self.odes[ctrl_sys_idx].outputs
            input_items = elec_inputs.items
            output_items = ctrl_outputs.items
            input_sizes = self._resolve_item_sizes(
                input_items, self._varlist_item_sizes(elec_inputs)
            )
            output_sizes = self._resolve_item_sizes(
                output_items, self._varlist_item_sizes(ctrl_outputs)
            )
            self._M_c2e_model_inp = self._build_selection_matrix(
                input_items,
                output_items,
                input_sizes=input_sizes,
                output_sizes=output_sizes,
            )
        return self._M_c2e_model_inp

    def M_e2c(self) -> np.ndarray:
        """Selection matrix from electrical outputs to control inputs.

        Returns:
            Matrix M with shape (sum(n_c_in_sizes), sum(n_e_out_sizes))
            such that u_c = M @ y_e. Each matched port uses an identity block
            sized to the flattened port shape.
        """
        if self._M_e2c is None:
            _, _, ctrl_sys_idx, elec_sys_idx = self._resolve_io_systems()
            ctrl_inputs = self.odes[ctrl_sys_idx].inputs
            elec_outputs = self.odes[elec_sys_idx].outputs
            input_items = ctrl_inputs.items
            output_items = elec_outputs.items
            input_sizes = self._resolve_item_sizes(
                input_items, self._varlist_item_sizes(ctrl_inputs)
            )
            output_sizes = self._resolve_item_sizes(
                output_items, self._varlist_item_sizes(elec_outputs)
            )
            self._M_e2c = self._build_selection_matrix(
                input_items,
                output_items,
                input_sizes=input_sizes,
                output_sizes=output_sizes,
            )
        return self._M_e2c

    def M_src2c(self) -> np.ndarray:
        """Selection matrix from global sources to control inputs.

        Returns:
            Matrix M with shape (sum(n_c_in_sizes), sum(n_src_sizes))
            such that u_c = M @ u_src + M_e2c @ y_e. Each matched port uses
            an identity block sized to the flattened port shape.
        """
        if self._M_src2c is None:
            _, _, ctrl_sys_idx, _ = self._resolve_io_systems()
            ctrl_inputs = self.odes[ctrl_sys_idx].inputs
            input_items = ctrl_inputs.items
            output_items = self.inputs.items
            input_sizes = self._resolve_item_sizes(
                input_items, self._varlist_item_sizes(ctrl_inputs)
            )
            output_sizes = self._resolve_item_sizes(
                output_items, self._varlist_item_sizes(self.inputs)
            )
            self._M_src2c = self._build_selection_matrix(
                input_items,
                output_items,
                input_sizes=input_sizes,
                output_sizes=output_sizes,
            )
        return self._M_src2c

    def M_src2e(self) -> np.ndarray:
        """Selection matrix from global sources to electrical model inputs.

        Returns:
            Matrix M with shape (sum(n_e_in_sizes), sum(n_src_sizes))
            such that u_e = M @ u_src + M_c2e_model_inp @ y_c. Each matched
            port uses an identity block sized to the flattened port shape;
            a fixed electrical source maps to its own electrical input, so
            the diode mode decision sees its value. The electrical inputs
            driven by control ports (controlled sources and the gates of
            gate-driven switches) have zero rows here.
        """
        if self._M_src2e is None:
            _, _, _, elec_sys_idx = self._resolve_io_systems()
            elec_inputs = self.odes[elec_sys_idx].inputs
            input_items = elec_inputs.items
            output_items = self.inputs.items
            input_sizes = self._resolve_item_sizes(
                input_items, self._varlist_item_sizes(elec_inputs)
            )
            output_sizes = self._resolve_item_sizes(
                output_items, self._varlist_item_sizes(self.inputs)
            )
            self._M_src2e = self._build_selection_matrix(
                input_items,
                output_items,
                input_sizes=input_sizes,
                output_sizes=output_sizes,
            )
        return self._M_src2e

    def _build_interconnection_fields(self) -> None:
        """Compute and cache interconnection fields for the coupled IO system.

        Builds connections, inplist_idx, outlist_idx, input_names, and output_names
        by matching control/electrical port names.

        Internal connections:
          - ctrl outputs -> elec inputs (where control_port_name matches ctrl outport name;
            the electrical inputs include the gates of gate-driven switches, which
            ElectricalODE handles itself)
          - elec outputs -> ctrl inputs (where control_port_name matches ctrl inport name)

        Global inputs (inplist_idx):
          - system.sources + system.inports

        Global outputs (outlist_idx):
          - system.outputs

        States:
          - ctrl_ode.states + elec_ode.states
        """
        _, _, ctrl_sys_idx, elec_sys_idx = self._resolve_io_systems()

        ctrl_ode = self.odes[ctrl_sys_idx]
        elec_ode = self.odes[elec_sys_idx]

        ctrl_input_idx_map = ctrl_ode.inputs.name_to_idx_map
        ctrl_output_idx_map = ctrl_ode.outputs.name_to_idx_map
        elec_input_idx_map = elec_ode.inputs.name_to_idx_map
        elec_output_idx_map = elec_ode.outputs.name_to_idx_map

        ctrl_input_label_map = ctrl_ode.inputs.name_to_label_map
        ctrl_output_label_map = ctrl_ode.outputs.name_to_label_map
        elec_input_label_map = elec_ode.inputs.name_to_label_map
        elec_output_label_map = elec_ode.outputs.name_to_label_map

        def _as_list(value: Any) -> List[Any]:
            if isinstance(value, list):
                return value
            if isinstance(value, tuple):
                return list(value)
            if isinstance(value, np.ndarray):
                converted = value.tolist()
                return converted if isinstance(converted, list) else [converted]
            return [value]

        connections: List[List[Tuple[int, int]]] = []
        input_names: List[str] = []
        output_names: List[str] = []
        inplist_idx: List[Tuple[int, int]] = []
        outlist_idx: List[Tuple[int, int]] = []

        self.sys_out_to_ctrl_out = []
        self.sys_out_to_elec_out = []

        ctrl_input_names = {str(item.name) for item in ctrl_ode.inputs.items}
        ctrl_output_names = {str(item.name) for item in ctrl_ode.outputs.items}
        elec_input_names = {str(item.name) for item in elec_ode.inputs.items}
        elec_output_names = {str(item.name) for item in elec_ode.outputs.items}

        # Internal connections: ctrl outputs -> elec inputs
        for i in range(len(elec_ode.inputs)):
            elec_item = elec_ode.inputs.items[i]
            port_name = getattr(elec_item, "control_port_name", None)
            if not port_name:
                continue
            port_name = str(port_name)
            if port_name not in ctrl_output_names:
                raise KeyError(f"Control output '{port_name}' not found in control ODE outputs")
            elec_idx_list = _as_list(elec_ode.inputs.idx[i])
            ctrl_idx_list = _as_list(ctrl_ode.outputs.name_to_idx_map[port_name])
            for elec_idx, ctrl_idx in zip(elec_idx_list, ctrl_idx_list):
                connections.append([
                    (elec_sys_idx, int(elec_idx)),
                    (ctrl_sys_idx, int(ctrl_idx)),
                ])

        # Internal connections: elec outputs -> ctrl inputs
        for i in range(len(elec_ode.outputs)):
            elec_item = elec_ode.outputs.items[i]
            port_name = getattr(elec_item, "control_port_name", None)
            if not port_name:
                continue
            port_name = str(port_name)
            if port_name not in ctrl_input_names:
                raise KeyError(f"Control input '{port_name}' not found in control ODE inputs")
            elec_idx_list = _as_list(elec_ode.outputs.idx[i])
            ctrl_idx_list = _as_list(ctrl_input_idx_map[port_name])
            for elec_idx, ctrl_idx in zip(elec_idx_list, ctrl_idx_list):
                connections.append([
                    (ctrl_sys_idx, int(ctrl_idx)),
                    (elec_sys_idx, int(elec_idx)),
                ])

        # Global inputs: system.sources
        self._inputs = None
        global_input_idx = 0
        input_items = list(self.system.sources.items)
        for item in input_items:
            item_name = str(item.name)
            if isinstance(item, ControlSource):
                if item_name not in ctrl_input_names:
                    raise KeyError(f"Input item '{item_name}' not found in control ODE inputs")
                idx_list = _as_list(ctrl_input_idx_map[item_name])
                label_list = _as_list(ctrl_input_label_map[item_name])
                sys_idx = ctrl_sys_idx
            elif isinstance(item, Source):
                if item_name not in elec_input_names:
                    raise KeyError(f"Input item '{item_name}' not found in electrical ODE inputs")
                idx_list = _as_list(elec_input_idx_map[item_name])
                label_list = _as_list(elec_input_label_map[item_name])
                sys_idx = elec_sys_idx
            else:
                raise TypeError(f"Unsupported source item type '{type(item).__name__}' for global inputs")

            for idx, label in zip(idx_list, label_list):
                inplist_idx.append((sys_idx, int(idx)))
                input_names.append(str(label))
                self.inputs.extend_var(item, global_input_idx, str(label))
                global_input_idx += 1

        # Global outputs: system.outputs
        self._outputs = None
        global_output_idx = 0
        ctrl_output_idx_to_sys_idx: Dict[int, int] = {}
        all_output_items = self.system.electrical_model.components.output_items + self.system.control_model.blocks.outports
        for item in all_output_items:
            item_name = str(item.name)
            if isinstance(item, OutPort):
                if item_name not in ctrl_output_names:
                    raise KeyError(f"Output item '{item_name}' not found in control ODE outputs")
                idx_list = _as_list(ctrl_output_idx_map[item_name])
                label_list = _as_list(ctrl_output_label_map[item_name])
                for idx, label in zip(idx_list, label_list):
                    outlist_idx.append((ctrl_sys_idx, int(idx)))
                    output_names.append(str(label))
                    ctrl_output_idx_to_sys_idx[int(idx)] = global_output_idx
                    self.outputs.extend_var(item, global_output_idx, str(label))
                    global_output_idx += 1
                continue
            if item_name not in elec_output_names:
                raise KeyError(f"Output item '{item_name}' not found in electrical ODE outputs")
            idx_list = _as_list(elec_output_idx_map[item_name])
            label_list = _as_list(elec_output_label_map[item_name])
            port_name = getattr(item, "control_port_name", None)
            if port_name:
                port_name = str(port_name)
                if len(idx_list) == 1:
                    labels = [port_name]
                else:
                    labels = [f"{port_name}__{idx}" for idx in range(len(idx_list))]
            else:
                labels = [str(label) for label in label_list]

            for idx, label in zip(idx_list, labels):
                outlist_idx.append((elec_sys_idx, int(idx)))
                output_names.append(str(label))
                self.sys_out_to_elec_out.append(global_output_idx)
                self.outputs.extend_var(item, global_output_idx, str(label))
                global_output_idx += 1

        # States: ctrl_ode.states + elec_ode.states
        self._states = None
        global_state_idx = 0
        for state_list in (ctrl_ode.states, elec_ode.states):
            state_idx_map = state_list.name_to_idx_map
            state_label_map = state_list.name_to_label_map
            for state_item in state_list.items:
                state_name = str(state_item.name)
                idx_list = _as_list(state_idx_map[state_name])
                label_list = _as_list(state_label_map[state_name])
                for _, label in zip(idx_list, label_list):
                    self.states.extend_var(state_item, global_state_idx, str(label))
                    global_state_idx += 1

        sys_name = self.system.name

        self._interconnect_connections = connections
        self._interconnect_inplist_idx = inplist_idx
        self._interconnect_outlist_idx = outlist_idx
        self._interconnect_input_names = input_names
        self._interconnect_output_names = output_names
        self._interconnect_sys_name = sys_name

        ctrl_output_flat: List[int] = []
        for idx_entry in ctrl_ode.outputs.idx:
            if isinstance(idx_entry, (list, tuple, np.ndarray)):
                ctrl_output_flat.extend(int(i) for i in idx_entry)
            else:
                ctrl_output_flat.append(int(idx_entry))
        if ctrl_output_flat:
            missing = [idx for idx in ctrl_output_flat if idx not in ctrl_output_idx_to_sys_idx]
            if missing:
                raise ValueError(
                    f"Missing system output indices for control outputs: {missing}"
                )
            self.sys_out_to_ctrl_out = [ctrl_output_idx_to_sys_idx[idx] for idx in ctrl_output_flat]

    def interconnect(self) -> Any:
        """Interconnect control and electrical IO systems using selection matrices.

        This method:
        - Builds IO systems for both models (if needed) and identifies which
          system is control vs electrical based on ODE wrapper types.
        - Uses phase-expanded selection matrices to create internal connections
          from control outputs to electrical inputs and from electrical outputs
          to control inputs.
        - Exposes system sources plus system inputs as global inputs and
          system outputs as global outputs.
        - Populates index maps that relate coupled system outputs/states back to
          the control and electrical subsystems.

        Returns:
            Interconnected InputOutputSystem for the coupled control/electrical models.
        """
        if not self.odes:
            self.initialize()
            return self.io_system

        ctrl_sys, elec_sys, ctrl_sys_idx, elec_sys_idx = self._resolve_io_systems()

        connections = self._interconnect_connections
        inplist_idx = self._interconnect_inplist_idx
        outlist_idx = self._interconnect_outlist_idx
        input_names = self._interconnect_input_names
        output_names = self._interconnect_output_names
        sys_name = self._interconnect_sys_name
        if (
            connections is None
            or inplist_idx is None
            or outlist_idx is None
            or input_names is None
            or output_names is None
            or sys_name is None
        ):
            raise ValueError("Interconnection fields have not been built; call initialize() first.")
        io_system = self._interconnect_io_systems(
            self.syslist,
            connections,
            inplist_idx,
            outlist_idx,
            input_names,
            output_names,
            sys_name,
        )

        self.io_system = io_system
        self._child_io_memo = None  # outputs depend on the new interconnection

        state_offsets: List[int] = []
        total_states = 0
        for sys in self.syslist:
            state_offsets.append(total_states)
            total_states += int(getattr(sys, "nstates", 0) or 0)

        ctrl_nstates = int(getattr(ctrl_sys, "nstates", 0) or 0)
        elec_nstates = int(getattr(elec_sys, "nstates", 0) or 0)
        ctrl_offset = state_offsets[int(ctrl_sys_idx)]
        elec_offset = state_offsets[int(elec_sys_idx)]
        self.sys_states_to_ctrl_states = list(
            range(ctrl_offset, ctrl_offset + ctrl_nstates)
        )
        self.sys_states_to_elec_states = list(
            range(elec_offset, elec_offset + elec_nstates)
        )

        logging.debug('n_states: total=%d, ctrl=%d, elec=%d', io_system.nstates, ctrl_nstates, elec_nstates)
        logging.debug('state labels: %s', io_system.state_labels)
        logging.debug('n_inputs: %d', io_system.ninputs)
        logging.debug('input labels: %s', io_system.input_labels)
        logging.debug('n_outputs: %d', io_system.noutputs)
        logging.debug('output labels: %s', io_system.output_labels)

        logging.debug('overall io system: %s', io_system)

        return io_system

    @property
    def x_init(self) -> List[float]:
        """Initial values of the coupled states, one per state: the ``x_init`` lists of the child ODEs.

        The lists are joined in the order of :attr:`odes` (control, then
        electrical), which is the order of the subsystem states in the coupled
        IO system and in :attr:`states`. The child ODEs are created first
        (:meth:`initialize`) if they do not exist yet.

        Raises:
            ValueError: If the list of a child ODE does not hold one value per
                state of that ODE.
        """
        if not self.odes:
            self.initialize()
        x_init: List[float] = []
        for ode in self.odes:
            x_init.extend(ode.x_init)
        return x_init

    @property
    def system_output_indices(self) -> List[int]:
        """Flattened coupled-output indices of the system-declared outputs.

        The coupled IO system exposes internal feedback signals (e.g. control
        ports) as outputs in addition to the outputs declared on the System.
        This property maps ``system.outputs`` items to their flat indices in
        the coupled output vector so callers can filter reported outputs.
        """
        indices: List[int] = []
        output_idx_map = self.outputs.name_to_idx_map
        for item in self.system.outputs.items:
            item_name = str(item.name)
            if item_name not in output_idx_map:
                raise KeyError(f"System output '{item_name}' not found in SystemODE outputs")
            idx_entry = output_idx_map[item_name]
            if isinstance(idx_entry, (list, tuple, np.ndarray)):
                indices.extend(int(idx) for idx in idx_entry)
            else:
                indices.append(int(idx_entry))
        return indices

    def _child_io(
        self, t: float, x: Any, u: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split the coupled state and input into the child ODE states and inputs.

        The electrical inputs are the system sources routed to the electrical
        model plus the control outputs that drive electrical input items, and the
        control inputs are the sources routed to the control model plus the
        electrical outputs fed back to control inports. This is a pure function of
        the frozen ``io_system`` (no side effects), so it can be evaluated on the
        solver's dense output during event location.

        Args:
            t: Time value.
            x: Coupled state vector.
            u: System source values (list from :meth:`evaluate_sources` or a flat
                array); evaluated at ``t`` when None.

        Returns:
            Tuple ``(x_elec, u_elec, x_ctrl, u_ctrl)``.
        """
        if u is None:
            u = self.evaluate_sources(t)
        u = self._flatten_values(u)
        x = np.asarray(x, dtype=float)

        memo_key = (float(t), x.tobytes(), u.tobytes())
        if self._child_io_memo is not None and self._child_io_memo[0] == memo_key:
            return self._child_io_memo[1]

        io_system = self.io_system
        if io_system is None:
            y_c_cols = self.M_c2e_model_inp().shape[1]
            y_e_cols = self.M_e2c().shape[1]
            y_c = np.zeros(y_c_cols, dtype=float)
            y_e = np.zeros(y_e_cols, dtype=float)
        else:
            # Same evaluation as output(); ``u`` is already flat, so the wrapper's
            # second flattening and its debug formatting are skipped.
            y_flat = io_system.output(t, x, u)
            y_e = y_flat[self.sys_out_to_elec_out] if self.sys_out_to_elec_out else np.array([], dtype=float)
            y_c = y_flat[self.sys_out_to_ctrl_out] if self.sys_out_to_ctrl_out else np.array([], dtype=float)

        x_elec = x[self.sys_states_to_elec_states]
        u_elec = self.M_src2e() @ u + self.M_c2e_model_inp() @ y_c
        x_ctrl = x[self.sys_states_to_ctrl_states]
        u_ctrl = self.M_src2c() @ u + self.M_e2c() @ y_e
        result = (x_elec, u_elec, x_ctrl, u_ctrl)
        self._child_io_memo = (memo_key, result)
        return result

    def update(self, t: float, x: Any, u: Optional[np.ndarray] = None, sw: Optional[List[int]] = None) -> bool:
        """Update child ODEs and rebuild the interconnection when needed.

        A change reported by a child redefines the coupled event functions (see
        :meth:`event_values`), because they are evaluated in the child modes set
        here.
        """
        if not self.odes:
            self.initialize(build_io_system=False)

        x_elec, u_elec, x_ctrl, u_ctrl = self._child_io(t, x, u)

        has_changed = False
        for ode in self.odes:
            if isinstance(ode, ElectricalODE):
                changed = ode.update(t, x_elec, u_elec, sw)
            elif isinstance(ode, ControlODE):
                changed = ode.update(t, x_ctrl, u_ctrl, sw)
            else:
                changed = False
            if changed:
                has_changed = True

        if has_changed:
            self.interconnect()

        return has_changed

    @property
    def event_names(self) -> List[str]:
        """Event names of the child ODEs, concatenated in ``odes`` order (control first).

        Cached once the child ODEs exist (``initialize`` resets the cache); a copy
        is returned so callers cannot alter it.
        """
        if self._event_names is None:
            names: List[str] = []
            for ode in self.odes:
                names.extend(ode.event_names)
            if not self.odes:
                return names
            self._event_names = names
        return list(self._event_names)

    def event_values(self, t: float, x: Any, u: Optional[np.ndarray] = None) -> np.ndarray:
        """Evaluate the event functions of all child ODEs at ``(t, x, u)``.

        The coupled state and source values are split with :meth:`_child_io`
        exactly as :meth:`update` does, and the child event vectors are
        concatenated in ``odes`` order (control first, electrical second), matching
        :attr:`event_names`.
        """
        names = self._event_names if self._event_names is not None else self.event_names
        if not self.odes or not names:
            # No child declares events: skip the output evaluation entirely.
            return np.empty(0, dtype=float)
        x_elec, u_elec, x_ctrl, u_ctrl = self._child_io(t, x, u)
        parts: List[np.ndarray] = []
        for ode in self.odes:
            if isinstance(ode, ElectricalODE):
                values = ode.event_values(t, x_elec, u_elec)
            elif isinstance(ode, ControlODE):
                values = ode.event_values(t, x_ctrl, u_ctrl)
            else:
                continue
            parts.append(np.asarray(values, dtype=float).reshape(-1))
        if not parts:
            return np.empty(0, dtype=float)
        return np.concatenate(parts)

    def evaluate_sources(self, t: float, as_dict: bool = False) -> Union[Sequence[Any], Dict[str, Any]]:
        """Evaluate system sources at time t, returning a list or name-mapped dict.

        Args:
            t: Time value for evaluating source functions.
            as_dict: When True, return a dict keyed by source name.
        """
        if not as_dict:
            values: List[Any] = []
            for item in self.inputs.items:
                if hasattr(item, "evaluate"):
                    try:
                        values.append(item.evaluate(t))
                    except NotImplementedError:
                        item_name = getattr(item, "name", None) or "?"
                        if isinstance(item, InPort):
                            raise NotImplementedError(
                                f"InPort '{item_name}' is not connected. Replace by a ControlSource."
                            ) from None
                        raise NotImplementedError(
                            f"Input item '{item_name}' does not implement an evaluate(t) method"
                        ) from None
            return values

        values: List[Any] = []
        names: List[str] = []
        for item in self.inputs.items:
            if hasattr(item, "evaluate"):
                try:
                    value = item.evaluate(t)
                except NotImplementedError:
                    item_name = getattr(item, "name", None) or "?"
                    if isinstance(item, InPort):
                        raise NotImplementedError(
                            f"InPort '{item_name}' is not connected. Replace by a ControlSource."
                        ) from None
                    raise NotImplementedError(
                        f"Input item '{item_name}' does not implement an evaluate(t) method"
                    ) from None
                values.append(value)
                names.append(str(item.name))
        return dict(zip(names, values))

    def dynamics(self, t: float, x: Any, u: Any = None) -> Any:
        """Evaluate the coupled IO system state derivatives at time t."""
        if u is None:
            u = self.evaluate_sources(t)
        u_flat = self._flatten_values(u)
        logging.debug("Evaluating SystemODE dynamics at time %.4f with state %s and input %s", t, x, u)
        return self.io_system.dynamics(t, x, u_flat)

    def output(self, t: float, x: Any, u: Any = None) -> Any:
        """Evaluate the coupled IO system outputs at time t."""
        if u is None:
            u = self.evaluate_sources(t)
        u_flat = self._flatten_values(u)
        logging.debug("Evaluating SystemODE output at time %.4f with state %s and input %s", t, x, u)
        logging.debug("number of inputs: %d", self.io_system.ninputs)
        logging.debug("input labels: %s", self.io_system.input_labels)
        return self.io_system.output(t, x, u_flat)

    def _flatten_values(self, values: Any) -> np.ndarray:
        """Flatten a list or array of values (scalars or arrays) into a 1-D array.

        A 1-D float array is returned as is (it is already flat; callers do not
        modify it), which the hot paths rely on: ``_child_io`` and ``dynamics``
        receive already-flattened inputs several times per step. Scalar sources
        return Python numbers from evaluate(t), so a list of int, float or bool
        values (np.float64 included) is converted with one np.array() call, which
        gives the same values and dtype as flattening each value. Anything else
        (arrays, lists, other NumPy scalars) is flattened value by value and
        concatenated.
        """
        if isinstance(values, np.ndarray) and values.ndim == 1 and values.dtype == float:
            return values
        if len(values) == 0:
            return np.array([], dtype=float)
        if all(isinstance(v, (int, float)) for v in values):
            return np.array(values)
        return np.concatenate([np.asarray(v).flatten() for v in values])
