from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Union

from pecanet.electrical.components import Component, ElectricalJunction
from pecanet.control.blocks import ControlPort, InPort, OutPort
from pecanet.control.model import ControlModel
from pecanet.electrical.model import ElectricalModel
from pecanet.base.model import Model
from pecanet.base.var_list import VarList


class System(Model):
    """Overall system container for electrical and control models."""

    def __init__(
        self,
        name: str,
        control_model: Optional[ControlModel] = None,
        electrical_model: Optional[ElectricalModel] = None,
        subsystems: Optional[Sequence["System"]] = None,
    ):
        """Initialize the system with control/electrical models and optional subsystems.

        Args:
            name: Human-readable system name.
            control_model: Optional ControlModel instance; defaults to a new ControlModel.
            electrical_model: Optional ElectricalModel instance; defaults to a new ElectricalModel.
            subsystems: Optional iterable of child System instances.
        """
        super().__init__(name=name, submodels=list(subsystems) if subsystems is not None else None)
        self.subsystems: List["System"] = self.submodels
        self._validate_name()
        for subsystem in self.subsystems:
            if not isinstance(subsystem, System):
                raise TypeError("subsystems must contain System instances")

        if control_model is None:
            base = str(self.name)
            control_name = f"{base}control" if base.endswith("_") else f"{base}_control"
            self.control_model = ControlModel(name=control_name)
        else:
            self.control_model = control_model

        if electrical_model is None:
            base = str(self.name)
            electrical_name = f"{base}electrical" if base.endswith("_") else f"{base}_electrical"
            self.electrical_model = ElectricalModel(name=electrical_name)
        else:
            self.electrical_model = electrical_model

        self._electrical_components: Dict[str, Component] = {}
        self._elec_input_port_names: List[str] = []
        self._elec_port_names: List[str] = []
        self._sources: Optional[VarList] = None
        self._inputs: Optional[VarList] = None
        self._outputs: Optional[VarList] = None

    def initialize(self) -> None:
        """Initialize electrical/control models, sync port shapes, and validate control ports."""
        self.electrical_model.initialize()

        # Sync control port shapes for electrical interface signals.
        # Mapping from electrical input_vars -> control port nodes is carried on Source.control_port_name.
        self._elec_input_port_names = self._get_elec_input_port_names()
        self._elec_port_names = self._get_elec_port_names()
        self._set_ctrl_port_shapes(self._elec_port_names)

        self.control_model.initialize()
        self._raise_if_missing_control_ports()

    @property
    def sources(self) -> VarList:
        """Return internal sources that are not driven by external signals."""
        ctrl_sources = self.control_model.sources.items
        elec_sources = self.electrical_model.sources.items
        return VarList(items=ctrl_sources + elec_sources)

    @property
    def inports(self) -> VarList:
        """Return external inports from control model not driven by electrical outputs."""
        elec_output_ports = {
            str(getattr(item, "control_port_name"))
            for item in self.electrical_model.components.output_items
            if getattr(item, "control_port_name", None)
        }
        ctrl_inports = [
            inport
            for inport in self.control_model.blocks.inports
            if str(inport.name) not in elec_output_ports
        ]
        return VarList(items=ctrl_inports)

    @property
    def inputs(self) -> VarList:
        """Return external inputs from control model that are not driven by electrical outputs."""
        raise DeprecationWarning("inputs is deprecated; use inports instead")
        return self.inports

    @property
    def outputs(self) -> VarList:
        """Return system outputs: control outports + electrical measurements."""
        global_ctrl_outputs = [item for item in self.control_model.blocks.outports if getattr(item, "is_system_output", False)]
        elec_outputs = list(self.electrical_model.components.output_items)
        return VarList(items=global_ctrl_outputs + elec_outputs)
    
    @property
    def states(self) -> VarList:
        """Return state variables from the electrical model."""
        elec_states = VarList(items=list(self.electrical_model.components.state_items))
        ctrl_states = VarList(items=[block for block in self.control_model.blocks.state_items])
        return VarList(items=ctrl_states.items + elec_states.items)

    def _get_elec_port_names(self) -> List[str]:
        """Return unique control port names for electrical inputs, outputs, and switches."""
        port_names: List[str] = []
        for item in self.electrical_model.components.input_items:
            port_name = getattr(item, "control_port_name", None)
            if port_name:
                port_names.append(str(port_name))
        for item in self.electrical_model.components.output_items:
            port_name = getattr(item, "control_port_name", None)
            if port_name:
                port_names.append(str(port_name))
        for item in self.electrical_model.components.switches:
            port_name = getattr(item, "control_port_name", None)
            if port_name:
                port_names.append(str(port_name))
        # Deduplicate while preserving order.
        seen = set()
        unique_names: List[str] = []
        for name in port_names:
            if name in seen:
                continue
            seen.add(name)
            unique_names.append(name)
        return unique_names

    def _raise_if_missing_control_ports(self) -> None:
        """Raise if electrical components reference missing or mismatched control ports."""
        ctrl_blocks = {str(block.name): block for block in self.control_model.blocks.items}
        missing: Dict[str, List[str]] = {}
        mismatched: List[str] = []
        for component in self.electrical_model.components.items:
            port_name = getattr(component, "control_port_name", None)
            if not port_name:
                continue
            port_name = str(port_name)
            block = ctrl_blocks.get(port_name)
            if block is None:
                missing.setdefault(port_name, []).append(str(component.name))
                continue
            if not isinstance(block, ControlPort):
                mismatched.append(
                    f"{port_name} (component: {component.name}, block: {block.__class__.__name__})"
                )
                continue
            expects_inport = component.n_outports > 0 or component.n_outputs > 0
            expects_outport = component.n_inports > 0 or component.n_inputs > 0
            if expects_inport and not isinstance(block, InPort):
                mismatched.append(
                    f"{port_name} (component: {component.name}, expected: InPort, "
                    f"block: {block.__class__.__name__})"
                )
            if expects_outport and not isinstance(block, OutPort):
                mismatched.append(
                    f"{port_name} (component: {component.name}, expected: OutPort, "
                    f"block: {block.__class__.__name__})"
                )
        if missing:
            parts: List[str] = []
            for port_name in sorted(missing):
                components = ", ".join(sorted(missing[port_name]))
                parts.append(f"{port_name} (components: {components})")
            detail = "; ".join(parts)
            raise KeyError(
                "Control port(s) referenced by electrical components not found in "
                f"ControlModel '{self.control_model.name}': {detail}"
            )
        if mismatched:
            detail = "; ".join(sorted(mismatched))
            raise TypeError(
                "Control port type mismatch for electrical components in "
                f"ControlModel '{self.control_model.name}' (electrical outports map to control "
                f"inports, electrical inports map to control outports): {detail}"
            )

    def _get_elec_input_port_names(self) -> List[str]:
        """Return control port names aligned with electrical input items."""
        port_order: List[str] = []
        for input_item in self.electrical_model.components.input_items:
            port_name = getattr(input_item, "control_port_name", None)
            if not port_name:
                continue
            port_order.append(port_name)
        return port_order

    def _set_ctrl_port_shapes(self, port_names: List[str]) -> None:
        """Set control port shapes for matching control inports/outports.

        Ports not present as ControlModel InPort/OutPort blocks are ignored.
        """
        if not port_names:
            return
        shape = self.electrical_model.n_phases
        ctrl_inports = {port.name for port in self.control_model.blocks.inports}
        ctrl_outports = {port.name for port in self.control_model.blocks.outports}
        for port_name in port_names:
            if port_name in ctrl_inports:
                self.control_model.set_inport_shape(port_name, shape)
            elif port_name in ctrl_outports:
                self.control_model.set_outport_shape(port_name, shape)
            else:
                logging.debug(
                    "Skipping control port shape for '%s' without a matching InPort/OutPort in ControlModel '%s'",
                    port_name,
                    self.control_model.name,
                )

    def connect(self, *args, **kwargs):
        """Connect control blocks or wire electrical components in the system.

        For electrical wiring, use: connect(component, terminals=[n1, n2]) or
        connect(component, p=n1, n=n2). For control wiring, pass the arguments
        supported by ControlModel.connect(), including IORef endpoints.
        """
        if not args:
            raise TypeError("connect() requires at least one positional argument")

        first = args[0]
        if isinstance(first, Component):
            if len(args) > 2:
                raise TypeError(
                    "connect(component, terminals, **kwargs) accepts at most 2 positional arguments"
                )
            terminals = args[1] if len(args) == 2 else None
            self.add_component(first, terminals=terminals, **kwargs)
            return None

        return self.control_model.connect(*args, **kwargs)

    def add_component(
        self,
        component: Component,
        terminals: Union[List[int], Dict[str, int], None] = None,
        **kwargs,
    ) -> None:
        """Add an electrical component to the electrical model.

        Args:
            component: Component instance to add to the electrical model.
            terminals: Terminal connections as list [node1, node2] or dict {"p": node1, "n": node2}.
            **kwargs: Additional named terminal connections (e.g. p=1, n=0).
        """
        self._register_component(component)
        self.electrical_model.add_component(component, terminals=terminals, **kwargs)

    def add_node(self, node_id: Union[int, ElectricalJunction], is_ground: bool = False) -> None:
        """Add an electrical junction node to the electrical model.

        Args:
            node_id: Junction identifier or ElectricalJunction instance.
            is_ground: Whether the node should be treated as a ground reference.
        """
        if isinstance(node_id, ElectricalJunction):
            junction = node_id
            self.electrical_model.add_node(junction.name, is_ground=junction.is_ground)
            node_data = self.electrical_model.graph.nodes[junction.name]
            node_data["junction"] = junction
            sim_info = node_data.get("sim_info")
            if sim_info is not None:
                junction.set_sim_info(sim_info)
            return

        self.electrical_model.add_node(node_id, is_ground=is_ground)

    def _register_component(self, component: Component) -> None:
        """Register an electrical component for system-level bookkeeping."""
        existing = self._electrical_components.get(component.name)
        if existing is None:
            self._electrical_components[component.name] = component
            return
        if existing is component:
            return
        raise ValueError(
            f"Component name '{component.name}' already exists in System '{self.name}'"
        )
