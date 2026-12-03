from typing import Any, Dict, List, Optional, Union, Set
import numpy as np
import networkx as nx
from sympy import Symbol
from pydantic import ConfigDict, Field, PrivateAttr, field_validator, model_validator, model_serializer
from pecanet.electrical.components import (
    PowerSwitch,
    Inductor,
    Capacitor,
    Source,
    Meter,
    Diode,
    Component,
    ElectricalJunction,
    component_from_dict,
)
from pecanet.base.model import Model
from pecanet.electrical.sim_info import ElectricalSimInfo
from pecanet.electrical.var_list import ElectricalVarList


class ElectricalModel(Model):
    """
    Class for managing electrical circuit model structure and topology.

    This class handles the electrical circuit model representation, including:
    - Circuit topology and incidence matrix
    - Component discovery and management (switches, etc.)
    - Variable lists for nodes and components
    - Graph-level operations and properties

    Separates graph structure concerns from mathematical ODE model computation.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, validate_assignment=True)

    graph: nx.MultiDiGraph = Field(default_factory=nx.MultiDiGraph)

    def __init__(self, name: str, graph: Optional[nx.MultiDiGraph] = None, **kwargs):
        if graph is not None:
            kwargs["graph"] = graph
        super().__init__(name=name, **kwargs)
    n_phases: int = Field(default=1, ge=1)
    ref_frame: str = Field(default="natural")
    w_n: Optional[float] = None
    phase_names: List[str] = Field(default_factory=list)

    # Derived/runtime state — excluded from serialization
    incidence_matrix: Optional[Any] = Field(default=None, exclude=True)
    initialized: bool = Field(default=False, exclude=True)

    _junctions: Optional[ElectricalVarList] = PrivateAttr(default=None)
    _components: Optional[ElectricalVarList] = PrivateAttr(default=None)

    @field_validator("n_phases", mode="before")
    @classmethod
    def _coerce_n_phases(cls, v: Any) -> int:
        try:
            return int(v)
        except (TypeError, ValueError):
            raise TypeError("n_phases must be an integer") from None

    @field_validator("ref_frame", mode="before")
    @classmethod
    def _coerce_ref_frame(cls, v: Any) -> str:
        if not isinstance(v, str):
            raise TypeError("ref_frame must be a string")
        normalized = v.lower()
        if normalized not in ("natural", "synchronous"):
            raise ValueError("ref_frame must be 'natural' or 'synchronous'")
        return normalized

    @field_validator("w_n", mode="before")
    @classmethod
    def _coerce_w_n(cls, v: Any) -> Optional[float]:
        if v is None:
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            raise TypeError("w_n must be a float") from None

    @model_validator(mode="after")
    def _setup_phase_names(self) -> "ElectricalModel":
        if not self.phase_names:
            self._set_default_phase_names()
        else:
            self.set_phase_names(self.phase_names)
        return self

    @model_serializer(mode="plain")
    def _serialize(self) -> dict:
        component_to_terminals = {
            data["component"]: (src, tgt)
            for src, tgt, data in self.graph.edges(data=True)
            if data.get("component") is not None
        }

        junctions = []
        for _, node_data in self.graph.nodes(data=True):
            junction = node_data.get("junction")
            if junction is None:
                continue
            entry: dict = {"name": junction.name}
            if junction.is_ground:
                entry["is_ground"] = True
            junctions.append(entry)

        components = []
        for _, _, edge_data in self.graph.edges(data=True):
            component = edge_data.get("component")
            if component is not None:
                src, tgt = component_to_terminals[component]
                comp_dict = component.model_dump()
                comp_dict["terminals"] = [src, tgt]
                components.append(comp_dict)

        result: dict = {
            "name": self.name,
            "n_phases": self.n_phases,
            "ref_frame": self.ref_frame,
            "phase_names": self.phase_names,
            "junctions": junctions,
            "components": components,
        }
        if self.w_n is not None:
            result["w_n"] = self.w_n
        return result

    @classmethod
    def from_dict(cls, data: dict) -> "ElectricalModel":
        """Reconstruct an ElectricalModel from a serialized dictionary."""
        model = cls(
            name=data["name"],
            n_phases=data.get("n_phases", 1),
            ref_frame=data.get("ref_frame", "natural"),
            phase_names=data.get("phase_names", []),
            w_n=data.get("w_n"),
        )
        for junction_data in data.get("junctions", []):
            model.add_node(junction_data["name"], is_ground=junction_data.get("is_ground", False))
        for comp_data in data.get("components", []):
            comp_data = dict(comp_data)
            terminals = comp_data.pop("terminals", None)
            model.add_component(component_from_dict(comp_data), terminals=terminals)
        return model

    def _set_default_phase_names(self) -> None:
        """Set default phase names based on phase count and reference frame."""
        if self.n_phases == 1:
            default_names = [""]
        elif self.n_phases == 2:
            default_names = ["d", "q"] if self.ref_frame == "synchronous" else ["a", "b"]
        elif self.n_phases == 3:
            default_names = ["a", "b", "c"]
        else:
            default_names = [f"p{idx + 1}" for idx in range(self.n_phases)]
        self.set_phase_names(default_names)

    def set_phase_names(self, phase_names: List[str]) -> None:
        """
        Set the phase names for the electrical model.

        Args:
            phase_names: List of phase name strings, one per phase.
        """
        if not isinstance(phase_names, (list, tuple)):
            raise TypeError("phase_names must be a list of strings")
        if len(phase_names) != self.n_phases:
            raise ValueError(f"phase_names must have length {self.n_phases}")
        if any(not isinstance(name, str) for name in phase_names):
            raise TypeError("phase_names must contain only strings")
        if len(set(phase_names)) != len(phase_names):
            raise ValueError("phase_names must not contain duplicate entries")
        object.__setattr__(self, "phase_names", list(phase_names))

    @staticmethod
    def _component_runtime_control_value(component: Component) -> Optional[bool]:
        """Get initial runtime control value for a component if applicable."""
        if isinstance(component, (PowerSwitch, Diode)):
            return False
        return None

    def _existing_component_names(self) -> Set[str]:
        """Collect component names already present in the graph."""
        names: Set[str] = set()
        for _, _, data in self.graph.edges(data=True):
            component = data.get("component")
            if isinstance(component, Component):
                names.add(component.name)
        return names

    def _existing_junction_names(self) -> Set[Union[int, str]]:
        """Collect junction names already present in the graph."""
        names: Set[Union[int, str]] = set()
        for _, data in self.graph.nodes(data=True):
            junction = data.get("junction")
            if isinstance(junction, ElectricalJunction):
                names.add(junction.name)
        return names

    def _existing_junction_names_as_str(self) -> Set[str]:
        """Collect junction names as strings for cross-type uniqueness checks."""
        return {str(name) for name in self._existing_junction_names()}

    def _raise_if_component_name_exists(self, name: str) -> None:
        """Ensure the component name is unique within the model graph."""
        if name in self._existing_component_names():
            raise ValueError(f"Component name '{name}' already exists in ElectricalModel '{self.name}'")
        if name in self._existing_junction_names_as_str():
            raise ValueError(f"Component name '{name}' conflicts with existing junction in ElectricalModel '{self.name}'")

    def _raise_if_junction_name_exists(self, name: Union[int, str]) -> None:
        """Ensure the junction name is unique within the model graph."""
        if name in self._existing_junction_names():
            raise ValueError(f"Junction name '{name}' already exists in ElectricalModel '{self.name}'")
        if str(name) in self._existing_component_names():
            raise ValueError(f"Junction name '{name}' conflicts with existing component in ElectricalModel '{self.name}'")

    def _validate_unique_names(self) -> None:
        """Verify component and junction names are unique before attaching sim info."""
        component_names: Set[str] = set()
        for _, _, _, data in self.graph.edges(keys=True, data=True):
            component = data.get("component")
            if not isinstance(component, Component):
                continue
            if component.name in component_names:
                raise ValueError(f"Duplicate component name '{component.name}' found in ElectricalModel '{self.name}'")
            component_names.add(component.name)

        junction_names: Set[Union[int, str]] = set()
        for _, node_data in self.graph.nodes(data=True):
            junction = node_data.get("junction")
            if not isinstance(junction, ElectricalJunction):
                continue
            if junction.name in junction_names:
                raise ValueError(f"Duplicate junction name '{junction.name}' found in ElectricalModel '{self.name}'")
            junction_names.add(junction.name)

        # Cross-type uniqueness: components and junctions must not share names
        component_name_strings = {str(name) for name in component_names}
        junction_name_strings = {str(name) for name in junction_names}
        shared_names = component_name_strings.intersection(junction_name_strings)
        if shared_names:
            shared = next(iter(shared_names))
            raise ValueError(f"Name '{shared}' is used by both a component and a junction in ElectricalModel '{self.name}'")

    def _validate_component_requirements(self) -> None:
        """Validate component phase and reference frame requirements against the model."""
        for _, _, edge_data in self.graph.edges(data=True):
            component = edge_data.get("component")
            if component is None:
                continue

            req_ref_frame = getattr(component, "req_ref_frame", None)
            if req_ref_frame is not None and req_ref_frame != self.ref_frame:
                raise ValueError(
                    f"Component '{component.name}' requires ref_frame '{req_ref_frame}', "
                    f"but ElectricalModel '{self.name}' uses '{self.ref_frame}'"
                )

            req_n_phases = getattr(component, "req_n_phases", None)
            if req_n_phases is not None and req_n_phases != self.n_phases:
                raise ValueError(
                    f"Component '{component.name}' requires n_phases {req_n_phases}, "
                    f"but ElectricalModel '{self.name}' uses {self.n_phases}"
                )

    def _ensure_varlists(self) -> None:
        """Build VarLists if they have not been initialized yet."""
        # Check private attributes to avoid recursion through properties
        junctions_missing = getattr(self, '_junctions', None) is None
        components_missing = getattr(self, '_components', None) is None
        if junctions_missing or components_missing:
            # Only attach sim_info if not already done (check if any component has sim_info)
            needs_sim_info = True
            for _, _, edge_data in self.graph.edges(data=True):
                component = edge_data.get("component")
                if component is not None and component.sim_info is not None:
                    needs_sim_info = False
                    break
            if needs_sim_info:
                self._attach_elec_sim_info()
            self._build_varlists()

    def _build_varlists(self) -> None:
        """Construct VarLists for junctions, components, and their subsets."""
        temp_junctions = []
        for _, node_data in self.graph.nodes(data=True):
            junction = node_data.get("junction")
            if junction is None:
                continue
            temp_junctions.append(junction)

        temp_components = []
        for _, _, edge_data in self.graph.edges(data=True):
            component = edge_data.get("component")
            if component is None:
                continue
            temp_components.append(component)

        self._junctions = ElectricalVarList(items=temp_junctions)
        self._components = ElectricalVarList(items=temp_components)

    @property
    def junctions(self) -> ElectricalVarList:
        """VarList of junctions in the electrical model."""
        self._ensure_varlists()
        return self._junctions
    
    @property
    def components(self) -> ElectricalVarList:
        """VarList of components in the electrical model."""
        self._ensure_varlists()
        return self._components

    @property
    def sources(self) -> ElectricalVarList:
        """VarList subset containing input components not driven by control ports."""
        self._ensure_varlists()
        all_inputs = self._components.input_items
        internal_sources = [
            item for item in all_inputs if not getattr(item, "control_port_name", None)
        ]
        return ElectricalVarList(items=internal_sources)

    @property
    def inputs(self) -> ElectricalVarList:
        """VarList subset containing only external input components (driven by control signals)."""
        raise DeprecationWarning("inputs is deprecated; use inports instead")
        return self.inports
   
    @property
    def outputs(self) -> ElectricalVarList:
        """VarList subset containing only output components (alias for output_items)."""
        raise DeprecationWarning("outputs is deprecated; use outports instead")
        self._ensure_varlists()
        return ElectricalVarList(items=self._components.output_items)
    
    @property
    def inports(self) -> ElectricalVarList:
        """VarList subset containing only external input components (driven by control signals)."""
        self._ensure_varlists()
        external_inputs = [item for item in self.components.input_items if item.control_port_name and item.n_inports>0]
        return ElectricalVarList(items=external_inputs)

    @property
    def outports(self) -> ElectricalVarList:
        """VarList of control output ports (OutPort) in the electrical model."""
        self._ensure_varlists()
        return ElectricalVarList(items=[item for item in self.components.output_items if item.n_outports>0 and item.control_port_name])
    
    @property
    def states(self) -> ElectricalVarList:
        """VarList subset containing only stateful components (alias for state_items)."""
        self._ensure_varlists()
        return ElectricalVarList(items=self.components.state_items)

    @property
    def x_init(self) -> List[float]:
        """
        Initial values of the model's states, one per state, in the order of the component VarList.

        The components of :attr:`states` (the components with states) each
        contribute their ``x_init``, one value per phase (component by
        component, phase by phase), so the list follows
        ``components.state_vars``. ElectricalODE takes its initial states from this
        list; its states follow the same order.
        """
        values: List[float] = []
        for component in self.states:
            values.extend(float(value) for value in np.asarray(component.x_init, dtype=float).reshape(-1))
        return values

    def initialize(self) -> None:
        """
        Initialize all graph structure properties.

        This computes the incidence matrix, variable lists, and component lists,
        and validates component requirements against model settings.
        """
        self._validate_name()
        self._validate_component_requirements()
        # Ensure every node and edge carries ElectricalSimInfo scoped to this model
        self._attach_elec_sim_info()

        # Build ordered lists of junctions and components using VarLists
        self._build_varlists()

        # Compute graph topology
        self.incidence_matrix = self.compute_incidence_matrix()

        self.initialized = True

    def _attach_elec_sim_info(self) -> None:
        """Attach ElectricalSimInfo to all nodes and edges with model-scoped reference frame data."""
        self._validate_unique_names()
        for node_id, node_data in self.graph.nodes(data=True):
            junction = node_data.get("junction")

            name = f"junction_{junction.name}" if junction else str(node_id)
            sim_info = ElectricalSimInfo(
                name=name,
                path=(self.name,),
                n_phases=self.n_phases,
                phase_names=self.phase_names,
                ref_frame=self.ref_frame,
                w=self.w_n,
            )
            if junction is not None:
                junction.set_sim_info(sim_info)

        for u, v, _, edge_data in self.graph.edges(keys=True, data=True):
            component = edge_data.get("component")

            name = component.name if component else f"{u}->{v}"
            control_value = self._component_runtime_control_value(component) if component is not None else None

            sim_info = ElectricalSimInfo(
                name=name,
                path=(self.name,),
                control_value=control_value,
                n_phases=self.n_phases,
                phase_names=self.phase_names,
                ref_frame=self.ref_frame,
                w=self.w_n,
            )

            if component is not None:
                component.set_sim_info(sim_info)
    
    def compute_incidence_matrix(self) -> np.ndarray:
        """Compute the incidence matrix of the graph.

        Rows follow ``junctions.items``, columns ``components.items``; entry
        ``+1`` marks the component's source (``p``) node and ``-1`` its target
        (``n``) node.

        Returns:
            np.ndarray: The incidence matrix of shape (n_junctions, n_components)
        """
        # Build lists on-the-fly if not initialized yet
        self._ensure_varlists()
        # junction_list = self.junctions.items
        # component_list = self.components.items

        # Use explicit lists for consistent ordering
        n_nodes = len(self.junctions.items)
        n_edges = len(self.components.items)
        incidence_matrix = np.zeros((n_nodes, n_edges))

        # Mapping junction name (stringified for graph node IDs) -> index for quick lookup
        junction_index = {str(junction.name): idx for idx, junction in enumerate(self.junctions.items)}

        # Create mapping from component object to (source, target) to ensure edge ordering matches component_list
        component_to_edge = {}
        for source, target, edge_data in self.graph.edges(data=True):
            component = edge_data.get('component')
            if component is None:
                continue
            component_to_edge[component] = (source, target)

        # Fill incidence matrix based on edge directions, using component_list ordering
        for edge_idx, component in enumerate(self.components.items):
            if component not in component_to_edge:
                raise ValueError(f"Component {component.name} not found in graph edges")

            source, target = component_to_edge[component]
            source_key = str(source)
            target_key = str(target)
            if source_key not in junction_index or target_key not in junction_index:
                raise ValueError(f"Component {component.name} references unknown junction")

            source_idx = junction_index[source_key]
            target_idx = junction_index[target_key]

            # Set +1 for source node and -1 for target node based on edge direction
            incidence_matrix[source_idx, edge_idx] = 1
            incidence_matrix[target_idx, edge_idx] = -1

        self.incidence_matrix = incidence_matrix
        return incidence_matrix
    
    def find_switches(self) -> List[PowerSwitch]:
        """Find the switches in the graph.

        Returns:
            List[PowerSwitch]: List of switches
        """
        self._ensure_varlists()
        return list(self.components.switches)

    def find_diodes(self) -> List[Diode]:
        """Find the diodes in the graph.

        Returns:
            List[Diode]: List of diodes
        """
        self._ensure_varlists()
        return list(self.components.diodes)
    
    def add_node(self, node_id: int, is_ground: bool = False) -> None:
        """
        Add an electrical junction node to the circuit.

        Args:
            node_id: Unique integer identifier for the node
            is_ground: Whether this node should be treated as ground reference
        """
        if node_id in self.graph.nodes:
            raise ValueError(f"Junction name '{node_id}' already exists in ElectricalModel '{self.name}'")

        # Ensure name is unique before creating junction/sim info
        self._raise_if_junction_name_exists(node_id)

        junction = ElectricalJunction(name=node_id, is_ground=is_ground)
        sim_info = ElectricalSimInfo(
            name=f"junction_{junction.name}",
            path=(self.name,),
            n_phases=self.n_phases,
            phase_names=self.phase_names,
            ref_frame=self.ref_frame,
            w=self.w_n,
        )
        self.graph.add_node(node_id, junction=junction, sim_info=sim_info)

    def add_component(self, component: Component, terminals: Union[List[int], Dict[str, int], None] = None, **kwargs) -> None:
        """
        Add a component to the circuit with specified terminal connections.

        Args:
            component: The component instance to add
            terminals: Terminal connections as list [node1, node2] or dict {"p": node1, "n": node2}
            **kwargs: Additional named terminal connections (e.g. p=1, n=0)
        """
        # Parse terminal connections
        if isinstance(terminals, list):
            # List format: [node1, node2]
            if len(terminals) != 2:
                raise ValueError(f"List format requires exactly 2 terminals, got {len(terminals)}")
            node1, node2 = terminals
        elif isinstance(terminals, dict):
            # Dict format: {"p": node1, "n": node2}
            terminal_dict = terminals.copy()
            terminal_dict.update(kwargs)  # Merge with any additional kwargs

            # For now, handle common 2-terminal case
            if "p" in terminal_dict and "n" in terminal_dict:
                node1, node2 = terminal_dict["p"], terminal_dict["n"]
            elif len(terminal_dict) == 2:
                # Take first two values for 2-terminal components
                nodes = list(terminal_dict.values())
                node1, node2 = nodes[0], nodes[1]
            else:
                raise ValueError(f"Unsupported terminal configuration: {terminal_dict}")
        elif terminals is None:
            # kwargs only (e.g. p=1, n=0)
            if len(kwargs) != 2:
                raise ValueError(f"Expected 2 terminal connections, got {len(kwargs)}")
            if "p" in kwargs and "n" in kwargs:
                node1, node2 = kwargs["p"], kwargs["n"]
            else:
                # Take first two values
                nodes = list(kwargs.values())
                node1, node2 = nodes[0], nodes[1]
        else:
            raise ValueError(f"Unsupported terminals parameter: {terminals}")

        # Auto-create nodes if they don't exist
        if node1 not in self.graph.nodes:
            self.add_node(node1)
        if node2 not in self.graph.nodes:
            self.add_node(node2)

        # Enforce uniqueness before adding to the graph
        self._raise_if_component_name_exists(component.name)

        # # Add component as edge between the two nodes
        self.graph.add_edge(node1, node2, component=component)

    def find_state_vars(self) -> List[Symbol]:
        """Find the state variables in the graph.

        Returns:
            List[Symbol]: List of state variables
        """
        self._ensure_varlists()

        state_vars = []
        for component in self.states.items:
            if isinstance(component, Inductor):
                state_vars.append(component.current_var)
            elif isinstance(component, Capacitor):
                state_vars.append(component.voltage_var)
            elif getattr(component, "n_states", 0) > 0:
                # Generic fallback for any other stateful component
                if hasattr(component, "state_var"):
                    var = getattr(component, "state_var")
                    if var is not None:
                        state_vars.append(var)
                        continue
                state_vars.append(component.current_var)
        return state_vars

    def find_output_vars(self) -> List[Symbol]:
        """Find the output variables in the graph.

        Returns:
            List[Symbol]: List of output variables
        """
        self._ensure_varlists()

        output_vars = []
        for component in self.outputs.items:
            if isinstance(component, Meter) and component.output_var is not None:
                output_vars.append(component.output_var)
            elif getattr(component, "output_var", None) is not None:
                output_vars.append(component.output_var)
        return output_vars

    def find_input_vars(self) -> List[Symbol]:
        """Find the input variables in the graph.

        Returns:
            List[Symbol]: List of input variables
        """
        self._ensure_varlists()

        input_vars = []
        for component in self.inports.items:
            if isinstance(component, Source) and component.input_var is not None:
                input_vars.append(component.input_var)
            elif getattr(component, "input_var", None) is not None:
                input_vars.append(component.input_var)
        return input_vars

    @property
    def state_vars(self) -> List[Symbol]:
        """State variable symbols derived from the stateful components VarList."""
        return self.find_state_vars()

    @property
    def input_vars(self) -> List[Symbol]:
        """Input variable symbols derived from the input components VarList."""
        return self.find_input_vars()

    @property
    def output_vars(self) -> List[Symbol]:
        """Output variable symbols derived from the output components VarList."""
        return self.find_output_vars()
