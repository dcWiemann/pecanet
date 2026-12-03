import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple, List, Optional, Set
import networkx as nx
from pecanet.electrical.components import (
    Component,
    Resistor,
    Capacitor,
    Inductor,
    PowerSwitch,
    Diode,
    VoltageSource,
    CurrentSource,
    ElectricalJunction,
    Ammeter,
    Voltmeter,
)
from pecanet.control.model import ControlModel
from pecanet.control.blocks import ControlSource, Constant, OutPort
from pecanet.control.signal import ControlSignal
from pecanet.base.sim_info import SimInfo

class CircuitParser(ABC):
    """Abstract base class for circuit parsers that produce NetworkX graphs."""
    
    @abstractmethod
    def parse(self, circuit_data: Any) -> Tuple[nx.Graph, nx.MultiDiGraph]:
        """
        Parse circuit data into NetworkX graph and control graph structures.
        
        Args:
            circuit_data: Circuit description in the format supported by this parser
            
        Returns:
            Tuple[nx.Graph, nx.MultiDiGraph]: Electrical graph and control graph
        """
        pass


class ParserJson(CircuitParser):
    """Parser for JSON circuit descriptions that produces NetworkX graphs."""
    
    def __init__(self):
        """Initialize the parser with an empty directed graph."""
        self.graph = nx.MultiDiGraph()
        self.control_model = ControlModel(name="parser_control_model")
        self.components_list = []
        self.components_by_name: Dict[str, Component] = {}
        self.ground_node_ids: Set[str] = set()

    
    def parse(self, circuit_json: Dict[str, Any]) -> Tuple[nx.Graph, nx.MultiDiGraph]:
        """
        Parse JSON circuit description into NetworkX graph and control graph structures.
        
        Args:
            circuit_json: Dictionary containing circuit description with 'nodes' and 'edges'
            
        Returns:
            Tuple[nx.Graph, nx.MultiDiGraph]: Electrical graph and control graph
        """
        # Extract components and connections
        components = circuit_json["nodes"]
        connections = circuit_json["edges"]
        
        self.components_list = self._create_circuit_components(components)
        self.components_by_name = {component.name: component for component in self.components_list}
        self._create_electrical_model(connections, components)
        self._create_control_graph(components)
        
        return self.graph, self.control_model.graph
    

    def _create_circuit_components(self, components: list) -> List[Component]:
        """
        Create component objects from a list of component dictionaries (from JSON nodes).
        Returns a list of component objects in the same order as input.
        """
        self.ground_node_ids.clear()
        component_map = {
            "resistor": Resistor,
            "capacitor": Capacitor,
            "inductor": Inductor,
            "switch": PowerSwitch,
            "diode": Diode,
            "voltage-source": VoltageSource,
            "current-source": CurrentSource,
            "ammeter": Ammeter,
            "voltmeter": Voltmeter,
        }
        component_list = []
        for comp in components:
            comp_name = comp["id"]
            data = comp["data"]
            ctype = data.get("componentType")
            if ctype == "ground":
                self.ground_node_ids.add(comp_name)
                continue
            cls = component_map.get(ctype)
            if not cls:
                logging.warning(f"Unknown component type: {ctype} for id {comp_name}")
                continue
            kwargs = {"name": comp_name}
            if ctype == "resistor":
                kwargs["resistance"] = data.get("value")
            elif ctype == "capacitor":
                kwargs["capacitance"] = data.get("value")
                x_init = data.get("x_init")
                if x_init is not None:
                    kwargs["x_init"] = x_init
            elif ctype == "inductor":
                kwargs["inductance"] = data.get("value")
                x_init = data.get("x_init")
                if x_init is not None:
                    kwargs["x_init"] = x_init
            elif ctype == "voltage-source":
                # Use "voltage" field if present, otherwise "value" field for control-driven sources.
                value = data.get("voltage", data.get("value"))
                amplitude = data.get("amplitude")
                frequency = data.get("frequency")
                phase = data.get("phase")
                if value is not None:
                    kwargs["control_port_name"] = f"{comp_name}_port"
                else:
                    if amplitude is None:
                        amplitude = 0.0
                    kwargs["amplitude"] = amplitude
                    if frequency is not None:
                        kwargs["frequency"] = frequency
                    if phase is not None:
                        kwargs["phase"] = phase
            elif ctype == "current-source":
                # Use "current" field if present, otherwise "value" field for control-driven sources.
                value = data.get("current", data.get("value"))
                amplitude = data.get("amplitude")
                frequency = data.get("frequency")
                phase = data.get("phase")
                if value is not None:
                    kwargs["control_port_name"] = f"{comp_name}_port"
                else:
                    if amplitude is None:
                        amplitude = 0.0
                    kwargs["amplitude"] = amplitude
                    if frequency is not None:
                        kwargs["frequency"] = frequency
                    if phase is not None:
                        kwargs["phase"] = phase
            elif ctype == "switch":
                kwargs["switch_time"] = data.get("value")
            # Add more mappings as needed for other types
            component_list.append(cls(**kwargs))
        return component_list

    def _get_component(self, name: str) -> Optional[Component]:
        """Get a component by its name from the current parse context."""
        if name in self.components_by_name:
            return self.components_by_name[name]

        for component in self.components_list:
            if component.name == name:
                return component
        return None

    def _identify_electrical_nodes(self, connections: list) -> Tuple[Dict[Tuple[str, str], int], int, Optional[int]]:
        """
        Identify and map electrical nodes based on the given connections.

        This function processes the connections between components to determine
        which terminals are electrically connected, assigning a unique node number
        to each distinct electrical junction. It also handles merging of ground nodes.

        Args:
            connections (list): A list of connection dictionaries, each specifying
                the source and target components and their respective terminals.

        Returns:
            Tuple[Dict[Tuple[str, str], int], int, Optional[int]]: A tuple containing:
                - A dictionary mapping (component ID, terminal) pairs to node numbers.
                - The next available node number for new nodes.
                - The node number for the merged ground node, if any.
        """
        node_mapping = {}
        next_node_number = 1
        ground_node = None
        def _is_ground(component_name: str) -> bool:
            return component_name in self.ground_node_ids

        # Process all connections in two passes
        # First pass: handle all non-ground connections
        for conn in connections:
            source_name = conn["source"]
            target_name = conn["target"]
            
            # Skip ground connections for first pass
            if any(_is_ground(comp_name) for comp_name in [source_name, target_name]):
                continue

            source_key = (source_name, conn.get("sourceHandle"))
            target_key = (target_name, conn.get("targetHandle"))
            
            if source_key in node_mapping and target_key in node_mapping:
                # Both terminals already mapped - merge if different
                source_node = node_mapping[source_key]
                target_node = node_mapping[target_key]
                if source_node != target_node:
                    # Merge target_node into source_node
                    for key, node in list(node_mapping.items()):
                        if node == target_node:
                            node_mapping[key] = source_node
            elif source_key in node_mapping:
                # Source mapped, assign target to same node
                node_mapping[target_key] = node_mapping[source_key]
            elif target_key in node_mapping:
                # Target mapped, assign source to same node
                node_mapping[source_key] = node_mapping[target_key]
            else:
                # Neither mapped, create new node for both
                node_mapping[source_key] = next_node_number
                node_mapping[target_key] = next_node_number
                next_node_number += 1

        # Second pass: handle ground connections and merge with existing nodes
        for conn in connections:
            source_name = conn["source"]
            target_name = conn["target"]
            
            # Only process ground connections
            if not any(_is_ground(comp_name) 
                       for comp_name in [source_name, target_name]):
                continue

            source_key = (source_name, conn.get("sourceHandle"))
            target_key = (target_name, conn.get("targetHandle"))
            
            # Find which terminal is already mapped (non-ground terminal)
            existing_node = None
            if source_key in node_mapping:
                existing_node = node_mapping[source_key]
            elif target_key in node_mapping:
                existing_node = node_mapping[target_key]
            
            if existing_node is not None:
                # If we already have a ground node, merge the existing node with it
                if ground_node is not None:
                    # Merge existing_node into ground_node
                    for key, node in list(node_mapping.items()):
                        if node == existing_node:
                            node_mapping[key] = ground_node
                else:
                    # Use the existing node as the ground node
                    ground_node = existing_node
            else:
                # Neither terminal is mapped yet, create new ground node
                if ground_node is None:
                    ground_node = next_node_number
                    next_node_number += 1
            
            # Assign both terminals to ground node
            node_mapping[source_key] = ground_node
            node_mapping[target_key] = ground_node

        # Create nodes for unconnected terminals (excluding ground)
        for comp in self.components_list:
            comp_name = comp.name
            terminals = {"0", "1"}
            for terminal in terminals:
                key = (comp_name, terminal)
                if key not in node_mapping:
                    node_mapping[key] = next_node_number
                    next_node_number += 1

        return node_mapping, next_node_number, ground_node

    def _create_junctions(self, node_mapping: Dict[Tuple[str, str], int], ground_node: Optional[int]) -> Dict[int, ElectricalJunction]:
        """
        Create ElectricalJunction objects for each unique electrical node.

        Args:
            node_mapping (Dict[Tuple[str, str], int]): A dictionary mapping
                (component ID, terminal) pairs to node numbers.
            ground_node (Optional[int]): The node number of the ground node, if any.

        Returns:
            Dict[int, ElectricalJunction]: A dictionary mapping node numbers to their
            corresponding ElectricalJunction objects.
        """
        used_numbers = sorted(set(node_mapping.values()))
        number_map = {old: i + 1 for i, old in enumerate(used_numbers)}
        for key, value in node_mapping.items():
            node_mapping[key] = number_map[value]

        # Update ground_node to new numbering if it exists
        if ground_node is not None:
            ground_node = number_map[ground_node]

        junctions = {}
        for node_number in number_map.values():
            is_ground = (node_number == ground_node) if ground_node is not None else False
            junctions[node_number] = ElectricalJunction(name=node_number, is_ground=is_ground)

        return junctions

    def _add_nodes_and_edges(self, node_mapping: Dict[Tuple[str, str], int], junctions: Dict[int, ElectricalJunction]) -> None:
        """
        Add nodes and edges to the graph using the identified nodes and junctions.

        This function iterates over the circuit components, adding nodes to the
        graph for each junction and creating edges between nodes to represent
        the components. Ground nodes are represented via ElectricalJunction.is_ground
        rather than a dedicated component.

        Args:
            junctions (Dict[int, ElectricalJunction]): A dictionary mapping node numbers
                to ElectricalJunction objects, representing the electrical junctions.
        """
        def _initial_state(component: Component) -> Optional[bool]:
            if isinstance(component, (PowerSwitch, Diode)):
                return False
            return None

        for comp in self.components_list:
            comp_name = comp.name

            terminals = {}
            for terminal in ("0", "1"):
                key = (comp_name, terminal)
                if key in node_mapping:
                    terminals[terminal] = node_mapping[key]

            if "0" in terminals and "1" in terminals:
                source_node = str(terminals["0"])
                target_node = str(terminals["1"])

                if not self.graph.has_node(source_node):
                    elec_junction = junctions[int(source_node)]
                    self.graph.add_node(
                        source_node,
                        junction=elec_junction,
                        sim_info=SimInfo(name=f"junction_{elec_junction.name}",
                                         path=("junction", str(elec_junction.name)))
                    )
                if not self.graph.has_node(target_node):
                    elec_junction = junctions[int(target_node)]
                    self.graph.add_node(
                        target_node,
                        junction=elec_junction,
                        sim_info=SimInfo(name=f"junction_{elec_junction.name}",
                                         path=("junction", str(elec_junction.name)))
                    )

                self.graph.add_edge(
                    source_node,
                    target_node,
                    component=comp,
                    sim_info=SimInfo(name=comp.name, path=("component", comp.name),
                                     control_value=_initial_state(comp))
                )

    def _create_electrical_model(self, connections: list, components: list) -> None:
        """
        Create an electrical graph from the circuit connections and components.

        This function orchestrates the process of building a graph representation
        of the circuit by identifying electrical nodes, creating junctions, and
        adding nodes and edges to the graph. It ensures that all components and
        their connections are accurately represented in the graph structure.

        Args:
            connections (list): A list of connection dictionaries from JSON edges.
            components (list): A list of component dictionaries from JSON nodes.
        """
        node_mapping, next_node_number, ground_node = self._identify_electrical_nodes(connections)
        junctions = self._create_junctions(node_mapping, ground_node)
        self._add_nodes_and_edges(node_mapping, junctions)

        # Add ground node to the graph
        if ground_node is None:
            # Find the node with the most components (edges) connected to it
            node_degrees = self.graph.degree()
            max_degree_node = max(node_degrees, key=lambda x: x[1])[0]
            ground_node = int(max_degree_node)
            # Assign is_ground = True to the node with the most connections
            junctions[ground_node].is_ground = True

    def _create_control_graph(self, components: List[Dict[str, Any]]) -> None:
        """
        Create control graph from source components with numeric or expression values.

        Voltage/current sources with numeric values use Constant blocks to provide
        evaluatable control sources; non-numeric values use ControlSource blocks.

        Args:
            components: List of component dictionaries from JSON nodes
        """
        for comp_dict in components:
            comp_name = comp_dict["id"]
            data = comp_dict["data"]
            comp_type = data.get("componentType")
            
            # Only process voltage and current sources
            if comp_type not in ["voltage-source", "current-source"]:
                continue

            if comp_type == "voltage-source":
                value = data.get("voltage", data.get("value"))
            else:
                value = data.get("current", data.get("value"))
            if value is None:
                continue
                
            # Create control signal from value
            signal_name = f"{comp_name}_signal"
            signal = ControlSignal(signal_name, value)
            
            # Create control port for the source
            port_name = f"{comp_name}_port"
            # Get the component to access its input_var
            component = self._get_component(comp_name)
            if component and hasattr(component, 'input_var'):
                # Assign port name to the component
                component.control_port_name = port_name
                
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    signal_source = Constant(
                        name=f"{comp_name}_signal_source",
                        outport_names=[f"{comp_name}_out"],
                        value=value,
                    )
                else:
                    signal_source = ControlSource(
                        name=f"{comp_name}_signal_source",
                        outport_names=[f"{comp_name}_out"],
                    )
                port_block = OutPort(name=port_name)
                self.control_model.add_block([signal_source, port_block])

                # Connect signal to port (1:1 mapping for now)
                self.control_model.connect(
                    from_block=signal_source,
                    from_outport=0,
                    to_block=port_block,
                    to_inport=0,
                    signal=signal,
                )
