import pytest
import json
import networkx as nx
from pecanet.io import ParserJson
from pecanet.electrical import (
    Resistor,
    Capacitor,
    Inductor,
    PowerSwitch,
    VoltageSource,
    Component,
    CurrentSource,
    Diode,
    Ammeter,
    Voltmeter,
    ElectricalJunction,
)
from pecanet.control import ControlModel, ControlSignal

def load_test_file(filename: str) -> dict:
    """Load a test circuit file from the test_data directory."""
    with open(f"test_data/{filename}", "r") as f:
        return json.load(f)

def get_component_by_name(graph: nx.MultiDiGraph, name: str):
    for _, _, data in graph.edges(data=True):
        comp = data.get("component")
        if comp is not None and getattr(comp, "name", None) == name:
            return comp
    return None

def print_graph(graph, title="Graph Structure"):
    """Helper function to print graph structure."""
    print(f"\n=== {title} ===")
    print("\nNodes:", graph.nodes)
        # Print detailed node information
    print("\nDetailed Node Information:")
    for node in graph.nodes:
        print(f"Node {node}: {graph.nodes[node]}")
        
    print("\nEdges:", graph.edges)
    print("\nDetailed Edge Information:")
    for u, v, d in graph.edges(data=True):
        comp = d["component"]
        print(f"\n  {u} -> {v}:")
        print(f"    Component Type: {comp.__class__.__name__}")
        print(f"    Component ID: {comp.name}")
        # Print component-specific attributes
        if hasattr(comp, "resistance"):
            print(f"    Resistance: {comp.resistance}")
        if hasattr(comp, "capacitance"):
            print(f"    Capacitance: {comp.capacitance}")
        if hasattr(comp, "inductance"):
            print(f"    Inductance: {comp.inductance}")
        if hasattr(comp, "voltage"):
            print(f"    Voltage: {comp.voltage}")
        if hasattr(comp, "current"):
            print(f"    Current: {comp.current}")

def test_parser_json_creates_correct_graph():
    """Test parsing a complex circuit from JSON file into an electrical graph."""
    # Load the test circuit
    with open("test_data/parser_nodes.json", "r") as f:
        circuit_json = json.load(f)
    
    # Create parser and parse circuit
    parser = ParserJson()
    graph, control_graph = parser.parse(circuit_json)
    print_graph(graph, "Complex Circuit")
    
    # Print node mapping for debugging
    print("\nComponent Connections:")
    for conn in circuit_json["edges"]:
        print(f"  {conn['source']}:{conn['sourceHandle']} -> {conn['target']}:{conn['targetHandle']}")
    
    # Check that we have the correct number of nodes (electrical junctions)
    # We expect 6 electrical junctions:
    # 1. V2 top/S2 left
    # 2. S2 right/R7 left
    # 3. R7 right/C4 top/L2 left
    # 4. V2 bottom/C4 bottom/GND1/GND2 (merged ground node)
    # 5. L2 right
    # 6. R8/C5 connection point
    assert len(graph.nodes) == 6
    
    # Check node attributes
    for node in graph.nodes:
        assert "junction" in graph.nodes[node]  # Check for junction attribute
        # Verify nodes are numbered sequentially
        assert node.isdigit()
        assert 1 <= int(node) <= 6
    
    # Check that we have the correct number of edges (components)
    # We expect 7 edges (one for each two-terminal component)
    assert len(graph.edges) == 7
    
    # Check that all nodes are connected (no isolated nodes)
    assert nx.is_connected(graph.to_undirected())
    
    # Check component types in edges
    # Find edges with specific components by checking edge attributes
    voltage_source_edges = [(u, v) for u, v, d in graph.edges(data=True) 
                           if isinstance(d["component"], VoltageSource)]
    assert len(voltage_source_edges) == 1  # One voltage source
    
    resistor_edges = [(u, v) for u, v, d in graph.edges(data=True) 
                     if isinstance(d["component"], Resistor)]
    assert len(resistor_edges) == 2  # Two resistors (R7, R8)
    
    capacitor_edges = [(u, v) for u, v, d in graph.edges(data=True) 
                      if isinstance(d["component"], Capacitor)]
    assert len(capacitor_edges) == 2  # Two capacitors (C4, C5)
    
    inductor_edges = [(u, v) for u, v, d in graph.edges(data=True) 
                     if isinstance(d["component"], Inductor)]
    assert len(inductor_edges) == 1  # One inductor
    
    switch_edges = [(u, v) for u, v, d in graph.edges(data=True) 
                   if isinstance(d["component"], PowerSwitch)]
    assert len(switch_edges) == 1  # One switch


def test_parser_networkx_all_components() -> None:
    """
    Test ParserJson from parser_networkx.py with a circuit containing all supported components.
    
    Given:
        - A circuit description in JSON format containing all supported components
        - The circuit contains voltage source, resistor, inductor, capacitor, ground, and switch
        
    When:
        - The circuit is parsed by ParserJson
        
    Then:
        - All components are correctly created with their proper types and values
        - The graph structure is properly initialized
        
    Raises:
        AssertionError: If any validation check fails
        Exception: If parsing fails
    """
    # Load test circuit
    circuit_data = load_test_file("parser_all_components.json")
    
    # Create parser instance
    parser = ParserJson()
    
    # Parse circuit data
    graph, control_graph = parser.parse(circuit_data)
    print_graph(graph, "All Components Test")
    
    # Get the created components
    components = graph.edges(data=True)

    # Verify graph is initialized
    assert isinstance(graph, nx.MultiDiGraph), "Parser should return a directed graph"
    
    # Verify we have the expected number of components
    assert len(components) == 9, "Should have 9 components (Vin, Iin, S, D, R, C, L, Am, Vm)"
    
    type_list = ['VoltageSource', 'CurrentSource', 'PowerSwitch', 'Diode', 'Resistor', 'Capacitor', 'Inductor', 'Ammeter', 'Voltmeter']
    
    # Verify that the components are of the correct type
    for comp in components:
        assert isinstance(comp[2]['component'], Component), "Component should be of type Component"
    
    # Create a mapping from type names to actual component classes
    component_type_map = {
        'VoltageSource': VoltageSource,
        'CurrentSource': CurrentSource,
        'PowerSwitch': PowerSwitch,
        'Diode': Diode,
        'Resistor': Resistor,
        'Capacitor': Capacitor,
        'Inductor': Inductor,
        'Ammeter': Ammeter,
        'Voltmeter': Voltmeter
    }

    # Verify that each type appears exactly once
    for t in type_list:
        count = 0  # Initialize count for each type
        for comp in components:
            if isinstance(comp[2]['component'], component_type_map[t]):
                count += 1
        assert count == 1, f"Component type {t} should appear exactly once"


def test_parser_applies_x_init_for_stateful_components() -> None:
    parser = ParserJson()
    circuit_data = {
        "nodes": [
            {"id": "C1", "data": {"componentType": "capacitor", "value": 1.0, "x_init": 2.5}},
            {"id": "L1", "data": {"componentType": "inductor", "value": 2.0, "x_init": -0.5}},
            {"id": "GND", "data": {"componentType": "ground"}},
        ],
        "edges": [
            {"source": "C1", "target": "GND", "sourceHandle": "1", "targetHandle": "0"},
            {"source": "L1", "target": "GND", "sourceHandle": "1", "targetHandle": "0"},
        ],
    }

    graph, _ = parser.parse(circuit_data)
    components = {data["component"].name: data["component"] for _, _, data in graph.edges(data=True)}

    assert components["C1"].x_init.shape == (1, 1)
    assert components["C1"].x_init[0, 0] == pytest.approx(2.5)
    assert components["L1"].x_init.shape == (1, 1)
    assert components["L1"].x_init[0, 0] == pytest.approx(-0.5)


def test_parser_networkx_has_ground_node() -> None:
    """Test that the parser creates a ground node."""
    # Load test circuit
    circuit_data = load_test_file("parser_no_ground_node.json")

    # Create parser instance
    parser = ParserJson()

    # Parse circuit data
    graph, control_graph = parser.parse(circuit_data)
    print_graph(graph, "No Ground Node Test")

    nodes = graph.nodes(data=True)
    count = 0
    for node in nodes:
        assert isinstance(node[1]['junction'], ElectricalJunction), "Node should be an instance of ElectricalJunction"
        if node[1]['junction'].is_ground:
            # Ground nodes have is_ground=True; voltage_var requires sim_info which is
            # only attached when ElectricalModel.initialize() is called
            count += 1
    assert count == 1, "Should have exactly one ground node"

def test_parser_creates_control_graph():
    """Test that parser creates control graph from sources with values."""
    # Create test circuit with voltage source having a value
    circuit_data = {
        "nodes": [
            {"id": "V1", "data": {"componentType": "voltage-source", "value": 12.0}},
            {"id": "R1", "data": {"componentType": "resistor", "value": 100}},
            {"id": "GND", "data": {"componentType": "ground"}}
        ],
        "edges": [
            {"source": "V1", "target": "R1", "sourceHandle": "positive", "targetHandle": "left"},
            {"source": "R1", "target": "GND", "sourceHandle": "right", "targetHandle": "terminal"},
            {"source": "GND", "target": "V1", "sourceHandle": "terminal", "targetHandle": "negative"}
        ]
    }

    parser = ParserJson()
    graph, control_graph = parser.parse(circuit_data)

    # Verify control graph was created
    assert isinstance(control_graph, nx.MultiDiGraph)
    control_model = ControlModel("test_parser_control_model", control_graph)
    
    # Should have one control port block for the voltage source
    ports = control_model.port_blocks()
    assert len(ports) == 1
    assert "V1_port" in ports
    
    # Port should have exactly one driving signal edge
    in_edges = list(control_graph.in_edges("V1_port", keys=True, data=True))
    assert len(in_edges) == 1
    _, _, edge_key, edge_data = in_edges[0]
    assert edge_key == "V1_signal"
    assert isinstance(edge_data.get("signal"), ControlSignal)
    
    # Verify signal value
    signal = edge_data["signal"]
    assert signal.evaluate(0.0) == 12.0
    assert signal.evaluate(5.0) == 12.0  # Constant value
    
    # Verify component has control_port_name set
    v_source = get_component_by_name(graph, "V1")
    assert v_source is not None
    assert v_source.control_port_name == "V1_port"

def test_parser_control_graph_multiple_sources():
    """Test control graph creation with multiple sources."""
    circuit_data = {
        "nodes": [
            {"id": "V1", "data": {"componentType": "voltage-source", "value": 5.0}},
            {"id": "I1", "data": {"componentType": "current-source", "value": 0.1}},
            {"id": "V2", "data": {"componentType": "voltage-source"}},  # No value field
            {"id": "R1", "data": {"componentType": "resistor", "value": 50}},
            {"id": "GND", "data": {"componentType": "ground"}}
        ],
        "edges": [
            {"source": "V1", "target": "R1", "sourceHandle": "positive", "targetHandle": "left"},
            {"source": "R1", "target": "I1", "sourceHandle": "right", "targetHandle": "negative"},
            {"source": "I1", "target": "V2", "sourceHandle": "positive", "targetHandle": "negative"},
            {"source": "V2", "target": "GND", "sourceHandle": "positive", "targetHandle": "terminal"},
            {"source": "GND", "target": "V1", "sourceHandle": "terminal", "targetHandle": "negative"}
        ]
    }

    parser = ParserJson()
    graph, control_graph = parser.parse(circuit_data)
    control_model = ControlModel("test_parser_control_model", control_graph)

    # Should have ports only for sources with values
    ports = control_model.port_blocks()
    assert len(ports) == 2
    assert "V1_port" in ports
    assert "I1_port" in ports
    assert "V2_port" not in ports  # No value provided

    # Verify driving signal edges exist for each port
    v1_in = list(control_graph.in_edges("V1_port", keys=True, data=True))
    i1_in = list(control_graph.in_edges("I1_port", keys=True, data=True))
    assert len(v1_in) == 1
    assert len(i1_in) == 1
    assert v1_in[0][3]["signal"].evaluate(0.0) == 5.0
    assert i1_in[0][3]["signal"].evaluate(0.0) == 0.1

def test_parser_control_graph_no_sources_with_values():
    """Test control graph when no sources have values."""
    circuit_data = {
        "nodes": [
            {"id": "V1", "data": {"componentType": "voltage-source"}},  # No value field
            {"id": "R1", "data": {"componentType": "resistor", "value": 100}},
            {"id": "GND", "data": {"componentType": "ground"}}
        ],
        "edges": [
            {"source": "V1", "target": "R1", "sourceHandle": "positive", "targetHandle": "left"},
            {"source": "R1", "target": "GND", "sourceHandle": "right", "targetHandle": "terminal"},
            {"source": "GND", "target": "V1", "sourceHandle": "terminal", "targetHandle": "negative"}
        ]
    }

    parser = ParserJson()
    graph, control_graph = parser.parse(circuit_data)

    # Voltage source should default to a fixed zero amplitude when no value is provided
    v_source = get_component_by_name(graph, "V1")
    assert v_source is not None
    assert v_source.voltage == 0.0
    
    # Control graph should be empty since no "value" field was provided
    assert len(control_graph.nodes) == 0
    assert len(control_graph.edges) == 0


def test_parser_does_not_execute_code_in_source_value(tmp_path):
    """A source value from a circuit file is an expression in t, never Python code."""
    marker = tmp_path / "executed"
    test_circuit = load_test_file("control_sources_V_LCR.json")
    sources = [
        node for node in test_circuit["nodes"]
        if node.get("data", {}).get("componentType") == "voltage-source"
    ]
    assert sources
    sources[0]["data"]["value"] = f"__import__('pathlib').Path('{marker}').touch()"

    with pytest.raises(ValueError, match="Cannot parse expression"):
        ParserJson().parse(test_circuit)

    assert not marker.exists()
