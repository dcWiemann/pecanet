import pytest
import json
import networkx as nx
from pecanet.electrical import (
    ElectricalModel,
    PowerSwitch,
    Resistor,
    Capacitor,
    Inductor,
    VoltageSource,
    Diode,
    Voltmeter,
)
from pecanet.io import ParserJson
from pecanet.electrical.sim_info import ElectricalSimInfo
from pecanet.base import SimInfo


def create_simple_test_circuit():
    """Create a simple test circuit with 3 nodes and 2 resistors."""
    circuit_json = {
        "nodes": [
            {
                "id": "R1",
                "data": {
                    "componentType": "resistor",
                    "value": 10.0
                }
            },
            {
                "id": "R2",
                "data": {
                    "componentType": "resistor", 
                    "value": 20.0
                }
            },
            {
                "id": "GND",
                "data": {
                    "componentType": "ground"
                }
            }
        ],
        "edges": [
            {
                "source": "R1",
                "target": "R2",
                "sourceHandle": "1",
                "targetHandle": "0"
            },
            {
                "source": "R2",
                "target": "GND",
                "sourceHandle": "1",
                "targetHandle": "0"
            }
        ]
    }
    
    parser = ParserJson()
    graph, control_graph = parser.parse(circuit_json)
    return graph


def test_electrical_model_initialization():
    """Test basic initialization of ElectricalModel."""
    graph = create_simple_test_circuit()
    electrical_model = ElectricalModel("test_electrical_model", graph)

    # Check initial state before initialize() is called
    assert electrical_model.graph is graph
    assert electrical_model.n_phases == 1
    assert electrical_model.initialized is False
    assert electrical_model.incidence_matrix is None
    # Note: components, junctions, switches are now lazy-evaluated properties
    # that auto-initialize when accessed, so check private attributes instead
    assert getattr(electrical_model, '_components', None) is None
    assert getattr(electrical_model, '_junctions', None) is None


def test_electrical_model_submodels_keyword():
    """`submodels=` sets the Model field; with extra="allow", a keyword the field does not match
    would be kept as an extra attribute instead."""
    child = ElectricalModel("child")
    parent = ElectricalModel("parent", submodels=[child])
    assert parent.submodels == [child]
    assert "submodels" not in parent.model_extra
    assert ElectricalModel("no_children").submodels == []


def test_electrical_model_initialize():
    """Test initialization method of ElectricalModel."""
    graph = create_simple_test_circuit()
    electrical_model = ElectricalModel("test_electrical_model", graph)
    
    # Initialize
    electrical_model.initialize()
    
    # Check that initialization completed
    assert electrical_model.initialized is True
    assert electrical_model.incidence_matrix is not None
    assert electrical_model.junctions is not None
    assert electrical_model.components is not None


def test_initialize_attaches_elec_sim_info():
    """ElectricalModel.initialize attaches ElectricalSimInfo to Components and Junctions with model-scoped paths."""
    graph = create_simple_test_circuit()
    # Force legacy SimInfo on a Component and Junction to ensure they are overwritten
    _, _, edge_data = next(iter(graph.edges(data=True)))
    component = edge_data["component"]
    component.sim_info = SimInfo(name="custom_component", path="legacy", control_value=True)

    _, node_data = next(iter(graph.nodes(data=True)))
    junction = node_data["junction"]
    junction.sim_info = SimInfo(name="custom_junction", path="legacy", control_value=True)

    electrical_model = ElectricalModel("test_electrical_model", graph, n_phases=3)
    electrical_model.initialize()

    # Verify sim_info is attached to Junction objects
    junction_sim_infos = [j.sim_info for j in electrical_model.junctions.items]
    assert all(isinstance(info, ElectricalSimInfo) for info in junction_sim_infos)
    assert {info.path for info in junction_sim_infos} == {("test_electrical_model",)}
    assert {info.n_phases for info in junction_sim_infos} == {3}
    expected_junction_names = {f"junction_{j.name}" for j in electrical_model.junctions.items}
    assert {info.name for info in junction_sim_infos} == expected_junction_names
    assert all(info.control_value is None for info in junction_sim_infos)

    # Verify sim_info is attached to Component objects
    component_sim_infos = [c.sim_info for c in electrical_model.components.items]
    assert all(isinstance(info, ElectricalSimInfo) for info in component_sim_infos)
    assert {info.path for info in component_sim_infos} == {("test_electrical_model",)}
    assert {info.n_phases for info in component_sim_infos} == {3}
    expected_component_names = {c.name for c in electrical_model.components.items}
    assert {info.name for info in component_sim_infos} == expected_component_names
    # Resistors default to no runtime control, so legacy True should be overwritten
    assert all(info.control_value is None for info in component_sim_infos)


def test_initialize_rejects_duplicate_component_names():
    from pecanet.electrical import ElectricalJunction, Resistor

    graph = nx.MultiDiGraph()
    graph.add_node(1, junction=ElectricalJunction(name=1))
    graph.add_node(2, junction=ElectricalJunction(name=2))

    r1 = Resistor("R1", 10.0)
    graph.add_edge(1, 2, component=r1)
    graph.add_edge(2, 1, component=r1)  # Duplicate component name within the model

    electrical_model = ElectricalModel("test_electrical_model", graph)
    with pytest.raises(ValueError, match="Duplicate component name 'R1'"):
        electrical_model.initialize()


def test_initialize_rejects_duplicate_junction_names():
    from pecanet.electrical import ElectricalJunction, Resistor

    graph = nx.MultiDiGraph()
    shared_junction = ElectricalJunction(name=1)
    graph.add_node("a", junction=shared_junction)
    graph.add_node("b", junction=shared_junction)
    graph.add_edge("a", "b", component=Resistor("R1", 10.0))

    electrical_model = ElectricalModel("test_electrical_model", graph)
    with pytest.raises(ValueError, match="Duplicate junction name '1'"):
        electrical_model.initialize()


def test_compute_incidence_matrix():
    """Test computation of incidence matrix."""
    graph = create_simple_test_circuit()
    electrical_model = ElectricalModel("test_electrical_model", graph)
    
    incidence_matrix = electrical_model.compute_incidence_matrix()
    
    # Check matrix dimensions (3 nodes including ground, 2 components)
    assert incidence_matrix.shape == (3, 2)
    
    # Check that matrix is numeric
    import numpy as np
    assert isinstance(incidence_matrix, np.ndarray)

    # Check matrix values (should be -1, 0, or 1), one +1 and one -1 per component
    unique_values = set(incidence_matrix.flatten())
    assert unique_values.issubset({-1.0, 0.0, 1.0})
    assert np.all(incidence_matrix.sum(axis=0) == 0)


def test_varlists_are_populated_and_ordered():
    """Test VarLists contents and alignment."""
    graph = create_simple_test_circuit()
    electrical_model = ElectricalModel("test_electrical_model", graph)
    electrical_model.initialize()

    # Junction VarList
    assert electrical_model.junctions is not None
    assert len(electrical_model.junctions.items) == 3
    assert sum(j.is_ground for j in electrical_model.junctions.items) == 1

    # Component VarList
    assert electrical_model.components is not None
    component_names = [comp.name for comp in electrical_model.components.items]
    assert component_names == ["R1", "R2"]

    # Subsets derived from components
    assert len(electrical_model.components.switches) == 0
    assert len(electrical_model.components.diodes) == 0
    assert len(electrical_model.components.input_items) == 0
    assert len(electrical_model.components.output_items) == 0
    assert len(electrical_model.components.state_items) == 0

def test_varlists_subset_membership():
    """VarLists correctly group switches, diodes, inputs, outputs, and states."""
    em = ElectricalModel("test_electrical_model")
    em.add_node(0, is_ground=True)
    em.add_node(1)
    em.add_node(2)
    em.add_node(3)

    v1 = VoltageSource("V1", voltage=None, control_port_name="V1_port")
    r1 = Resistor("R1", resistance=10.0)
    c1 = Capacitor("C1", capacitance=1e-6)
    d1 = Diode("D1")
    s1 = PowerSwitch("S1", switch_time=0.5)
    vm1 = Voltmeter(name="VM1", control_port_name="VM1_port")

    em.add_component(v1, [1, 0])
    em.add_component(r1, [1, 2])
    em.add_component(c1, [2, 0])
    em.add_component(d1, [2, 3])
    em.add_component(s1, [3, 0])
    em.add_component(vm1, [1, 0])

    em.initialize()

    component_names = [comp.name for comp in em.components.items]
    assert sorted(component_names) == sorted(["V1", "R1", "C1", "D1", "S1", "VM1"])
    assert [comp.name for comp in em.components.switches] == ["S1"]
    assert [comp.name for comp in em.components.diodes] == ["D1"]
    assert [comp.name for comp in em.components.input_items] == ["V1"]
    assert [comp.name for comp in em.components.output_items] == ["VM1"]
    assert [comp.name for comp in em.components.state_items] == ["C1"]
    assert [comp.name for comp in em.inports.items] == ["V1"]
    assert [comp.name for comp in em.outports.items] == ["VM1"]

def test_initial_state_values_use_component_x_init():

    em = ElectricalModel("test_initial_states")
    em.add_node(0, is_ground=True)
    em.add_node(1)
    em.add_node(2)

    l1 = Inductor("L_init", inductance=1e-3, x_init=0.25)
    c1 = Capacitor("C_init", capacitance=2e-6, x_init=-1.5)

    em.add_component(l1, [1, 0])
    em.add_component(c1, [2, 0])

    em.initialize()

    assert list(em.components.state_vars) == [l1.current_var[0], c1.voltage_var[0]]
    assert em.x_init == pytest.approx([0.25, -1.5])
    assert not hasattr(em, "initial_state_values")


def test_find_switches_empty():
    """Test finding switches in circuit with no switches."""
    graph = create_simple_test_circuit()
    electrical_model = ElectricalModel("test_electrical_model", graph)
    
    switches = electrical_model.find_switches()
    
    # Should find no switches
    assert len(switches) == 0
    assert switches == []


def test_find_switches_with_switch():
    """Test finding switches in circuit with switches."""
    # Load circuit with switches
    parser = ParserJson()
    with open('test_data/DaeModel_meters.json', 'r') as f:
        circuit_json = json.load(f)
    graph, _ = parser.parse(circuit_json)
    
    electrical_model = ElectricalModel("test_electrical_model", graph)
    switches = electrical_model.find_switches()
    
    # Should find switches
    assert len(switches) > 0
    assert all(isinstance(switch, PowerSwitch) for switch in switches)


def test_initialize_sets_all_properties():
    """Test that initialize() properly sets all properties."""
    graph = create_simple_test_circuit()
    electrical_model = ElectricalModel("test_electrical_model", graph)
    
    # Initialize
    electrical_model.initialize()
    
    # Verify all properties are set
    assert electrical_model.incidence_matrix is not None
    assert electrical_model.junctions is not None
    assert electrical_model.components is not None
    assert electrical_model.initialized is True
    
    # Verify properties have expected types
    assert hasattr(electrical_model.incidence_matrix, 'shape')  # Matrix-like
    from pecanet.base import VarList
    assert isinstance(electrical_model.junctions, VarList)
    assert isinstance(electrical_model.components, VarList)


def test_multiple_initializations():
    """Test that multiple calls to initialize() don't cause issues."""
    graph = create_simple_test_circuit()
    electrical_model = ElectricalModel("test_electrical_model", graph)
    
    # Initialize multiple times
    electrical_model.initialize()
    first_incidence_matrix = electrical_model.incidence_matrix
    
    electrical_model.initialize()
    second_incidence_matrix = electrical_model.incidence_matrix
    
    # Should get consistent results
    assert electrical_model.initialized is True
    # Matrices should be equivalent (though potentially different objects)
    assert first_incidence_matrix.shape == second_incidence_matrix.shape


def test_electrical_model_integration():
    """Test ElectricalModel integration with more complex circuit."""
    # Load a more complex circuit
    parser = ParserJson()
    with open('test_data/DaeModel_circuit_var_solution.json', 'r') as f:
        circuit_json = json.load(f)
    graph, _ = parser.parse(circuit_json)
    
    electrical_model = ElectricalModel("test_electrical_model", graph)
    electrical_model.initialize()
    
    # Verify initialization worked
    assert electrical_model.initialized is True
    
    # Check dimensions make sense
    n_nodes = len(list(graph.nodes()))
    n_edges = len(list(graph.edges()))
    
    assert electrical_model.incidence_matrix.shape[0] == n_nodes
    assert electrical_model.incidence_matrix.shape[1] == n_edges
    assert len(electrical_model.junctions.items) == n_nodes
    assert len(electrical_model.components.items) == n_edges


# Tests for new programmatic API

def test_electrical_model_empty_constructor():
    """Test ElectricalModel can be created without graph parameter."""

    em = ElectricalModel("test_electrical_model")
    assert em.graph is not None
    assert isinstance(em.graph, nx.MultiDiGraph)
    assert len(em.graph.nodes()) == 0
    assert len(em.graph.edges()) == 0


def test_add_node_basic():
    """Test adding nodes to empty ElectricalModel."""

    em = ElectricalModel("test_electrical_model")

    # Add regular node
    em.add_node(1)
    assert 1 in em.graph.nodes()
    assert em.graph.nodes[1]['junction'].name == 1
    assert em.graph.nodes[1]['junction'].is_ground == False

    # Add ground node
    em.add_node(0, is_ground=True)
    assert 0 in em.graph.nodes()
    assert em.graph.nodes[0]['junction'].name == 0
    assert em.graph.nodes[0]['junction'].is_ground == True


def test_add_node_rejects_duplicate_names():

    em = ElectricalModel("test_electrical_model")
    em.add_node(1)

    with pytest.raises(ValueError, match="Junction name '1' already exists"):
        em.add_node(1)


def test_add_component_list_format():
    """Test adding components with list format terminals."""
    from pecanet.electrical import Resistor

    em = ElectricalModel("test_electrical_model")
    R1 = Resistor('R1', 10)

    # Add component with list format
    em.add_component(R1, [1, 0])

    # Check nodes were auto-created
    assert 1 in em.graph.nodes()
    assert 0 in em.graph.nodes()

    # Check edge was created
    assert em.graph.has_edge(1, 0)
    edge_data = em.graph.get_edge_data(1, 0)
    assert len(edge_data) == 1  # One edge between these nodes
    assert edge_data[0]['component'] == R1


def test_add_component_rejects_duplicate_names():
    from pecanet.electrical import Resistor

    em = ElectricalModel("test_electrical_model")
    R1 = Resistor('R1', 10)
    em.add_component(R1, [1, 0])

    with pytest.raises(ValueError, match="Component name 'R1' already exists"):
        em.add_component(R1, [2, 0])


def test_add_component_kwargs_format():
    """Test adding components with named terminal arguments."""
    from pecanet.electrical import Capacitor

    em = ElectricalModel("test_electrical_model")
    C1 = Capacitor('C1', 1e-4)

    # Add component with named terminals
    em.add_component(C1, p=3, n=0)

    # Check nodes were auto-created
    assert 3 in em.graph.nodes()
    assert 0 in em.graph.nodes()

    # Check edge was created
    assert em.graph.has_edge(3, 0)
    edge_data = em.graph.get_edge_data(3, 0)
    assert edge_data[0]['component'] == C1


def test_component_positional_constructors():
    """Test component constructors with positional arguments."""
    from pecanet.electrical import Resistor, Capacitor, Inductor, VoltageSource, Diode

    # Test Resistor
    R1 = Resistor('R1', 10)
    assert R1.name == 'R1'
    assert R1.resistance == 10

    # Test Capacitor
    C1 = Capacitor('C1', 1e-4)
    assert C1.name == 'C1'
    assert C1.capacitance == 1e-4

    # Test Inductor
    L1 = Inductor('L1', 1e-2)
    assert L1.name == 'L1'
    assert L1.inductance == 1e-2

    # Test VoltageSource
    V1 = VoltageSource('V1', 12)
    assert V1.name == 'V1'
    assert V1.voltage == 12

    # Test Diode
    D1 = Diode('D1')
    assert D1.name == 'D1'
    D1.set_sim_info(ElectricalSimInfo(name="D1", path=("test",), control_value=False))
    assert D1.equation() == D1.current_var  # Default behavior when off


def test_programmatic_api_example():
    """Test complete example matching API documentation."""
    from pecanet.electrical import Resistor, Capacitor, VoltageSource, Inductor, Diode

    # Create model and components
    em = ElectricalModel("test_electrical_model")

    R1 = Resistor('R1', 10)
    C1 = Capacitor('C1', 1e-4)
    V1 = VoltageSource('V1', 12)
    L1 = Inductor('L1', 1e-2)
    D1 = Diode('D1')

    # Build circuit
    em.add_node(0, is_ground=True)
    em.add_component(V1, [1, 0])
    em.add_component(L1, [2, 3])
    em.add_component(R1, [3, 0])
    em.add_component(C1, p=3, n=0)
    em.add_component(D1, [0, 2])

    # Verify structure
    assert len(em.graph.nodes()) == 4  # nodes 0, 1, 2, 3
    assert len(em.graph.edges()) == 5  # 5 components

    # Check ground node
    assert em.graph.nodes[0]['junction'].is_ground == True

    # Check components are connected correctly
    assert em.graph.has_edge(1, 0)  # V1
    assert em.graph.has_edge(2, 3)  # L1
    assert em.graph.has_edge(3, 0)  # R1
    assert em.graph.has_edge(3, 0)  # C1 (parallel to R1)
    assert em.graph.has_edge(0, 2)  # D1


def test_backward_compatibility():
    """Test that existing graph-based constructor still works."""

    # Create graph manually (old way)
    graph = create_simple_test_circuit()
    em = ElectricalModel("test_electrical_model", graph)

    # Should still work
    assert em.graph is not None
    assert len(em.graph.nodes()) > 0
    assert len(em.graph.edges()) > 0


def test_x_init_follows_the_state_vars_component_by_component_and_phase_by_phase():
    """ElectricalModel.x_init holds one value per state, in the order of components.state_vars."""
    em = ElectricalModel("two_phase_initial_states", n_phases=2)
    em.add_node(0, is_ground=True)
    em.add_node(1)
    em.add_node(2)
    c1 = Capacitor("C1", capacitance=1e-6, x_init=[3.0, 4.0])
    l1 = Inductor("L1", inductance=1e-3, x_init=[1.0, 2.0])
    l2 = Inductor("L2", inductance=1e-3)  # no x_init: starts at zero
    em.add_component(Resistor("R1", resistance=1.0), [1, 2])
    em.add_component(c1, [2, 0])
    em.add_component(l1, [1, 0])
    em.add_component(l2, [2, 1])
    em.initialize()

    value_of = {}
    for component, values in ((c1, [3.0, 4.0]), (l1, [1.0, 2.0]), (l2, [0.0, 0.0])):
        value_of.update(zip(component.state_var, values))
    assert len(em.components.state_vars) == 6
    assert em.x_init == [value_of[var] for var in em.components.state_vars]
