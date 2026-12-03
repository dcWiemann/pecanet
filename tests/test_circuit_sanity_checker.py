"""
Tests for the circuit sanity checker module.
"""

import pytest
import networkx as nx
from pecanet.electrical import (
    VoltageSource,
    CurrentSource,
    Resistor,
    Capacitor,
    Inductor,
    PowerSwitch,
    Diode,
    ElectricalJunction,
    Ammeter,
    Voltmeter,
    CircuitTopologyError,
    ElectricalModel,
)
from pecanet.electrical.sanity_checker import CircuitSanityChecker
from pecanet.electrical.sim_info import ElectricalSimInfo
from pecanet.base import SimInfo

@pytest.fixture
def basic_graph():
    """Create a basic graph for testing."""
    graph = nx.MultiDiGraph()
    
    # Create junctions
    j1 = ElectricalJunction(name=1, is_ground=False)
    j2 = ElectricalJunction(name=2, is_ground=False) 
    j3 = ElectricalJunction(name=3, is_ground=True)
    
    # Add nodes
    graph.add_node("1", junction=j1)
    graph.add_node("2", junction=j2)
    graph.add_node("3", junction=j3)
    
    return graph

class TestComponentAttributes:
    """Test component is_short_circuit and is_open_circuit attributes."""
    
    def test_resistor_attributes(self):
        r_normal = Resistor(name="R1", resistance=100.0)
        assert not r_normal.is_short_circuit()
        assert not r_normal.is_open_circuit()
        
        r_short = Resistor(name="R2", resistance=0.0)
        assert r_short.is_short_circuit()
        assert not r_short.is_open_circuit()
        
        r_open = Resistor(name="R3", resistance=float('inf'))
        assert not r_open.is_short_circuit()
        assert r_open.is_open_circuit()
    
    def test_capacitor_attributes(self):
        c_normal = Capacitor(name="C1", capacitance=1e-6)
        assert not c_normal.is_short_circuit()
        assert not c_normal.is_open_circuit()
        
        c_open = Capacitor(name="C2", capacitance=0.0)
        assert not c_open.is_short_circuit()
        assert c_open.is_open_circuit()
        
        c_short = Capacitor(name="C3", capacitance=float('inf'))
        assert c_short.is_short_circuit()
        assert not c_short.is_open_circuit()
    
    def test_inductor_attributes(self):
        l_normal = Inductor(name="L1", inductance=1e-3)
        assert not l_normal.is_short_circuit()
        assert not l_normal.is_open_circuit()
        
        l_short = Inductor(name="L2", inductance=0.0)
        assert l_short.is_short_circuit()
        assert not l_short.is_open_circuit()
        
        l_open = Inductor(name="L3", inductance=float('inf'))
        assert not l_open.is_short_circuit()
        assert l_open.is_open_circuit()
    
    def test_switch_attributes(self):
        switch_open = PowerSwitch(name="S1", switch_time=1.0)
        switch_open.set_sim_info(SimInfo(name="S1", path=("test",), control_value=False))
        assert not switch_open.is_short_circuit()
        assert switch_open.is_open_circuit()

        switch_closed = PowerSwitch(name="S2", switch_time=1.0)
        switch_closed.set_sim_info(SimInfo(name="S2", path=("test",), control_value=True))
        assert switch_closed.is_short_circuit()
        assert not switch_closed.is_open_circuit()

    def test_diode_attributes(self):
        diode_off = Diode(name="D1")
        diode_off.set_sim_info(SimInfo(name="D1", path=("test",), control_value=False))
        assert not diode_off.is_short_circuit()
        assert diode_off.is_open_circuit()

        diode_on = Diode(name="D2")
        diode_on.set_sim_info(SimInfo(name="D2", path=("test",), control_value=True))
        assert diode_on.is_short_circuit()
        assert not diode_on.is_open_circuit()
    
    def test_source_attributes(self):
        vs_normal = VoltageSource(name="V1", voltage=5.0)
        assert not vs_normal.is_short_circuit()
        assert not vs_normal.is_open_circuit()
        
        vs_short = VoltageSource(name="V2", voltage=0.0)
        assert vs_short.is_short_circuit()
        assert not vs_short.is_open_circuit()
        
        cs_normal = CurrentSource(name="I1", current=1.0)
        assert not cs_normal.is_short_circuit()
        assert not cs_normal.is_open_circuit()
        
        cs_open = CurrentSource(name="I2", current=0.0)
        assert not cs_open.is_short_circuit()
        assert cs_open.is_open_circuit()
    
    def test_meter_attributes(self):
        ammeter = Ammeter(name="A1")
        assert ammeter.is_short_circuit()
        assert not ammeter.is_open_circuit()
        
        voltmeter = Voltmeter(name="V1")
        assert not voltmeter.is_short_circuit()
        assert voltmeter.is_open_circuit()

class TestSanityChecker:
    """Test the main sanity checker functionality."""
    
    def test_short_circuited_voltage_source(self, basic_graph):
        # Create voltage source and parallel ammeter (short circuit)
        vs = VoltageSource(name="V1", voltage=5.0)
        ammeter = Ammeter(name="A1")  # Creates short circuit
        
        _add_edge(basic_graph, "1", "2", vs)
        _add_edge(basic_graph, "1", "2", ammeter)  # Parallel short
        
        checker = _checker(basic_graph, name="short_circuit_vs")
        result = checker.check_all(raise_on_error=False)
        
        assert len(result['errors']) > 0
        assert any("short-circuited" in error for error in result['errors'])
    
    def test_open_circuit_current_source(self, basic_graph):
        # Create current source with no current path
        cs = CurrentSource(name="I1", current=1.0)
        voltmeter = Voltmeter(name="V1")  # Blocks current
        
        _add_edge(basic_graph, "1", "2", cs)
        _add_edge(basic_graph, "2", "3", voltmeter)  # No return path for current
        
        checker = _checker(basic_graph, name="open_circuit_cs")
        result = checker.check_all(raise_on_error=False)
        
        assert len(result['errors']) > 0
        assert any("open circuit" in error for error in result['errors'])
    
    def test_parallel_voltage_sources_always_error(self, basic_graph):
        # Create two voltage sources in parallel - always an error regardless of voltage
        vs1 = VoltageSource(name="V1", voltage=5.0)
        vs2 = VoltageSource(name="V2", voltage=3.0)
        
        _add_edge(basic_graph, "1", "2", vs1)
        _add_edge(basic_graph, "1", "2", vs2)  # Same nodes = parallel
        
        checker = _checker(basic_graph, name="parallel_vs")
        result = checker.check_all(raise_on_error=False)
        
        assert len(result['errors']) > 0
        assert any("parallel" in error and "not allowed" in error for error in result['errors'])
    
    def test_parallel_voltage_sources_same_voltage_still_error(self, basic_graph):
        # Create two voltage sources in parallel with same voltage - still an error
        vs1 = VoltageSource(name="V1", voltage=5.0)
        vs2 = VoltageSource(name="V2", voltage=5.0)
        
        _add_edge(basic_graph, "1", "2", vs1)
        _add_edge(basic_graph, "1", "2", vs2)
        
        checker = _checker(basic_graph, name="parallel_vs_same_voltage")
        result = checker.check_all(raise_on_error=False)
        
        assert len(result['errors']) > 0
        assert any("parallel" in error and "not allowed" in error for error in result['errors'])
    
    def test_series_current_sources_always_error(self):
        # Create graph with series current sources sharing a common node with return path
        graph = nx.MultiDiGraph()
        
        j1 = ElectricalJunction(name=1, is_ground=True)
        j2 = ElectricalJunction(name=2)
        j3 = ElectricalJunction(name=3)
        
        graph.add_node("1", junction=j1)  # Ground
        graph.add_node("2", junction=j2)  # Shared node 
        graph.add_node("3", junction=j3)
        
        cs1 = CurrentSource(name="I1", current=1.0)
        cs2 = CurrentSource(name="I2", current=2.0)
        resistor = Resistor(name="R1", resistance=100.0)  # Return path
        
        # Series connection: cs1 from 1 to 2, cs2 from 2 to 3, resistor from 3 back to 1
        _add_edge(graph, "1", "2", cs1)
        _add_edge(graph, "2", "3", cs2)
        _add_edge(graph, "3", "1", resistor)  # Complete the circuit
        
        checker = _checker(graph, name="series_current_sources")
        result = checker.check_all(raise_on_error=False)
        
        print("Errors:", result['errors'])  # Debug print
        assert len(result['errors']) > 0
        assert any("series" in error and "not allowed" in error for error in result['errors'])
    
    def test_series_current_sources_same_current_still_error(self):
        # Create graph with series current sources with same current - still an error
        graph = nx.MultiDiGraph()
        
        j1 = ElectricalJunction(name=1, is_ground=True)
        j2 = ElectricalJunction(name=2)
        j3 = ElectricalJunction(name=3)
        
        graph.add_node("1", junction=j1)  # Ground
        graph.add_node("2", junction=j2)  # Shared node
        graph.add_node("3", junction=j3)
        
        cs1 = CurrentSource(name="I1", current=1.0)
        cs2 = CurrentSource(name="I2", current=1.0)  # Same current
        resistor = Resistor(name="R1", resistance=100.0)  # Return path
        
        # Series connection: cs1 from 1 to 2, cs2 from 2 to 3, resistor from 3 back to 1
        _add_edge(graph, "1", "2", cs1)
        _add_edge(graph, "2", "3", cs2)
        _add_edge(graph, "3", "1", resistor)  # Complete the circuit
        
        checker = _checker(graph, name="series_current_sources_same")
        result = checker.check_all(raise_on_error=False)
        
        assert len(result['errors']) > 0
        assert any("series" in error and "not allowed" in error for error in result['errors'])
    
    def test_floating_nodes(self):
        # Create graph with floating nodes (no ground connection)
        graph = nx.MultiDiGraph()
        
        j1 = ElectricalJunction(name=1)  # Not ground
        j2 = ElectricalJunction(name=2)  # Not ground
        j3 = ElectricalJunction(name=3, is_ground=True)  # Ground
        j4 = ElectricalJunction(name=4)  # Floating
        
        graph.add_node("1", junction=j1)
        graph.add_node("2", junction=j2)
        graph.add_node("3", junction=j3)
        graph.add_node("4", junction=j4)  # This will be floating
        
        resistor1 = Resistor(name="R1", resistance=100.0)
        resistor2 = Resistor(name="R2", resistance=200.0)
        
        # Connect 1-2-3 (connected to ground)
        _add_edge(graph, "1", "2", resistor1)
        _add_edge(graph, "2", "3", resistor2)
        
        # Node 4 is isolated
        
        checker = _checker(graph, name="floating_nodes")
        result = checker.check_all(raise_on_error=False)
        
        assert len(result['warnings']) > 0
        assert any("Floating nodes" in warning for warning in result['warnings'])
    
    def test_open_circuit_inductor(self, basic_graph):
        # Create inductor that's the only current path
        inductor = Inductor(name="L1", inductance=1e-3)
        voltmeter = Voltmeter(name="V1")  # Blocks alternative path
        
        _add_edge(basic_graph, "1", "2", inductor)
        _add_edge(basic_graph, "1", "3", voltmeter)  # No alternative current path
        
        checker = _checker(basic_graph, name="open_circuit_inductor")
        result = checker.check_all(raise_on_error=False)
        
        assert len(result['warnings']) > 0
        assert any("open circuit" in warning and "i_L = 0" in warning for warning in result['warnings'])
    
    def test_short_circuit_capacitor(self, basic_graph):
        # Create capacitor with parallel short circuit
        capacitor = Capacitor(name="C1", capacitance=1e-6)
        ammeter = Ammeter(name="A1")  # Creates short circuit
        
        _add_edge(basic_graph, "1", "2", capacitor)
        _add_edge(basic_graph, "1", "2", ammeter)  # Parallel short
        
        checker = _checker(basic_graph, name="short_circuit_capacitor")
        result = checker.check_all(raise_on_error=False)
        
        assert len(result['warnings']) > 0
        assert any("short circuit" in warning and "v_C = 0" in warning for warning in result['warnings'])
    
    def test_state_dependencies(self, basic_graph):
        # An open-circuit inductor and a short-circuited capacitor are dependent states
        inductor = Inductor(name="L1", inductance=1e-3)
        capacitor = Capacitor(name="C1", capacitance=1e-6)
        ammeter = Ammeter(name="A1")
        
        # Open circuit inductor
        _add_edge(basic_graph, "1", "2", inductor)
        
        # Short circuit capacitor  
        _add_edge(basic_graph, "2", "3", capacitor)
        _add_edge(basic_graph, "2", "3", ammeter)
        
        checker = _checker(basic_graph, name="state_dependencies")
        dependencies = checker.get_state_dependencies()
        
        # One entry per state [inductor, capacitor]: both dependent
        assert dependencies.dependent == [True, True]
        # The inductor's cut set (node 1, which only L1 leaves; nodes 2 and 3 hold
        # the ground) holds i_L = 0
        assert [(cut.nodes, cut.coefficients) for cut in dependencies.cut_sets] == [(("1",), {"L1": 1.0})]
        # The ammeter merges nodes 2 and 3: C1 is a self-loop, its loop holds v_C = 0
        assert [(cycle.dependent, cycle.coefficients) for cycle in dependencies.cycles] == [("C1", {"C1": 1.0})]
    
    def test_raise_on_error(self, basic_graph):
        # Create error condition
        vs1 = VoltageSource(name="V1", voltage=5.0)
        vs2 = VoltageSource(name="V2", voltage=3.0)
        
        _add_edge(basic_graph, "1", "2", vs1)
        _add_edge(basic_graph, "1", "2", vs2)
        
        checker = _checker(basic_graph, name="no_errors")
        
        # Should raise exception
        with pytest.raises(CircuitTopologyError):
            checker.check_all(raise_on_error=True)
        
        # Should not raise exception
        result = checker.check_all(raise_on_error=False)
        assert len(result['errors']) > 0
    
    def test_no_errors_or_warnings(self, basic_graph):
        # Create a valid circuit
        vs = VoltageSource(name="V1", voltage=5.0)
        resistor = Resistor(name="R1", resistance=100.0)

        _add_edge(basic_graph, "1", "2", vs)
        _add_edge(basic_graph, "2", "3", resistor)

        checker = _checker(basic_graph, name="no_errors_or_warnings")
        result = checker.check_all(raise_on_error=False)

        assert len(result['errors']) == 0
        assert len(result['warnings']) == 0

    def test_ground_node_check_no_ground(self):
        # Create graph without ground node
        graph = nx.MultiDiGraph()

        j1 = ElectricalJunction(name=1, is_ground=False)
        j2 = ElectricalJunction(name=2, is_ground=False)

        graph.add_node("1", junction=j1)
        graph.add_node("2", junction=j2)

        r1 = Resistor(name="R1", resistance=100.0)
        _add_edge(graph, "1", "2", r1)

        checker = _checker(graph, name="ground_node_missing")
        result = checker.check_all(raise_on_error=False)

        # Should have error about missing ground
        assert len(result['errors']) > 0
        assert any("ground reference node" in error.lower() for error in result['errors'])

    def test_ground_node_check_with_ground(self):
        # Create graph with ground node
        graph = nx.MultiDiGraph()

        j1 = ElectricalJunction(name=1, is_ground=True)  # Ground
        j2 = ElectricalJunction(name=2, is_ground=False)

        graph.add_node("1", junction=j1)
        graph.add_node("2", junction=j2)

        r1 = Resistor(name="R1", resistance=100.0)
        _add_edge(graph, "1", "2", r1)

        checker = _checker(graph, name="ground_node_present")
        result = checker.check_all(raise_on_error=False)

        # Should not have ground-related errors
        assert not any("ground reference node" in error.lower() for error in result['errors'])

    def test_ground_node_check_raises_error(self):
        # Test that missing ground raises exception when raise_on_error=True
        graph = nx.MultiDiGraph()

        j1 = ElectricalJunction(name=1, is_ground=False)
        graph.add_node("1", junction=j1)

        checker = _checker(graph, name="ground_node_exception")

        with pytest.raises(CircuitTopologyError):
            checker.check_all(raise_on_error=True)

class TestIslandDetection:
    """Test the island detection functionality."""

    def test_no_islands_when_all_connected_to_ground(self):
        """Test that no islands are detected when all nodes connect to ground."""
        model = ElectricalModel("test_model")

        # Add nodes
        model.add_node(1, is_ground=True)
        model.add_node(2)
        model.add_node(3)

        # Add components
        r1 = Resistor(name="R1", resistance=100.0)
        r2 = Resistor(name="R2", resistance=200.0)

        model.add_component(r1, p=1, n=2)
        model.add_component(r2, p=2, n=3)

        checker = CircuitSanityChecker(model)
        islands = checker.detect_islands()

        assert len(islands) == 0

    def test_single_island_isolated_by_open_switch(self):
        """Test detection of single island isolated by an open switch."""
        model = ElectricalModel("test_model")

        # Add nodes
        model.add_node(0, is_ground=True)
        model.add_node(1)
        model.add_node(2)  # Island
        model.add_node(3)  # Island

        # Main circuit
        v1 = VoltageSource(name="V1", voltage=10.0)
        r1 = Resistor(name="R1", resistance=100.0)
        model.add_component(v1, p=1, n=0)
        model.add_component(r1, p=1, n=0)

        # Island components (internal)
        r2 = Resistor(name="R2", resistance=50.0)
        c1 = Capacitor(name="C1", capacitance=1e-6)
        model.add_component(r2, p=2, n=3)
        model.add_component(c1, p=3, n=2)

        # Boundary component (open switch)
        switch = PowerSwitch(name="S1", switch_time=1.0)
        model.add_component(switch, p=1, n=2)
        model.initialize()

        checker = CircuitSanityChecker(model)
        islands = checker.detect_islands()

        # Verify one island detected
        assert len(islands) == 1

        island = islands[0]
        assert island['island_id'] == 0
        assert island['node_count'] == 2
        assert set(island['nodes']) == {2, 3}

        # Verify internal components
        assert len(island['internal_components']) == 2
        internal_ids = {comp.name for _, _, comp in island['internal_components']}
        assert internal_ids == {"R2", "C1"}

        # Verify boundary components
        assert len(island['boundary_components']) == 1
        boundary_comp = island['boundary_components'][0]
        assert boundary_comp[2].name == "S1"
        boundary_comp[2].set_sim_info(_sim_info(boundary_comp[2], control_value=False))
        assert boundary_comp[2].is_open_circuit()

    def test_single_island_isolated_by_blocking_diode(self):
        """Test island isolated by a blocking diode."""
        model = ElectricalModel("test_model")

        # Add nodes
        model.add_node(0, is_ground=True)
        model.add_node(1)
        model.add_node(2)  # Island node
        model.add_node(3)  # Island node

        # Main circuit
        r1 = Resistor(name="R1", resistance=100.0)
        model.add_component(r1, p=1, n=0)

        # Island circuit (isolated from ground)
        r2 = Resistor(name="R2", resistance=50.0)
        model.add_component(r2, p=2, n=3)

        # Boundary (blocking diode)
        diode = Diode(name="D1")
        model.add_component(diode, p=1, n=2)
        model.initialize()

        checker = CircuitSanityChecker(model)
        islands = checker.detect_islands()

        assert len(islands) == 1
        assert islands[0]['node_count'] == 2
        assert set(islands[0]['nodes']) == {2, 3}

        # Verify boundary component is the diode
        assert len(islands[0]['boundary_components']) == 1
        boundary_diode = islands[0]['boundary_components'][0][2]
        assert boundary_diode.name == "D1"
        boundary_diode.set_sim_info(_sim_info(boundary_diode, control_value=False))
        assert boundary_diode.is_open_circuit()

    def test_multiple_islands(self):
        """Test detection of multiple independent islands."""
        model = ElectricalModel("test_model")

        # Add nodes
        model.add_node(0, is_ground=True)
        model.add_node(1)
        model.add_node(2)  # First island
        model.add_node(3)  # First island
        model.add_node(4)  # Second island
        model.add_node(5)  # Second island

        # Main circuit
        r_main = Resistor(name="R_main", resistance=100.0)
        model.add_component(r_main, p=1, n=0)

        # First island
        r2 = Resistor(name="R2", resistance=50.0)
        model.add_component(r2, p=2, n=3)

        # Second island
        r3 = Resistor(name="R3", resistance=75.0)
        model.add_component(r3, p=4, n=5)

        # Boundary components
        s1 = PowerSwitch(name="S1", switch_time=1.0)
        s2 = PowerSwitch(name="S2", switch_time=2.0)
        model.add_component(s1, p=1, n=2)
        model.add_component(s2, p=1, n=4)
        model.initialize()

        checker = CircuitSanityChecker(model)
        islands = checker.detect_islands()

        # Should detect two islands
        assert len(islands) == 2

        # Verify island IDs are sequential
        island_ids = {island['island_id'] for island in islands}
        assert island_ids == {0, 1}

        # Each island should have 2 nodes
        for island in islands:
            assert island['node_count'] == 2

    def test_island_with_multiple_boundary_components(self):
        """Test island connected via multiple open components."""
        model = ElectricalModel("test_model")

        # Add nodes
        model.add_node(0, is_ground=True)
        model.add_node(1)
        model.add_node(2)  # Island
        model.add_node(3)  # Island

        # Main circuit
        r1 = Resistor(name="R1", resistance=100.0)
        model.add_component(r1, p=1, n=0)

        # Island
        r2 = Resistor(name="R2", resistance=50.0)
        model.add_component(r2, p=2, n=3)

        # Multiple boundary components
        s1 = PowerSwitch(name="S1", switch_time=1.0)
        d1 = Diode(name="D1")
        vm = Voltmeter(name="VM1")

        model.add_component(s1, p=1, n=2)
        model.add_component(d1, p=1, n=3)
        model.add_component(vm, p=1, n=2)
        model.initialize()

        checker = CircuitSanityChecker(model)
        islands = checker.detect_islands()

        assert len(islands) == 1
        island = islands[0]

        # Should have 3 boundary components
        assert len(island['boundary_components']) == 3
        boundary_ids = {comp.name for _, _, comp in island['boundary_components']}
        assert boundary_ids == {"S1", "D1", "VM1"}

    def test_two_islands_connected_to_each_other(self):
        """Test two islands connected to each other but not to ground."""
        model = ElectricalModel("test_model")

        # Add nodes
        model.add_node(0, is_ground=True)
        model.add_node(1)
        model.add_node(2)  # Island node
        model.add_node(3)  # Island node

        # Main circuit
        r1 = Resistor(name="R1", resistance=100.0)
        model.add_component(r1, p=1, n=0)

        # Islands isolated from main but connected to each other via closed switch
        s1 = PowerSwitch(name="S1", switch_time=1.0)
        s2 = PowerSwitch(name="S2", switch_time=2.0)
        s3 = PowerSwitch(name="S3", switch_time=3.0)  # Closed switch connecting islands

        model.add_component(s1, p=1, n=2)  # Main to node 2 (open)
        model.add_component(s2, p=1, n=3)  # Main to node 3 (open)
        model.add_component(s3, p=2, n=3)  # Node 2 to node 3 (closed)
        model.initialize()
        
        for _, _, edge_data in model.graph.edges(data=True):
            if edge_data.get('component') is s3:
                edge_data['component'].set_control_value(True)

        checker = CircuitSanityChecker(model)
        islands = checker.detect_islands()

        # Nodes 2 and 3 should be in SAME island (connected via S3)
        assert len(islands) == 1
        island = islands[0]
        assert island['node_count'] == 2
        assert set(island['nodes']) == {2, 3}

        # S3 is internal (connects island nodes)
        assert len(island['internal_components']) == 1
        assert island['internal_components'][0][2].name == "S3"

        # S1 and S2 are boundary (connect to external)
        assert len(island['boundary_components']) == 2
        boundary_ids = {comp.name for _, _, comp in island['boundary_components']}
        assert boundary_ids == {"S1", "S2"}

    def test_island_structure_fields(self):
        """Test that island dictionary has all required fields."""
        model = ElectricalModel("test_model")

        # Add nodes
        model.add_node(0, is_ground=True)
        model.add_node(1)
        model.add_node(2)  # Island

        # Main circuit
        r1 = Resistor(name="R1", resistance=100.0)
        model.add_component(r1, p=1, n=0)

        # Boundary to island
        s1 = PowerSwitch(name="S1", switch_time=1.0)
        model.add_component(s1, p=1, n=2)
        model.initialize()
        
        checker = CircuitSanityChecker(model)
        islands = checker.detect_islands()

        assert len(islands) == 1
        island = islands[0]

        # Verify all required fields exist
        assert 'island_id' in island
        assert 'nodes' in island
        assert 'node_count' in island
        assert 'internal_components' in island
        assert 'boundary_components' in island

        # Verify field types
        assert isinstance(island['island_id'], int)
        assert isinstance(island['nodes'], set)
        assert isinstance(island['node_count'], int)
        assert isinstance(island['internal_components'], list)
        assert isinstance(island['boundary_components'], list)

        # Verify consistency
        assert island['node_count'] == len(island['nodes'])
def _sim_info(component, control_value=None) -> ElectricalSimInfo:
    """Create ElectricalSimInfo for test components."""
    return ElectricalSimInfo(
        name=component.name,
        path=("test",),
        control_value=control_value,
    )


def _add_edge(graph, u, v, component, control_value=None):
    graph.add_edge(u, v, component=component, sim_info=_sim_info(component, control_value))


def _checker(graph, name="test_model"):
    """Create a CircuitSanityChecker for a raw graph."""
    return CircuitSanityChecker(ElectricalModel(name, graph=graph))


def test_constraints_and_errors_per_phase():
    """A diode's modes differ per phase, so the topology checks and constraints are per phase.

    V1 -> D1 -> L1 -> R1 (three phases) with D1 blocking in phase b: L1 is cut off
    (a dependent state held at zero current) in phase b only. A current source in series with D1
    is in open circuit in phase b only, and the error names that phase.
    """
    model = ElectricalModel(name="per_phase", n_phases=3)
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=1.0), p=1, n=0)
    model.add_component(Diode("D1"), p=1, n=2)
    model.add_component(Inductor("L1", inductance=1e-3), p=2, n=3)
    model.add_component(Resistor("R1", resistance=1.0), p=3, n=0)
    model.initialize()
    model.components.diodes[0].set_control_value([True, False, True])

    checker = CircuitSanityChecker(model)
    assert checker.phase_groups() == [(0, [0, 2]), (1, [1])]
    dependencies = checker.get_state_dependencies()
    assert dependencies.dependent == [False, True, False]
    assert [(cut.phase, cut.coefficients) for cut in dependencies.cut_sets] == [(1, {"L1": 1.0})]
    assert dependencies.cycles == []
    result = checker.check_all(raise_on_error=False)
    assert any("Inductor 'L1' is in open circuit" in warning and warning.endswith(" in phase b")
               for warning in result["warnings"])

    source_model = ElectricalModel(name="per_phase_source", n_phases=3)
    source_model.add_node(0, is_ground=True)
    source_model.add_component(CurrentSource("I1", current=1.0), p=0, n=1)
    source_model.add_component(Diode("D1"), p=1, n=2)
    source_model.add_component(Resistor("R1", resistance=1.0), p=2, n=0)
    source_model.initialize()
    source_model.components.diodes[0].set_control_value([True, False, True])

    with pytest.raises(CircuitTopologyError, match=r"Current source 'I1' is in open circuit .* in phase b$"):
        CircuitSanityChecker(source_model).check_all(raise_on_error=True)


def test_inductor_analysis_counts_dependent_inductors():
    """p' - p dependent inductors: one per island that only inductors leave.

    V1 (1-0), R1 (1-2), L1 (2-3), L2 (3-4), R2 (4-0); L3 and L4 (4-5) in parallel,
    S1 (5-0) open. Without inductors and current sources the circuit falls apart
    into the islands {0, 1, 2, 4}, {3} and {5} (p' = 3); with them it is one
    connected circuit (p = 1). L1-L2 are in series (node 3), L3-L4 form a loop
    that the open switch cuts off (node 5): one dependent inductor each.
    """
    model = ElectricalModel(name="cut_sets")
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=1.0), p=1, n=0)
    model.add_component(Resistor("R1", resistance=1.0), p=1, n=2)
    model.add_component(Inductor("L1", inductance=1e-3), p=2, n=3)
    model.add_component(Inductor("L2", inductance=1e-3), p=3, n=4)
    model.add_component(Resistor("R2", resistance=1.0), p=4, n=0)
    model.add_component(Inductor("L3", inductance=1e-3), p=4, n=5)
    model.add_component(Inductor("L4", inductance=1e-3), p=4, n=5)
    model.add_component(PowerSwitch("S1", switch_time=1.0), p=5, n=0)
    model.initialize()
    model.components.switches[0].set_control_value(False)

    checker = CircuitSanityChecker(model)
    analysis = checker._inductor_analysis(0)
    assert (analysis.n_islands, analysis.n_components) == (3, 1)
    assert sorted(analysis.dependent) == ["L2", "L4"]  # the later inductor of each set follows the earlier one
    cut_sets = {nodes: coefficients for nodes, coefficients in analysis.cut_sets}
    assert cut_sets == {(3,): {"L1": -1.0, "L2": 1.0}, (5,): {"L3": -1.0, "L4": -1.0}}
    assert checker.get_state_dependencies().dependent == [False, True, False, True]
    assert not checker.check_all(raise_on_error=False)["errors"]


def test_current_source_in_series_with_inductor_is_a_topology_error():
    """I1 -> L1 -> R1: the current source's only path runs through the inductor, whose current it would fix."""
    model = ElectricalModel(name="i_series_l")
    model.add_node(0, is_ground=True)
    model.add_component(CurrentSource("I1", current=1.0), p=0, n=1)
    model.add_component(Inductor("L1", inductance=1e-3), p=1, n=2)
    model.add_component(Resistor("R1", resistance=1.0), p=2, n=0)
    model.initialize()

    with pytest.raises(CircuitTopologyError, match=r"Current source 'I1' has a current path only through inductors "
                                                   r"and current sources \(\['L1'\]\)"):
        CircuitSanityChecker(model).check_all(raise_on_error=True)


def test_capacitor_analysis_counts_dependent_capacitors():
    """k_c = m_c - n_c' + p_c' dependent capacitors: one per link of the capacitor forest.

    V1 (1-0), R1 (1-2); C1, C2 (2-0) in parallel; C3 (2-3), C4 (3-0) a loop with C1;
    C5 (4-5) with S1 (4-5) closed across it, R2 (2-4), R3 (5-0). After merging the
    switch's nodes, H holds V1 and C1..C5 on the nodes {0}, {1}, {2}, {3}, {4, 5}
    (C5 a self-loop): k_c = 6 - 5 + 2 = 3. V1 is a bridge. Of the capacitors in
    model order, C1 and C3 are tree edges, C2 (parallel to C1), C4 (C1-C3-C4 loop)
    and C5 (short-circuited) are links.
    """
    model = ElectricalModel(name="capacitor_loops")
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=1.0), p=1, n=0)
    model.add_component(Resistor("R1", resistance=1.0), p=1, n=2)
    model.add_component(Capacitor("C1", capacitance=1e-3), p=2, n=0)
    model.add_component(Capacitor("C2", capacitance=1e-3), p=2, n=0)
    model.add_component(Capacitor("C3", capacitance=1e-3), p=2, n=3)
    model.add_component(Capacitor("C4", capacitance=1e-3), p=3, n=0)
    model.add_component(Capacitor("C5", capacitance=1e-3), p=4, n=5)
    model.add_component(PowerSwitch("S1", switch_time=1.0), p=4, n=5)
    model.add_component(Resistor("R2", resistance=1.0), p=2, n=4)
    model.add_component(Resistor("R3", resistance=1.0), p=5, n=0)
    model.initialize()
    model.components.switches[0].set_control_value(True)

    checker = CircuitSanityChecker(model)
    analysis = checker._capacitor_analysis(0)
    assert analysis.n_loops == 3
    assert analysis.dependent == ["C2", "C4", "C5"]
    cycles = dict(analysis.cycles)
    assert cycles["C2"] == {"C2": 1.0, "C1": -1.0}             # v_C2 = v_C1
    assert cycles["C4"] == {"C4": 1.0, "C1": -1.0, "C3": 1.0}  # v_C4 = v_C1 - v_C3
    assert cycles["C5"] == {"C5": 1.0}                         # short-circuited: v_C5 = 0
    assert not checker.check_all(raise_on_error=False)["errors"]


@pytest.mark.parametrize(
    "build, message",
    [
        pytest.param(
            lambda m: (m.add_component(VoltageSource("V1", voltage=1.0), p=1, n=0),
                       m.add_component(Capacitor("C1", capacitance=1e-3), p=1, n=0)),
            r"Voltage source\(s\) \['V1'\] in a loop with capacitors \['C1'\]", id="capacitor_parallel_to_source",
        ),
        pytest.param(
            lambda m: (m.add_component(VoltageSource("V1", voltage=1.0), p=1, n=0),
                       m.add_component(Capacitor("C1", capacitance=1e-3), p=1, n=2),
                       m.add_component(Capacitor("C2", capacitance=1e-3), p=2, n=0)),
            r"Voltage source\(s\) \['V1'\] in a loop with capacitors \['C1', 'C2'\]", id="capacitor_source_loop",
        ),
        pytest.param(
            lambda m: (m.add_component(VoltageSource("V1", voltage=1.0), p=1, n=0),
                       m.add_component(VoltageSource("V2", voltage=2.0), p=2, n=0),
                       m.add_component(Ammeter(name="A1"), p=1, n=2)),
            r"Voltage sources \['V1', 'V2'\] connected in parallel", id="sources_parallel_through_short_circuit",
        ),
        pytest.param(
            lambda m: (m.add_component(VoltageSource("V1", voltage=1.0), p=1, n=0),
                       m.add_component(Ammeter(name="A1"), p=1, n=0)),
            r"Voltage source 'V1' is short-circuited", id="source_short_circuited",
        ),
    ],
)
def test_voltage_source_in_a_loop_is_a_topology_error(build, message):
    """A voltage source must be a bridge of the capacitor graph: in a loop it is a topology error."""
    model = ElectricalModel(name="source_loop")
    model.add_node(0, is_ground=True)
    build(model)
    model.initialize()

    with pytest.raises(CircuitTopologyError, match=message):
        CircuitSanityChecker(model).check_all(raise_on_error=True)
