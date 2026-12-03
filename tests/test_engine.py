import pytest
import sympy as sp
from sympy.abc import t
import json
import numpy as np
from pecanet.engine import Engine
from pecanet.io import ParserJson
from pecanet.electrical import ElectricalModel
from pecanet.control import ControlModel, Constant, FixedPWM

def load_test_circuit(filename):
    """Helper function to load test circuit from JSON file."""
    with open(f"test_data/{filename}", 'r') as f:
        return json.load(f)

def test_initialize_rlc():
    """
    Test initialization of RLC circuit.
    """
    # Load and parse RLC circuit
    circuit_data = load_test_circuit("test_rlc.json")
    parser = ParserJson()
    graph, control_graph = parser.parse(circuit_data)

    # Create electrical model and engine instance
    electrical_model = ElectricalModel("test_engine_model", graph)
    control_model = ControlModel("test_engine_control_model", control_graph)
    engine = Engine(electrical_model, control_model)
    engine.initialize()
    
    # Test components list
    # assert len(engine.components_list) > 0
    
    # Test state variables
    assert len(electrical_model.components.state_vars) == 2

    # Test input variables
    assert len(electrical_model.components.input_vars) == 1

    # Test power switches (should be empty for RLC)
    assert len(electrical_model.components.switches) == 0

def test_initialize_resistive():
    """
    Test initialization of resistive circuit with switch.
    """
    # Load and parse resistive circuit
    circuit_data = load_test_circuit("engine_resistive.json")
    parser = ParserJson()
    graph, control_graph = parser.parse(circuit_data)

    # Create electrical model and engine instance
    electrical_model = ElectricalModel("test_engine_model", graph)
    control_model = ControlModel("test_engine_control_model", control_graph)
    engine = Engine(electrical_model, control_model)
    engine.initialize()
    
    # Test components list
    assert len(electrical_model.components.items) > 0

    # Test state variables (should be empty for resistive circuit)
    assert len(electrical_model.components.state_vars) == 0

    # Test input variables
    v_V1 = sp.Function("test_engine_model__V1__v")(t)  # voltage source V1
    assert v_V1 in electrical_model.components.input_vars

    # Test power switches
    assert len(electrical_model.components.switches) == 1
    assert any(switch.name == "S1" for switch in electrical_model.components.switches)

def test_run_simulation_basic():
    """Test the new run_simulation method with a simple circuit."""
    # Load and parse RC circuit
    circuit_data = load_test_circuit("test_rc.json")
    parser = ParserJson()
    graph, control_graph = parser.parse(circuit_data)

    # Create electrical model and engine instance
    electrical_model = ElectricalModel("test_engine_model", graph)
    control_model = ControlModel("test_engine_control_model", control_graph)
    engine = Engine(electrical_model, control_model)
    engine.initialize()
    
    # Run simulation
    result = engine.run_simulation(t_span=(0, 0.1))

    # Test result structure
    assert result['success'] == True
    assert 't' in result
    assert 'y' in result
    assert 'out' in result
    assert 'switchmap_size' in result

    # Test that time array is reasonable
    assert len(result['t']) > 1
    assert result['t'][0] == 0.0
    assert result['t'][-1] >= 0.1
    
    # Test that state array has correct shape
    n_states = len(electrical_model.components.state_vars)
    assert result['y'].shape[0] == n_states
    assert result['y'].shape[1] == len(result['t'])

def test_run_simulation_with_switch():
    """Test the new run_simulation method with a switching circuit."""
    # Load and parse switching circuit with meters
    circuit_data = load_test_circuit("engine_switch_meters.json")
    parser = ParserJson()
    graph, control_graph = parser.parse(circuit_data)

    # Create electrical model and engine instance
    electrical_model = ElectricalModel("test_engine_model", graph)
    control_model = ControlModel("test_engine_control_model", control_graph)
    engine = Engine(electrical_model, control_model)
    engine.initialize()
    
    # Run simulation that spans the switch event
    result = engine.run_simulation(t_span=(0, 1.5))

    # Test result structure
    assert result['success'] == True
    assert 't' in result
    assert 'y' in result
    assert 'out' in result
    assert 'switchmap_size' in result

    # Test switch-specific features
    assert result['switchmap_size'] == 2  # Should cache models for switch open/closed

    # Test that outputs exist (circuit has meters)
    assert result['out'] is not None
    assert result['out'].shape[1] == len(electrical_model.components.output_vars) + 1  # time column + meter outputs
    assert result['out'].shape[0] >= len(result['t'])  # RHS sampled at least as often as solver outputs

def test_run_simulation_with_outputs():
    """Test that run_simulation correctly generates outputs for circuits with meters."""
    # Use the switching circuit which has both state variables and meter outputs
    circuit_data = load_test_circuit("engine_switch_meters.json")
    parser = ParserJson()
    graph, control_graph = parser.parse(circuit_data)

    electrical_model = ElectricalModel("test_engine_model", graph)
    control_model = ControlModel("test_engine_control_model", control_graph)
    engine = Engine(electrical_model, control_model)
    engine.initialize()
    
    # Run simulation
    result = engine.run_simulation(t_span=(0, 0.5))
    
    # Test outputs
    assert result['success'] == True
    assert result['out'] is not None
    assert len(electrical_model.components.output_vars) > 0  # Should have meter outputs
    assert result['out'].shape[1] == len(electrical_model.components.output_vars) + 1
    assert result['out'].shape[0] >= len(result['t'])

def test_run_simulation_no_states():
    """Test the run_simulation method with a circuit that has no state variables."""
    # Load and parse the no-states circuit (current source + resistor + voltmeter)
    circuit_data = load_test_circuit("engine_nostates.json")
    parser = ParserJson()
    graph, control_graph = parser.parse(circuit_data)

    # Create electrical model and engine instance
    electrical_model = ElectricalModel("test_engine_model", graph)
    control_model = ControlModel("test_engine_control_model", control_graph)
    engine = Engine(electrical_model, control_model)
    engine.initialize()
    
    # Verify this is indeed a no-states circuit
    assert len(electrical_model.components.state_vars) == 0, "Circuit should have no state variables"
    assert len(electrical_model.components.input_vars) > 0, "Circuit should have input variables (current source)"
    assert len(electrical_model.components.output_vars) > 0, "Circuit should have output variables (voltmeter)"
    
    # Run simulation - this should work even with no states
    result = engine.run_simulation(t_span=(0, 0.1))
    
    # Test result structure
    assert result['success'] == True, "Simulation should succeed even with no states"
    assert 't' in result
    assert 'y' in result
    assert 'out' in result
    assert 'switchmap_size' in result
    
    # For no-states circuit, y should be empty but out should have values
    assert result['y'].shape[0] == 0, "Should have no state variables"
    assert result['out'] is not None, "Should have outputs"
    assert result['out'].shape[1] == len(electrical_model.components.output_vars) + 1, "Should include time and all meter outputs"
    
    # Outputs should be constant (steady-state algebraic solution)
    # For I=4.4A through R=0.5Ω, voltage magnitude should be |V|=|IR|=2.2V
    # The ODE solver found v_VM2 = -0.5*i_I1(t) = -2.2V due to direction convention
    expected_voltage = -2.2  # From ODE solution: v_VM2 = -0.5*i_I1(t) = -0.5*4.4 = -2.2V
    output_values = result['out'][:, 1]  # Voltmeter reading (column 1 is first output var)
    assert np.allclose(output_values, expected_voltage, rtol=1e-6), f"Expected {expected_voltage}V, got {output_values}"

def test_engine_control_model_integration():
    """Test that Engine integrates with ControlModel for sources with values."""
    # Create test circuit with voltage source having a value
    circuit_data = {
        "nodes": [
            {"id": "V1", "data": {"componentType": "voltage-source", "value": 10.0}},
            {"id": "R1", "data": {"componentType": "resistor", "value": 100}},
            {"id": "C1", "data": {"componentType": "capacitor", "value": 1e-6}},
            {"id": "GND", "data": {"componentType": "ground"}}
        ],
        "edges": [
            {"source": "V1", "target": "R1", "sourceHandle": "0", "targetHandle": "0"},
            {"source": "R1", "target": "C1", "sourceHandle": "1", "targetHandle": "0"},
            {"source": "C1", "target": "GND", "sourceHandle": "1", "targetHandle": "0"},
            {"source": "GND", "target": "V1", "sourceHandle": "0", "targetHandle": "1"}
        ]
    }

    parser = ParserJson()
    graph, control_graph = parser.parse(circuit_data)

    # Create electrical model and engine with control model
    electrical_model = ElectricalModel("test_engine_model", graph)
    control_model = ControlModel("test_engine_control_model", control_graph)
    engine = Engine(electrical_model, control_model)
    engine.initialize()

    # Verify ControlModel was created
    assert hasattr(engine, 'control_model')
    assert engine.control_model.graph is control_graph

    # Verify control input function was created for source ports
    assert hasattr(engine, 'control_input_function')
    
    # Test the input function
    input_values = engine.control_input_function(0.0)
    assert len(input_values) == 1  # One source
    assert input_values[0] == 10.0  # Voltage source value

def test_engine_no_control_sources():
    """Test Engine behavior when circuit has no sources with values."""
    # Create test circuit without sources with values
    circuit_data = {
        "nodes": [
            {"id": "V1", "data": {"componentType": "voltage-source"}},  # No value field
            {"id": "R1", "data": {"componentType": "resistor", "value": 100}},
            {"id": "GND", "data": {"componentType": "ground"}}
        ],
        "edges": [
            {"source": "V1", "target": "R1", "sourceHandle": "0", "targetHandle": "0"},
            {"source": "R1", "target": "GND", "sourceHandle": "1", "targetHandle": "0"},
            {"source": "GND", "target": "V1", "sourceHandle": "0", "targetHandle": "1"}
        ]
    }

    parser = ParserJson()
    graph, control_graph = parser.parse(circuit_data)

    # Create electrical model and engine with empty control model
    electrical_model = ElectricalModel("test_engine_model", graph)
    control_model = ControlModel("test_engine_control_model", control_graph)
    engine = Engine(electrical_model, control_model)
    engine.initialize()

    # Should still have ControlModel
    assert hasattr(engine, 'control_model')
    
    # Should not have control input function since no source ports
    assert not hasattr(engine, 'control_input_function')

def test_engine_multiple_source_control():
    """Test Engine with multiple sources having values."""
    circuit_data = {
        "nodes": [
            {"id": "V1", "data": {"componentType": "voltage-source", "value": 5.0}},
            {"id": "I1", "data": {"componentType": "current-source", "value": 0.1}},
            {"id": "R1", "data": {"componentType": "resistor", "value": 50}},
            {"id": "R2", "data": {"componentType": "resistor", "value": 100}},
            {"id": "GND", "data": {"componentType": "ground"}}
        ],
        "edges": [
            {"source": "V1", "target": "R1", "sourceHandle": "0", "targetHandle": "0"},
            {"source": "R1", "target": "I1", "sourceHandle": "1", "targetHandle": "1"},
            {"source": "I1", "target": "R2", "sourceHandle": "0", "targetHandle": "0"},
            {"source": "R2", "target": "GND", "sourceHandle": "1", "targetHandle": "0"},
            {"source": "GND", "target": "V1", "sourceHandle": "0", "targetHandle": "1"}
        ]
    }

    parser = ParserJson()
    graph, control_graph = parser.parse(circuit_data)

    electrical_model = ElectricalModel("test_engine_model", graph)
    assert len(electrical_model.components.input_items) == 2  # Two sources
    # assert that components.input_items of electrical_model have port name
    assert hasattr(electrical_model.components, 'input_items')
    assert all(hasattr(comp, 'control_port_name') for comp in electrical_model.components.input_items)
    control_model = ControlModel("test_engine_control_model", control_graph)
    engine = Engine(electrical_model, control_model)
    engine.initialize()

    # Should have control input function for multiple sources
    assert hasattr(engine, 'control_input_function')
    
    # Test input function returns values for both sources
    input_values = engine.control_input_function(0.0)
    assert len(input_values) == 2  # Two sources
    # Values should match the order engine determines for input_vars
    assert 5.0 in input_values  # Voltage source value
    assert 0.1 in input_values  # Current source value


def _make_sampling_engine():
    """Build an Engine over a minimal resistive circuit for sampling tests."""
    circuit_data = {
        "nodes": [
            {"id": "V1", "data": {"componentType": "voltage-source", "value": 10.0}},
            {"id": "R1", "data": {"componentType": "resistor", "value": 100}},
            {"id": "GND", "data": {"componentType": "ground"}},
        ],
        "edges": [
            {"source": "V1", "target": "R1", "sourceHandle": "0", "targetHandle": "0"},
            {"source": "R1", "target": "GND", "sourceHandle": "1", "targetHandle": "0"},
            {"source": "GND", "target": "V1", "sourceHandle": "0", "targetHandle": "1"},
        ],
    }
    parser = ParserJson()
    graph, control_graph = parser.parse(circuit_data)
    electrical_model = ElectricalModel("samp_model", graph)
    control_model = ControlModel("samp_control_model", control_graph)
    return Engine(electrical_model, control_model)


def test_all_sampling_t_empty_without_specs():
    engine = _make_sampling_engine()
    points = engine.all_sampling_t(0.0, 1.0)
    assert isinstance(points, np.ndarray)
    assert points.size == 0


def test_all_sampling_t_explicit_points_clipped_sorted_deduped():
    engine = _make_sampling_engine()
    engine.control_model.add_block(Constant("CS1", 1.0, sampling_t=[0.2, 0.4, 1.5]))
    engine.control_model.add_block(Constant("CS2", 2.0, sampling_t=[0.1, 0.4]))
    points = engine.all_sampling_t(0.0, 1.0)
    assert np.allclose(points, [0.1, 0.2, 0.4])


def test_all_sampling_t_periodic_anchored_at_zero():
    engine = _make_sampling_engine()
    engine.control_model.add_block(Constant("CS1", 1.0, sampling_period=0.25))
    points = engine.all_sampling_t(0.0, 1.0)
    assert np.allclose(points, [0.0, 0.25, 0.5, 0.75, 1.0])


def test_all_sampling_t_periodic_centered_around_anchor():
    engine = _make_sampling_engine()
    engine.control_model.add_block(Constant("CS1", 1.0, sampling_t=0.5, sampling_period=0.2))
    # Grid extends on both sides of the anchor within the span
    points = engine.all_sampling_t(0.0, 1.0)
    assert np.allclose(points, [0.1, 0.3, 0.5, 0.7, 0.9])
    # Span excluding the anchor still yields the in-span grid points
    points = engine.all_sampling_t(0.55, 0.95)
    assert np.allclose(points, [0.7, 0.9])


def test_all_sampling_t_merges_explicit_and_periodic_blocks():
    engine = _make_sampling_engine()
    engine.control_model.add_block(Constant("CS1", 1.0, sampling_t=[0.15, 0.5]))
    engine.control_model.add_block(Constant("CS2", 2.0, sampling_period=0.5))
    points = engine.all_sampling_t(0.0, 1.0)
    assert np.allclose(points, [0.0, 0.15, 0.5, 1.0])


def test_all_sampling_t_negative_explicit_points():
    engine = _make_sampling_engine()
    engine.control_model.add_block(Constant("CS1", 1.0, sampling_t=[-0.3, -0.1, 0.2]))
    points = engine.all_sampling_t(-0.2, 1.0)
    assert np.allclose(points, [-0.1, 0.2])


def test_all_sampling_t_negative_span_periodic_anchored_at_zero():
    engine = _make_sampling_engine()
    engine.control_model.add_block(Constant("CS1", 1.0, sampling_period=0.25))
    # Span crossing zero
    points = engine.all_sampling_t(-0.5, 0.5)
    assert np.allclose(points, [-0.5, -0.25, 0.0, 0.25, 0.5])
    # Entirely negative span
    points = engine.all_sampling_t(-1.0, -0.5)
    assert np.allclose(points, [-1.0, -0.75, -0.5])


def test_all_sampling_t_periodic_around_negative_anchor():
    engine = _make_sampling_engine()
    engine.control_model.add_block(Constant("CS1", 1.0, sampling_t=-0.05, sampling_period=0.1))
    points = engine.all_sampling_t(-0.2, 0.2)
    assert np.allclose(points, [-0.15, -0.05, 0.05, 0.15])


def test_all_sampling_t_collects_fixed_pwm_edges():
    engine = _make_sampling_engine()
    engine.control_model.add_block(FixedPWM("PWM1", duty_cycle=0.25, frequency=10.0))
    points = engine.all_sampling_t(0.0, 0.3)
    # Rising edges at k*0.1, falling edges at k*0.1 + 0.025
    assert np.allclose(points, [0.0, 0.025, 0.1, 0.125, 0.2, 0.225, 0.3])


def test_all_sampling_t_rejects_reversed_span():
    engine = _make_sampling_engine()
    with pytest.raises(ValueError):
        engine.all_sampling_t(1.0, 0.0)
