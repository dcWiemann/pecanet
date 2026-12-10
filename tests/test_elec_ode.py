import json
import logging
from math import pi
from typing import Tuple

import networkx as nx
import numpy as np
import pytest
import sympy
from sympy.abc import t

from pecanet.electrical.tableau import COMPONENT, CURRENT, CUTSET, KCL, KVL, REFERENCE, VOLTAGE
from pecanet.electrical import (
    CircuitTopologyError,
    Ammeter,
    Capacitor,
    CurrentSource,
    Diode,
    DQCapacitor,
    DQInductor,
    Inductor,
    PowerSwitch,
    Resistor,
    Source,
    VoltageSource,
    Voltmeter,
    ElectricalODE,
    ElectricalModel,
)
from pecanet.control import CosineSource, OutPort, ControlModel
from pecanet.engine import Engine
from pecanet.io import ParserJson


def create_test_circuit():
    """Create a simple test circuit with 3 nodes and 2 resistors using ParserJson."""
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


def create_dq_lc_model() -> ElectricalModel:
    """Create a 2-phase synchronous LC circuit using DQ components and a voltage source."""
    model = ElectricalModel(
        "dq_ode_model",
        n_phases=2,
        ref_frame="synchronous",
        w_n=2 * np.pi * 50.0,
    )
    model.add_node(0, is_ground=True)

    v1 = VoltageSource("V1", voltage=0.0)
    l1 = DQInductor("L1", inductance=2.0)
    c1 = DQCapacitor("C1", capacitance=4.0)

    model.add_component(v1, [1, 0])
    model.add_component(l1, [1, 2])
    model.add_component(c1, [2, 0])

    return model


def load_test_circuit(filename):
    """Helper function to load test circuit from JSON file."""
    with open(f"test_data/{filename}", "r") as f:
        return json.load(f)


def test_elec_ode_initialization():
    """Test initialization of ElectricalODE."""
    G = create_test_circuit()
    electrical_model = ElectricalModel("test_ode_model", G)
    model = ElectricalODE(electrical_model)
    assert isinstance(model.electrical_model.graph, nx.Graph)
    assert model.derivatives == {}
    assert model.output_eqs == {}


def test_elec_ode_io_system_labels_match_varlists():
    model = ElectricalModel("elec_label_test")
    model.add_node(0, is_ground=True)

    v1 = VoltageSource("V1", voltage=1.0)
    r1 = Resistor("R1", resistance=1.0)
    l1 = Inductor("L1", inductance=0.5)
    vm1 = Voltmeter(name="VM1")

    model.add_component(v1, p=1, n=0)
    model.add_component(r1, p=1, n=2)
    model.add_component(l1, p=2, n=0)
    model.add_component(vm1, p=2, n=0)

    elec_ode = ElectricalODE(model)
    io_system = elec_ode.io_system

    def _flatten_labels(labels):
        flattened = []
        for label in labels:
            if isinstance(label, list):
                flattened.extend(label)
            else:
                flattened.append(label)
        return [str(label) for label in flattened]

    input_labels = _flatten_labels(elec_ode.inputs.labels)
    output_labels = _flatten_labels(elec_ode.outputs.labels)
    state_labels = _flatten_labels(elec_ode.states.labels)

    assert input_labels == list(io_system.input_labels)
    assert output_labels == list(io_system.output_labels)
    assert state_labels == list(io_system.state_labels)


def test_compute_incidence_matrix():
    """Test computation of incidence matrix."""
    G = create_test_circuit()
    electrical_model = ElectricalModel("test_ode_model", G)

    incidence_matrix = electrical_model.compute_incidence_matrix()

    # Check matrix dimensions (3 nodes including ground, 2 components)
    assert incidence_matrix.shape == (3, 2)


def test_tableau_kcl_rows():
    """The tableau has one KCL row per non-ground node, over the component currents only."""
    G = create_test_circuit()
    electrical_model = ElectricalModel("test_ode_model", G)
    model = ElectricalODE(electrical_model)

    tableau = model.assemble_tableau()
    kcl_rows = [idx for idx, equation in enumerate(tableau.equations) if equation.kind == KCL]

    # One equation for each non-ground node
    assert len(kcl_rows) == 2
    current_cols = {idx for idx, var in enumerate(tableau.variables) if var.kind == CURRENT}
    for row in kcl_rows:
        assert set(np.flatnonzero(tableau.T[row])) <= current_cols


def test_tableau_kvl_rows():
    """The tableau has one KVL row per component: B_G^T v_n - v_m = 0."""
    G = create_test_circuit()
    electrical_model = ElectricalModel("test_ode_model", G)
    model = ElectricalODE(electrical_model)

    tableau = model.assemble_tableau()
    kvl_rows = [idx for idx, equation in enumerate(tableau.equations) if equation.kind == KVL]

    assert len(kvl_rows) == 2
    for row in kvl_rows:
        owner = tableau.equations[row].owner
        assert tableau.T[row, tableau.column(VOLTAGE, owner)] == -1.0


def test_tableau_component_rows():
    """Every component except the sources has an equation row with its coefficients."""
    parser = ParserJson()
    with open('test_data/DaeModel_meters.json', 'r') as f:
        circuit_json = json.load(f)
    G, _ = parser.parse(circuit_json)
    electrical_model = ElectricalModel("test_ode_model", G)
    model = ElectricalODE(electrical_model)
    model.electrical_model.initialize()

    tableau = model.assemble_tableau()

    owners = [equation.owner for equation in tableau.equations if equation.kind == COMPONENT]
    expected = [c.name for c in electrical_model.components.items if not isinstance(c, Source)]
    assert owners == expected
    # Square in the unknowns: all columns except the known states and inputs
    assert tableau.T.shape[0] == tableau.T.shape[1] - len(model.state_vars) - len(model.input_vars)

    for row, equation in enumerate(tableau.equations):
        if equation.kind != COMPONENT:
            continue
        component = electrical_model.components.name_to_item_map[equation.owner]
        a_v, a_i, _ = component.coefficients()
        assert tableau.T[row, tableau.column(VOLTAGE, component.name)] == a_v[0, 0]
        assert tableau.T[row, tableau.column(CURRENT, component.name)] == a_i[0, 0]


def test_tableau_symbolic_rows_match_component_equations():
    """The symbolic component rows rendered from T equal the components' own equation()."""
    circuit_data = load_test_circuit("test_rlc.json")
    graph, _ = ParserJson().parse(circuit_data)
    model = ElectricalODE(ElectricalModel("test_ode_model", graph))
    model.initialize()

    rows = dict(model.symbolic_tableau_equations())
    for component in model.electrical_model.components.items:
        if isinstance(component, Source):
            assert f"component {component.name}[0]" not in rows
            continue
        (equation,) = component.equation()
        row = rows[f"component {component.name}[0]"]
        if isinstance(equation, sympy.Eq):
            # der(x) - rhs = 0 (a_der = 1 for these components)
            assert sympy.simplify(row - (equation.lhs - equation.rhs)) == 0
        else:
            assert sympy.simplify(row - equation) == 0


def test_switch_rows_follow_switch_mode():
    """The switch row of the tableau is i = 0 when open and v = 0 when closed."""
    parser = ParserJson()
    with open('test_data/DaeModel_meters.json', 'r') as f:
        circuit_json = json.load(f)
    G, _ = parser.parse(circuit_json)
    electrical_model = ElectricalModel("test_ode_model", G)
    elec_ode = ElectricalODE(electrical_model)
    elec_ode.initialize()

    rows = dict(elec_ode.symbolic_tableau_equations())
    # Variable names include the model path prefix: test_ode_model__S2__i
    assert rows["component S2[0]"] == sympy.symbols('test_ode_model__S2__i')

    for switch in electrical_model.components.switches:
        switch.set_control_value(True)

    rows = dict(elec_ode.symbolic_tableau_equations())
    assert rows["component S2[0]"] == sympy.symbols('test_ode_model__S2__v')


def test_symbolic_circuit_solution():
    """The solved tableau rendered symbolically gives the circuit variables in x and u."""
    # Load and analyze the circuit from DaeModel_circuit_var_solution.json
    parser = ParserJson()
    with open('test_data/DaeModel_circuit_var_solution.json', 'r') as f:
        circuit_json = json.load(f)
    G, _ = parser.parse(circuit_json)

    electrical_model = ElectricalModel("test_ode_model", G)
    model = ElectricalODE(electrical_model)
    model.initialize()

    circuit_eqs = model.symbolic_circuit_solution()

    # Check that the solution is a dictionary
    assert isinstance(circuit_eqs, dict)

    # Define resistance value
    R = 10
    # Variable names now include model path prefix
    v_V1 = sympy.Function('test_ode_model__V1__v')(t)
    i_R1 = sympy.symbols('test_ode_model__R1__i')
    i_C1 = sympy.symbols('test_ode_model__C1__i')
    v_L1 = sympy.symbols('test_ode_model__L1__v')
    v_C1 = sympy.Function('test_ode_model__C1__v')(t)
    i_L1 = sympy.Function('test_ode_model__L1__i')(t)

    # Check that the solution contains expected symbolic relationships
    expected_relationships = {
        i_R1: -(1/R) * v_C1 + (1/R) * v_V1,
        i_C1: -i_L1 - (1/R) * v_C1 + (1/R) * v_V1,
        v_L1: v_C1
    }
    for var, expr in expected_relationships.items():
        actual_expr = circuit_eqs.get(var)
        # Use sympy.simplify to check if the difference is zero
        assert sympy.simplify(actual_expr - expr) == 0, f"Mismatch for {var}: expected {expr}, got {actual_expr}"


def test_print_ode_model_components():
    """Print the tableau and the state-space equations of the ODE model for inspection."""
    # Load and analyze the circuit from DaeModel_meters.json
    print("\n=== Circuit Analysis from DaeModel_meters.json ===")
    parser = ParserJson()
    with open('test_data/DaeModel_meters.json', 'r') as f:
        circuit_json = json.load(f)
    G, _ = parser.parse(circuit_json)
    electrical_model = ElectricalModel("test_ode_model", G)
    model = ElectricalODE(electrical_model)
    model.initialize()
    x = np.zeros(len(model.state_vars))
    u = np.zeros(len(model.input_vars))
    model.update(0.0, x, u, [1] * len(electrical_model.components.switches))

    print("\nstate_vars: ", model.state_vars)
    print("\noutput_vars: ", model.output_vars)
    print("\ninput_vars: ", model.input_vars)
    print("\nincidence_matrix:\n", model.electrical_model.incidence_matrix)
    tableau = model.assemble_tableau()
    print("\ntableau variables: ", [var.name for var in tableau.variables])
    print("\ntableau equations:\n" + tableau.describe(model._variable_symbols(tableau)))
    print("\ncircuit solution: ", model.symbolic_circuit_solution())
    print("\nderivatives: ", model.symbolic_derivatives())
    print("\noutputs: ", model.symbolic_outputs())

    assert len(model.symbolic_derivatives()) == len(model.state_vars)
    assert len(model.symbolic_outputs()) == len(model.output_vars)


def test_compute_state_space_model():
    """compute_state_space returns the state-space matrices of the RLC circuit in test_rlc.json.

    The parsed circuit: V: 2 -> 1 (node 1 is ground), R = 1 Ohm: 2 -> 3, C = 1 mF and
    L = 1 mH both 3 -> 1. With x = [v_C, i_L] and u = [V]:
    ``C dv_C/dt = (V - v_C)/R - i_L`` and ``L di_L/dt = v_C``; no outputs.
    """
    circuit_data = load_test_circuit("test_rlc.json")
    parser = ParserJson()
    graph, _ = parser.parse(circuit_data)

    electrical_model = ElectricalModel("test_ode_model", graph)
    model = ElectricalODE(electrical_model)
    model.initialize()

    A, B, C, D = model.compute_state_space()

    n_states = len(model.state_vars)
    n_inputs = len(model.input_vars)
    n_outputs = len(model.output_vars)

    assert A.shape == (n_states, n_states)
    assert B.shape == (n_states, n_inputs)
    assert C.shape == (n_outputs, n_states)
    assert D.shape == (n_outputs, n_inputs)
    for matrix in (A, B, C, D):
        assert isinstance(matrix, np.ndarray)
        assert matrix.dtype == float

    assert [str(x) for x in model.state_vars] == ["test_ode_model__C__v(t)", "test_ode_model__L__i(t)"]
    R, C_val, L_val = 1.0, 1e-3, 1e-3
    np.testing.assert_allclose(A, [[-1 / (R * C_val), -1 / C_val], [1 / L_val, 0.0]], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(B, [[1 / (R * C_val)], [0.0]], rtol=1e-12, atol=1e-12)
    assert C.shape == (0, 2) and D.shape == (0, 1)


def test_update_returns_numeric_matrices_and_caches():
    """Test update returns numeric matrices and caches results."""
    circuit_data = load_test_circuit("test_rlc.json")
    parser = ParserJson()
    graph, _ = parser.parse(circuit_data)

    electrical_model = ElectricalModel("test_ode_model", graph)
    model = ElectricalODE(electrical_model)
    model.initialize()

    x = np.zeros(len(model.state_vars))
    u = np.zeros(len(model.input_vars))

    model.update(0.0, x, u, [])
    A1 = np.asarray(model.io_system.A, dtype=float)
    B1 = np.asarray(model.io_system.B, dtype=float)
    C1 = np.asarray(model.io_system.C, dtype=float)
    D1 = np.asarray(model.io_system.D, dtype=float)

    def _flatten_labels(labels):
        flattened = []
        for label in labels:
            if isinstance(label, list):
                flattened.extend(label)
            else:
                flattened.append(label)
        return [str(label) for label in flattened]

    assert list(model.io_system.input_labels) == _flatten_labels(model.inputs.labels)
    assert list(model.io_system.output_labels) == _flatten_labels(model.outputs.labels)
    assert list(model.io_system.state_labels) == _flatten_labels(model.states.labels)

    assert isinstance(A1, np.ndarray)
    assert isinstance(B1, np.ndarray)
    assert isinstance(C1, np.ndarray)
    assert isinstance(D1, np.ndarray)

    n_states = len(model.state_vars)
    n_inputs = len(model.input_vars)
    n_outputs = len(model.output_vars)
    assert A1.shape == (n_states, n_states)
    assert B1.shape == (n_states, n_inputs)
    assert C1.shape == (n_outputs, n_states)
    assert D1.shape == (n_outputs, n_inputs)

    assert len(model.switchmap) == 1
    model.update(0.0, x, u, [])
    A2 = np.asarray(model.io_system.A, dtype=float)
    B2 = np.asarray(model.io_system.B, dtype=float)
    C2 = np.asarray(model.io_system.C, dtype=float)
    D2 = np.asarray(model.io_system.D, dtype=float)
    assert len(model.switchmap) == 1

    assert np.allclose(A1, A2)
    assert np.allclose(B1, B2)
    assert np.allclose(C1, C2)
    assert np.allclose(D1, D2)


def test_kcl_rows_exclude_ground():
    """The tableau has no KCL row for the ground node."""
    # Load and analyze the circuit from DaeModel_kcl_minimal.json
    parser = ParserJson()
    with open('test_data/DaeModel_kcl_minimal.json', 'r') as f:
        circuit_json = json.load(f)
    G, _ = parser.parse(circuit_json)
    electrical_model = ElectricalModel("test_ode_model", G)
    model = ElectricalODE(electrical_model)

    tableau = model.assemble_tableau()
    kcl_rows = [idx for idx, equation in enumerate(tableau.equations) if equation.kind == KCL]

    # Verify that we only have one equation (for the non-ground node)
    assert len(kcl_rows) == 1, "Should have only one KCL equation (excluding ground)"
    ground = next(j for j in electrical_model.junctions.items if j.is_ground)
    assert tableau.equations[kcl_rows[0]].owner != str(ground.name)

    # The KCL row contains the resistor currents
    involved = {tableau.variables[col].name for col in np.flatnonzero(tableau.T[kcl_rows[0]])}
    assert {'test_ode_model__R8__i', 'test_ode_model__R9__i'} & involved


def test_compute_derivatives():
    """Symbolic derivatives rendered from A and B for DaeModel_circuit_var_solution.json."""
    # Load and analyze the circuit from DaeModel_circuit_var_solution.json
    parser = ParserJson()
    with open('test_data/DaeModel_circuit_var_solution.json', 'r') as f:
        circuit_json = json.load(f)
    G, _ = parser.parse(circuit_json)
    electrical_model = ElectricalModel("test_ode_model", G)
    model = ElectricalODE(electrical_model)
    model.initialize()

    derivatives = model.symbolic_derivatives()

    # Check that derivatives are computed
    assert len(derivatives) == 2

    # Define the component values
    R1 = 10.0
    L1 = 0.001
    C1 = 0.002
    # Use the correct symbolic variables with time dependency and model path prefix
    i_L1 = sympy.Function('test_ode_model__L1__i')(t)
    v_C1 = sympy.Function('test_ode_model__C1__v')(t)
    v_V1 = sympy.Function('test_ode_model__V1__v')(t)

    expected_derivatives = [
        (v_C1.diff(t), (-i_L1*R1 - v_C1 + v_V1)/(C1*R1)),
        (i_L1.diff(t), v_C1/L1)
    ]

    for expected in expected_derivatives:
        for derivative in derivatives:
            if sympy.simplify(derivative.lhs - expected[0]) == 0:
                assert sympy.simplify(derivative.rhs - expected[1]) == 0
                break
        else:
            # If no match was found, the test should fail
            assert False, f"No matching derivative found for {expected}"


def test_dq_ode_generation():
    """Test ODE generation for DQ inductor/capacitor components."""
    electrical_model = create_dq_lc_model()
    model = ElectricalODE(electrical_model)
    model.initialize()

    components = {component.name: component for component in electrical_model.components.items}
    l1 = components["L1"]
    c1 = components["C1"]
    v1 = components["V1"]

    i_l_d, i_l_q = l1.current_var
    v_c_d, v_c_q = c1.voltage_var
    v_v_d, v_v_q = v1.voltage_var

    w_n = electrical_model.w_n
    l_val = l1.inductance
    c_val = c1.capacitance

    expected_derivatives = [
        (v_c_d.diff(t), (1 / c_val) * i_l_d + w_n * v_c_q),
        (v_c_q.diff(t), (1 / c_val) * i_l_q - w_n * v_c_d),
        (i_l_d.diff(t), (1 / l_val) * (v_v_d - v_c_d) + w_n * i_l_q),
        (i_l_q.diff(t), (1 / l_val) * (v_v_q - v_c_q) - w_n * i_l_d),
    ]

    derivatives = model.symbolic_derivatives()
    assert len(derivatives) == 4

    for expected in expected_derivatives:
        for derivative in derivatives:
            if sympy.simplify(derivative.lhs - expected[0]) == 0:
                assert sympy.simplify(derivative.rhs - expected[1]) == 0
                break
        else:
            assert False, f"No matching derivative found for {expected}"


def test_elec_ode_update_requires_initialize():
    """ElectricalODE.update should raise if called before initialize()."""
    graph = create_test_circuit()
    electrical_model = ElectricalModel("test_ode_model", graph)
    model = ElectricalODE(electrical_model)

    with pytest.raises(ValueError, match="initialized"):
        model.update(0.0, np.array([]), np.array([]))


def test_elec_ode_update_tracks_switch_changes():
    """ElectricalODE.update should report changes when switch topology changes."""
    circuit_data = load_test_circuit("test_rc_switch.json")
    parser = ParserJson()
    graph, _ = parser.parse(circuit_data)

    electrical_model = ElectricalModel("test_switch_model", graph)
    model = ElectricalODE(electrical_model)
    model.initialize()

    x = np.zeros(len(model.state_vars))
    u = np.zeros(len(model.input_vars))
    n_switches = len(model.electrical_model.components.switches)
    assert n_switches > 0

    sw_off = [0] * n_switches
    sw_on = [1] * n_switches

    changed = model.update(0.0, x, u, sw_off)
    assert changed
    assert model.io_system is not None
    assert len(model.switchmap) == 1

    changed = model.update(0.0, x, u, sw_off)
    assert not changed
    assert len(model.switchmap) == 1

    changed = model.update(0.0, x, u, sw_on)
    assert changed
    assert len(model.switchmap) == 2


def _series_model(name: str) -> ElectricalModel:
    """Voltage source V1 (node 1) -> L1 (1-2) -> S1 (2-0), as a building block."""
    model = ElectricalModel(name)
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=1.0), p=1, n=0)
    model.add_component(Inductor("L1", inductance=1e-3), p=1, n=2)
    model.add_component(PowerSwitch("S1", switch_time=1.0), p=2, n=0)
    return model


def test_inductor_cut_off_by_open_switch_is_held_constant():
    """An inductor whose only current path is an open switch is a dependent state with der(i_L) = 0.

    Node 2 is an island that only L1 leaves: its KCL makes i_L dependent (it is
    an unknown of the tableau, i_L = 0), and the derivative of that KCL is the
    cut-set row der(i_L) = 0. The tableau stays square.
    """
    ode = ElectricalODE(_series_model("cutoff"))
    ode.initialize()
    assert ode.dependent_states == ["L1"]

    tableau = ode.assemble_tableau(dependencies=ode._current_dependencies())
    assert [eq.label for eq in tableau.equations if eq.kind == CUTSET] == ["cutset 2[0]"]
    assert tableau.T.shape[0] == tableau.T.shape[1] - 1  # square in the unknowns: the input V1 is known

    A, B, _, _ = ode.compute_state_space()
    assert np.all(A == 0.0) and np.all(B == 0.0)

    # Closing the switch connects the inductor to the source: der(i_L) = u / L.
    ode.update(0.0, np.zeros(1), np.ones(1), [1])
    A, B, _, _ = ode.state_space
    assert A == pytest.approx(np.zeros((1, 1)))
    assert B == pytest.approx(np.array([[1e3]]))


def test_island_gets_reference_row():
    """A node set cut off by an open switch has its potential fixed by a reference row."""
    model = ElectricalModel("island")
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=1.0), p=1, n=0)
    model.add_component(PowerSwitch("S1", switch_time=1.0), p=1, n=2)
    model.add_component(Resistor("R1", resistance=2.0), p=2, n=3)
    model.add_component(Capacitor("C1", capacitance=0.5), p=3, n=2)
    model.add_component(Voltmeter(name="VM1"), p=2, n=0)
    ode = ElectricalODE(model)
    ode.initialize()

    tableau = ode.assemble_tableau()
    references = [eq for eq in tableau.equations if eq.kind == REFERENCE]
    assert [eq.owner for eq in references] == ["2"]
    assert tableau.T.shape[0] == tableau.T.shape[1] - 2  # square in the unknowns (x and u known)

    A, B, C, D = ode.compute_state_space()
    # Inside the island C1 discharges through R1: der(v_C) = -v_C / (R C)
    assert A == pytest.approx(np.array([[-1.0]]))
    assert B == pytest.approx(np.zeros((1, 1)))
    # The voltmeter reads the island's reference potential, 0 V
    assert C == pytest.approx(np.zeros((1, 1)))
    assert D == pytest.approx(np.zeros((1, 1)))


def test_widely_scaled_component_values_solve():
    """Coefficients spanning many decades (1/C = 1e15) do not make the tableau look singular."""
    model = ElectricalModel("stiff")
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=5.0), p=1, n=0)
    model.add_component(Resistor("R1", resistance=50.0), p=1, n=2)
    model.add_component(Capacitor("C1", capacitance=1e-15), p=2, n=0)
    ode = ElectricalODE(model)
    ode.initialize()

    A, B, _, _ = ode.compute_state_space()
    tau = 50.0 * 1e-15
    assert A == pytest.approx(np.array([[-1.0 / tau]]), rel=1e-12)
    assert B == pytest.approx(np.array([[1.0 / tau]]), rel=1e-12)


def test_singular_tableau_names_undetermined_variables():
    """The tableau solve names the variables the equations leave undetermined.

    V1 -> R1 -> C1 || C2 without its capacitor loop (no dependent state): with
    both capacitor voltages known, the current split between them is
    undetermined, and so are their derivatives.
    """
    model = ElectricalModel("singular")
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=1.0), p=1, n=0)
    model.add_component(Resistor("R1", 2.0), p=1, n=2)
    model.add_component(Capacitor("C1", capacitance=1e-3), p=2, n=0)
    model.add_component(Capacitor("C2", capacitance=1e-3), p=2, n=0)
    ode = ElectricalODE(model)
    ode.initialize()
    assert ode.dependent_states == ["C2"]

    tableau = ode.assemble_tableau()
    known = ode._ode_columns(tableau, "state") + ode._ode_columns(tableau, "input")
    with pytest.raises(ValueError, match=r"undetermined variables: .*singular__C1__i.*der\(singular__C2__v\)"):
        tableau.solve(known, required=ode._derivative_columns(tableau))


def test_capacitor_parallel_to_voltage_source_is_a_topology_error():
    """A capacitor in parallel with a voltage source has no state of its own: initialize() raises."""
    model = ElectricalModel("c_parallel_v")
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", control_port_name="V1_in"), p=1, n=0)
    model.add_component(Capacitor("C1", capacitance=1e-3), p=1, n=0)
    ode = ElectricalODE(model)

    with pytest.raises(CircuitTopologyError, match=r"Voltage source\(s\) \['V1'\] in a loop with capacitors \['C1'\]"):
        ode.initialize()


def _diode_inductor_model(name: str, ac: bool = False, i_init: float = 0.0) -> ElectricalModel:
    """V1 -> D1 -> L1 (1 mH) -> R1 (10 Ohm) -> ground: D1 is the only current path of L1.

    With ``ac`` the source is driven through the control port ``V1_port``.
    """
    model = ElectricalModel(name)
    model.add_node(0, is_ground=True)
    source = VoltageSource("V1", voltage=0.0 if ac else 3.0)
    if ac:
        source.control_port_name = "V1_port"
    model.add_component(source, p=1, n=0)
    model.add_component(Diode("D1"), p=1, n=2)
    model.add_component(Inductor("L1", 1e-3, i_init=i_init), p=2, n=3)
    model.add_component(Resistor("R1", 10.0), p=3, n=0)
    return model


def _sine_port_control(port_name: str) -> ControlModel:
    """Control model driving ``port_name`` with ``sin(2 pi 50 t)``."""
    control = ControlModel(f"{port_name}_ctrl")
    source = CosineSource(name="src", amplitude=1.0, omega=2 * pi * 50.0, phase=-pi / 2)
    port = OutPort(name=port_name)
    control.add_block([source, port])
    control.connect(from_block=source, from_outport=0, to_block=port, to_inport=0)
    return control


@pytest.mark.parametrize("u, conducting", [(3.0, True), (-3.0, False)])
def test_diode_in_series_with_inductor_decided_by_its_forward_voltage(u, conducting):
    """At i_L = 0 the diode LCP of V1 -> D1 -> L1 -> R1 is a tie (q = -R_shunt i_L = 0).

    The LCP decides the tie at first order: the source drives der(i_L), so the
    diode blocks with the inductor held at zero current only while the source
    reverse-biases it; forward-biased, it conducts: L di_L/dt = V1 - R i_L.
    """
    model = _diode_inductor_model("d_l")
    ode = ElectricalODE(model)
    ode.initialize(initial_input_values=np.array([u]))

    assert model.components.diodes[0].get_control_value().tolist() == [conducting]
    A, B, _, _ = ode.state_space
    expected_A, expected_B = ([[-1e4]], [[1e3]]) if conducting else ([[0.0]], [[0.0]])
    np.testing.assert_allclose(A, expected_A, atol=1e-9)
    np.testing.assert_allclose(B, expected_B, atol=1e-9)


@pytest.mark.parametrize("u, conducting", [(3.0, [True]), (-3.0, [False]), (0.0, [False])])
def test_diode_lcp_decides_inductor_tie_at_first_order(u, conducting):
    """The LCP itself decides V1 -> D1 -> L1 -> R1 at i_L = 0, where its zero-order slack is a tie.

    The zero-order LCP is ``w = R_s i_D - R_s i_L`` with ``i_L = 0``: current and
    reverse voltage are both zero for any source voltage. Its first-order LCP is
    ``w' = R_s i_D' - R_s V1 / L``: forward-biased (V1 > 0) the current rises, the
    diode conducts; reverse-biased it blocks; at V1 = 0 it is a tie at first order
    too and keeps its mode (blocking).
    """
    ode = ElectricalODE(_diode_inductor_model("first_order"))
    ode.initialize()

    modes = ode.detect_diode_states(np.zeros(1), np.array([u]))
    assert [m.tolist() for m in modes] == [conducting]


def test_cut_off_diode_turns_on_when_the_source_turns_forward():
    """A diode that cuts off an inductor keeps blocking under reverse bias and turns on under forward bias.

    Blocking at i_L = 0 the diode carries no current and L1 is a dependent state,
    so only the source decides: update() keeps the diode blocking while V1
    reverse-biases it and turns it on as soon as V1 turns forward, for a residue
    of the frozen inductor current as well (the integrator keeps that current at
    its value from the turn-off event). The assertions are the committed modes.
    """
    ode = ElectricalODE(_diode_inductor_model("first_order_event"))
    ode.initialize()
    diode = ode.electrical_model.components.diodes[0]
    ode.update(0.0, np.zeros(1), np.array([-3.0]))
    assert diode.get_control_value().tolist() == [False]
    assert ode.dependent_states == ["L1"]

    for residue in (-1e-15, 0.0, 1e-15):
        assert ode.update(1e-3, np.array([residue]), np.array([-3.0])) is False
        assert diode.get_control_value().tolist() == [False]

    assert ode.update(2e-3, np.array([1e-15]), np.array([3.0])) is True
    assert diode.get_control_value().tolist() == [True]


def test_first_update_takes_operating_point_states_as_given():
    """The first update decides with the states it gets, not with the constraints of the initialization point.

    initialize() at i_L = 0 and V1 = 0 leaves D1 blocking with L1 cut off. A run
    that starts from i_L = 1 A (an operating point) needs D1 conducting; no state
    jumps.
    """
    ode = ElectricalODE(_diode_inductor_model("op_start"))
    ode.initialize()
    assert ode.dependent_states == ["L1"]

    assert ode.update(0.0, np.array([1.0]), np.array([0.0])) is True
    assert ode.electrical_model.components.diodes[0].get_control_value().tolist() == [True]
    assert ode.dependent_states == []


def test_diode_in_series_with_inductor_conducts_from_rest_with_dc_source():
    """Engine run of V1 = 3 V -> D1 -> L1 -> R1 from i_L = 0: i_L = V/R (1 - exp(-t R / L))."""
    engine = Engine(_diode_inductor_model("d_l_dc"))
    engine.initialize()
    engine.settings.max_step_size = 1e-4
    result = engine.run_simulation(t_span=(0.0, 2e-3))

    assert result["success"]
    i_end = np.asarray(result["y"])[0, -1]
    assert i_end == pytest.approx(0.3 * (1 - np.exp(-2e-3 * 10.0 / 1e-3)), rel=1e-4)


@pytest.mark.parametrize("i_init", [0.0, 0.05])
def test_halfwave_rl_rectifier_conducts_every_positive_half_cycle(i_init):
    """sin(2 pi 50 t) -> D1 -> L1 -> R1: the diode turns on again in every period.

    After a turn-off the inductor is cut off and held at zero current; the event
    function of the diode is then its first-order slack, which turns negative with
    the source voltage, and the LCP turns the diode on. Peak current:
    1 V / |R + j w L|.
    """
    engine = Engine(_diode_inductor_model("hw_rl", ac=True, i_init=i_init), _sine_port_control("V1_port"))
    engine.initialize()
    engine.settings.max_step_size = 1e-4
    result = engine.run_simulation(t_span=(0.0, 0.06))

    assert result["success"]
    t_values, current = np.asarray(result["t"]), np.asarray(result["y"])[0]
    peak = 1.0 / abs(10.0 + 1j * 2 * pi * 50.0 * 1e-3)
    for period in range(3):
        window = (t_values >= 0.02 * period) & (t_values < 0.02 * (period + 1))
        assert current[window].max() == pytest.approx(peak, rel=1e-2)
    assert current.min() > -1e-6


def test_switch_closing_across_charged_capacitor_raises_in_simulation():
    """A switch that short-circuits a charged capacitor would make its voltage jump: the run raises."""
    model = ElectricalModel("short_c")
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=1.0), p=1, n=0)
    model.add_component(Resistor("R1", 1.0), p=1, n=2)
    model.add_component(Capacitor("C1", 1e-3, v_init=2.0), p=2, n=0)
    model.add_component(PowerSwitch("S1", switch_time=1e-3), p=2, n=0)
    engine = Engine(model)
    engine.initialize()

    with pytest.raises(ValueError, match=r"State discontinuity at t=0.001: Capacitor 'C1'.*short-circuited"):
        engine.run_simulation(t_span=(0.0, 2e-3))


def test_compute_state_space_follows_the_current_modes():
    """compute_state_space() derives the constraints of the current modes, whatever ran before.

    V1 -> L1 -> S1: after the switch sequence open (init), closed, open, closed the
    last topology is a cache hit; the matrices are those of the closed switch, and
    computing them leaves the model of the last update in place.
    """
    ode = ElectricalODE(_series_model("history"))
    ode.initialize()
    for closed in (1, 0, 1):
        ode.update(0.0, np.zeros(1), np.ones(1), [closed])

    A, B, _, _ = ode.compute_state_space()
    assert A == pytest.approx(np.zeros((1, 1)))
    assert B == pytest.approx(np.array([[1e3]]))
    assert ode.state_space[1] == pytest.approx(np.array([[1e3]]))
    assert ode.io_system.B == pytest.approx(np.array([[1e3]]))


def test_compute_state_space_before_initialize_raises():
    """The state, input and output order comes from the variable lists initialize() builds: no matrices before."""
    with pytest.raises(RuntimeError, match=r"'pre_init' is not initialized: call initialize\(\) first"):
        ElectricalODE(_series_model("pre_init")).compute_state_space()


def test_diode_lcp_matrices_before_initialize_raise():
    """The diode LCP uses the ODE's variable lists and does not build its own: it raises before initialize()."""
    model = ElectricalModel("lcp_pre_init")
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=1.0), p=1, n=0)
    model.add_component(Diode("D1"), p=1, n=2)
    model.add_component(Resistor("R1", resistance=10.0), p=2, n=0)
    ode = ElectricalODE(model)

    with pytest.raises(RuntimeError, match=r"call initialize\(\) first"):
        ode.compute_diode_lcp_matrices(np.zeros(0), np.array([5.0]))
    with pytest.raises(RuntimeError, match=r"call initialize\(\) first"):
        ode.detect_diode_states(np.zeros(0), np.array([5.0]))


def test_exhaustive_diode_search_uses_the_constraints_of_each_combination(caplog):
    """The debug search solves each mode combination with its own dependent inductor currents.

    V1 -> D1 -> L1 -> R1 initialized with D1 blocking (L1 cut off). At i_L = 1 A
    the blocking combination is inconsistent (it forces i_L = 0); the conducting
    one carries the current.
    """
    ode = ElectricalODE(_diode_inductor_model("search"))
    ode.initialize()
    assert ode.dependent_states == ["L1"]

    with caplog.at_level(logging.INFO):
        result = ode._detect_diode_states_iterative(np.array([1.0]), np.array([1.0]))

    assert result == [True]
    assert "(False,) -> inconsistent with the states and inputs" in caplog.text
    assert "(True,) -> feasible" in caplog.text


def test_closed_parallel_switches_imply_no_equation_on_the_states():
    """Two closed parallel switches leave their current split undetermined, nothing else.

    The zero-impedance loop makes the tableau singular (SVD path); its KVL rows
    combine into the identity 0 = 0, so the solution implies no equation on the
    states and inputs (the rounding noise of the computed null space must not
    show up as one).
    """
    model = ElectricalModel("parallel_closed")
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=1.0), p=1, n=0)
    model.add_component(Resistor("R1", 2.0), p=1, n=2)
    model.add_component(Capacitor("C1", 1e-3), p=2, n=0)
    model.add_component(PowerSwitch("S1", switch_time=1.0), p=2, n=3)
    model.add_component(PowerSwitch("S2", switch_time=1.0), p=2, n=3)
    model.add_component(Resistor("R2", 4.0), p=3, n=0)
    ode = ElectricalODE(model)
    ode.initialize()
    ode.update(0.0, np.zeros(1), np.ones(1), [1, 1])

    tableau, solution, _, _ = ode._solve_tableau()
    undetermined = [tableau.variables[col].owner for col in np.flatnonzero(solution.undetermined)]
    assert sorted(undetermined) == ["S1", "S2"]
    assert solution.implied.shape[0] == 0
    A, B, _, _ = ode.state_space
    assert A == pytest.approx(np.array([[-(1 / 2.0 + 1 / 4.0) / 1e-3]]))
    assert B == pytest.approx(np.array([[1 / (2.0 * 1e-3)]]))


def _current_source_diode_model(name: str) -> ElectricalModel:
    """I1 (0 -> 1, injected into node 1) -> D1 (2 -> 1) -> C1 (2 -> 0): D1 is the only path of I1."""
    model = ElectricalModel(name)
    model.add_node(0, is_ground=True)
    model.add_component(CurrentSource("I1", current=1.0), p=0, n=1)
    model.add_component(Diode("D1"), p=2, n=1)
    model.add_component(Capacitor("C1", 1e-3), p=0, n=2)
    return model


def test_tie_takes_the_mode_whose_topology_passes_the_sanity_checks():
    """At a tie both modes are consistent; the one whose topology is valid is taken.

    At I1 = 0 the diode's current and reverse voltage are both zero. Blocking
    (its mode so far) would leave I1 in an open circuit, so it conducts.
    """
    ode = ElectricalODE(_current_source_diode_model("tie_topology"))
    ode.initialize()
    assert ode.electrical_model.components.diodes[0].get_control_value().tolist() == [True]

    # Forward through the diode (I1 < 0): conducting, now decided by the LCP itself
    ode.update(0.0, np.zeros(1), np.array([-1.0]))
    assert ode.electrical_model.components.diodes[0].get_control_value().tolist() == [True]
    A, B, _, _ = ode.state_space
    assert A == pytest.approx(np.zeros((1, 1)))
    assert B == pytest.approx(np.array([[-1.0 / 1e-3]]))  # C1 dv_C1/dt = i_D = -I1


def test_strict_lcp_decision_is_not_overridden_by_the_topology_check():
    """Only ties are moved to a valid topology: I1 > 0 reverse-biases the diode beyond rounding.

    The LCP decides blocking, and the topology of that mode (I1 in an open
    circuit) raises.
    """
    ode = ElectricalODE(_current_source_diode_model("strict_blocking"))

    with pytest.raises(CircuitTopologyError, match=r"Current source 'I1' is in open circuit"):
        ode.initialize(initial_input_values=np.array([1.0]))


def _series_inductors_model(name: str, i_init: Tuple[float, float] = (0.0, 0.0)) -> ElectricalModel:
    """V1 (3 V) -> R1 (10 Ohm) -> L1 (1 mH) -> L2 (3 mH) -> ground: L1 and L2 carry one current."""
    model = ElectricalModel(name)
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=3.0), p=1, n=0)
    model.add_component(Resistor("R1", 10.0), p=1, n=2)
    model.add_component(Inductor("L1", 1e-3, i_init=i_init[0]), p=2, n=3)
    model.add_component(Inductor("L2", 3e-3, i_init=i_init[1]), p=3, n=0)
    return model


def test_series_inductors_simulate_as_one_inductor():
    """L2 is a dependent state: its current follows L1's, and the pair acts as L1 + L2.

    The A and C columns of the dependent state are zero; the engine still records
    its current, which equals i_L1 = V/R (1 - exp(-t R / (L1 + L2))).
    """
    engine = Engine(_series_inductors_model("series_l_run"))
    engine.initialize()
    engine.settings.max_step_size = 1e-4
    result = engine.run_simulation(t_span=(0.0, 1e-3))

    assert result["success"]
    ode = engine.electrical_ode
    assert ode.dependent_states == ["L2"]
    A, _, _, _ = ode.state_space
    assert np.all(A[:, 1] == 0.0)
    states = np.asarray(result["y"])  # state trajectories, one row per state
    t_end = np.asarray(result["t"])[-1]
    expected = 0.3 * (1.0 - np.exp(-t_end * 10.0 / 4e-3))
    assert states[0, -1] == pytest.approx(expected, rel=1e-4)
    assert states[1, -1] == pytest.approx(states[0, -1], rel=1e-12)


def test_inconsistent_initial_currents_of_series_inductors_raise():
    """Series inductors with different initial currents: the first update reports the dependent state's jump."""
    ode = ElectricalODE(_series_inductors_model("series_l_init", i_init=(1.0, 0.0)))
    ode.initialize()

    with pytest.raises(ValueError, match=r"State discontinuity at t=0: Inductor 'L2' \(phase 0\) is a dependent "
                                         r"state .* forces its current to i\(L1\) = 1 A, but it is 0 A"):
        ode.update(0.0, np.array([1.0, 0.0]), np.array([3.0]))


def _switch_series_inductors_model(name: str) -> ElectricalModel:
    """V1 -> L1 (1-2) -> L2 (2-0), S1 (2-0) across L2: opening S1 puts L1 and L2 in series."""
    model = ElectricalModel(name)
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=1.0), p=1, n=0)
    model.add_component(Inductor("L1", 1e-3), p=1, n=2)
    model.add_component(Inductor("L2", 3e-3), p=2, n=0)
    model.add_component(PowerSwitch("S1", switch_time=1.0), p=2, n=0)
    return model


def test_switch_putting_inductors_with_different_currents_in_series_raises():
    """Opening S1 makes i_L2 dependent (i_L2 = i_L1): with different currents the switching is a discontinuity."""
    ode = ElectricalODE(_switch_series_inductors_model("series_by_switch"))
    ode.initialize()
    ode.update(0.0, np.array([0.5, 0.2]), np.ones(1), [1])
    assert ode.dependent_states == []

    with pytest.raises(ValueError, match=r"Inductor 'L2' \(phase 0\) is a dependent state in the new topology "
                                         r".* i\(L1\) = 0.5 A, but it is 0.2 A"):
        ode.update(1e-3, np.array([0.5, 0.2]), np.ones(1), [0])


def test_switch_putting_inductors_with_equal_currents_in_series():
    """With equal currents the pair continues as one inductor: der(i) = V / (L1 + L2) for both."""
    ode = ElectricalODE(_switch_series_inductors_model("series_by_switch_ok"))
    ode.initialize()
    ode.update(0.0, np.array([0.5, 0.5]), np.ones(1), [1])
    assert ode.update(1e-3, np.array([0.5, 0.5]), np.ones(1), [0]) is True

    assert ode.dependent_states == ["L2"]
    A, B, _, _ = ode.state_space
    np.testing.assert_allclose(A, np.zeros((2, 2)), atol=1e-12)
    np.testing.assert_allclose(B, np.array([[1.0 / 4e-3], [1.0 / 4e-3]]), rtol=1e-12)


def test_dependent_inductor_per_phase():
    """A three-phase diode blocking in phase b cuts off L1 in that phase only: L1[b] is dependent."""
    model = ElectricalModel("dependent_per_phase", n_phases=3)
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=1.0), p=1, n=0)
    model.add_component(Diode("D1"), p=1, n=2)
    model.add_component(Inductor("L1", 1e-3), p=2, n=3)
    model.add_component(Resistor("R1", 10.0), p=3, n=0)
    ode = ElectricalODE(model)
    ode.initialize()
    ode.update(0.0, np.zeros(3), np.array([3.0, -3.0, 3.0]))

    assert model.components.diodes[0].get_control_value().tolist() == [True, False, True]
    assert ode.dependent_states == ["L1[b]"]
    A, B, _, _ = ode.state_space
    np.testing.assert_allclose(np.diag(A), [-1e4, 0.0, -1e4])
    np.testing.assert_allclose(np.diag(B), [1e3, 0.0, 1e3])


def _parallel_capacitors_model(name: str, v_init: Tuple[float, float] = (0.0, 0.0)) -> ElectricalModel:
    """V1 (3 V) -> R1 (10 Ohm) -> C1 (1 mF) || C2 (3 mF) to ground: C1 and C2 share one voltage."""
    model = ElectricalModel(name)
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=3.0), p=1, n=0)
    model.add_component(Resistor("R1", 10.0), p=1, n=2)
    model.add_component(Capacitor("C1", 1e-3, v_init=v_init[0]), p=2, n=0)
    model.add_component(Capacitor("C2", 3e-3, v_init=v_init[1]), p=2, n=0)
    return model


def test_parallel_capacitors_simulate_as_one_capacitor():
    """C2 is a dependent state: its voltage follows C1's, and the pair acts as C1 + C2.

    The loop C2-C1 adds the row der(v_C2) - der(v_C1) = 0, which splits the
    current; v = V (1 - exp(-t / (R (C1 + C2)))).
    """
    engine = Engine(_parallel_capacitors_model("parallel_c_run"))
    engine.initialize()
    engine.settings.max_step_size = 1e-3
    result = engine.run_simulation(t_span=(0.0, 0.02))

    assert result["success"]
    ode = engine.electrical_ode
    assert ode.dependent_states == ["C2"]
    A, _, _, _ = ode.state_space
    assert np.all(A[:, 1] == 0.0)
    states = np.asarray(result["y"])
    t_end = np.asarray(result["t"])[-1]
    expected = 3.0 * (1.0 - np.exp(-t_end / (10.0 * 4e-3)))
    assert states[0, -1] == pytest.approx(expected, rel=1e-4)
    assert states[1, -1] == pytest.approx(states[0, -1], rel=1e-12)


def test_inconsistent_initial_voltages_of_parallel_capacitors_raise():
    """Parallel capacitors with different initial voltages: the first update reports the dependent state's jump."""
    ode = ElectricalODE(_parallel_capacitors_model("parallel_c_init", v_init=(2.0, 0.0)))
    ode.initialize()

    with pytest.raises(ValueError, match=r"State discontinuity at t=0: Capacitor 'C2' \(phase 0\) is a dependent "
                                         r"state .*KVL of its loop.* forces its voltage to v\(C1\) = 2 V, but it is 0 V"):
        ode.update(0.0, np.array([2.0, 0.0]), np.array([3.0]))


def _switch_parallel_capacitors_model(name: str) -> ElectricalModel:
    """V1 -> R1 -> C1 (2-0); S1 (2-3) connects C2 (3-0) in parallel to C1 when closed; R2 (3-0) discharges C2."""
    model = ElectricalModel(name)
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=1.0), p=1, n=0)
    model.add_component(Resistor("R1", 10.0), p=1, n=2)
    model.add_component(Capacitor("C1", 1e-3), p=2, n=0)
    model.add_component(PowerSwitch("S1", switch_time=1.0), p=2, n=3)
    model.add_component(Capacitor("C2", 3e-3), p=3, n=0)
    model.add_component(Resistor("R2", 100.0), p=3, n=0)
    return model


def test_switch_connecting_capacitors_with_different_voltages_raises():
    """Closing S1 makes v_C2 dependent (v_C2 = v_C1): with different voltages the switching is a discontinuity."""
    ode = ElectricalODE(_switch_parallel_capacitors_model("parallel_by_switch"))
    ode.initialize()
    ode.update(0.0, np.array([0.5, 0.2]), np.ones(1), [0])
    assert ode.dependent_states == []

    with pytest.raises(ValueError, match=r"Capacitor 'C2' \(phase 0\) is a dependent state in the new topology "
                                         r".* v\(C1\) = 0.5 V, but it is 0.2 V"):
        ode.update(1e-3, np.array([0.5, 0.2]), np.ones(1), [1])


def test_switch_connecting_capacitors_with_equal_voltages():
    """With equal voltages the pair continues as one capacitor C1 + C2 fed by R1 and discharged by R2."""
    ode = ElectricalODE(_switch_parallel_capacitors_model("parallel_by_switch_ok"))
    ode.initialize()
    ode.update(0.0, np.array([0.5, 0.5]), np.ones(1), [0])
    assert ode.update(1e-3, np.array([0.5, 0.5]), np.ones(1), [1]) is True

    assert ode.dependent_states == ["C2"]
    A, B, _, _ = ode.state_space
    rate = -(1.0 / 10.0 + 1.0 / 100.0) / 4e-3
    np.testing.assert_allclose(A, np.array([[rate, 0.0], [rate, 0.0]]), rtol=1e-12)
    np.testing.assert_allclose(B, np.array([[1.0 / (10.0 * 4e-3)], [1.0 / (10.0 * 4e-3)]]), rtol=1e-12)


def test_elec_ode_x_init_is_the_electrical_model_list():
    """ElectricalODE.x_init is ElectricalModel.x_init in state order; it needs the states list of initialize()."""
    em = ElectricalModel("elec_x_init")
    em.add_node(0, is_ground=True)
    inductor = Inductor("L1", inductance=1e-3, x_init=0.5)
    capacitor = Capacitor("C1", capacitance=1e-6, x_init=2.0)
    em.add_component(VoltageSource("V1", voltage=1.0), [1, 0])
    em.add_component(Resistor("R1", resistance=1.0), [1, 2])
    em.add_component(inductor, [2, 3])
    em.add_component(capacitor, [3, 0])

    ode = ElectricalODE(em)
    with pytest.raises(RuntimeError, match="not initialized"):
        _ = ode.x_init

    ode.initialize()
    assert ode.state_vars == [*inductor.current_var, *capacitor.voltage_var]
    assert ode.x_init == em.x_init == [0.5, 2.0]


def _negative_resistance_model(name: str, resistance: float, inductance: float = None) -> ElectricalModel:
    """V1 (10 V) -> R1 (``resistance``) -> [L1 (``inductance``)] -> AM1 -> ground.

    ``resistance`` may be negative: a resistor is a linear component with
    ``v = R i`` for any R, so a negative one feeds the circuit instead of
    loading it. The ammeter measures the current driven through the branch.
    """
    model = ElectricalModel(name)
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=10.0), p=1, n=0)
    model.add_component(Resistor("R1", resistance), p=1, n=2)
    if inductance is None:
        model.add_component(Ammeter(name="AM1"), p=2, n=0)
    else:
        model.add_component(Inductor("L1", inductance), p=2, n=3)
        model.add_component(Ammeter(name="AM1"), p=3, n=0)
    return model


@pytest.mark.parametrize("resistance, expected_current", [(5.0, 2.0), (-5.0, -2.0)])
def test_negative_resistance_reverses_the_measured_current(resistance, expected_current):
    """A voltage source across a negative resistor drives the current backwards.

    Ohm's law ``v = R i`` holds for a negative R as well, so the 10 V source
    across R1 = -5 Ohm drives i = 10 / -5 = -2 A: the branch feeds the source
    instead of drawing from it. The resistive circuit has no state, so the
    ammeter reading is the single entry of D.
    """
    ode = ElectricalODE(_negative_resistance_model("neg_r_dc", resistance))
    ode.initialize()
    ode.update(0.0, np.zeros(0), np.array([10.0]))

    _, _, _, D = ode.state_space
    assert D.shape == (1, 1)
    assert D[0, 0] == pytest.approx(1.0 / resistance, rel=1e-12)
    assert D[0, 0] * 10.0 == pytest.approx(expected_current, rel=1e-12)


@pytest.mark.parametrize("resistance, expected_current", [(5.0, 2.0), (-5.0, -2.0)])
def test_negative_resistance_simulates_as_a_resistive_branch(resistance, expected_current):
    """The engine runs the stateless negative-resistance circuit and records i = V / R."""
    engine = Engine(_negative_resistance_model("neg_r_sim", resistance))
    engine.initialize()
    engine.settings.max_step_size = 1e-3
    result = engine.run_simulation(t_span=(0.0, 1e-2))

    assert result["success"]
    # out: column 0 is the time, the remaining columns the outputs in output order.
    assert engine.electrical_ode.output_vars == engine.electrical_model.components.output_vars
    currents = np.asarray(result["out"])[:, 1]
    np.testing.assert_allclose(currents, expected_current, rtol=1e-12)


def test_negative_resistance_in_series_with_a_positive_one_adds_up():
    """Resistances in series add, negative ones included: i = V / (R1 + R2).

    R1 = 10 Ohm and R2 = -4 Ohm leave 6 Ohm, so the 12 V source drives 2 A.
    """
    model = ElectricalModel("neg_r_series")
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=12.0), p=1, n=0)
    model.add_component(Resistor("R1", 10.0), p=1, n=2)
    model.add_component(Resistor("R2", -4.0), p=2, n=3)
    model.add_component(Ammeter(name="AM1"), p=3, n=0)

    ode = ElectricalODE(model)
    ode.initialize()
    ode.update(0.0, np.zeros(0), np.array([12.0]))

    _, _, _, D = ode.state_space
    assert D[0, 0] * 12.0 == pytest.approx(2.0, rel=1e-12)


def test_negative_resistance_cancelling_a_positive_one_leaves_the_current_undetermined():
    """R1 + R2 = 0 in series with a voltage source: the equations have no unique solution.

    The branch has zero resistance across a non-zero source voltage, so the
    tableau is singular: ``initialize()`` already compiles the topology, and the
    solver names the variables it cannot determine (among them the ammeter
    current, which the ODE requires) instead of returning a value.
    """
    model = ElectricalModel("neg_r_cancel")
    model.add_node(0, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=12.0), p=1, n=0)
    model.add_component(Resistor("R1", 10.0), p=1, n=2)
    model.add_component(Resistor("R2", -10.0), p=2, n=3)
    model.add_component(Ammeter(name="AM1"), p=3, n=0)

    ode = ElectricalODE(model)
    with pytest.raises(ValueError, match=r"Could not solve circuit equations.*neg_r_cancel__AM1__i"):
        ode.initialize()


def test_negative_resistance_with_an_inductor_grows_exponentially():
    """An RL branch with R < 0 has a positive eigenvalue: the current runs away.

    ``L der(i) = V - R i`` gives ``i(t) = V/R (1 - exp(-R t / L))``, which for
    V = 10 V, R = -5 Ohm and L = 1 H is ``-2 (1 - exp(5 t))`` from i(0) = 0.
    The state equation is checked against -R/L and V/L, the simulation against
    that solution.
    """
    engine = Engine(_negative_resistance_model("neg_r_rl", -5.0, inductance=1.0))
    engine.initialize()
    engine.settings.max_step_size = 1e-3
    result = engine.run_simulation(t_span=(0.0, 1.0))

    assert result["success"]
    A, B, _, _ = engine.electrical_ode.state_space
    np.testing.assert_allclose(A, np.array([[5.0]]), rtol=1e-12)
    np.testing.assert_allclose(B, np.array([[1.0]]), rtol=1e-12)

    times = np.asarray(result["t"])
    currents = np.asarray(result["y"])[0]
    expected = -2.0 * (1.0 - np.exp(5.0 * times))
    np.testing.assert_allclose(currents, expected, rtol=1e-6)


def test_current_source_feeding_parallel_positive_and_negative_resistances():
    """A negative resistor in parallel with a positive one: R1 || R2 = R1 R2 / (R1 + R2).

    I1 = 3 A into R1 = 10 Ohm parallel to R2 = -20 Ohm sees 20 Ohm, so the node
    sits at 60 V, R1 draws 6 A and R2 delivers -3 A; the two currents add up to
    the source current.
    """
    model = ElectricalModel("neg_r_parallel")
    model.add_node(0, is_ground=True)
    model.add_component(CurrentSource("I1", current=3.0), p=0, n=1)
    model.add_component(Resistor("R1", 10.0), p=1, n=2)
    model.add_component(Ammeter(name="AM1"), p=2, n=0)
    model.add_component(Resistor("R2", -20.0), p=1, n=3)
    model.add_component(Ammeter(name="AM2"), p=3, n=0)
    model.add_component(Voltmeter(name="VM1"), p=1, n=0)

    ode = ElectricalODE(model)
    ode.initialize()
    ode.update(0.0, np.zeros(0), np.array([3.0]))

    _, _, _, D = ode.state_space
    idx = ode.outputs.name_to_idx_map
    readings = {name: D[idx[name], 0] * 3.0 for name in ("VM1", "AM1", "AM2")}
    assert readings["VM1"] == pytest.approx(60.0, rel=1e-12)
    assert readings["AM1"] == pytest.approx(6.0, rel=1e-12)
    assert readings["AM2"] == pytest.approx(-3.0, rel=1e-12)
    assert readings["AM1"] + readings["AM2"] == pytest.approx(3.0, rel=1e-12)
