from typing import ClassVar, Optional

import numpy as np
import pytest
from pecanet.electrical import (
    Resistor,
    Component,
    ElectricalJunction,
    PowerSwitch,
    Diode,
    Source,
    VoltageSource,
    CurrentSource,
    Ammeter,
    Voltmeter,
    Inductor,
)
from pecanet.electrical.components import _COMPONENT_REGISTRY
from pecanet.electrical.sim_info import ElectricalSimInfo
from sympy import symbols
from sympy.abc import t as t_sym


def test_component_variable_names():
    """Test that component variable names are correctly generated."""
    # Create a test component
    R1a = Resistor(name="R1", resistance=100.0)
    sim_info1 = ElectricalSimInfo(name="R1", path=("path1", "subpath"))
    R1a.set_sim_info(sim_info1)

    R1b = Resistor(name="R1", resistance=150.0)
    sim_info2 = ElectricalSimInfo(name="R1", path=("path2", "subpath"))
    R1b.set_sim_info(sim_info2)

    # Test current and voltage variable names
    assert R1a.current_var == [symbols("path1__subpath__R1__i")]
    assert R1a.voltage_var == [symbols("path1__subpath__R1__v")]
    # Test that two components with same name but different paths have different variable names
    assert R1b.current_var == [symbols("path2__subpath__R1__i")]
    assert R1b.voltage_var == [symbols("path2__subpath__R1__v")]
def test_component_id_starts_with_letter():
    """Test that component IDs must start with a letter."""
    # Valid component IDs
    Resistor(name="R1", resistance=100.0)
    Resistor(name="L1", resistance=200.0)
    Resistor(name="C1", resistance=300.0)
    
    # Invalid component IDs
    with pytest.raises(ValueError, match=r"String should match pattern '\^\[A-Za-z\]\..*'"):
        Resistor(name="1R", resistance=400.0)
    
    with pytest.raises(ValueError, match=r"String should match pattern '\^\[A-Za-z\]\..*'"):
        Resistor(name="_R1", resistance=500.0)

def test_elec_junction_voltage_var():
    """Test that ElectricalJunction voltage variable names are correctly generated."""
    # Create a test junction
    junction = ElectricalJunction(name=1)
    sim_info = ElectricalSimInfo(name="1", path=("junctions"))
    junction.set_sim_info(sim_info)
    
    # Test voltage variable name
    assert junction.voltage_var == [symbols('junctions__1__v')]

def test_unique_names():
    """Test that junction IDs can be instantiated without registry collisions."""
    ElectricalJunction(name=1)
    ElectricalJunction(name=1)

def test_power_switch_control_signal():
    """A time-driven PowerSwitch is open before its switch_time and closed from then on, in every phase."""
    switch = PowerSwitch(name="SW1", switch_time=1.0)
    switch.set_sim_info(ElectricalSimInfo(name="SW1", path=("test",), n_phases=2))

    assert switch.position(0.2).tolist() == [False, False]  # open before switch_time
    assert switch.position(1).tolist() == [True, True]  # closed from switch_time on

def test_voltage_source_input_var():
    vs = VoltageSource(name='V1', voltage=5.0)
    sim_info = ElectricalSimInfo(name='V1', path=('sources', 'V1'))
    vs.set_sim_info(sim_info)
    assert vs.input_var == vs.voltage_var


def test_current_source_input_var():
    cs = CurrentSource(name='I1', current=10.0)
    sim_info = ElectricalSimInfo(name='I1', path=('sources'))
    cs.set_sim_info(sim_info)
    assert cs.input_var == cs.current_var


def test_ammeter_output_var():
    am = Ammeter(name='A1')
    sim_info = ElectricalSimInfo(name='A1', path=('meters'))
    am.set_sim_info(sim_info)
    assert am.output_var == am.current_var


def test_voltmeter_output_var():
    vm = Voltmeter(name='VM1')
    sim_info = ElectricalSimInfo(name='VM1', path=('meters'))
    vm.set_sim_info(sim_info)
    assert vm.output_var == vm.voltage_var


def test_source_inports_from_init_args():
    vs_fixed = VoltageSource(name="V_fixed", voltage=5.0)
    vs_controlled = VoltageSource(name="V_ctrl", control_port_name="V_ctrl_port")
    cs_fixed = CurrentSource(name="I_fixed", current=1.0)
    cs_controlled = CurrentSource(name="I_ctrl", control_port_name="I_ctrl_port")

    assert vs_fixed.n_inports == 0
    assert vs_controlled.n_inports == 1
    assert cs_fixed.n_inports == 0
    assert cs_controlled.n_inports == 1

    with pytest.raises(ValueError, match="control_port_name"):
        VoltageSource(name="V_bad", voltage=1.0, control_port_name="V_bad_port")

    with pytest.raises(ValueError, match="control_port_name"):
        CurrentSource(name="I_bad", current=1.0, control_port_name="I_bad_port")

    with pytest.raises(ValueError, match="does not accept current"):
        VoltageSource(name="V_bad_current", current=1.0)

    with pytest.raises(ValueError, match="does not accept voltage"):
        CurrentSource(name="I_bad_voltage", voltage=1.0)

    with pytest.raises(ValueError, match="Either control_port_name or amplitude"):
        VoltageSource(name="V_missing")

    with pytest.raises(ValueError, match="Either control_port_name or amplitude"):
        CurrentSource(name="I_missing")

    vs_amp = VoltageSource(name="V_amp", amplitude=2.5)
    cs_amp = CurrentSource(name="I_amp", amplitude=1.5)
    assert vs_amp.voltage == pytest.approx(2.5)
    assert cs_amp.current == pytest.approx(1.5)


def test_fixed_sources_evaluate_at_time_t():
    """Electrical sources share the evaluate(t) signature of control sources."""
    vs = VoltageSource(name="V_fixed", voltage=5.0)
    cs = CurrentSource(name="I_fixed", current=2.0)
    vs_amp = VoltageSource(name="V_amp", amplitude=2.5)

    # input_value is the fixed value, not a shadowed property object.
    assert vs.input_value == pytest.approx(5.0)
    assert cs.input_value == pytest.approx(2.0)
    assert vs_amp.input_value == pytest.approx(2.5)

    for t in (0.0, 0.7, 3.0):
        assert vs.evaluate(t) == pytest.approx(5.0)
        assert cs.evaluate(t) == pytest.approx(2.0)

    vs.input_value = 3.0
    assert vs.voltage == pytest.approx(3.0)
    assert vs.evaluate(0.0) == pytest.approx(3.0)

    assert VoltageSource(name="V_ctrl", control_port_name="V_ctrl_port").evaluate(0.0) is None


# Constructor arguments of every registered component type except the sources
# (which have no equation); a new component type needs an entry here.
EQUATION_TEST_ARGS = {
    "Resistor": {"resistance": 2.0},
    "Capacitor": {"capacitance": 4.0},
    "DQCapacitor": {"capacitance": 4.0},
    "Inductor": {"inductance": 2.0},
    "DQInductor": {"inductance": 2.0},
    "PowerSwitch": {"switch_time": 1.0},
    "Diode": {},
    "Ammeter": {},
    "Voltmeter": {},
}


@pytest.mark.parametrize(
    "comp_type",
    sorted(name for name, cls in _COMPONENT_REGISTRY.items() if not issubclass(cls, Source)),
)
def test_equation_returns_one_entry_per_phase(comp_type):
    """Every component except the sources implements equation(), with one entry per phase."""
    component = _COMPONENT_REGISTRY[comp_type](name="X1", **EQUATION_TEST_ARGS[comp_type])
    # Two phases and a nominal angular frequency, as the d-q components require.
    component.set_sim_info(ElectricalSimInfo(name="X1", path=("test",), n_phases=2, w=100.0, control_value=False))

    equations = component.equation()

    assert len(equations) == 2
    if component.n_states > 0:
        # State equations d(x)/dt = rhs for the state variable x of each phase.
        assert [eq.lhs for eq in equations] == [x.diff(t_sym) for x in component.state_var]


@pytest.mark.parametrize(
    "comp_type",
    sorted(name for name, cls in _COMPONENT_REGISTRY.items() if not issubclass(cls, Source)),
)
def test_coefficients_are_per_phase_matrices(comp_type):
    """coefficients() returns (a_v, a_i, a_der), each n_phases x n_phases; a_der is regular for states, zero otherwise."""
    component = _COMPONENT_REGISTRY[comp_type](name="X1", **EQUATION_TEST_ARGS[comp_type])
    component.set_sim_info(ElectricalSimInfo(name="X1", path=("test",), n_phases=2, w=100.0, control_value=False))

    a_v, a_i, a_der = component.coefficients()

    for matrix in (a_v, a_i, a_der):
        assert isinstance(matrix, np.ndarray)
        assert matrix.shape == (2, 2)
    if component.n_states > 0:
        assert component.state_quantity in ("v", "i")
        assert np.linalg.matrix_rank(a_der) == 2
    else:
        assert not np.any(a_der)
    # Each phase equation constrains the component's own variables
    assert np.all(np.abs(np.hstack([a_v, a_i])).sum(axis=1) > 0)


@pytest.mark.parametrize("attribute", ["state_quantity", "input_quantity", "output_quantity"])
def test_quantity_class_attributes_must_be_v_or_i(attribute):
    """state_quantity, input_quantity and output_quantity accept only 'v', 'i' or None, checked at class definition."""
    with pytest.raises(TypeError, match=rf"Bad.{attribute} must be 'v', 'i' or None, got 'x'"):
        type("Bad", (Component,), {attribute: "x", "__module__": __name__})


def test_component_with_states_requires_state_quantity():
    """A component with states must declare which of its variables (v or i) the state is."""

    class Stateful(Component):
        n_states: int = 1

    with pytest.raises(ValueError, match=r"Stateful 'X1' has states but no state_quantity \('v' or 'i'\)"):
        Stateful(name="X1")


def test_coefficient_matrix_with_wrong_shape_raises():
    """Coefficient matrices must be n_phases x n_phases."""
    resistor = Resistor(name="R1", resistance=1.0)
    resistor.set_sim_info(ElectricalSimInfo(name="R1", path=("test",), n_phases=2))

    with pytest.raises(ValueError, match=r"'R1': a_v has shape \(3, 3\), expected \(2, 2\)"):
        resistor._coefficient_matrices(a_v=np.eye(3))


@pytest.mark.parametrize(
    "component",
    [PowerSwitch(name="S1", switch_time=1.0), Diode(name="D1")],
    ids=["PowerSwitch", "Diode"],
)
def test_switching_component_equation_follows_mode(component):
    """Closed (conducting): v = 0; open (blocking): i = 0."""
    component.set_sim_info(ElectricalSimInfo(name=component.name, path=("test",), control_value=True))
    assert component.equation() == component.voltage_var
    component.set_control_value(False)
    assert component.equation() == component.current_var


def test_component_without_coefficients_raises():
    """The base Component.coefficients() (and equation(), derived from it) raises NotImplementedError naming the class."""

    class Bare(Component):
        pass

    with pytest.raises(NotImplementedError, match=r"coefficients\(\) not implemented for Bare"):
        Bare(name="B1").coefficients()
    with pytest.raises(NotImplementedError, match=r"coefficients\(\) not implemented for Bare"):
        Bare(name="B1").equation()


def test_sources_have_no_equation():
    """The value of a source is an input of the electrical system, so sources have no equation."""
    with pytest.raises(NotImplementedError, match="VoltageSource 'V1' is a source"):
        VoltageSource(name="V1", voltage=1.0).equation()
    with pytest.raises(NotImplementedError, match="CurrentSource 'I1' is a source"):
        CurrentSource(name="I1", control_port_name="I1_port").equation()

# def test_source_control_port_exposes_input_var():
#     # VoltageSource: input_var should be voltage_var, control_port_name should be None (set by parser)
#     vs = VoltageSource(name="V1", voltage=12.0)
#     assert vs.input_var == vs.voltage_var
#     assert vs.control_port_name is None  # Will be set by parser
#     # CurrentSource: input_var should be current_var, control_port_name should be None (set by parser)
#     cs = CurrentSource(name="I1", current=2.0)
#     assert cs.input_var == cs.current_var
#     assert cs.control_port_name is None  # Will be set by parser


def test_state_input_output_variables_follow_the_quantity_attributes():
    """state_var, input_var and output_var are the variables the quantity attributes name.

    A component class only declares which of its variables is the state, input or
    output; e.g. a resistor subclass measuring its voltage needs ``output_quantity``
    and ``n_outputs`` only.
    """

    class SensingResistor(Resistor):
        output_quantity: ClassVar[Optional[str]] = "v"
        n_outputs: int = 1

    sim_info = ElectricalSimInfo(name="X1", path=("test",), n_phases=2)
    sensor = SensingResistor("X1", resistance=1.0)
    sensor.set_sim_info(sim_info)
    assert sensor.output_var == sensor.voltage_var
    assert sensor.state_var == [] and sensor.input_var == []

    inductor = Inductor(name="L1", inductance=1e-3)
    inductor.set_sim_info(ElectricalSimInfo(name="L1", path=("test",), n_phases=2))
    assert inductor.state_var == inductor.current_var


def test_diode_control_value_is_a_vector_per_phase():
    """A diode has one conduction mode per phase: the control value is a boolean vector."""
    diode = Diode(name="D1")
    diode.set_sim_info(ElectricalSimInfo(name="D1", path=("test",), n_phases=3, control_value=False))
    assert diode.get_control_value().tolist() == [False, False, False]  # a scalar stands for all phases

    diode.set_control_value([True, False, True])
    assert diode.get_control_value().tolist() == [True, False, True]
    assert [diode.is_short_circuit(phase) for phase in range(3)] == [True, False, True]
    assert [diode.is_open_circuit(phase) for phase in range(3)] == [False, True, False]
    # Without a phase: short (open) only if short (open) in every phase
    assert not diode.is_short_circuit() and not diode.is_open_circuit()

    a_v, a_i, a_der = diode.coefficients()
    np.testing.assert_array_equal(a_v, np.diag([1.0, 0.0, 1.0]))   # conducting phases: v = 0
    np.testing.assert_array_equal(a_i, np.diag([0.0, 1.0, 0.0]))   # blocking phase: i = 0
    assert not np.any(a_der)

    with pytest.raises(ValueError, match=r"Diode 'D1': control value needs one mode per phase \(3\)"):
        diode.set_control_value([True, False])
    with pytest.raises(ValueError, match="read-only"):
        diode.get_control_value()[0] = False
