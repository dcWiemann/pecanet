import itertools
from collections import Counter
from math import pi

import control
import numpy as np
import pytest

from pecanet.system import SystemODE, System
from pecanet.control import (
    ControlODE,
    Constant,
    Gain,
    Integrator,
    InPort,
    OutPort,
    Sin,
    StateSpaceModel,
    Sum,
    ControlModel,
)
from pecanet.electrical import (
    ElectricalODE,
    Ammeter,
    Capacitor,
    Diode,
    Inductor,
    Resistor,
    VoltageSource,
    Voltmeter,
    ElectricalModel,
)
from pecanet.engine import Engine


def _build_system():
    control_model = ControlModel("test_control_model")
    cmd = OutPort(name="V1_port")
    meas = InPort(name="M1_port")
    control_model.add(cmd, meas)

    electrical_model = ElectricalModel("test_electrical_model")
    electrical_model.add_node(0, is_ground=True)
    electrical_model.add_node(1)

    source = VoltageSource("V1", voltage=1.0)
    source.control_port_name = "V1_port"
    meter = Voltmeter(name="M1")
    meter.control_port_name = "M1_port"

    electrical_model.add_component(source, [1, 0])
    electrical_model.add_component(meter, [1, 0])

    return System(
        name="test_system",
        control_model=control_model,
        electrical_model=electrical_model,
    )


def _build_feedback_system(n_phases: int = 1):
    """Create a feedback control/electrical pair with matching port names.

    Args:
        n_phases: Number of electrical phases; control ports and plant are sized to match.
    """
    n_phases = int(n_phases)
    port_shape = (n_phases,)
    control_model = ControlModel("feedback_control_model")
    # i_ref = InPort(name="I_ref", outport_shapes=[port_shape])
    i_ref = Constant(name="I_ref", value=np.ones(port_shape), outport_shapes=[port_shape])
    i_meas = InPort(name="I_meas", outport_shapes=[port_shape])
    add = Sum(name="Add", signs=[1, -1], n_inports=2)
    gain = Gain(name="K", gain=2.0)
    plant = StateSpaceModel(
        name="Plant",
        A=-1.0 * np.eye(n_phases),
        B=np.eye(n_phases),
        C=np.eye(n_phases),
        D=np.zeros((n_phases, n_phases), dtype=float),
    )
    v_cmd = OutPort(name="V_cmd", inport_shapes=[port_shape])

    control_model.add(i_ref, i_meas, add, gain, plant, v_cmd)
    with control_model:
        i_ref.outports[0] >> add.inports[0]
        i_meas.outports[0] >> add.inports[1]
        add.outports[0] >> gain.inports[0]
        gain.outports[0] >> plant.inports[0]
        plant.outports[0] >> v_cmd.inports[0]

    electrical_model = ElectricalModel("feedback_electrical_model", n_phases=n_phases)
    electrical_model.add_node(0, is_ground=True)
    electrical_model.add_node(1)
    electrical_model.add_node(2)
    electrical_model.add_node(3)
    electrical_model.add_node(4)

    source = VoltageSource("Vsrc", control_port_name="V_cmd")
    resistor = Resistor("R1", resistance=1.0)
    inductor = Inductor("L1", inductance=0.5)
    capacitor = Capacitor("C1", capacitance=1.0)
    ammeter = Ammeter(name="A1", control_port_name="I_meas")

    electrical_model.add_component(source, terminals=[1, 0])
    electrical_model.add_component(resistor, terminals=[1, 2])
    electrical_model.add_component(inductor, terminals=[2, 3])
    electrical_model.add_component(capacitor, terminals=[3, 4])
    electrical_model.add_component(ammeter, terminals=[4, 0])

    return System(
        name=f"feedback_system_{n_phases}p",
        control_model=control_model,
        electrical_model=electrical_model,
    )


def _matches_state_space_permutations(
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    D: np.ndarray,
    expected_A: np.ndarray,
    expected_B: np.ndarray,
    expected_C: np.ndarray,
    expected_D: np.ndarray,
) -> tuple[bool, bool]:
    """Return (shapes_ok, values_ok) for A/B/C/D against expected permutations."""
    if (
        A.shape != expected_A.shape
        or B.shape != expected_B.shape
        or C.shape != expected_C.shape
        or D.shape != expected_D.shape
    ):
        return False, False

    state_perms = list(itertools.permutations(range(expected_A.shape[0])))
    input_perms = list(itertools.permutations(range(expected_B.shape[1])))
    output_perms = list(itertools.permutations(range(expected_C.shape[0])))

    for state_perm in state_perms:
        state_idx = list(state_perm)
        A_perm = expected_A[np.ix_(state_idx, state_idx)]
        if not np.allclose(A, A_perm):
            continue
        B_state_perm = expected_B[state_idx, :]
        C_state_perm = expected_C[:, state_idx]
        for input_perm in input_perms:
            input_idx = list(input_perm)
            B_perm = B_state_perm[:, input_idx]
            if not np.allclose(B, B_perm):
                continue
            D_input_perm = expected_D[:, input_idx]
            for output_perm in output_perms:
                output_idx = list(output_perm)
                C_perm = C_state_perm[output_idx, :]
                D_perm = D_input_perm[output_idx, :]
                if np.allclose(C, C_perm) and np.allclose(D, D_perm):
                    return True, True

    return True, False


def test_system_ode_connections_by_port_name():
    system = _build_system()
    system_ode = SystemODE(system)
    system_ode.initialize()

    connections = system_ode.connections

    normalized = [tuple(sorted(conn)) for conn in connections]
    expected = [((0, 0), (1, 0)), ((0, 0), (1, 0))]
    assert Counter(normalized) == Counter(expected)


def test_system_ode_evaluate_sources_as_dict():
    """evaluate_sources should return expected values with/without as_dict."""
    system = _build_feedback_system(n_phases=2)
    system_ode = SystemODE(system)
    system_ode.initialize()

    expected_names = {str(item.name) for item in system_ode.inputs.items}
    assert expected_names
    expected_value = np.ones(2, dtype=float)

    for t in (0.0, 1.5):
        sources_dict = system_ode.evaluate_sources(t, as_dict=True)

        assert isinstance(sources_dict, dict)
        assert set(sources_dict.keys()) == expected_names
        assert "I_ref" in sources_dict
        np.testing.assert_allclose(sources_dict["I_ref"], expected_value)

        sources_list = system_ode.evaluate_sources(t)
        vector = np.concatenate([np.asarray(v).flatten() for v in sources_list])
        np.testing.assert_allclose(vector, expected_value)


def _build_fixed_source_rc_models():
    """RC low-pass driven by a fixed 5 V electrical source (no control port)."""
    electrical_model = ElectricalModel("rc")
    electrical_model.add_node(0, is_ground=True)
    electrical_model.add_component(VoltageSource("V1", voltage=5.0), p=1, n=0)
    electrical_model.add_component(Resistor("R1", resistance=1.0), p=1, n=2)
    electrical_model.add_component(Capacitor("C1", capacitance=1.0), p=2, n=0)
    electrical_model.add_component(Voltmeter(name="VM"), p=2, n=0)
    return electrical_model, ControlModel("rc_control")


def test_system_ode_evaluate_sources_fixed_electrical_source():
    """A fixed electrical source is sampled with evaluate(t) like a control source."""
    electrical_model, control_model = _build_fixed_source_rc_models()
    system_ode = SystemODE(System("rc_system", control_model=control_model, electrical_model=electrical_model))
    system_ode.initialize()

    assert system_ode.inputs.names == ["V1"]
    assert system_ode.evaluate_sources(0.0) == [5.0]
    assert system_ode.evaluate_sources(1.0, as_dict=True) == {"V1": 5.0}


def test_engine_simulates_fixed_electrical_source():
    """The RC voltage follows 5 V * (1 - exp(-t / RC)) for a fixed 5 V source."""
    electrical_model, control_model = _build_fixed_source_rc_models()
    engine = Engine(electrical_model, control_model)
    engine.initialize()

    result = engine.run_simulation(t_span=(0.0, 2.0))

    assert result["success"]
    t = np.asarray(result["data"]["t"])
    v_c = np.asarray(result["data"]["rc__VM__v"])
    np.testing.assert_allclose(v_c, 5.0 * (1.0 - np.exp(-t)), atol=1e-3)


def test_flatten_values_keeps_order_and_dtype():
    """_flatten_values gives the same values, order and dtype as flattening each value."""
    electrical_model, control_model = _build_fixed_source_rc_models()
    system_ode = SystemODE(System("rc_system", control_model=control_model, electrical_model=electrical_model))
    cases = [
        [5.0, -1.0, 2.5],  # float sources (one np.array() call)
        [5, 0, 1],  # int sources, e.g. JSON-parsed Constant values (one np.array() call)
        [True, 2.5],  # bool and float, promoted to float
        [np.float32(0.25), 1.0],  # other NumPy scalars (value by value)
        [np.array([1.0, 2.0]), 3.0, [4, 5]],  # arrays and lists (value by value)
        np.array([1.0, 2.0]),  # a flat input vector
    ]
    for values in cases:
        expected = np.concatenate([np.asarray(value).flatten() for value in values])
        result = system_ode._flatten_values(values)
        assert result.dtype == expected.dtype and np.array_equal(result, expected), values
    assert system_ode._flatten_values([]).shape == (0,)


def _build_diode_models(fixed):
    """
    5 V -> R1 (1 ohm) -> ideal diode -> C1 (1 F) || R2 (10 ohm), with a fixed or a
    Constant-driven V1, plus an unrelated control source (K0 -> Mon) that comes
    before V1 among the global sources, so V1 is not matched by its position.
    """
    electrical_model = ElectricalModel("rdc")
    electrical_model.add_node(0, is_ground=True)
    control_model = ControlModel("rdc_control")
    unrelated, monitor = Constant(name="K0", value=-1.0), OutPort(name="Mon")
    control_model.add(unrelated, monitor)
    control_model.connect(unrelated, 0, monitor, 0)
    if fixed:
        electrical_model.add_component(VoltageSource("V1", voltage=5.0), p=1, n=0)
    else:
        electrical_model.add_component(VoltageSource("V1", control_port_name="V1_port"), p=1, n=0)
        constant, port = Constant(name="K1", value=5.0), OutPort(name="V1_port")
        control_model.add(constant, port)
        control_model.connect(constant, 0, port, 0)
    electrical_model.add_component(Resistor("R1", resistance=1.0), p=1, n=2)
    electrical_model.add_component(Diode("D1"), p=2, n=3)
    electrical_model.add_component(Capacitor("C1", capacitance=1.0), p=3, n=0)
    electrical_model.add_component(Resistor("R2", resistance=10.0), p=3, n=0)
    electrical_model.add_component(Voltmeter(name="VM"), p=3, n=0)
    return electrical_model, control_model


def test_system_ode_maps_fixed_electrical_source_to_its_electrical_input():
    """M_src2e matches a fixed source (no control port) to its own electrical input, not by position."""
    electrical_model, control_model = _build_diode_models(fixed=True)
    system_ode = SystemODE(System("rdc_system", control_model=control_model, electrical_model=electrical_model))
    system_ode.initialize()

    assert system_ode.inputs.names == ["K0", "V1"]
    assert np.array_equal(system_ode.M_src2e(), np.array([[0.0, 1.0]]))


@pytest.mark.parametrize("fixed", [True, False], ids=["fixed_source", "control_driven_source"])
def test_engine_fixed_electrical_source_drives_diode_states(fixed):
    """
    The diode state detection sees the value of a fixed electrical source.

    The forward-biased diode conducts, so v_C(t) = 5 * 10/11 * (1 - exp(-1.1 t)),
    as for the same circuit driven by Constant -> OutPort (see _build_diode_models()).
    """
    electrical_model, control_model = _build_diode_models(fixed)
    engine = Engine(electrical_model, control_model)
    engine.initialize()

    result = engine.run_simulation(t_span=(0.0, 2.0))

    assert result["success"]
    t = np.asarray(result["data"]["t"])
    v_c = np.asarray(result["data"]["rdc__VM__v"])
    np.testing.assert_allclose(v_c, 50.0 / 11.0 * (1.0 - np.exp(-1.1 * t)), atol=1e-3)


def test_system_ode_interconnect_feedback_state_space():
    system = _build_feedback_system()
    system_ode = SystemODE(system)
    system_ode.initialize()

    io_system = system_ode.interconnect()

    assert isinstance(io_system, control.InputOutputSystem)
    assert io_system.nstates == 3
    assert io_system.ninputs == 1
    assert io_system.noutputs == 2
    assert Counter(io_system.input_labels) == Counter(["I_ref"])
    assert Counter(io_system.output_labels) == Counter(["V_cmd", "I_meas"])

    assert np.array_equal(system_ode.M_c2e_model_inp(), np.array([[1.0]]))

    sys_ss = control.ss(io_system)
    A = np.asarray(sys_ss.A, dtype=float)
    B = np.asarray(sys_ss.B, dtype=float)
    C = np.asarray(sys_ss.C, dtype=float)
    D = np.asarray(sys_ss.D, dtype=float)

    expected_A = np.array(
        [
            [-1.0, -2.0, 0.0],
            [2.0, -2.0, -2.0],
            [0.0, 1.0, 0.0],
        ]
    )
    expected_B = np.array([[2.0], [0.0], [0.0]])
    expected_C = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    expected_D = np.zeros((2, 1), dtype=float)

    shapes_ok, values_ok = _matches_state_space_permutations(
        A, B, C, D, expected_A, expected_B, expected_C, expected_D
    )
    assert shapes_ok, "Coupled state-space has unexpected matrix shapes"
    assert values_ok, (
        "Coupled state-space does not match expected matrices "
        "(up to state/input/output permutations)"
    )


def test_system_ode_interconnect_feedback_state_space_two_phase():
    """Ensure interconnect handles two-phase electrical models."""
    n_phases = 2
    system = _build_feedback_system(n_phases=n_phases)
    system_ode = SystemODE(system)

    io_system = system_ode.interconnect()

    assert isinstance(io_system, control.InputOutputSystem)
    assert io_system.nstates == 6
    assert io_system.ninputs == 2
    assert io_system.noutputs == 4
    assert Counter(io_system.input_labels) == Counter(["I_ref__0", "I_ref__1"])
    assert Counter(io_system.output_labels) == Counter(
        ["V_cmd__0", "V_cmd__1", "I_meas__0", "I_meas__1"]
    )
    ctrl_ode = next(ode for ode in system_ode.odes if isinstance(ode, ControlODE))
    elec_ode = next(ode for ode in system_ode.odes if isinstance(ode, ElectricalODE))
    expected_state_labels = [
        f"{ctrl_ode.io_system.name}_{label}"
        for label in ctrl_ode.io_system.state_labels
    ]
    expected_state_labels.extend(
        f"{elec_ode.io_system.name}_{label}"
        for label in elec_ode.io_system.state_labels
    )
    assert list(io_system.state_labels) == expected_state_labels

    assert np.array_equal(system_ode.M_c2e_model_inp(), np.eye(n_phases, dtype=float))

    sys_ss = control.ss(io_system)
    A = np.asarray(sys_ss.A, dtype=float)
    B = np.asarray(sys_ss.B, dtype=float)
    C = np.asarray(sys_ss.C, dtype=float)
    D = np.asarray(sys_ss.D, dtype=float)

    expected_A_single = np.array(
        [
            [-1.0, -2.0, 0.0],
            [2.0, -2.0, -2.0],
            [0.0, 1.0, 0.0],
        ]
    )
    expected_B_single = np.array([[2.0], [0.0], [0.0]])
    expected_C_single = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    expected_A = np.kron(np.eye(n_phases), expected_A_single)
    expected_B = np.kron(np.eye(n_phases), expected_B_single)
    expected_C = np.kron(np.eye(n_phases), expected_C_single)
    expected_C = expected_C[[0, 2, 1, 3], :]
    expected_D = np.zeros((4, 2), dtype=float)

    shapes_ok, values_ok = _matches_state_space_permutations(
        A, B, C, D, expected_A, expected_B, expected_C, expected_D
    )
    assert shapes_ok, "Coupled two-phase state-space has unexpected matrix shapes"
    assert values_ok, (
        "Coupled two-phase state-space does not match expected matrices "
        "(up to state/input/output permutations)"
    )


def test_system_ode_update_initializes_and_interconnects_on_change(monkeypatch):
    """SystemODE.update should initialize and interconnect when a subsystem changes."""
    system = _build_feedback_system()
    system_ode = SystemODE(system)

    monkeypatch.setattr(ElectricalODE, "update", lambda *args, **kwargs: True)

    calls = {"count": 0}

    def _fake_interconnect():
        calls["count"] += 1
        return "io_system"

    monkeypatch.setattr(system_ode, "interconnect", _fake_interconnect)

    assert system_ode.odes == []
    changed = system_ode.update(0.0, x=np.array([]), sw=np.array([]))

    assert changed
    assert system_ode.odes
    assert calls["count"] == 1


def test_system_ode_update_skips_interconnect_when_unchanged(monkeypatch):
    """SystemODE.update should skip interconnect when no subsystem changes."""
    system = _build_feedback_system()
    system_ode = SystemODE(system)

    monkeypatch.setattr(ElectricalODE, "update", lambda *args, **kwargs: False)

    calls = {"count": 0}

    def _fake_interconnect():
        calls["count"] += 1
        return "io_system"

    monkeypatch.setattr(system_ode, "interconnect", _fake_interconnect)

    changed = system_ode.update(0.0, x=np.array([]), sw=np.array([]))

    assert not changed
    assert calls["count"] == 0


def _build_single_line_models():
    """Build control and electrical models for a 2-phase single line test.

    Uses Inductor (not DQInductor), ref_frame="natural", and sinusoidal voltage
    inputs with 90 degree phase shift between the two phases. The control model
    uses Constant, Integrator, and Sin blocks to generate the sinusoidal signals.

    Returns:
        tuple[ControlModel, ElectricalModel]: Control and electrical models.
    """
    w_n = 50 * 2 * pi

    em = ElectricalModel(
        "single_line_electrical",
        n_phases=2,
        ref_frame="natural",
        w_n=w_n,
    )
    em.add_node(0, is_ground=True)

    v_vsg = VoltageSource("V_VSG", control_port_name="v_vsg")
    resistor = Resistor("R", resistance=1.0)
    inductor = Inductor("L", inductance=0.01 / w_n)
    ammeter = Ammeter(name="I_VSG", control_port_name="i_vsg")
    v_inf = VoltageSource("V_inf", control_port_name="v_inf")

    em.add_component(v_vsg, [1, 0])
    em.add_component(resistor, [1, 2])
    em.add_component(inductor, [2, 3])
    em.add_component(ammeter, [3, 4])
    em.add_component(v_inf, [4, 0])

    cm = ControlModel("single_line_control")

    # Build sinusoidal input using Constant, Integrator, Sin blocks
    # theta = integral(w_n), output = sin(theta) for phase 0, sin(theta + pi/2) for phase 1
    const_w_vsg = Constant(name="w_vsg", value=w_n)
    const_w_inf = Constant(name="w_inf", value=w_n)
    integrator_vsg = Integrator(name="theta_vsg", x_init=0.0)
    integrator_inf = Integrator(name="theta_inf", x_init=0.0)

    # Sin blocks for phase 0
    sin_vsg_0 = Sin(name="sin_vsg_0")
    sin_inf_0 = Sin(name="sin_inf_0")

    # For phase 1: sin(theta + pi/2) = cos(theta)
    # We add pi/2 offset to theta before applying sin
    const_offset = Constant(name="phase_offset", value=pi / 2)
    sum_vsg_offset = Sum(name="theta_vsg_offset", signs="++", n_inports=2)
    sum_inf_offset = Sum(name="theta_inf_offset", signs="++", n_inports=2)
    sin_vsg_1 = Sin(name="sin_vsg_1")
    sin_inf_1 = Sin(name="sin_inf_1")

    # Gain blocks to broadcast scalar to vector [val, 0] and [0, val]
    gain_vsg_0 = Gain(name="gain_vsg_0", gain=np.array([1.0, 0.0]))
    gain_vsg_1 = Gain(name="gain_vsg_1", gain=np.array([0.0, 1.0]))
    gain_inf_0 = Gain(name="gain_inf_0", gain=np.array([1.0, 0.0]))
    gain_inf_1 = Gain(name="gain_inf_1", gain=np.array([0.0, 1.0]))

    # Sum blocks to combine phases into 2-element vectors
    sum_v_vsg = Sum(name="sum_v_vsg", signs="++", n_inports=2)
    sum_v_inf = Sum(name="sum_v_inf", signs="++", n_inports=2)

    # Output ports for voltage sources
    v_vsg_port = OutPort(name="v_vsg", inport_shapes=[(2,)])
    v_inf_port = OutPort(name="v_inf", inport_shapes=[(2,)])
    i_vsg_port = InPort(name="i_vsg", outport_shapes=[(2,)])

    # System output for current measurement
    i_out = OutPort(
        name="I_meas", is_system_output=True, inport_shapes=[(2,)]
    )

    cm.add(
        const_w_vsg,
        const_w_inf,
        integrator_vsg,
        integrator_inf,
        sin_vsg_0,
        sin_inf_0,
        const_offset,
        sum_vsg_offset,
        sum_inf_offset,
        sin_vsg_1,
        sin_inf_1,
        gain_vsg_0,
        gain_vsg_1,
        gain_inf_0,
        gain_inf_1,
        sum_v_vsg,
        sum_v_inf,
        v_vsg_port,
        v_inf_port,
        i_vsg_port,
        i_out,
    )

    with cm:
        # VSG voltage generation: theta_vsg = integral(w_n)
        const_w_vsg.outports[0] >> integrator_vsg.inports[0]
        integrator_vsg.outports[0] >> sin_vsg_0.inports[0]

        # VSG phase 1: sin(theta + pi/2)
        integrator_vsg.outports[0] >> sum_vsg_offset.inports[0]
        const_offset.outports[0] >> sum_vsg_offset.inports[1]
        sum_vsg_offset.outports[0] >> sin_vsg_1.inports[0]

        # Broadcast to 2-phase vector for VSG
        sin_vsg_0.outports[0] >> gain_vsg_0.inports[0]
        sin_vsg_1.outports[0] >> gain_vsg_1.inports[0]
        gain_vsg_0.outports[0] >> sum_v_vsg.inports[0]
        gain_vsg_1.outports[0] >> sum_v_vsg.inports[1]
        sum_v_vsg.outports[0] >> v_vsg_port.inports[0]

        # Inf bus voltage generation: theta_inf = integral(w_n)
        const_w_inf.outports[0] >> integrator_inf.inports[0]
        integrator_inf.outports[0] >> sin_inf_0.inports[0]

        # Inf bus phase 1: sin(theta + pi/2)
        integrator_inf.outports[0] >> sum_inf_offset.inports[0]
        const_offset.outports[0] >> sum_inf_offset.inports[1]
        sum_inf_offset.outports[0] >> sin_inf_1.inports[0]

        # Broadcast to 2-phase vector for Inf bus
        sin_inf_0.outports[0] >> gain_inf_0.inports[0]
        sin_inf_1.outports[0] >> gain_inf_1.inports[0]
        gain_inf_0.outports[0] >> sum_v_inf.inports[0]
        gain_inf_1.outports[0] >> sum_v_inf.inports[1]
        sum_v_inf.outports[0] >> v_inf_port.inports[0]

        # Output current measurement
        i_vsg_port.outports[0] >> i_out.inports[0]

    return cm, em


def plot_single_line_results(result, engine):
    """Plot state and output trajectories from a single line simulation.

    This function is separate from the test so that plots are not shown during
    normal test runs.

    Args:
        result: Simulation result dictionary from engine.run_simulation().
        engine: The Engine instance used for simulation.
    """
    import matplotlib.pyplot as plt

    if not result.get("success", False):
        raise ValueError(result.get("message", "Simulation failed"))

    t = result.get("t")
    y = result.get("y")
    outputs = result.get("out")

    y_array = np.asarray(y) if y is not None else np.empty((0, 0))
    if y_array.ndim == 1:
        y_array = y_array.reshape(1, -1)

    output_array = np.asarray(outputs) if outputs is not None else None
    if output_array is not None and output_array.size and engine.system_ode.io_system is None:
        engine.system_ode.interconnect()
    output_labels = []
    if engine.system_ode.io_system is not None:
        output_labels = list(getattr(engine.system_ode.io_system, "output_labels", []))

    n_states = y_array.shape[0] if y_array.size else 0
    n_outputs = 0
    if output_array is not None and output_array.ndim == 2 and output_array.shape[1] > 1:
        n_outputs = output_array.shape[1] - 1

    total_plots = n_states + n_outputs
    if total_plots == 0:
        return

    fig, axes = plt.subplots(total_plots, 1, figsize=(10, 2 * total_plots), squeeze=False)
    axes = axes.flatten()

    plot_idx = 0
    for idx in range(n_states):
        label = f"state_{idx}"
        axes[plot_idx].plot(t, y_array[idx], label=label)
        axes[plot_idx].grid(True, alpha=0.3)
        axes[plot_idx].legend()
        plot_idx += 1

    if n_outputs:
        t_out = output_array[:, 0]
        for idx in range(n_outputs):
            label = output_labels[idx] if idx < len(output_labels) else f"out_{idx}"
            axes[plot_idx].plot(t_out, output_array[:, idx + 1], label=label)
            axes[plot_idx].grid(True, alpha=0.3)
            axes[plot_idx].legend()
            plot_idx += 1

    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.show()


def test_single_line_interconnect():
    """Test SystemODE interconnect with a 2-phase single line model.

    Uses Inductor, ref_frame="natural", and sinusoidal voltage inputs with
    90 degree phase shift between phases. The control model uses Constant,
    Integrator, and Sin blocks to generate the sinusoidal signals.

    Verifies:
    - SystemODE.interconnect produces a system with 4 states:
      2 from control integrators (theta_vsg, theta_inf) + 2 from inductor currents
    - SystemODE has no inputs (no control sources, all voltage sources driven by control ports)
    - The interconnected io_system input order matches SystemODE.inputs
    """
    control_model, electrical_model = _build_single_line_models()
    system = System(
        name="single_line_system",
        control_model=control_model,
        electrical_model=electrical_model,
    )
    system_ode = SystemODE(system)
    system_ode.initialize()

    # Interconnect the system
    io_system = system_ode.interconnect()

    # Verify the interconnected system has the expected structure
    assert io_system is not None, "interconnect() should return an io_system"

    # Expected: 2 control states (integrators) + 2 electrical states (inductor currents) = 4 states
    expected_states = 4
    assert io_system.nstates == expected_states, (
        f"Expected {expected_states} states (2 integrators + 2 inductor currents), "
        f"got {io_system.nstates}"
    )

    # Control sources are exposed as SystemODE inputs.
    n_system_ode_inputs = len(system_ode.inputs.items) if system_ode.inputs else 0
    assert n_system_ode_inputs == 3, (
        f"Expected 3 SystemODE inputs (control sources), got {n_system_ode_inputs}"
    )

    # io_system should have the same number of scalar inputs as SystemODE.inputs
    input_channels = 0
    for idx in system_ode.inputs.idx:
        input_channels += len(idx) if isinstance(idx, list) else 1
    assert io_system.ninputs == input_channels, (
        f"io_system.ninputs ({io_system.ninputs}) should match "
        f"SystemODE input channels ({input_channels})"
    )

    # Verify input labels match SystemODE.inputs order (if there are inputs)
    if n_system_ode_inputs > 0:
        def _flatten_labels(labels):
            flattened = []
            for label in labels:
                if isinstance(label, list):
                    flattened.extend(label)
                else:
                    flattened.append(label)
            return flattened

        system_ode_input_labels = _flatten_labels(system_ode.inputs.labels)
        io_input_labels = list(io_system.input_labels) if io_system.input_labels else []

        deduped = []
        for label in system_ode_input_labels:
            if not deduped or deduped[-1] != label:
                deduped.append(label)

        assert deduped == io_input_labels, (
            f"io_system input labels {io_input_labels} should match "
            f"SystemODE.inputs labels {deduped}"
        )


def _set_feedback_x_init(system: System, n_phases: int) -> None:
    """Give the plant and the electrical states of _build_feedback_system distinct initial values."""
    system.control_model.get_block("Plant").x_init = [0.1 * (k + 1) for k in range(n_phases)]
    components = {component.name: component for component in system.electrical_model.components.items}
    components["L1"].x_init = [1.0 + k for k in range(n_phases)]
    components["C1"].x_init = [3.0 + k for k in range(n_phases)]


def test_system_ode_x_init_joins_the_child_ode_lists():
    """SystemODE.x_init is the control list followed by the electrical list, at the child state positions."""
    system = _build_feedback_system(n_phases=2)
    _set_feedback_x_init(system, n_phases=2)
    system_ode = SystemODE(system)
    system_ode.initialize()

    ctrl_ode = next(ode for ode in system_ode.odes if isinstance(ode, ControlODE))
    elec_ode = next(ode for ode in system_ode.odes if isinstance(ode, ElectricalODE))
    assert ctrl_ode.x_init == system.control_model.x_init == [0.1, 0.2]
    assert elec_ode.x_init == system.electrical_model.x_init
    assert sorted(elec_ode.x_init) == [1.0, 2.0, 3.0, 4.0]
    assert system_ode.x_init == ctrl_ode.x_init + elec_ode.x_init
    assert len(system_ode.x_init) == system_ode.io_system.nstates

    x_init = np.asarray(system_ode.x_init)
    assert x_init[system_ode.sys_states_to_ctrl_states].tolist() == ctrl_ode.x_init
    assert x_init[system_ode.sys_states_to_elec_states].tolist() == elec_ode.x_init


def test_engine_run_starts_from_the_model_x_init():
    """Without initial_conditions, run_simulation starts from the x_init lists of the models."""
    system = _build_feedback_system(n_phases=1)
    _set_feedback_x_init(system, n_phases=1)
    engine = Engine(system)
    engine.initialize()

    result = engine.run_simulation((0.0, 1e-3))

    assert result["success"]
    expected = system.control_model.x_init + system.electrical_model.x_init
    assert sorted(expected) == [0.1, 1.0, 3.0]
    np.testing.assert_allclose(result["y"][:, 0], expected)
