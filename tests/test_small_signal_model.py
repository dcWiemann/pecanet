import numpy as np

from pecanet.control import (
    Constant,
    Cos,
    Gain,
    InPort,
    OutPort,
    Product,
    Sin,
    StateSpaceModel,
    Step,
    Sum,
    ControlODE,
    ControlModel,
)
from pecanet.system import SmallSignalModel


def _build_control_model() -> ControlModel:
    """
    Build a ControlModel that uses every requested block type.

    Topology:
        InPort("Ref") ──┐
                         ├─► Sum(+,−) ──► Product ──► SSM ──► OutPort("Output")
        Step("Dist")  ───┘                  ▲
                                            │
        Constant("K") ─────────────────────┘

    Blocks used: Step, Constant, Sum, Product, StateSpaceModel, InPort, OutPort
    """
    model = ControlModel("ssm_test_model")

    ref = InPort(name="Ref", outport_shapes=[(1,)])
    output = OutPort(name="Output")
    dist = Step(name="Dist", t0=0.5, initial_value=0.0, final_value=1.0)
    summer = Sum(name="Sum", signs=[1, -1], n_inports=2)
    gain_const = Constant(name="K", value=2.0)
    product = Product(name="Prod", n_inports=2)
    plant = StateSpaceModel(
        name="Plant",
        A=[[-1.0]],
        B=[[1.0]],
        C=[[1.0]],
        D=[[0.0]],
    )

    model.add(ref, output, dist, summer, gain_const, product, plant)

    with model:
        ref.outports[0] >> summer.inports[0]
        dist.outports[0] >> summer.inports[1]
        summer.outports[0] >> product.inports[0]
        gain_const.outports[0] >> product.inports[1]
        product.outports[0] >> plant.inports[0]
        plant.outports[0] >> output.inports[0]

    return model


def test_small_signal_model_instantiation():
    model = _build_control_model()

    # ControlModel does not yet expose inputs/states as properties;
    # SmallSignalModel derives input/state names from the model blocks.

    ssm = SmallSignalModel(model)
    ssm.initialize()

    assert ssm.control_model is model
    assert ssm.electrical_model is None
    assert model.initialized is True
    assert ssm.operating_point is not None

    # Verify input names were populated from system inputs (InPort + sources)
    input_names = ssm.operating_point.input_names
    assert "Ref" in input_names
    assert "Dist" in input_names
    assert "K" in input_names

    # Verify state names were populated from state-bearing blocks
    state_names = ssm.operating_point.state_names
    assert "Plant" in state_names

    # Operating point values should all be None before set_op
    assert all(v is None for v in ssm.operating_point.input_values)
    assert all(v is None for v in ssm.operating_point.state_values)


def test_small_signal_model_linearize_with_steady_state_op():
    """Linearize a nonlinear ControlModel using an OperatingPoint from find_steady_state()."""
    model = ControlModel("ssm_linearize_op_test")

    ref_input = InPort(name="Ref", outport_shapes=[(1,)])
    output_port = OutPort(name="Output")
    sin_block = Sin(name="Sin")
    plant = StateSpaceModel(
        name="Plant",
        A=[[-2.0]],
        B=[[1.0]],
        C=[[1.0]],
        D=[[0.0]],
    )

    model.add(ref_input, output_port, sin_block, plant)

    with model:
        ref_input.outports[0] >> sin_block.inports[0]
        sin_block.outports[0] >> plant.inports[0]
        plant.outports[0] >> output_port.inports[0]

    model.initialize()

    u0 = np.array([np.pi / 3])
    ctrl_ode = ControlODE(model)
    op = ctrl_ode.find_steady_state(u0, x0=np.array([0.0]))

    expected_state = 0.5 * np.sin(u0)
    np.testing.assert_allclose(op.state_values, expected_state, atol=1e-10)
    np.testing.assert_allclose(op.input_values, u0, atol=1e-10)

    ssm = SmallSignalModel(model)
    ssm.set_op(inputs={"Ref": 0.0}, states={"Plant": 0.0})

    lin_sys = ssm.linearize(op)
    ode_io_system = ssm.ode.io_system

    assert ssm.io_system is lin_sys
    assert list(lin_sys.input_labels) == list(ode_io_system.input_labels)
    assert list(lin_sys.output_labels) == list(ode_io_system.output_labels)
    assert list(lin_sys.state_labels) == list(ode_io_system.state_labels)

    expected_A = np.array([[-2.0]])
    expected_B = np.array([[np.cos(u0[0])]])
    expected_C = np.array([[1.0]])
    expected_D = np.array([[0.0]])

    np.testing.assert_allclose(lin_sys.A, expected_A, atol=1e-6)
    np.testing.assert_allclose(lin_sys.B, expected_B, atol=1e-6)
    np.testing.assert_allclose(lin_sys.C, expected_C, atol=1e-6)
    np.testing.assert_allclose(lin_sys.D, expected_D, atol=1e-6)


def test_small_signal_model_linearize_outputs_match_nonlinear_near_op():
    """Compare linearized and nonlinear outputs at and near an operating point."""
    model = ControlModel("ssm_linearize_output_compare")

    ref_input = InPort(name="Input", outport_shapes=[(1,)])
    output_port = OutPort(name="Output")
    sin_block = Sin(name="Sin")
    cos_block = Cos(name="Cos")
    input_tap = Gain(name="InputTap", gain=1.0)
    product = Product(name="Product", n_inports=2)
    gain_nl = Gain(name="GainNL", gain=1.25)
    gain_lin = Gain(name="GainLin", gain=0.7)
    summer = Sum(name="Sum", signs=[1, 1], n_inports=2)
    plant = StateSpaceModel(
        name="Plant",
        A=[[-1.3, 0.2], [-0.4, -0.9]],
        B=[[0.9], [0.1]],
        C=[[1.1, -0.3]],
        D=[[0.2]],
    )

    model.add(
        ref_input,
        output_port,
        sin_block,
        cos_block,
        input_tap,
        product,
        gain_nl,
        gain_lin,
        summer,
        plant,
    )

    with model:
        ref_input.outports[0] >> input_tap.inports[0]
        input_tap.outports[0] >> sin_block.inports[0]
        input_tap.outports[0] >> cos_block.inports[0]
        sin_block.outports[0] >> product.inports[0]
        cos_block.outports[0] >> product.inports[1]
        product.outports[0] >> gain_nl.inports[0]
        input_tap.outports[0] >> gain_lin.inports[0]
        gain_nl.outports[0] >> summer.inports[0]
        gain_lin.outports[0] >> summer.inports[1]
        summer.outports[0] >> plant.inports[0]
        plant.outports[0] >> output_port.inports[0]

    model.initialize()

    u0 = np.array([0.6])
    ctrl_ode = ControlODE(model)
    op = ctrl_ode.find_steady_state(u0, x0=np.zeros(2))

    ssm = SmallSignalModel(model)
    lin_sys = ssm.linearize(op)

    x0 = np.asarray(op.state_values, dtype=float).reshape(-1)
    u0 = np.asarray(op.input_values, dtype=float).reshape(-1)
    y0_nl = np.asarray(ctrl_ode.evaluate(0.0, x=x0, u=u0)).reshape(-1)

    delta_x = np.zeros_like(x0)
    delta_u = np.array([0.05])
    # control.linearize returns a delta system; add the nonlinear output offset for comparison.
    y0_lin = y0_nl + np.asarray(lin_sys.output(0.0, delta_x, np.zeros_like(u0))).reshape(-1)

    np.testing.assert_allclose(y0_lin, y0_nl, atol=1e-10)

    for sign in (1.0, -1.0):
        u_test = u0 + sign * delta_u
        y_nl = np.asarray(ctrl_ode.evaluate(0.0, x=x0, u=u_test)).reshape(-1)
        y_lin = y0_nl + np.asarray(lin_sys.output(0.0, delta_x, sign * delta_u)).reshape(-1)

        print(
            f"u={u_test}, nonlinear={y_nl}, linearized={y_lin}, delta={y_lin - y_nl}"
        )

        assert not np.allclose(y_lin, y_nl, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(y_lin, y_nl, atol=2e-3, rtol=1e-3)


def test_small_signal_model_find_steady_state_feedback_product():
    """Find the steady state of a nonlinear feedback loop using a Product block."""
    model = ControlModel("ssm_find_steady_state_feedback")

    ref_input = InPort(name="Ref", outport_shapes=[(1,)])
    summer = Sum(name="Sum", signs=[1, 1], n_inports=2)
    product = Product(name="Product", n_inports=2)
    plant = StateSpaceModel(
        name="Plant",
        A=[[-1.0]],
        B=[[1.0]],
        C=[[1.0]],
        D=[[0.0]],
    )
    output_port = OutPort(name="Output")

    model.add(ref_input, summer, product, plant, output_port)

    with model:
        ref_input.outports[0] >> summer.inports[0]
        ref_input.outports[0] >> product.inports[0]
        plant.outports[0] >> product.inports[1]
        product.outports[0] >> summer.inports[1]
        summer.outports[0] >> plant.inports[0]
        plant.outports[0] >> output_port.inports[0]

    ssm = SmallSignalModel(model)

    ref_value = 0.5
    op = ssm.find_steady_state(inputs={"Ref": ref_value})

    expected_state = np.array([ref_value / (1.0 - ref_value)])
    np.testing.assert_allclose(op.state_values, expected_state, atol=1e-8)
    np.testing.assert_allclose(op.input_values, np.array([ref_value]), atol=1e-8)
