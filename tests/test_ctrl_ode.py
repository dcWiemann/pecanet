import control
import numpy as np
import pytest

from pecanet.control import (
    Constant,
    ControlBlock,
    ControlSource,
    CosineSource,
    FixedPWM,
    Gain,
    InPort,
    Integrator,
    Mux,
    NonLinearStaticBlock,
    OutPort,
    Product,
    SISONonLinearStaticBlock,
    Sin,
    Step,
    StateSpaceModel,
    Sum,
    ControlModel,
    ControlODE,
)
from pecanet.base import OperatingPoint


def test_ctrl_ode_interconnect_overall_io_system_sources_sum_gain_ports():
    model = ControlModel("tiny_control_model")

    meas = InPort(name="Meas", outport_shapes=[(1,)])
    cmd = OutPort(name="Cmd")
    bias = Constant(name="Bias", value=0.5)
    step = Step(name="Step", t0=1.0, initial_value=0.0, final_value=2.0)
    summer = Sum(name="Sum", signs=[1, 1, 1], n_inports=3)
    gain = Gain(name="Gain", gain=3.0)

    model.add(meas, cmd, bias, step, summer, gain)

    with model:
        meas.outports[0] >> summer.inports[0]
        bias.outports[0] >> summer.inports[1]
        step.outports[0] >> summer.inports[2]
        summer.outports[0] >> gain.inports[0]
        gain.outports[0] >> cmd.inports[0]

    model.initialize()

    ctrl_ode = ControlODE(model)
    overall = ctrl_ode.interconnect_overall_io_system()

    assert isinstance(overall, control.InputOutputSystem)
    assert overall.ninputs == 3
    assert overall.noutputs == 1
    assert overall.input_labels == ["Meas", "Bias", "Step"]
    assert overall.output_labels == ["Cmd"]

    t = np.array([0.0, 2.0])
    ext_u = np.array([[1.0, 1.0]])
    int_u = [
        np.concatenate([np.ravel(value, order="C") for value in ctrl_ode.evaluate_internal_sources(ti)])
        for ti in t
    ]
    int_u = np.stack(int_u, axis=1)
    u = np.vstack((ext_u, int_u))
    response = control.input_output_response(overall, t, u, squeeze=False)

    expected = np.array([[4.5, 10.5]])
    assert np.allclose(response.outputs, expected)


def test_ctrl_ode_interconnect_overall_io_system_source_fanout():
    model = ControlModel("fanout_control_model")

    bias = Constant(name="Bias", value=1.5)
    gain_a = Gain(name="GainA", gain=2.0)
    gain_b = Gain(name="GainB", gain=-1.0)
    out_a = OutPort(name="OutA")
    out_b = OutPort(name="OutB")

    model.add(bias, gain_a, gain_b, out_a, out_b)

    with model:
        bias.outports[0] >> gain_a.inports[0]
        bias.outports[0] >> gain_b.inports[0]
        gain_a.outports[0] >> out_a.inports[0]
        gain_b.outports[0] >> out_b.inports[0]

    model.initialize()

    ctrl_ode = ControlODE(model)
    overall = ctrl_ode.interconnect_overall_io_system()

    assert overall.ninputs == 1
    assert overall.noutputs == 2
    assert overall.input_labels == ["Bias"]
    assert overall.output_labels == ["OutA", "OutB"]


def test_ctrl_ode_interconnect_overall_io_system_sources_sum_product_gain_ports():
    model = ControlModel("tiny_control_model")

    meas = InPort(name="Meas", outport_shapes=[(1,)])
    cmd = OutPort(name="Cmd")
    bias = Constant(name="Bias", value=0.5)
    step = Step(name="Step", t0=1.0, initial_value=1.0, final_value=2.0)
    summer = Sum(name="Sum", signs=[1, 1], n_inports=2)
    product = Product(name="Prod", n_inports=2)
    gain = Gain(name="Gain", gain=3.0)

    model.add(meas, cmd, bias, step, summer, product, gain)

    with model:
        meas.outports[0] >> summer.inports[0]
        bias.outports[0] >> summer.inports[1]
        summer.outports[0] >> product.inports[0]
        step.outports[0] >> product.inports[1]
        product.outports[0] >> gain.inports[0]
        gain.outports[0] >> cmd.inports[0]

    model.initialize()

    ctrl_ode = ControlODE(model)
    overall = ctrl_ode.interconnect_overall_io_system()

    assert isinstance(overall, control.InputOutputSystem)
    assert overall.ninputs == 3
    assert overall.noutputs == 1
    assert overall.input_labels == ["Meas", "Bias", "Step"]
    assert overall.output_labels == ["Cmd"]

    t = np.array([0.0, 2.0])
    ext_u = np.array([[1.0, 1.0]])
    int_u = [
        np.concatenate([np.ravel(value, order="C") for value in ctrl_ode.evaluate_internal_sources(ti)])
        for ti in t
    ]
    int_u = np.stack(int_u, axis=1)
    u = np.vstack((ext_u, int_u))
    response = control.input_output_response(overall, t, u, squeeze=False)

    expected = np.array([[4.5, 9.0]])
    assert np.allclose(response.outputs, expected)

    for idx, ti in enumerate(t):
        ui = u[:, idx]
        eval_first = np.asarray(ctrl_ode.evaluate(ti, u=ui)).ravel()
        eval_second = np.asarray(ctrl_ode.evaluate(ti, u=ui)).ravel()

        assert eval_first == eval_second
        assert eval_first == expected[:, idx]


def test_ctrl_ode_interconnect_overall_io_system_mux_gain_ports():
    model = ControlModel("mux_control_model")

    u1 = InPort(name="U1", outport_shapes=[(1,)])
    u2 = InPort(name="U2", outport_shapes=[(1,)])
    mux = Mux(name="Mux", n_inports=2)
    gain = Gain(name="Gain", gain=[1.0, -2.0], elementwise=True)
    cmd = OutPort(name="Cmd")

    model.add(u1, u2, mux, gain, cmd)

    with model:
        u1.outports[0] >> mux.inports[0]
        u2.outports[0] >> mux.inports[1]
        mux.outports[0] >> gain.inports[0]
        gain.outports[0] >> cmd.inports[0]

    model.initialize()

    ctrl_ode = ControlODE(model)
    overall = ctrl_ode.interconnect_overall_io_system()

    assert isinstance(overall, control.InputOutputSystem)
    assert overall.ninputs == 2
    assert overall.noutputs == 2
    assert overall.input_labels == ["U1", "U2"]
    assert overall.output_labels == ["Cmd__0", "Cmd__1"]

    t = np.array([0.0, 1.0])
    u = np.array([[1.0, 2.0], [3.0, -1.0]])
    response = control.input_output_response(overall, t, u, squeeze=False)

    expected = np.array([[1.0, 2.0], [-6.0, 2.0]])
    assert np.allclose(response.outputs, expected)


def test_ctrl_ode_interconnect_with_state_space_model():
    """
    Test ControlModel interconnection with a StateSpaceModel block.

    System topology:
        InPort("Ref") --> Sum(+/-) --> Gain(K) --> StateSpaceModel --> OutPort("Output")
                           ^                              |
                           |______ Step (disturbance) ____|

    The StateSpaceModel is a first-order system: dx/dt = A*x + B*u, y = C*x + D*u
    With A=-1, B=1, C=1, D=0, this represents a low-pass filter with time constant 1.

    At steady state with input u: x_ss = -A^(-1)*B*u = u, y_ss = C*x_ss = u
    """
    model = ControlModel("state_space_test_model")

    # Create blocks
    ref_input = InPort(name="Ref", outport_shapes=[(1,)])
    output_port = OutPort(name="Output")
    step_source = Step(name="StepDist", t0=0.5, initial_value=0.0, final_value=1.0)
    summer = Sum(name="ErrorSum", signs=[1, -1], n_inports=2)
    controller_gain = Gain(name="Kp", gain=2.0)
    plant = StateSpaceModel(
        name="Plant",
        A=[[-1.0]],
        B=[[1.0]],
        C=[[1.0]],
        D=[[0.0]],
    )

    model.add(ref_input, output_port, step_source, summer, controller_gain, plant)

    # Connect: Ref -> Sum(+), StepDist -> Sum(-), Sum -> Gain -> Plant -> Output
    with model:
        ref_input.outports[0] >> summer.inports[0]
        step_source.outports[0] >> summer.inports[1]
        summer.outports[0] >> controller_gain.inports[0]
        controller_gain.outports[0] >> plant.inports[0]
        plant.outports[0] >> output_port.inports[0]

    model.initialize()

    ctrl_ode = ControlODE(model)
    overall = ctrl_ode.interconnect_overall_io_system()

    assert isinstance(overall, control.InputOutputSystem)
    assert overall.nstates == 1
    assert overall.ninputs == 2
    assert overall.noutputs == 1
    assert overall.input_labels == ["Ref", "StepDist"]
    assert overall.output_labels == ["Output"]

    # Test evaluate() with multiple values of t, x, and u
    test_cases = [
        # (t, x, u_ext, expected_description)
        # Before step (t < 0.5): step_value = 0, so u_plant = Kp * (ref - 0) = 2 * ref
        # After step (t >= 0.5): step_value = 1, so u_plant = Kp * (ref - 1) = 2 * (ref - 1)
        # Output y = C*x + D*u = 1*x + 0*u = x

        # Case 1: t=0.0, x=0.0, ref=1.0 -> step=0.0, error=1.0, u_plant=2.0, y=x=0.0
        (0.0, np.array([0.0]), np.array([1.0]), 0.0),

        # Case 2: t=0.0, x=0.5, ref=1.0 -> step=0.0, error=1.0, u_plant=2.0, y=x=0.5
        (0.0, np.array([0.5]), np.array([1.0]), 0.5),

        # Case 3: t=1.0, x=0.0, ref=2.0 -> step=1.0, error=1.0, u_plant=2.0, y=x=0.0
        (1.0, np.array([0.0]), np.array([2.0]), 0.0),

        # Case 4: t=1.0, x=1.0, ref=3.0 -> step=1.0, error=2.0, u_plant=4.0, y=x=1.0
        (1.0, np.array([1.0]), np.array([3.0]), 1.0),

        # Case 5: t=0.25, x=0.25, ref=0.5 -> step=0.0, error=0.5, u_plant=1.0, y=x=0.25
        (0.25, np.array([0.25]), np.array([0.5]), 0.25),
    ]

    for t, x_init, u_ext, expected_y in test_cases:
        # Build full input vector: [external inputs, internal source inputs]
        int_sources = ctrl_ode.evaluate_internal_sources(t)
        int_u = np.concatenate([np.ravel(value, order="C") for value in int_sources])
        u_full = np.concatenate([u_ext, int_u])

        result = ctrl_ode.evaluate(t, x=x_init, u=u_full)
        result_y = np.asarray(result).ravel()[0]

        assert np.isclose(result_y, expected_y, atol=1e-10), (
            f"At t={t}, x={x_init}, u_ext={u_ext}: expected y={expected_y}, got y={result_y}"
        )

    # Additional test: verify that evaluate gives consistent results on repeated calls
    t_test = 0.75
    x_test = np.array([0.3])
    u_ext_test = np.array([1.5])
    int_sources = ctrl_ode.evaluate_internal_sources(t_test)
    int_u = np.concatenate([np.ravel(value, order="C") for value in int_sources])
    u_full_test = np.concatenate([u_ext_test, int_u])

    result1 = np.asarray(ctrl_ode.evaluate(t_test, x=x_test, u=u_full_test)).ravel()
    result2 = np.asarray(ctrl_ode.evaluate(t_test, x=x_test, u=u_full_test)).ravel()

    assert np.allclose(result1, result2), "evaluate() should return consistent results"


def test_ctrl_ode_find_steady_state_linear_system():
    """
    Build a linear ControlModel and verify find_steady_state(u0).

    System: InPort("Ref") --> Plant (StateSpaceModel) --> OutPort("Output")

    Plant: dx/dt = A*x + B*u,  y = C*x
        A = [[-2]],  B = [[3]],  C = [[1]],  D = [[0]]

    Steady state: 0 = A*x_ss + B*u0  =>  x_ss = -A^{-1} B u0 = (1/2)*3*u0 = 1.5*u0
    For u0 = [1.0]: x_ss = [1.5]
    """
    model = ControlModel("find_steady_test")

    ref_input = InPort(name="Ref", outport_shapes=[(1,)])
    output_port = OutPort(name="Output")
    plant = StateSpaceModel(
        name="Plant",
        A=[[-2.0]],
        B=[[3.0]],
        C=[[1.0]],
        D=[[0.0]],
    )

    model.add(ref_input, output_port, plant)

    with model:
        ref_input.outports[0] >> plant.inports[0]
        plant.outports[0] >> output_port.inports[0]

    model.initialize()

    u0 = np.array([1.0])
    ctrl_ode = ControlODE(model)
    op = ctrl_ode.find_steady_state(u0)

    expected = np.array([1.5])
    assert isinstance(op, OperatingPoint)
    np.testing.assert_allclose(op.state_values, expected, atol=1e-12)
    np.testing.assert_allclose(op.input_values, u0, atol=1e-12)
    assert len(op.state_names) == expected.size
    assert len(op.input_names) == u0.size


def test_ctrl_ode_find_steady_state_nonlinear_system():
    """
    Build a nonlinear ControlModel and verify find_steady_state(u0).

    System: InPort("Ref") --> Sin --> Plant (StateSpaceModel) --> OutPort("Output")

    Plant: dx/dt = A*x + B*u,  y = C*x
        A = [[-2]],  B = [[1]],  C = [[1]],  D = [[0]]

    With u = sin(ref), steady state: 0 = -2*x_ss + sin(u0)
        => x_ss = 0.5 * sin(u0)
    For u0 = pi/2: x_ss = 0.5
    """
    model = ControlModel("find_steady_nonlinear_test")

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

    u0 = np.array([np.pi / 2])
    ctrl_ode = ControlODE(model)
    op = ctrl_ode.find_steady_state(u0, x0=np.array([0.0]))

    expected = 0.5 * np.sin(u0)
    assert isinstance(op, OperatingPoint)
    np.testing.assert_allclose(op.state_values, expected, atol=1e-10)
    np.testing.assert_allclose(op.input_values, u0, atol=1e-10)
    assert len(op.state_names) == expected.size
    assert len(op.input_names) == u0.size


def test_ctrl_ode_varlists_match_io_system_labels():
    model = ControlModel("ctrl_ode_varlist_model")

    ref_input = InPort(name="U", outport_shapes=[(1,)])
    integrator = Integrator(name="Int")
    gain = Gain(name="G", gain=2.0)
    output_port = OutPort(name="Y")

    model.add(ref_input, integrator, gain, output_port)

    with model:
        ref_input.outports[0] >> integrator.inports[0]
        integrator.outports[0] >> gain.inports[0]
        gain.outports[0] >> output_port.inports[0]

    model.initialize()

    ctrl_ode = ControlODE(model)
    io_system = ctrl_ode.io_system

    assert list(io_system.input_labels) == ctrl_ode.inputs.labels
    assert list(io_system.output_labels) == ctrl_ode.outputs.labels

    expected_state_labels = []
    for name, labels in zip(ctrl_ode.states.names, ctrl_ode.states.labels):
        if isinstance(labels, list):
            expected_state_labels.extend([f"{name}_{label}" for label in labels])
        else:
            expected_state_labels.append(f"{name}_{labels}")

    assert list(io_system.state_labels) == expected_state_labels


# ---------------------------------------------------------------------------
# Per-block IO systems: ControlODE.block_idx_maps() / ControlODE.block_io_system()
# ---------------------------------------------------------------------------


def _flat_input(idx_maps, values):
    """Scatter per-port values into the flat input vector described by idx_maps."""
    u = np.zeros(sum(idx.size for idx in idx_maps), dtype=float)
    for idx_map, value in zip(idx_maps, values):
        u[idx_map] = value
    return u


def test_block_idx_maps():
    block = ControlBlock(name="B", n_inports=2, n_outports=1)

    inport_idx_map, outport_idx_map = ControlODE.block_idx_maps(block, [(2,), (2, 2)], [(3,)])

    assert np.array_equal(inport_idx_map[0], np.array([0, 1], dtype=np.int64))
    assert np.array_equal(inport_idx_map[1], np.array([[2, 3], [4, 5]], dtype=np.int64))
    assert np.array_equal(outport_idx_map[0], np.array([0, 1, 2], dtype=np.int64))


def test_block_idx_maps_rejects_unresolved_or_mismatched_shapes():
    block = ControlBlock(name="B", n_inports=1, n_outports=1)
    with pytest.raises(ValueError, match="must be resolved"):
        ControlODE.block_idx_maps(block, -1, [(1,)])
    with pytest.raises(ValueError, match="must match n_inports=1"):
        ControlODE.block_idx_maps(block, [(1,), (1,)], [(1,)])


@pytest.mark.parametrize(
    "gain,elementwise,input_shape",
    [
        (2.0, True, (2, 2)),
        ([[1.0, 2.0], [3.0, 4.0]], True, (1,)),
        ([[1.0, 2.0], [0.5, -1.0], [0.0, 1.5]], False, (2, 2)),
    ],
    ids=["elementwise_scalar", "elementwise_scalar_input", "matrix_gain"],
)
def test_block_io_system_gain(gain, elementwise, input_shape):
    gain_block = Gain(name="G", gain=gain, elementwise=elementwise)

    n_in = int(np.prod(input_shape))
    input_values = np.arange(1, n_in + 1, dtype=float).reshape(input_shape)

    gain_arr = np.asarray(gain, dtype=float)
    if elementwise:
        expected_output = gain_arr * input_values
    else:
        input_matrix = input_values
        if input_values.ndim == 1:
            input_matrix = input_values.reshape(-1, 1)
        expected_output = gain_arr @ input_matrix

    output_shape = expected_output.shape

    sys = ControlODE.block_io_system(gain_block, [input_shape], [output_shape])
    inport_idx_map, outport_idx_map = ControlODE.block_idx_maps(gain_block, [input_shape], [output_shape])

    n_out = int(np.prod(output_shape))
    if elementwise:
        if input_shape == (1,) and gain_arr.ndim != 0:
            expected_d = gain_arr.reshape(-1, order="C").reshape(-1, 1)
        elif gain_arr.ndim == 0:
            expected_d = gain_arr * np.eye(n_in)
        else:
            expected_d = np.diag(gain_arr.reshape(-1, order="C"))
    else:
        if input_shape == (1,):
            expected_d = gain_arr.reshape(-1, order="C").reshape(-1, 1)
        else:
            n_cols = input_shape[1] if len(input_shape) > 1 else 1
            if gain_arr.ndim == 0:
                gain_mat = gain_arr.reshape((1, 1))
            elif gain_arr.ndim == 1:
                gain_mat = gain_arr.reshape((-1, 1))
            else:
                gain_mat = gain_arr
            expected_d = np.kron(gain_mat, np.eye(n_cols))

    assert isinstance(sys, control.StateSpace)
    assert np.array_equal(sys.D, expected_d)
    assert sys.A.shape == (0, 0)
    assert sys.B.shape == (0, n_in)
    assert sys.C.shape == (n_out, 0)

    assert len(inport_idx_map) == 1
    assert len(outport_idx_map) == 1

    u = _flat_input(inport_idx_map, [input_values])
    y_flat = (np.asarray(sys.D) @ u).reshape(-1)
    assert np.array_equal(y_flat[outport_idx_map[0]], expected_output)


@pytest.mark.parametrize(
    "signs,input_shape",
    [
        ([1, -1, 1, -1], (1,)),
        ([1, -1, 1], (3,)),
        ([-1, 1], (2, 2)),
    ],
)
def test_block_io_system_sum(signs, input_shape):
    n_inports = len(signs)
    summer = Sum(name="S", signs=signs, n_inports=n_inports)
    inport_shapes, outport_shapes = [input_shape] * n_inports, [input_shape]

    sys = ControlODE.block_io_system(summer, inport_shapes, outport_shapes)
    inport_idx_map, outport_idx_map = ControlODE.block_idx_maps(summer, inport_shapes, outport_shapes)

    n = int(np.prod(input_shape))
    expected_d = np.hstack([sign * np.eye(n) for sign in signs])

    assert np.array_equal(sys.D, expected_d)
    assert sys.A.shape == (0, 0)
    assert sys.B.shape == (0, n_inports * n)
    assert sys.C.shape == (n, 0)
    assert len(inport_idx_map) == n_inports

    input_values = [
        np.arange(1 + k * n, 1 + (k + 1) * n, dtype=float).reshape(input_shape) for k in range(n_inports)
    ]
    u = _flat_input(inport_idx_map, input_values)
    y_flat = (np.asarray(sys.D) @ u).reshape(-1)

    expected_output = np.zeros(input_shape, dtype=float)
    for sign, values in zip(signs, input_values):
        expected_output += sign * values

    assert np.array_equal(y_flat[outport_idx_map[0]], expected_output)


def test_block_io_system_sum_single_input_reduces_to_scalar():
    summer = Sum(name="S", signs=[-1], n_inports=1)
    input_shape = (2, 2)

    sys = ControlODE.block_io_system(summer, [input_shape], [(1,)])
    inport_idx_map, outport_idx_map = ControlODE.block_idx_maps(summer, [input_shape], [(1,)])

    k = int(np.prod(input_shape))
    assert np.array_equal(sys.D, -1.0 * np.ones((1, k)))
    assert sys.A.shape == (0, 0)
    assert sys.B.shape == (0, k)
    assert sys.C.shape == (1, 0)

    values = np.arange(1, k + 1, dtype=float).reshape(input_shape)
    y_flat = (np.asarray(sys.D) @ _flat_input(inport_idx_map, [values])).reshape(-1)
    assert np.array_equal(y_flat[outport_idx_map[0]], np.array([-np.sum(values)]))


@pytest.mark.parametrize(
    "inport_shapes,input_values,expected_output",
    [
        (
            [(2, 2), (2, 2)],
            [
                np.array([[1.0, 2.0], [3.0, 4.0]]),
                np.array([[2.0, 3.0], [4.0, 5.0]]),
            ],
            np.array([[2.0, 6.0], [12.0, 20.0]]),
        ),
        (
            [(1,), (2, 2)],
            [
                np.array([2.0]),
                np.array([[1.0, 2.0], [3.0, 4.0]]),
            ],
            np.array([[2.0, 4.0], [6.0, 8.0]]),
        ),
    ],
    ids=["aligned_inputs", "scalar_broadcast"],
)
def test_block_io_system_product(inport_shapes, input_values, expected_output):
    product = Product(name="P", n_inports=len(inport_shapes))
    outport_shapes = [expected_output.shape]

    sys = ControlODE.block_io_system(product, inport_shapes, outport_shapes)
    inport_idx_map, outport_idx_map = ControlODE.block_idx_maps(product, inport_shapes, outport_shapes)

    assert isinstance(sys, control.NonlinearIOSystem)
    y = np.asarray(sys.output(0.0, np.array([]), _flat_input(inport_idx_map, input_values))).reshape(-1)
    assert np.array_equal(y[outport_idx_map[0]], expected_output)


def test_block_io_system_mux():
    mux = Mux(name="Mux", n_inports=2)
    inport_shapes, outport_shapes = [(2,), (1,)], [(3,)]

    sys = ControlODE.block_io_system(mux, inport_shapes, outport_shapes)
    inport_idx_map, outport_idx_map = ControlODE.block_idx_maps(mux, inport_shapes, outport_shapes)

    assert np.array_equal(sys.D, np.eye(3))
    assert sys.A.shape == (0, 0)
    assert sys.B.shape == (0, 3)
    assert sys.C.shape == (3, 0)

    input_values = [np.array([1.0, 2.0]), np.array([3.0])]
    y_flat = (np.asarray(sys.D) @ _flat_input(inport_idx_map, input_values)).reshape(-1)
    assert np.array_equal(y_flat[outport_idx_map[0]], np.concatenate(input_values))


def test_block_io_system_integrator():
    integrator = Integrator(
        name="Int",
        x_init=2.5,
        x_name="x_int",
        inport_names=["u"],
        outport_names=["y"],
    )

    sys = ControlODE.block_io_system(integrator, [(1,)], [(1,)])

    assert np.array_equal(sys.A, np.array([[0.0]]))
    assert np.array_equal(sys.B, np.array([[1.0]]))
    assert np.array_equal(sys.C, np.array([[1.0]]))
    assert np.array_equal(sys.D, np.array([[0.0]]))
    assert sys.nstates == 1
    assert list(sys.input_labels) == ["u"]
    assert list(sys.output_labels) == ["y"]
    assert list(sys.state_labels) == ["x_int"]
    assert np.array_equal(integrator.x_init, np.array([[2.5]]))
    assert integrator.state_names == ["x_int"]
    assert integrator.x_names == ["x_int"]


def test_block_io_system_ports_and_sources():
    """Ports are identity systems; a one-sided port mirrors its single side. Sources have none."""
    inport = InPort(name="In", outport_shapes=[(2, 2)])
    in_maps, out_maps = ControlODE.block_idx_maps(inport, [], [(2, 2)])
    assert len(in_maps) == 1 and np.array_equal(in_maps[0], out_maps[0])
    sys = ControlODE.block_io_system(inport, [], [(2, 2)])
    assert np.array_equal(sys.D, np.eye(4))
    assert list(sys.output_labels) == ["y__0,0", "y__0,1", "y__1,0", "y__1,1"]

    outport = OutPort(name="Out", inport_shapes=[(3,)])
    in_maps, out_maps = ControlODE.block_idx_maps(outport, [(3,)], [])
    assert len(out_maps) == 1 and np.array_equal(in_maps[0], out_maps[0])
    assert np.array_equal(ControlODE.block_io_system(outport, [(3,)], []).D, np.eye(3))

    assert ControlODE.block_io_system(Constant(name="C", value=[[1.0, 2.0], [3.0, 4.0]]), [], [(2, 2)]) is None


def test_block_io_system_rejects_blocks_without_math():
    with pytest.raises(NotImplementedError, match="cannot build an IO system"):
        ControlODE.block_io_system(ControlBlock(name="B", n_inports=1, n_outports=1), [(1,)], [(1,)])


def test_block_io_system_matches_evaluate_for_nonlinear_blocks():
    """The NonlinearIOSystem built from equation() agrees with block.evaluate()."""
    sin_block = Sin(name="Sin")
    sys = ControlODE.block_io_system(sin_block, [(1,)], [(1,)])
    assert np.allclose(sys.output(0.0, np.array([]), np.array([0.3])), np.sin(0.3))
    assert np.allclose(sin_block.evaluate(0.0, u=[0.3]), np.sin(0.3))

    product = Product(name="P", n_inports=2)
    inport_shapes, outport_shapes = [(1,), (2, 2)], [(2, 2)]
    sys = ControlODE.block_io_system(product, inport_shapes, outport_shapes)
    inport_idx_map, _ = ControlODE.block_idx_maps(product, inport_shapes, outport_shapes)
    u_per_port = [np.array([2.0]), np.array([[1.0, 2.0], [3.0, 4.0]])]
    expected = np.array([[2.0, 4.0], [6.0, 8.0]])
    assert np.array_equal(product.evaluate(0.0, u=u_per_port), expected)
    assert np.array_equal(sys.output(0.0, np.array([]), _flat_input(inport_idx_map, u_per_port)), expected.ravel())


def test_equation_gets_the_same_inputs_in_evaluate_and_simulation():
    """equation() gets x=None and u[k] in the inport's shape from evaluate(), the output check and the IO system."""
    calls = []

    class Square(SISONonLinearStaticBlock):
        def __init__(self, name):
            super().__init__(name=name, n_inports=1, n_outports=1, inport_shapes=[(1,)], outport_shapes=[(1,)])

        def equation(self):
            def output(t, x, u):
                calls.append((x, u[0].shape))
                return u[0][0] ** 2  # indexes the (1,) inport array

            return output

    square = Square(name="Sq")
    assert square.evaluate(0.0, u=[3.0]) == 9.0  # the scalar u reaches equation() as shape (1,)
    sys = ControlODE.block_io_system(square, [(1,)], [(1,)])  # runs the output check
    assert np.allclose(sys.output(0.0, np.array([]), np.array([3.0])), [9.0])
    assert calls and all(x is None and shape == (1,) for x, shape in calls), calls


def test_block_io_system_rejects_port_name_count_mismatch():
    """Port names assigned after construction must still match the port shapes."""
    summer = Sum(name="S", signs=[1, 1], n_inports=2)
    summer.inport_names = ["a", "b", "c"]
    with pytest.raises(ValueError, match=r"has 3 port name\(s\) \['a', 'b', 'c'\] for 2 port shape\(s\)"):
        ControlODE.block_io_system(summer, [(1,), (1,)], [(1,)])
    # A side without ports may be unresolved (-1/None); names on it are still rejected.
    for unresolved in (-1, None):
        outport = OutPort(name="O", inport_shapes=[(1,)])
        outport.outport_names = ["extra"]
        with pytest.raises(ValueError, match=r"has 1 port name\(s\) \['extra'\] for 0 port shape\(s\)"):
            ControlODE.block_io_system(outport, [(1,)], unresolved)


def test_block_io_system_matches_evaluate_for_linear_blocks():
    """The StateSpace system built from get_matrices_for() agrees with block.evaluate()."""
    cases = [
        (Gain(name="G", gain=[[1.0, 2.0], [0.5, -1.0], [0.0, 1.5]], elementwise=False), [(2, 2)], [(3, 2)]),
        (Gain(name="Ge", gain=2.0), [(2, 2)], [(2, 2)]),
        (Sum(name="S", signs=[1, -1, 1], n_inports=3), [(2,), (2,), (2,)], [(2,)]),
        (Sum(name="S1", signs=[-1], n_inports=1), [(2, 2)], [(1,)]),
        (Mux(name="M", n_inports=2), [(2,), (1,)], [(3,)]),
    ]
    for block, inport_shapes, outport_shapes in cases:
        sys = ControlODE.block_io_system(block, inport_shapes, outport_shapes)
        inport_idx_map, _ = ControlODE.block_idx_maps(block, inport_shapes, outport_shapes)
        u = np.arange(1, sys.ninputs + 1, dtype=float)
        u_per_port = [u[idx] for idx in inport_idx_map]
        y = block.evaluate(0.0, u=u_per_port)
        assert y.shape == outport_shapes[0], block.name
        assert np.allclose(np.ravel(y), sys.D @ u), block.name


def test_interconnect_stores_block_io_systems_in_sim_info():
    """ControlODE (not the blocks) fills the io_system and index maps of each block's sim_info."""
    model = ControlModel("sim_info_model")
    src = Constant(name="Src", value=[1.0, 2.0])
    gain = Gain(name="G", gain=2.0)
    summer = Sum(name="S", signs=[1], n_inports=1)
    out = OutPort(name="Out")
    model.add(src, gain, summer, out)
    with model:
        src.outports[0] >> gain.inports[0]
        gain.outports[0] >> summer.inports[0]
        summer.outports[0] >> out.inports[0]
    model.initialize()

    ControlODE(model).interconnect_overall_io_system()

    assert src.sim_info.io_system is None
    assert np.array_equal(src.sim_info.outport_idx_map[0], np.array([0, 1]))
    assert isinstance(gain.sim_info.io_system, control.StateSpace)
    assert np.array_equal(gain.sim_info.io_system.D, 2.0 * np.eye(2))
    assert np.array_equal(gain.sim_info.inport_idx_map[0], np.array([0, 1]))
    assert np.array_equal(out.sim_info.outport_idx_map[0], out.sim_info.inport_idx_map[0])


# ---------------------------------------------------------------------------
# Assembly-time checks: ControlODE.check_equation_output() and matrix port sizes
# ---------------------------------------------------------------------------


def test_check_equation_output_accepts_builtin_blocks():
    cases = [
        (Sin(name="Sin"), [(1,)], [(1,)]),
        (Product(name="P", n_inports=2), [(1,), (2, 2)], [(2, 2)]),
        (Gain(name="G", gain=[[1.0, 2.0], [0.5, -1.0], [0.0, 1.5]], elementwise=False), [(2, 2)], [(3, 2)]),
        (Sum(name="S", signs=[1, -1], n_inports=2), [(2,), (2,)], [(2,)]),
        (Mux(name="M", n_inports=2), [(2,), (1,)], [(3,)]),
        (StateSpaceModel(name="SS", A=[[-1.0]], B=[[2.0]], C=[[3.0]], D=[[4.0]]), [(1,)], [(1,)]),
    ]
    for block, inport_shapes, outport_shapes in cases:
        ControlODE.check_equation_output(block, inport_shapes, outport_shapes)

    sources = [
        Step(name="St", initial_value=[1.0, 2.0], final_value=[3.0, 4.0]),
        Constant(name="C", value=[[1.0, 2.0], [3.0, 4.0]]),
        CosineSource(name="Cs", amplitude=1.0, omega=1.0, phase=0.0),
        FixedPWM(name="PWM", duty_cycle=0.5, frequency=10.0),
    ]
    for source in sources:
        ControlODE.check_equation_output(source, [], source.outport_shapes)
        assert ControlODE.block_io_system(source, [], source.outport_shapes) is None


def test_check_equation_output_rejects_wrong_source_shape():
    class Ramp2(ControlSource):
        def equation(self):
            return lambda t, x, u: [t, 2.0 * t]  # two values, but outport_shapes defaults to [(1,)]

    ramp = Ramp2(name="R")
    with pytest.raises(ValueError, match=r"returned shape \(2,\) for outport 0; expected \(1,\)"):
        ControlODE.check_equation_output(ramp, [], [(1,)])
    with pytest.raises(ValueError, match="expected"):
        ControlODE.block_io_system(ramp, [], [(1,)])


def test_nonlinear_block_io_system_rejects_wrong_outport_shape():
    with pytest.raises(ValueError, match=r"returned shape \(1,\) for outport 0; expected \(2,\)"):
        ControlODE.block_io_system(Sin(name="Sin"), [(1,)], [(2,)])


def test_check_equation_output_counts_outports():
    class TwoOut(NonLinearStaticBlock):
        def __init__(self, name):
            super().__init__(
                name=name, n_inports=1, n_outports=2, inport_shapes=[(1,)], outport_shapes=[(1,), (1,)]
            )

        def equation(self):
            return lambda t, x, u: u[0]  # one value for two outports

    with pytest.raises(ValueError, match="one value per outport"):
        ControlODE.check_equation_output(TwoOut(name="T"), [(1,)], [(1,), (1,)])


def test_check_equation_output_rejects_non_sequence_for_several_outports():
    class TwoOutScalar(NonLinearStaticBlock):
        def __init__(self, name):
            super().__init__(
                name=name, n_inports=1, n_outports=2, inport_shapes=[(1,)], outport_shapes=[(1,), (1,)]
            )

        def equation(self):
            return lambda t, x, u: 1.0  # not one value per outport

    with pytest.raises(ValueError, match=r"one value per outport \(2\), got float"):
        ControlODE.check_equation_output(TwoOutScalar(name="T"), [(1,)], [(1,), (1,)])


def test_check_equation_output_rejects_non_numeric_values():
    class NoReturn(SISONonLinearStaticBlock):
        def __init__(self, name):
            super().__init__(name=name, n_inports=1, n_outports=1, inport_shapes=[(1,)], outport_shapes=[(1,)])

        def equation(self):
            def output(t, x, u):
                np.sin(u[0])  # forgot the return

            return output

    with pytest.raises(ValueError, match="non-numeric value of type NoneType"):
        ControlODE.check_equation_output(NoReturn(name="N"), [(1,)], [(1,)])

    class NoCallable(SISONonLinearStaticBlock):
        def __init__(self, name):
            super().__init__(name=name, n_inports=1, n_outports=1, inport_shapes=[(1,)], outport_shapes=[(1,)])

        def equation(self):
            lambda t, x, u: np.sin(u[0])  # forgot to return the callable

    with pytest.raises(ValueError, match=r"must return a callable f\(t, x, u\), got NoneType"):
        ControlODE.block_io_system(NoCallable(name="NC"), [(1,)], [(1,)])

    class StrSource(ControlSource):
        def equation(self):
            return lambda t, x, u: "1.0"

    with pytest.raises(ValueError, match="non-numeric value of type str"):
        ControlODE.block_io_system(StrSource(name="S"), [], [(1,)])


def test_check_equation_output_reports_equation_factory_failures():
    """An exception raised by equation() itself (before it returns the callable) names the block."""

    class Cfg(NonLinearStaticBlock):
        def __init__(self, name):
            super().__init__(name=name, n_inports=1, n_outports=1, inport_shapes=[(1,)], outport_shapes=[(1,)])

        def equation(self):
            k = self.k  # parameter never set
            return lambda t, x, u: k * u[0]

    with pytest.raises(ValueError, match=r"Cfg 'C'.equation\(\) raised AttributeError: .* while building the output equation"):
        ControlODE.block_io_system(Cfg(name="C"), [(1,)], [(1,)])

    class OldStyle(ControlSource):  # still written with the former equation(t, x, u) signature
        def equation(self, t, x=None, u=None):
            return 1.0

    with pytest.raises(ValueError, match=r"raised TypeError: .* must return a callable f\(t, x, u\)"):
        ControlODE.block_io_system(OldStyle(name="O"), [], [(1,)])

    with pytest.raises(NotImplementedError):  # a source without an equation is not wrapped
        ControlODE.block_io_system(ControlSource(name="Bare"), [], [(1,)])


def test_check_equation_output_reports_probe_failures():
    class LogSweep(ControlSource):
        def equation(self):
            return lambda t, x, u: np.cos(np.log(float(t))) if t > 0 else 1 / 0  # undefined at t=0

    sweep = LogSweep(name="L")
    with pytest.raises(ValueError, match=r"raised ZeroDivisionError: .* at t=0.0"):
        ControlODE.block_io_system(sweep, [], [(1,)])
    ControlODE.check_equation_output(sweep, [], [(1,)], t=1.0)  # evaluable at a later probe time


def test_block_io_system_validates_matrix_port_sizes():
    mux = Mux(name="M", n_inports=2)
    with pytest.raises(ValueError, match="flattened inport size"):
        ControlODE.block_io_system(mux, [(2,), (1,)], [(4,)])

    gain = Gain(name="G", gain=[[1.0, 2.0], [0.5, -1.0], [0.0, 1.5]], elementwise=False)
    with pytest.raises(ValueError, match="flattened outport size"):
        ControlODE.block_io_system(gain, [(2, 2)], [(2, 2)])


def test_wrong_source_shape_is_reported_when_control_system_is_assembled():
    class Ramp2(ControlSource):
        def equation(self):
            return lambda t, x, u: [t, 2.0 * t]  # two values for a (1,) outport

    model = ControlModel("bad_source_model")
    ramp = Ramp2(name="R")
    gain = Gain(name="G", gain=2.0)
    out = OutPort(name="Out")
    model.add(ramp, gain, out)
    with model:
        ramp.outports[0] >> gain.inports[0]
        gain.outports[0] >> out.inports[0]
    model.initialize()

    with pytest.raises(ValueError, match=r"Ramp2 'R'.equation\(\) returned shape \(2,\) for outport 0; expected \(1,\)"):
        ControlODE(model).interconnect_overall_io_system()



def test_ctrl_ode_initialize_builds_consistent_varlists():
    """initialize() and repeated interconnects rebuild the inputs/outputs/states VarLists from scratch."""
    model = ControlModel("ctrl_ode_initialize")
    ref = InPort(name="Ref", outport_shapes=[(2,)])
    offset = Constant(name="Offset", value=np.array([0.5, -0.5]))
    summer = Sum(name="S", signs="++")
    plant = StateSpaceModel(name="Plant", A=-np.eye(2), B=np.eye(2), C=np.eye(2), D=np.zeros((2, 2)))
    out = OutPort(name="Y")
    model.add(ref, offset, summer, plant, out)
    with model:
        ref.outports[0] >> summer.inports[0]
        offset.outports[0] >> summer.inports[1]
        summer.outports[0] >> plant.inports[0]
        plant.outports[0] >> out.inports[0]
    model.initialize()

    ctrl_ode = ControlODE(model)
    ctrl_ode.initialize()
    snapshot = [
        (varlist.names, varlist.idx, varlist.labels)
        for varlist in (ctrl_ode.inputs, ctrl_ode.outputs, ctrl_ode.states)
    ]
    assert ctrl_ode.inputs.names == ["Ref", "Offset"]
    assert ctrl_ode.inputs.idx == [[0, 1], [2, 3]]
    assert ctrl_ode.states.idx == [[0, 1]]

    ctrl_ode.interconnect_overall_io_system()
    assert [
        (varlist.names, varlist.idx, varlist.labels)
        for varlist in (ctrl_ode.inputs, ctrl_ode.outputs, ctrl_ode.states)
    ] == snapshot


def test_ctrl_ode_inputs_and_outputs_follow_the_block_varlist():
    """Overall inputs/outputs are numbered in block-VarList order, not in the order of their signals."""
    model = ControlModel("ctrl_ode_io_order")
    a = InPort(name="A", outport_shapes=[(1,)])
    unused = InPort(name="Unused", outport_shapes=[(1,)])
    k = Constant(name="K", value=np.array([1.0, 2.0]))
    g1 = Gain(name="G1", gain=2.0)
    g2 = Gain(name="G2", gain=3.0)
    o2 = OutPort(name="O2")
    o1 = OutPort(name="O1")
    model.add(a, unused, k, g1, g2, o2, o1)
    with model:
        a.outports[0] >> g1.inports[0]
        k.outports[0] >> g2.inports[0]
        g1.outports[0] >> o1.inports[0]
        g2.outports[0] >> o2.inports[0]
    model.initialize()
    # O1's driver G1 comes before O2's driver G2, but O2 comes before O1 in the VarList.
    assert model.blocks.names == ["A", "Unused", "K", "G1", "G2", "O2", "O1"]

    ctrl_ode = ControlODE(model)
    io_system = ctrl_ode.overall_io_system

    assert list(io_system.input_labels) == ["A", "Unused", "K__0", "K__1"]
    assert ctrl_ode.inputs.names == ["A", "Unused", "K"]
    assert ctrl_ode.inputs.idx == [0, 1, [2, 3]]
    assert list(io_system.output_labels) == ["O2__0", "O2__1", "O1"]
    assert ctrl_ode.outputs.names == ["O2", "O1"]
    assert ctrl_ode.outputs.idx == [[0, 1], 2]

    y = np.ravel(ctrl_ode.evaluate(0.0, x=np.zeros(0), u=np.array([1.5, 9.0, 1.0, 2.0])))
    np.testing.assert_allclose(y, [3.0, 6.0, 3.0])


def test_ctrl_ode_x_init_is_the_control_model_list():
    """ControlODE.x_init is ControlModel.x_init, aligned with the states of the overall IO system."""
    model = ControlModel("ctrl_x_init")
    filt = StateSpaceModel(
        "filt", A=-np.eye(2), B=np.ones((2, 1)), C=np.ones((1, 2)), D=np.zeros((1, 1)), x_init=[3.0, 4.0]
    )
    integ = Integrator("integ", x_init=2.0)
    src = Constant("src", value=1.0)
    out = OutPort("out")
    out_filt = OutPort("out_filt")
    model.add(filt, integ, src, out, out_filt)
    with model:
        src.outports[0] >> integ.inports[0]
        integ.outports[0] >> out.inports[0]
        src.outports[0] >> filt.inports[0]
        filt.outports[0] >> out_filt.inports[0]

    ctrl_ode = ControlODE(model)  # not initialized: x_init builds the overall IO system
    assert ctrl_ode.x_init == model.x_init == [3.0, 4.0, 2.0]
    assert list(ctrl_ode.io_system.state_labels) == ["filt_x1", "filt_x2", "integ_x"]
