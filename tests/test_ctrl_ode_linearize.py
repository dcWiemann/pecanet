"""Tests for the small-signal model: NonLinearStaticBlock.linearize() and ControlODE.linearize()."""

import control
import numpy as np
import pytest

from pecanet.control import (
    Constant,
    Cos,
    Gain,
    InPort,
    Integrator,
    Mux,
    NonLinearStaticBlock,
    OutPort,
    Product,
    Sin,
    StateSpaceModel,
    Sum,
    ControlModel,
    ControlODE,
)
from pecanet.base import OperatingPoint


def _numeric_jacobian(block, u_op, eps=1e-7):
    """Central-difference Jacobian of block.evaluate() w.r.t. the flattened inputs."""
    u_op = [np.asarray(value, dtype=float) for value in u_op]
    flat = np.concatenate([value.ravel() for value in u_op])
    sizes = [value.size for value in u_op]

    def f(vec):
        parts, start = [], 0
        for value, size in zip(u_op, sizes):
            parts.append(vec[start:start + size].reshape(value.shape))
            start += size
        return np.ravel(block.evaluate(0.0, u=parts))

    cols = []
    for i in range(flat.size):
        step = np.zeros_like(flat)
        step[i] = eps
        cols.append((f(flat + step) - f(flat - step)) / (2 * eps))
    return np.column_stack(cols)


# --- block linearizations ---------------------------------------------------------------


@pytest.mark.parametrize("block_cls", [Sin, Cos])
def test_sin_cos_linearize_matches_derivative(block_cls):
    block = block_cls(name="F")
    u_op = [np.array([0.7])]
    D = block.linearize(u_op)
    assert D.shape == (1, 1)
    np.testing.assert_allclose(D, _numeric_jacobian(block, u_op), atol=1e-8)


@pytest.mark.parametrize(
    "u_op",
    [
        [np.array([2.0]), np.array([-3.0])],
        [np.array([1.0, 2.0, 3.0]), np.array([0.5, 0.0, -1.5])],
        [np.array([2.0]), np.array([1.0, -2.0, 0.5])],  # scalar inport broadcast
        [np.array([0.0]), np.array([0.0])],  # zeros: no division by the inport value
    ],
)
def test_product_linearize_matches_jacobian(u_op):
    block = Product(name="P", n_inports=2)
    D = block.linearize(u_op)
    expected = _numeric_jacobian(block, u_op)
    assert D.shape == expected.shape
    np.testing.assert_allclose(D, expected, atol=1e-8)


def test_product_linearize_three_inports():
    block = Product(name="P", n_inports=3)
    u_op = [np.array([2.0, 1.0]), np.array([3.0]), np.array([-1.0, 4.0])]
    np.testing.assert_allclose(block.linearize(u_op), _numeric_jacobian(block, u_op), atol=1e-8)


def test_nonlinear_static_block_linearize_not_implemented():
    class Square(NonLinearStaticBlock):
        def equation(self):
            return lambda t, x, u: u[0] ** 2

    block = Square(name="Sq", n_inports=1, n_outports=1)
    with pytest.raises(NotImplementedError, match="linearize"):
        block.linearize([np.array([1.0])])


# --- ControlODE.linearize() ------------------------------------------------------------------


def _sin_plant_model():
    """Ref --> Sin --> Plant (dx = -2x + u, y = x) --> Output."""
    model = ControlModel("lin_sin_plant")
    ref = InPort(name="Ref", outport_shapes=[(1,)])
    out = OutPort(name="Output")
    sin_block = Sin(name="Sin")
    plant = StateSpaceModel(name="Plant", A=[[-2.0]], B=[[1.0]], C=[[1.0]], D=[[0.0]])
    model.add(ref, out, sin_block, plant)
    with model:
        ref.outports[0] >> sin_block.inports[0]
        sin_block.outports[0] >> plant.inports[0]
        plant.outports[0] >> out.inports[0]
    model.initialize()
    return model


def test_ctrl_ode_linearize_sin_plant():
    ctrl_ode = ControlODE(_sin_plant_model())
    u0 = np.array([np.pi / 3])
    op = ctrl_ode.find_steady_state(u0, x0=np.array([0.0]))

    lin = ctrl_ode.linearize(op)

    assert isinstance(lin, control.StateSpace)
    np.testing.assert_allclose(lin.A, [[-2.0]])
    np.testing.assert_allclose(lin.B, [[np.cos(u0[0])]])
    np.testing.assert_allclose(lin.C, [[1.0]])
    np.testing.assert_allclose(lin.D, [[0.0]])
    overall = ctrl_ode.overall_io_system
    assert list(lin.input_labels) == list(overall.input_labels)
    assert list(lin.output_labels) == list(overall.output_labels)
    assert list(lin.state_labels) == list(overall.state_labels)


def test_ctrl_ode_linearize_matches_numerical_linearization():
    """Sin, Cos, Product and linear blocks with fan-out and feedthrough vs control.linearize()."""
    model = ControlModel("lin_multi_block")
    ref = InPort(name="Input", outport_shapes=[(1,)])
    out = OutPort(name="Output")
    tap = Gain(name="Tap", gain=1.0)
    sin_block = Sin(name="Sin")
    cos_block = Cos(name="Cos")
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
    model.add(ref, out, tap, sin_block, cos_block, product, gain_nl, gain_lin, summer, plant)
    with model:
        ref.outports[0] >> tap.inports[0]
        tap.outports[0] >> sin_block.inports[0]
        tap.outports[0] >> cos_block.inports[0]
        sin_block.outports[0] >> product.inports[0]
        cos_block.outports[0] >> product.inports[1]
        product.outports[0] >> gain_nl.inports[0]
        tap.outports[0] >> gain_lin.inports[0]
        gain_nl.outports[0] >> summer.inports[0]
        gain_lin.outports[0] >> summer.inports[1]
        summer.outports[0] >> plant.inports[0]
        plant.outports[0] >> out.inports[0]
    model.initialize()

    ctrl_ode = ControlODE(model)
    op = ctrl_ode.find_steady_state(np.array([0.6]), x0=np.zeros(2))

    lin = ctrl_ode.linearize(op)
    ref_lin = control.linearize(
        ctrl_ode.overall_io_system, np.asarray(op.state_values), np.asarray(op.input_values)
    )

    # d/du [1.25 sin(u) cos(u) + 0.7 u] = 1.25 cos(2u) + 0.7
    b_scale = 1.25 * np.cos(2 * 0.6) + 0.7
    np.testing.assert_allclose(lin.A, plant.A, atol=1e-12)
    np.testing.assert_allclose(lin.B, plant.B * b_scale, atol=1e-12)
    np.testing.assert_allclose(lin.C, plant.C, atol=1e-12)
    np.testing.assert_allclose(lin.D, plant.D * b_scale, atol=1e-12)
    for name in "ABCD":
        np.testing.assert_allclose(getattr(lin, name), getattr(ref_lin, name), atol=1e-6)


def test_ctrl_ode_linearize_feedback_loop_depends_on_state():
    """dx = -x + r + r*x: A = r - 1, B = 1 + x_op; the Product input comes from the state."""
    model = ControlModel("lin_feedback_product")
    ref = InPort(name="Ref", outport_shapes=[(1,)])
    summer = Sum(name="Sum", signs=[1, 1], n_inports=2)
    product = Product(name="Product", n_inports=2)
    plant = StateSpaceModel(name="Plant", A=[[-1.0]], B=[[1.0]], C=[[1.0]], D=[[0.0]])
    out = OutPort(name="Output")
    model.add(ref, summer, product, plant, out)
    with model:
        ref.outports[0] >> summer.inports[0]
        ref.outports[0] >> product.inports[0]
        plant.outports[0] >> product.inports[1]
        product.outports[0] >> summer.inports[1]
        summer.outports[0] >> plant.inports[0]
        plant.outports[0] >> out.inports[0]
    model.initialize()

    ctrl_ode = ControlODE(model)
    r = 0.5
    op = ctrl_ode.find_steady_state(np.array([r]), x0=np.array([0.0]))
    x_op = op.state_values[0]
    np.testing.assert_allclose(x_op, r / (1 - r), atol=1e-8)

    lin = ctrl_ode.linearize(op)

    np.testing.assert_allclose(lin.A, [[r - 1.0]], atol=1e-12)
    np.testing.assert_allclose(lin.B, [[1.0 + x_op]], atol=1e-12)
    np.testing.assert_allclose(lin.C, [[1.0]], atol=1e-12)
    np.testing.assert_allclose(lin.D, [[0.0]], atol=1e-12)


def test_ctrl_ode_linearize_uses_source_operating_point():
    """A Constant source is an overall input; its op value enters the linearization."""
    model = ControlModel("lin_source_product")
    ref = InPort(name="Ref", outport_shapes=[(1,)])
    k = Constant(name="K", value=3.0)
    product = Product(name="Product", n_inports=2)
    plant = StateSpaceModel(name="Plant", A=[[-1.0]], B=[[1.0]], C=[[1.0]], D=[[0.0]])
    out = OutPort(name="Output")
    model.add(ref, k, product, plant, out)
    with model:
        ref.outports[0] >> product.inports[0]
        k.outports[0] >> product.inports[1]
        product.outports[0] >> plant.inports[0]
        plant.outports[0] >> out.inports[0]
    model.initialize()

    ctrl_ode = ControlODE(model)
    overall = ctrl_ode.overall_io_system
    op = OperatingPoint(input_names=list(overall.input_labels), state_names=list(overall.state_labels))
    op.set_inputs({"Ref": 2.0, "K": 3.0})
    op.set_states({overall.state_labels[0]: 6.0})

    lin = ctrl_ode.linearize(op)

    # d(Ref*K)/d[Ref, K] = [K, Ref] = [3, 2], input order follows the overall labels
    expected_B = {"Ref": 3.0, "K": 2.0}
    np.testing.assert_allclose(lin.B, [[expected_B[label] for label in lin.input_labels]])
    np.testing.assert_allclose(lin.A, [[-1.0]])


def test_ctrl_ode_linearize_linear_model_is_op_independent():
    model = ControlModel("lin_linear_only")
    ref = InPort(name="Ref", outport_shapes=[(1,)])
    gain = Gain(name="G", gain=4.0)
    plant = StateSpaceModel(name="Plant", A=[[-2.0]], B=[[1.0]], C=[[3.0]], D=[[0.5]])
    out = OutPort(name="Output")
    model.add(ref, gain, plant, out)
    with model:
        ref.outports[0] >> gain.inports[0]
        gain.outports[0] >> plant.inports[0]
        plant.outports[0] >> out.inports[0]
    model.initialize()

    ctrl_ode = ControlODE(model)
    op = ctrl_ode.find_steady_state(np.array([1.0]))
    lin = ctrl_ode.linearize(op)

    np.testing.assert_allclose(lin.A, [[-2.0]])
    np.testing.assert_allclose(lin.B, [[4.0]])
    np.testing.assert_allclose(lin.C, [[3.0]])
    np.testing.assert_allclose(lin.D, [[2.0]])


def test_ctrl_ode_linearize_rejects_incomplete_or_unknown_operating_point():
    ctrl_ode = ControlODE(_sin_plant_model())
    overall = ctrl_ode.overall_io_system

    missing = OperatingPoint(input_names=list(overall.input_labels), state_names=list(overall.state_labels))
    missing.set_inputs({"Ref": 0.1})
    with pytest.raises(ValueError, match="missing state"):
        ctrl_ode.linearize(missing)

    unknown = OperatingPoint(input_names=["Nope"], state_names=list(overall.state_labels))
    unknown.set_inputs({"Nope": 0.1})
    unknown.state_values = [0.0]
    with pytest.raises(ValueError, match="unknown input"):
        ctrl_ode.linearize(unknown)


def test_ctrl_ode_linearize_reports_wrong_d_shape():
    class BadSin(Sin):
        def linearize(self, u_op):
            return np.zeros((2, 1))

    model = ControlModel("lin_bad_shape")
    ref = InPort(name="Ref", outport_shapes=[(1,)])
    bad = BadSin(name="Bad")
    out = OutPort(name="Output")
    model.add(ref, bad, out)
    with model:
        ref.outports[0] >> bad.inports[0]
        bad.outports[0] >> out.inports[0]
    model.initialize()

    ctrl_ode = ControlODE(model)
    op = OperatingPoint(input_names=["Ref"])
    op.set_inputs({"Ref": 0.0})
    with pytest.raises(ValueError, match="shape"):
        ctrl_ode.linearize(op)


def test_ctrl_ode_linearize_blocks_added_against_the_signal_flow():
    """The block VarList reorders the blocks; the operating-point pass follows that order."""
    model = ControlModel("lin_reverse_order")
    ref = InPort(name="Ref", outport_shapes=[(1,)])
    k = Constant(name="K", value=0.8)
    sin_block = Sin(name="Sin")
    cos_block = Cos(name="Cos")
    product = Product(name="Product", n_inports=3)
    summer = Sum(name="Sum", signs="+-")
    plant = StateSpaceModel(name="Plant", A=[[-1.5]], B=[[1.0]], C=[[2.0]], D=[[0.0]])
    out = OutPort(name="Output")
    # added in reverse; Product depends on the Plant state through the feedback Sum -> Sin
    model.add(out, plant, summer, product, cos_block, sin_block, k, ref)
    with model:
        ref.outports[0] >> summer.inports[0]
        plant.outports[0] >> summer.inports[1]
        summer.outports[0] >> sin_block.inports[0]
        ref.outports[0] >> cos_block.inports[0]
        sin_block.outports[0] >> product.inports[0]
        cos_block.outports[0] >> product.inports[1]
        k.outports[0] >> product.inports[2]
        product.outports[0] >> plant.inports[0]
        plant.outports[0] >> out.inports[0]
    model.initialize()

    names = model.blocks.names
    assert names.index("Plant") < names.index("Sum") < names.index("Sin") < names.index("Product")

    ctrl_ode = ControlODE(model)
    overall = ctrl_ode.overall_io_system
    op = OperatingPoint(input_names=list(overall.input_labels), state_names=list(overall.state_labels))
    op.set_inputs({"Ref": 0.4, "K": 0.8})
    op.set_states({overall.state_labels[0]: 0.3})

    lin = ctrl_ode.linearize(op)
    ref_lin = control.linearize(overall, np.asarray(op.state_values), np.asarray(op.input_values))

    # analytic: e = r - 2x, p = sin(e) cos(r) k, dx = -1.5 x + p
    r, kv, x = 0.4, 0.8, 0.3
    e = r - 2.0 * x
    dp_de = np.cos(e) * np.cos(r) * kv
    np.testing.assert_allclose(lin.A, [[-1.5 - 2.0 * dp_de]], atol=1e-12)
    expected_B = {
        "Ref": dp_de - np.sin(e) * np.sin(r) * kv,
        "K": np.sin(e) * np.cos(r),
    }
    np.testing.assert_allclose(lin.B, [[expected_B[label] for label in lin.input_labels]], atol=1e-12)
    for name in "ABCD":
        np.testing.assert_allclose(getattr(lin, name), getattr(ref_lin, name), atol=1e-6)



# --- ControlODE.linearize() vs control.linearize() on further topologies ---------------------
#
# Each builder returns a model that exercises one aspect of the operating-point pass and the
# linear interconnection (vector and matrix ports, blocks added against the flow, fan-out,
# broadcast, feedback through a state, a block reached before its driver, static-only models).
# The small-signal matrices are checked against python-control's finite-difference
# linearization of the nonlinear overall system at a non-equilibrium operating point.


def _vector_ports_two_state_plant():
    """Ref (2,) and K (2,) -> Product -> 2-state plant -> Output: vector ports, per-element labels."""
    model = ControlModel("lin_vector_ports")
    ref = InPort(name="Ref", outport_shapes=[(2,)])
    k = Constant(name="K", value=np.array([0.5, 2.0]))
    product = Product(name="Product", n_inports=2)
    plant = StateSpaceModel(
        name="Plant", A=[[-1.0, 0.2], [0.1, -2.0]], B=[[1.0, 0.5], [0.0, 1.0]], C=[[1.0, -1.0]], D=[[0.0, 0.0]]
    )
    out = OutPort(name="Output")
    model.add(ref, k, product, plant, out)
    with model:
        ref.outports[0] >> product.inports[0]
        k.outports[0] >> product.inports[1]
        product.outports[0] >> plant.inports[0]
        plant.outports[0] >> out.inports[0]
    return model


def _two_stateful_blocks_added_in_reverse():
    """Ref -> Sin -> P1 (2 states) -> Cos -> P2 (D != 0) -> Output, blocks added in reverse."""
    model = ControlModel("lin_reverse_stateful")
    ref = InPort(name="Ref", outport_shapes=[(1,)])
    sin_block = Sin(name="Sin")
    cos_block = Cos(name="Cos")
    p1 = StateSpaceModel(name="P1", A=[[-1.0, 0.3], [0.0, -0.5]], B=[[1.0], [0.4]], C=[[1.0, 1.0]], D=[[0.0]])
    p2 = StateSpaceModel(name="P2", A=[[-3.0]], B=[[2.0]], C=[[1.0]], D=[[0.1]])
    out = OutPort(name="Output")
    model.add(out, p2, cos_block, p1, sin_block, ref)
    with model:
        ref.outports[0] >> sin_block.inports[0]
        sin_block.outports[0] >> p1.inports[0]
        p1.outports[0] >> cos_block.inports[0]
        cos_block.outports[0] >> p2.inports[0]
        p2.outports[0] >> out.inports[0]
    return model


def _source_fan_out():
    """K drives a Sum and a Product: one overall input with fan-out. Ref -> Sum -> Sin -> Product -> Int."""
    model = ControlModel("lin_source_fan_out")
    ref = InPort(name="Ref", outport_shapes=[(1,)])
    k = Constant(name="K", value=0.7)
    summer = Sum(name="Sum", signs="++")
    sin_block = Sin(name="Sin")
    product = Product(name="Product", n_inports=2)
    integrator = Integrator(name="Int")
    out = OutPort(name="Output")
    model.add(ref, k, summer, sin_block, product, integrator, out)
    with model:
        ref.outports[0] >> summer.inports[0]
        k.outports[0] >> summer.inports[1]
        summer.outports[0] >> sin_block.inports[0]
        sin_block.outports[0] >> product.inports[0]
        k.outports[0] >> product.inports[1]
        product.outports[0] >> integrator.inports[0]
        integrator.outports[0] >> out.inports[0]
    return model


def _inport_fan_out():
    """Ref drives Sin, Cos and a Gain, summed by a 3-inport Sum into an Integrator; blocks added in reverse."""
    model = ControlModel("lin_inport_fan_out")
    ref = InPort(name="Ref", outport_shapes=[(1,)])
    sin_block = Sin(name="Sin")
    cos_block = Cos(name="Cos")
    gain = Gain(name="G", gain=2.0)
    summer = Sum(name="Sum", signs="++-", n_inports=3)
    integrator = Integrator(name="Int")
    out = OutPort(name="Output")
    model.add(out, integrator, summer, gain, cos_block, sin_block, ref)
    with model:
        ref.outports[0] >> sin_block.inports[0]
        ref.outports[0] >> cos_block.inports[0]
        ref.outports[0] >> gain.inports[0]
        sin_block.outports[0] >> summer.inports[0]
        cos_block.outports[0] >> summer.inports[1]
        gain.outports[0] >> summer.inports[2]
        summer.outports[0] >> integrator.inports[0]
        integrator.outports[0] >> out.inports[0]
    return model


def _mux_and_product_broadcast():
    """A, B -> Mux -> Product with a scalar K (broadcast) -> Product with the Mux output -> plant."""
    model = ControlModel("lin_mux_product")
    a = InPort(name="A", outport_shapes=[(1,)])
    b = InPort(name="B", outport_shapes=[(1,)])
    k = Constant(name="K", value=1.5)
    mux = Mux(name="Mux", n_inports=2)
    scaled = Product(name="Scaled", n_inports=2)
    squared = Product(name="Squared", n_inports=2)
    plant = StateSpaceModel(name="Plant", A=[[-1.0]], B=[[1.0, 2.0]], C=[[1.0]], D=[[0.0, 0.0]])
    out = OutPort(name="Output")
    model.add(a, b, k, mux, scaled, squared, plant, out)
    with model:
        a.outports[0] >> mux.inports[0]
        b.outports[0] >> mux.inports[1]
        mux.outports[0] >> scaled.inports[0]
        k.outports[0] >> scaled.inports[1]
        scaled.outports[0] >> squared.inports[0]
        mux.outports[0] >> squared.inports[1]
        squared.outports[0] >> plant.inports[0]
        plant.outports[0] >> out.inports[0]
    return model


def _feedback_through_state_then_feedthrough_block():
    """Ref - P -> Sin -> P (D = 0, fed back) -> Cos -> Q (D != 0) -> Output."""
    model = ControlModel("lin_feedback_feedthrough")
    ref = InPort(name="Ref", outport_shapes=[(1,)])
    summer = Sum(name="Sum", signs="+-")
    sin_block = Sin(name="Sin")
    p = StateSpaceModel(name="P", A=[[-1.0]], B=[[1.0]], C=[[1.0]], D=[[0.0]])
    cos_block = Cos(name="Cos")
    q = StateSpaceModel(name="Q", A=[[-2.0]], B=[[1.0]], C=[[0.5]], D=[[0.5]])
    out = OutPort(name="Output")
    model.add(ref, summer, sin_block, p, cos_block, q, out)
    with model:
        ref.outports[0] >> summer.inports[0]
        p.outports[0] >> summer.inports[1]
        summer.outports[0] >> sin_block.inports[0]
        sin_block.outports[0] >> p.inports[0]
        p.outports[0] >> cos_block.inports[0]
        cos_block.outports[0] >> q.inports[0]
        q.outports[0] >> out.inports[0]
    return model


def _plant_reached_before_its_driver():
    """P (D = 0) added first: P -> Cos -> Product (with Ref) -> P; P is evaluated before its driver."""
    model = ControlModel("lin_plant_first")
    p = StateSpaceModel(name="P", A=[[-1.0]], B=[[1.0]], C=[[2.0]], D=[[0.0]])
    ref = InPort(name="Ref", outport_shapes=[(1,)])
    cos_block = Cos(name="Cos")
    product = Product(name="Product", n_inports=2)
    out = OutPort(name="Output")
    model.add(p, ref, cos_block, product, out)
    with model:
        p.outports[0] >> cos_block.inports[0]
        cos_block.outports[0] >> product.inports[0]
        ref.outports[0] >> product.inports[1]
        product.outports[0] >> p.inports[0]
        p.outports[0] >> out.inports[0]
    return model


def _matrix_port():
    """Ref (2, 2) and K (2, 2) -> Product -> plant with 4 inputs: row-major flattening of a matrix port."""
    model = ControlModel("lin_matrix_port")
    ref = InPort(name="Ref", outport_shapes=[(2, 2)])
    k = Constant(name="K", value=np.array([[1.0, 2.0], [3.0, 4.0]]))
    product = Product(name="Product", n_inports=2)
    plant = StateSpaceModel(name="Plant", A=[[-1.0]], B=[[1.0, 2.0, 3.0, 4.0]], C=[[1.0]], D=[[0.0, 0.0, 0.0, 0.0]])
    out = OutPort(name="Output")
    model.add(ref, k, product, plant, out)
    with model:
        ref.outports[0] >> product.inports[0]
        k.outports[0] >> product.inports[1]
        product.outports[0] >> plant.inports[0]
        plant.outports[0] >> out.inports[0]
    return model


def _product_with_three_inports():
    """A (3,), scalar K and B (3,) -> Product with 3 inports -> plant with 3 inputs."""
    model = ControlModel("lin_product_three")
    a = InPort(name="A", outport_shapes=[(3,)])
    b = InPort(name="B", outport_shapes=[(3,)])
    k = Constant(name="K", value=2.0)
    product = Product(name="Product", n_inports=3)
    plant = StateSpaceModel(name="Plant", A=[[-1.0]], B=[[1.0, 1.0, 1.0]], C=[[1.0]], D=[[0.0, 0.0, 0.0]])
    out = OutPort(name="Output")
    model.add(a, b, k, product, plant, out)
    with model:
        a.outports[0] >> product.inports[0]
        k.outports[0] >> product.inports[1]
        b.outports[0] >> product.inports[2]
        product.outports[0] >> plant.inports[0]
        plant.outports[0] >> out.inports[0]
    return model


def _static_model_with_two_outputs():
    """Ref -> Sin, Cos -> Product -> Out1 and Sin -> Out2: no states, two outputs."""
    model = ControlModel("lin_static_only")
    ref = InPort(name="Ref", outport_shapes=[(1,)])
    sin_block = Sin(name="Sin")
    cos_block = Cos(name="Cos")
    product = Product(name="Product", n_inports=2)
    out1 = OutPort(name="Out1")
    out2 = OutPort(name="Out2")
    model.add(ref, sin_block, cos_block, product, out1, out2)
    with model:
        ref.outports[0] >> sin_block.inports[0]
        ref.outports[0] >> cos_block.inports[0]
        sin_block.outports[0] >> product.inports[0]
        cos_block.outports[0] >> product.inports[1]
        product.outports[0] >> out1.inports[0]
        sin_block.outports[0] >> out2.inports[0]
    return model


def _operating_point_for(overall):
    """An OperatingPoint with distinct, non-equilibrium values for every overall input and state."""
    op = OperatingPoint(input_names=list(overall.input_labels), state_names=list(overall.state_labels))
    op.set_inputs(dict(zip(overall.input_labels, np.linspace(0.3, 1.1, len(overall.input_labels)))))
    op.set_states(dict(zip(overall.state_labels, np.linspace(0.2, 0.9, len(overall.state_labels)))))
    return op


def _assert_linearize_matches_numerical(model, atol=1e-5):
    """
    Check ControlODE.linearize() of model against control.linearize() of the overall system.

    The analytic matrices are exact; control.linearize() uses a forward
    difference with step 1e-6, whose error is about f'' * step / 2, i.e. a
    few 1e-6 for the products and sines here, hence the default tolerance.

    Also checks that linearizing twice gives identical matrices, that the
    small-signal system carries the overall labels, and that the overall
    system evaluates the same afterwards (the second interconnection does not
    modify the block systems it reuses).

    Returns:
        (ctrl_ode, op, lin) for further assertions.
    """
    model.initialize()
    ctrl_ode = ControlODE(model)
    overall = ctrl_ode.overall_io_system
    op = _operating_point_for(overall)
    u_op = np.asarray(op.input_values, dtype=float)
    x_op = np.asarray(op.state_values, dtype=float)
    y_before = np.ravel(overall.output(0.0, x_op, u_op))

    lin = ctrl_ode.linearize(op)
    lin_again = ctrl_ode.linearize(op)
    ref_lin = control.linearize(overall, x_op, u_op)

    for name in "ABCD":
        np.testing.assert_allclose(getattr(lin, name), getattr(ref_lin, name), atol=atol, err_msg=name)
        np.testing.assert_array_equal(getattr(lin, name), getattr(lin_again, name), err_msg=name)
    assert list(lin.input_labels) == list(overall.input_labels)
    assert list(lin.output_labels) == list(overall.output_labels)
    assert list(lin.state_labels) == list(overall.state_labels)
    np.testing.assert_array_equal(np.ravel(overall.output(0.0, x_op, u_op)), y_before)
    return ctrl_ode, op, lin


@pytest.mark.parametrize(
    "build_model",
    [
        _vector_ports_two_state_plant,
        _two_stateful_blocks_added_in_reverse,
        _source_fan_out,
        _inport_fan_out,
        _mux_and_product_broadcast,
        _feedback_through_state_then_feedthrough_block,
        _plant_reached_before_its_driver,
        _matrix_port,
        _product_with_three_inports,
        _static_model_with_two_outputs,
    ],
    ids=[
        "vector_ports",
        "stateful_blocks_reversed",
        "source_fan_out",
        "inport_fan_out",
        "mux_product_broadcast",
        "feedback_then_feedthrough",
        "plant_before_driver",
        "matrix_port",
        "product_three_inports",
        "static_two_outputs",
    ],
)
def test_ctrl_ode_linearize_matches_numerical_on_further_topologies(build_model):
    _assert_linearize_matches_numerical(build_model())


def test_ctrl_ode_linearize_sums_two_signals_into_one_inport():
    """
    2 Ref and 3 Ref wired into the same Sum inport are summed: the Sin sees 5 r, so B = 5 cos(5 r).

    The analytic value is exact; control.linearize() (forward difference, step
    1e-6) is off by f''/2 * step ~ 1e-5 here, hence the looser tolerance for
    the numerical comparison.
    """
    model = ControlModel("lin_two_signals_one_inport")
    ref = InPort(name="Ref", outport_shapes=[(1,)])
    gain_2 = Gain(name="G2", gain=2.0)
    gain_3 = Gain(name="G3", gain=3.0)
    summer = Sum(name="Sum", signs="+", n_inports=1)
    sin_block = Sin(name="Sin")
    integrator = Integrator(name="Int")
    out = OutPort(name="Output")
    model.add(ref, gain_2, gain_3, summer, sin_block, integrator, out)
    with model:
        ref.outports[0] >> gain_2.inports[0]
        ref.outports[0] >> gain_3.inports[0]
        gain_2.outports[0] >> summer.inports[0]
        gain_3.outports[0] >> summer.inports[0]
        summer.outports[0] >> sin_block.inports[0]
        sin_block.outports[0] >> integrator.inports[0]
        integrator.outports[0] >> out.inports[0]

    _, op, lin = _assert_linearize_matches_numerical(model, atol=1e-4)

    r = op.input_values[0]
    np.testing.assert_allclose(lin.A, [[0.0]], atol=1e-12)
    np.testing.assert_allclose(lin.B, [[5.0 * np.cos(5.0 * r)]], atol=1e-12)
    np.testing.assert_allclose(lin.C, [[1.0]], atol=1e-12)
    np.testing.assert_allclose(lin.D, [[0.0]], atol=1e-12)
