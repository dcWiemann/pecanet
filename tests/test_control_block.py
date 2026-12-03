import inspect

import numpy as np
import pytest

from pecanet.control import (
    blocks as control_block_module,
    CompositeBlock,
    Constant,
    ControlPort,
    ControlSource,
    CosineSource,
    ControlBlock,
    FixedPWM,
    Gain,
    InPort,
    Integrator,
    LinearControlBlock,
    Mux,
    NonLinearStaticBlock,
    OutPort,
    Product,
    SISONonLinearStaticBlock,
    Sin,
    StateSpaceModel,
    Step,
    Sum,
    ControlODE,
)
from pecanet.control.sim_info import ControlSimInfo


def test_control_block_defaults():
    base = ControlBlock(name="B")
    assert base.n_inports == 0
    assert base.n_outports == 0
    assert base.inport_names == []
    assert base.outport_names == []


def test_control_block_accepts_custom_io_names():
    block = ControlBlock(name="B", n_inports=1, n_outports=1, inport_names=["custom_u"], outport_names=["custom_y"])
    assert block.n_inports == 1
    assert block.n_outports == 1
    assert block.inport_names == ["custom_u"]
    assert block.outport_names == ["custom_y"]

def test_linear_control_block_accepts_custom_io_names():
    linear = LinearControlBlock(name="G", n_inports=1, n_outports=1, inport_names=["custom_u"], outport_names=["custom_y"])
    assert linear.inport_names == ["custom_u"]
    assert linear.outport_names == ["custom_y"]

def test_control_block_rejects_mismatched_io_names():
    try:
        ControlBlock(name="B", n_inports=1, inport_names=["one_name", "extra_name"])
        assert False, "Expected ValueError for mismatched inport names"
    except ValueError:
        pass
    
    try:
        ControlBlock(name="B", n_inports=2, inport_names=["only_one_name"])
        assert False, "Expected ValueError for mismatched inport names"
    except ValueError:
        pass

    try:
        ControlBlock(name="B", n_outports=1, outport_names=["one_name", "extra_name"])
        assert False, "Expected ValueError for mismatched outport names"
    except ValueError:
        pass

    try:
        ControlBlock(name="B", n_outports=2, outport_names=["only_one_name"])
        assert False, "Expected ValueError for mismatched outport names"
    except ValueError:
        pass


def test_source_outport_shapes_match_values():
    cases = [
        (3.0, [(1,)]),
        ([1.0, 2.0, 3.0], [(3,)]),
        ([[1.0, 2.0], [3.0, 4.0]], [(2, 2)]),
    ]

    for idx, (value, expected_shape) in enumerate(cases, start=1):
        constant = Constant(name=f"C{idx}", value=value)
        step = Step(name=f"S{idx}", initial_value=value, final_value=value)

        assert constant.outport_shapes == expected_shape
        assert step.outport_shapes == expected_shape
        assert constant.get_outport_shapes_for() == expected_shape
        assert step.get_outport_shapes_for() == expected_shape


def test_cosine_source_evaluate_matches_expected():
    amplitude = 2.0
    omega = 2.0 * np.pi
    phase = np.pi / 4.0
    source = CosineSource(name="Cos", amplitude=amplitude, omega=omega, phase=phase)

    assert source.outport_shapes == [(1,)]

    for t in (0.0, 0.25, 0.5):
        expected = amplitude * np.cos(omega * t + phase)
        assert np.isclose(source.evaluate(t), expected)


def test_step_rejects_mismatched_initial_final_values():
    with pytest.raises(ValueError, match="same dimension"):
        Step(name="S_mismatch", initial_value=0.0, final_value=[1.0, 2.0])


def test_control_block_set_inherited_shapes_requires_sim_info():
    block = ControlBlock(name="B", n_inports=1, n_outports=1)

    with pytest.raises(ValueError, match="sim_info must be set"):
        block.set_inherited_shapes(inport_shapes=1)


def test_control_block_set_inherited_shapes_updates_sim_info():
    block = ControlBlock(name="B", n_inports=1, n_outports=1, outport_shapes=[(2,)])
    block.sim_info = ControlSimInfo(name="B", path=("model",))

    block.set_inherited_shapes(inport_shapes=2)

    assert block.sim_info.inport_shapes == [(2,)]
    assert block.sim_info.outport_shapes == [(2,)]


def test_control_block_set_inherited_shapes_rejects_mismatched_inport_shapes():
    block = ControlBlock(name="B", n_inports=1, n_outports=1, inport_shapes=[(2,)])
    block.sim_info = ControlSimInfo(name="B", path=("model",))

    with pytest.raises(ValueError, match="inport_shapes do not match block configuration"):
        block.set_inherited_shapes(inport_shapes=3)


def test_gain_get_inherited_outport_shapes_elementwise():
    gain = Gain(name="G", gain=2.0, elementwise=True)
    gain.sim_info = ControlSimInfo(name="G", path=("model",), inport_shapes=[(4,)])

    assert gain.get_inherited_outport_shapes() == [(4,)]


def test_gain_get_inherited_outport_shapes_matrix():
    gain = Gain(
        name="G",
        gain=[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        elementwise=False,
    )
    gain.sim_info = ControlSimInfo(name="G", path=("model",), inport_shapes=[(2, 5)])

    assert gain.get_inherited_outport_shapes() == [(3, 5)]


def test_gain_get_inherited_outport_shapes_vector_inputs():
    vector_gain = Gain(name="Gv", gain=[1.0, 2.0, 3.0], elementwise=False)
    vector_gain.sim_info = ControlSimInfo(name="Gv", path=("model",), inport_shapes=[(1, 4)])

    assert vector_gain.get_inherited_outport_shapes() == [(3, 4)]

    matrix_gain = Gain(
        name="Gv2",
        gain=[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        elementwise=False,
    )
    matrix_gain.sim_info = ControlSimInfo(name="Gv2", path=("model",), inport_shapes=[(2,)])

    assert matrix_gain.get_inherited_outport_shapes() == [(3, 1)]


def test_gain_get_inherited_outport_shapes_rejects_mismatched_inputs():
    gain = Gain(name="G", gain=[1.0, 2.0], elementwise=True)
    gain.sim_info = ControlSimInfo(name="G", path=("model",), inport_shapes=[(3,)])

    with pytest.raises(ValueError, match="Gain elementwise inport_shapes must match gain shape"):
        gain.get_inherited_outport_shapes()

    scalar_gain = Gain(name="Gs", gain=[1.0, 2.0], elementwise=True)
    scalar_gain.sim_info = ControlSimInfo(name="Gs", path=("model",), inport_shapes=1)

    assert scalar_gain.get_inherited_outport_shapes() == [(2,)]

    matrix_gain = Gain(
        name="Gm",
        gain=[[1.0, 0.0], [0.0, 1.0]],
        elementwise=False,
    )
    matrix_gain.sim_info = ControlSimInfo(name="Gm", path=("model",), inport_shapes=[(3, 5)])

    with pytest.raises(ValueError, match="Gain shape does not align with inport_shape"):
        matrix_gain.get_inherited_outport_shapes()

    scalar_matrix_gain = Gain(
        name="Gms",
        gain=[[1.0, 0.0], [0.0, 1.0]],
        elementwise=False,
    )
    scalar_matrix_gain.sim_info = ControlSimInfo(name="Gms", path=("model",), inport_shapes=1)

    assert scalar_matrix_gain.get_inherited_outport_shapes() == [(2, 2)]


def test_sum_get_inherited_outport_shapes_matches_inputs():
    summer = Sum(name="S", signs=[1, -1, 1], n_inports=3)
    summer.sim_info = ControlSimInfo(
        name="S",
        path=("model",),
        inport_shapes=[(2,), (2,), (2,)],
    )

    assert summer.get_inherited_outport_shapes() == [(2,)]


def test_sum_get_inherited_outport_shapes_single_input_is_scalar():
    summer = Sum(name="S", signs=[1], n_inports=1)
    summer.sim_info = ControlSimInfo(
        name="S",
        path=("model",),
        inport_shapes=[(2, 2)],
    )

    assert summer.get_inherited_outport_shapes() == [(1,)]


def test_sum_get_inherited_outport_shapes_rejects_mismatched_inputs():
    summer = Sum(name="S", signs=[1, -1], n_inports=2)
    summer.sim_info = ControlSimInfo(
        name="S",
        path=("model",),
        inport_shapes=[(2,), (3,)],
    )

    with pytest.raises(ValueError, match="All inport_shapes must be the same"):
        summer.get_inherited_outport_shapes()


def test_product_get_inherited_outport_shapes_matches_inputs():
    product = Product(name="P", n_inports=3)
    product.sim_info = ControlSimInfo(
        name="P",
        path=("model",),
        inport_shapes=[(2, 2), (1,), (2, 2)],
    )

    assert product.get_inherited_outport_shapes() == [(2, 2)]

    product_scalar = Product(name="Ps", n_inports=2)
    product_scalar.sim_info = ControlSimInfo(
        name="Ps",
        path=("model",),
        inport_shapes=[(1,), (1,)],
    )

    assert product_scalar.get_inherited_outport_shapes() == [(1,)]


def test_product_get_inherited_outport_shapes_rejects_mismatched_inputs():
    product = Product(name="P", n_inports=2)
    product.sim_info = ControlSimInfo(
        name="P",
        path=("model",),
        inport_shapes=[(2,), (3,)],
    )

    with pytest.raises(ValueError, match="All inport_shapes must be the same or scalar"):
        product.get_inherited_outport_shapes()


def test_mux_get_inherited_outport_shapes():
    mux = Mux(name="Mux", n_inports=3)
    mux.sim_info = ControlSimInfo(
        name="Mux",
        path=("model",),
        inport_shapes=[(2,), (1,), (3,)],
    )

    assert mux.get_inherited_outport_shapes() == [(6,)]


def test_shape_rule_validates_inport_shapes():
    """get_outport_shapes_for() is the single shape method: it validates and infers."""
    mux = Mux(name="Mux", n_inports=2)
    assert mux.get_outport_shapes_for([(2,), (1,)]) == [(3,)]
    with pytest.raises(ValueError, match="single column vectors"):
        mux.get_outport_shapes_for([(2, 2), (1,)])

    plant = StateSpaceModel(name="P", A=-np.eye(2), B=np.ones((2, 1)), C=np.eye(2), D=np.zeros((2, 1)))
    assert plant.get_outport_shapes_for(-1) == [(2,)]
    assert plant.get_outport_shapes_for([(1,)]) == [(2,)]
    with pytest.raises(ValueError, match=r"must match B.shape\[1\]"):
        plant.get_outport_shapes_for([(3,)])

    # Shape propagation (ControlModel -> set_inherited_shapes) still validates.
    plant.sim_info = ControlSimInfo(name="P", path=("model",))
    with pytest.raises(ValueError, match=r"must match B.shape\[1\]"):
        plant.set_inherited_shapes(inport_shapes=[(3,)])
    assert plant.sim_info.inport_shapes is None  # rejected shapes are not stored
    plant.set_inherited_shapes(inport_shapes=[(1,)])
    assert plant.sim_info.outport_shapes == [(2,)]


def test_block_hooks_have_public_names():
    """The override methods are public; the old private names and the separate
    inport-constraint hook are gone."""
    for cls in _block_classes():
        for legacy in ("_get_outport_shapes_for", "_get_matrices_for", "_inport_shapes_constraints"):
            assert not hasattr(cls, legacy), f"{cls.__name__}.{legacy}"
    assert hasattr(ControlBlock, "get_outport_shapes_for")
    assert hasattr(LinearControlBlock, "get_matrices_for")


def test_control_block_sampling_defaults():
    block = ControlBlock(name="B")
    assert block.sampling_t is None
    assert block.sampling_period is None


def test_control_block_sampling_t_scalar_becomes_array():
    block = ControlBlock(name="B", sampling_t=0.5)
    assert isinstance(block.sampling_t, np.ndarray)
    assert block.sampling_t.dtype == float
    assert np.array_equal(block.sampling_t, np.array([0.5]))


def test_control_block_sampling_t_list_becomes_array():
    block = ControlBlock(name="B", sampling_t=[0.1, 0.2, 0.5])
    assert isinstance(block.sampling_t, np.ndarray)
    assert np.array_equal(block.sampling_t, np.array([0.1, 0.2, 0.5]))


def test_control_block_sampling_t_empty_list_becomes_none():
    block = ControlBlock(name="B", sampling_t=[])
    assert block.sampling_t is None


def test_control_block_sampling_t_assignment_revalidates():
    block = ControlBlock(name="B")
    block.sampling_t = [1, 2, 3]
    assert block.sampling_t.dtype == float
    assert np.array_equal(block.sampling_t, np.array([1.0, 2.0, 3.0]))


def test_control_block_sampling_t_rejects_invalid_values():
    with pytest.raises(ValueError):
        ControlBlock(name="B", sampling_t=[0.5, 0.2])
    with pytest.raises(ValueError):
        ControlBlock(name="B", sampling_t=[0.1, 0.1])
    with pytest.raises(ValueError):
        ControlBlock(name="B", sampling_t=[np.nan])
    with pytest.raises(ValueError):
        ControlBlock(name="B", sampling_t=[[0.1, 0.2]])


def test_control_block_sampling_period():
    block = ControlBlock(name="B", sampling_t=0.0, sampling_period=1e-3)
    assert block.sampling_period == 1e-3


def test_control_block_sampling_period_rejects_nonpositive():
    with pytest.raises(ValueError):
        ControlBlock(name="B", sampling_period=0.0)
    with pytest.raises(ValueError):
        ControlBlock(name="B", sampling_period=-1.0)
    with pytest.raises(ValueError):
        ControlBlock(name="B", sampling_period=np.inf)
    with pytest.raises(ValueError):
        ControlBlock(name="B", sampling_period=np.nan)


def test_sampling_attributes_inherited_by_subclasses():
    gain = Gain("G", gain=2.0, sampling_t=[0.0, 1.0], sampling_period=0.5)
    assert np.array_equal(gain.sampling_t, np.array([0.0, 1.0]))
    assert gain.sampling_period == 0.5


def test_step_declares_sampling_t_at_t0():
    step = Step(name="S", t0=0.3)
    assert np.array_equal(step.sampling_t, np.array([0.3]))
    assert step.sampling_period is None


def test_step_respects_explicit_sampling_t():
    step = Step(name="S", t0=0.3, sampling_t=[0.1, 0.3])
    assert np.array_equal(step.sampling_t, np.array([0.1, 0.3]))


def test_fixed_pwm_sampling_spec():
    pwm = FixedPWM(name="PWM", duty_cycle=0.25, frequency=10.0)
    assert np.allclose(pwm.sampling_t, np.array([0.0, 0.025]))
    assert pwm.sampling_period == 0.1


def test_fixed_pwm_output_over_period():
    pwm = FixedPWM(name="PWM", duty_cycle=0.25, frequency=10.0)
    # Period 0.1 s, on-phase [0, 0.025)
    assert pwm.evaluate(0.0) == 1.0
    assert pwm.evaluate(0.02) == 1.0
    assert pwm.evaluate(0.025) == 0.0
    assert pwm.evaluate(0.09) == 0.0
    # Next period
    assert pwm.evaluate(0.1) == 1.0
    assert pwm.evaluate(0.125) == 0.0
    # Negative time: period [-0.1, 0) has on-phase [-0.1, -0.075)
    assert pwm.evaluate(-0.09) == 1.0
    assert pwm.evaluate(-0.05) == 0.0


def test_fixed_pwm_snaps_to_period_start_at_float_edge():
    pwm = FixedPWM(name="PWM", duty_cycle=0.25, frequency=10.0)
    # 0.3 * 10 == 2.9999999999999996 in float; must count as the period start
    assert pwm.evaluate(0.3) == 1.0


def test_fixed_pwm_degenerate_duty_cycles():
    always_off = FixedPWM(name="PWM0", duty_cycle=0.0, frequency=10.0)
    assert always_off.sampling_t is None
    assert always_off.sampling_period is None
    for t in (0.0, 0.03, 0.1, -0.05):
        assert always_off.evaluate(t) == 0.0

    always_on = FixedPWM(name="PWM1", duty_cycle=1.0, frequency=10.0)
    assert always_on.sampling_t is None
    assert always_on.sampling_period is None
    for t in (0.0, 0.03, 0.1, -0.05):
        assert always_on.evaluate(t) == 1.0


def test_fixed_pwm_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        FixedPWM(name="PWM", duty_cycle=-0.1, frequency=10.0)
    with pytest.raises(ValueError):
        FixedPWM(name="PWM", duty_cycle=1.1, frequency=10.0)
    with pytest.raises(ValueError):
        FixedPWM(name="PWM", duty_cycle=0.5, frequency=0.0)
    with pytest.raises(ValueError):
        FixedPWM(name="PWM", duty_cycle=0.5, frequency=-50.0)


# ---------------------------------------------------------------------------
# Evaluation API: equation() / get_matrices_for() -> evaluate(); IO systems live in ControlODE
# ---------------------------------------------------------------------------


def _block_classes():
    """All ControlBlock subclasses defined in pecanet.control.blocks."""
    return [
        cls
        for cls in vars(control_block_module).values()
        if isinstance(cls, type) and issubclass(cls, ControlBlock)
    ]


def test_blocks_know_no_io_systems():
    """Blocks only describe their math; ControlODE builds the IO systems."""
    assert not hasattr(control_block_module, "control")  # python-control is not imported
    removed = ("get_io_system", "get_idx_maps", "output_function", "_set_labels", "check_equation_output")
    for cls in _block_classes():
        for name in removed:
            assert not hasattr(cls, name), f"{cls.__name__}.{name}"
        if cls is not ControlBlock:
            assert "evaluate" not in vars(cls), cls.__name__
    # get_matrices() takes the port shapes explicitly (no sim_info lookup).
    assert list(inspect.signature(LinearControlBlock.get_matrices).parameters) == [
        "self", "inport_shapes", "outport_shapes"
    ]


def test_equation_returns_callable_that_evaluate_applies():
    blocks_and_inputs = [
        (Sin(name="Sin"), [0.3]),
        (Product(name="P", n_inports=2), [2.0, [[1.0, 2.0], [3.0, 4.0]]]),
        (Gain(name="G", gain=3.0), [[1.0, 2.0]]),
        (Step(name="S", t0=1.0, final_value=5.0), None),
        (ControlPort(name="Port"), [[1.0, 2.0]]),
    ]
    for block, u in blocks_and_inputs:
        equation = block.equation()
        assert callable(equation), block.name
        # evaluate() passes each value as an array, a scalar as shape (1,).
        inputs = [] if u is None else [np.atleast_1d(value) for value in u]
        assert np.array_equal(block.evaluate(2.0, u=u), equation(2.0, None, inputs)), block.name
    assert np.shape(Sin(name="Sin").evaluate(0.0, u=[0.3])) == (1,)


def test_evaluate_takes_one_value_per_inport():
    product = Product(name="P", n_inports=2)
    assert np.array_equal(product.evaluate(0.0, u=[2.0, [[1.0, 2.0], [3.0, 4.0]]]), [[2.0, 4.0], [6.0, 8.0]])
    # A flat input vector (the former convention) is rejected instead of misread.
    with pytest.raises(ValueError, match="expects 2 inport value"):
        product.evaluate(0.0, u=[2.0, 1.0, 2.0, 3.0, 4.0])
    with pytest.raises(ValueError, match="expects 1 inport value"):
        Sin(name="Sin").evaluate(0.0)


@pytest.mark.filterwarnings("ignore:the matrix subclass:PendingDeprecationWarning")
def test_evaluate_passes_plain_arrays():
    """ndarray subclasses are converted to plain arrays, as in a simulation (np.matrix keeps * elementwise)."""
    m = np.matrix([[1.0, 2.0], [3.0, 4.0]])
    y = Product(name="P", n_inports=2).evaluate(0.0, u=[m, m])
    assert type(y) is np.ndarray
    assert np.array_equal(y, [[1.0, 4.0], [9.0, 16.0]])
    assert type(ControlPort(name="Port").evaluate(0.0, u=[m])) is np.ndarray


def test_linear_equation_takes_shapes_from_inputs():
    """A linear block's derived equation needs no resolved shapes: it reads them from u."""
    matrix_gain = Gain(name="G", gain=[[1.0, 2.0], [0.5, -1.0], [0.0, 1.5]], elementwise=False)
    u = np.arange(1.0, 5.0).reshape(2, 2)
    y = matrix_gain.evaluate(0.0, u=[u])
    assert y.shape == (3, 2)
    assert np.allclose(y, np.asarray(matrix_gain.gain) @ u)

    assert np.array_equal(Gain(name="Ge", gain=2.0).evaluate(0.0, u=[[1.0, 2.0, 3.0]]), [2.0, 4.0, 6.0])
    assert np.array_equal(Sum(name="S", signs="+-").evaluate(0.0, u=[[5.0, 1.0], [2.0, 3.0]]), [3.0, -2.0])
    assert np.array_equal(Mux(name="M").evaluate(0.0, u=[[1.0, 2.0], [3.0]]), [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="single column vectors"):
        Mux(name="M2").evaluate(0.0, u=[[[1.0, 2.0]], [3.0]])


def test_every_concrete_block_defines_equation_or_matrices():
    abstract = {
        ControlBlock,
        LinearControlBlock,
        NonLinearStaticBlock,
        SISONonLinearStaticBlock,
        ControlSource,
        CompositeBlock,
    }
    for cls in _block_classes():
        if cls in abstract:
            continue
        if issubclass(cls, LinearControlBlock):
            assert cls.get_matrices_for is not LinearControlBlock.get_matrices_for, cls.__name__
        else:
            assert cls.equation is not ControlBlock.equation, cls.__name__


def test_state_space_model_evaluate_uses_state_and_input():
    plant = StateSpaceModel(name="P", A=[[-1.0]], B=[[2.0]], C=[[3.0]], D=[[4.0]])
    assert np.allclose(plant.evaluate(0.0, x=[0.5], u=[1.0]), [5.5])

    integrator = Integrator(name="I")
    assert np.allclose(integrator.evaluate(0.0, x=[2.5], u=[7.0]), [2.5])
    assert plant.sim_info is None and integrator.sim_info is None


def test_sources_evaluate_standalone():
    step = Step(name="S", t0=1.0, initial_value=[1.0, 2.0], final_value=[3.0, 4.0])
    assert np.array_equal(step.evaluate(0.5), [1.0, 2.0])
    assert np.array_equal(step.evaluate(1.0), [3.0, 4.0])

    constant = Constant(name="C", value=[[1.0, 2.0], [3.0, 4.0]])
    assert np.array_equal(constant.evaluate(0.0), [[1.0, 2.0], [3.0, 4.0]])


def test_boundary_ports_have_no_equation():
    # SystemODE.evaluate_sources() relies on this to report unconnected InPorts.
    with pytest.raises(NotImplementedError):
        InPort(name="In", outport_shapes=[(1,)]).evaluate(0.0)
    with pytest.raises(NotImplementedError):
        OutPort(name="Out", inport_shapes=[(1,)]).evaluate(0.0, u=[1.0])


def test_custom_blocks_define_only_equation_or_matrices():
    class Square(SISONonLinearStaticBlock):
        def __init__(self, name):
            super().__init__(name=name, n_inports=1, n_outports=1, inport_shapes=[(1,)], outport_shapes=[(1,)])

        def equation(self):
            return lambda t, x, u: u[0] ** 2

    class Ramp(ControlSource):
        def __init__(self, name, slope=1.0):
            super().__init__(name=name)
            self.slope = slope

        def equation(self):
            return lambda t, x, u: self.slope * t

    class Scale(LinearControlBlock):
        def __init__(self, name, k=2.0):
            super().__init__(name=name, n_inports=1, n_outports=1, inport_shapes=[(2,)], outport_shapes=[(2,)])
            self.k = k

        def get_matrices_for(self, inport_shapes, outport_shapes):
            return None, None, None, self.k * np.eye(2)

    square = Square(name="Sq")
    assert np.allclose(square.evaluate(0.0, u=[3.0]), 9.0)
    sys = ControlODE.block_io_system(square, [(1,)], [(1,)])
    assert np.allclose(sys.output(0.0, np.array([]), np.array([3.0])), [9.0])

    assert np.allclose(Ramp(name="R", slope=2.0).evaluate(1.5), 3.0)

    scale = Scale(name="Sc")
    assert np.allclose(scale.evaluate(0.0, u=[[1.0, 2.0]]), [2.0, 4.0])
    assert np.array_equal(ControlODE.block_io_system(scale, [(2,)], [(2,)]).D, 2.0 * np.eye(2))


# ---------------------------------------------------------------------------
# Validation: get_matrices() port sizes, evaluate() inputs and states
# ---------------------------------------------------------------------------


def test_get_matrices_validates_port_sizes():
    plant = StateSpaceModel(name="P", A=[[-1.0]], B=[[2.0]], C=[[3.0]], D=[[4.0]])
    with pytest.raises(ValueError, match="flattened inport size"):
        plant.get_matrices([(2,)], [(1,)])
    A, B, C, D = plant.get_matrices([(1,)], [(1,)])
    assert (A.shape, B.shape, C.shape, D.shape) == ((1, 1), (1, 1), (1, 1), (1, 1))

    class Drift(LinearControlBlock):  # declares no states but returns a 1-state system
        def __init__(self, name):
            super().__init__(name=name, n_inports=1, n_outports=1, inport_shapes=[(1,)], outport_shapes=[(1,)])

        def get_matrices_for(self, inport_shapes, outport_shapes):
            return [[-1.0]], [[1.0]], [[1.0]], [[0.0]]

    with pytest.raises(ValueError, match="n_states"):
        Drift(name="D").evaluate(0.0, u=[1.0])


def test_get_matrices_rejects_inconsistent_shape_lists():
    gain = Gain(name="G", gain=2.0)
    with pytest.raises(ValueError, match=r"len\(inport_shapes\)=0 must match n_inports=1"):
        gain.get_matrices([], [(1,)])
    with pytest.raises(ValueError, match="inport_shapes must be set"):
        gain.get_matrices(-1, -1)
    with pytest.raises(ValueError, match="inport_shapes must be set"):
        gain.get_matrices(None, None)
    with pytest.raises(ValueError, match=r"Invalid shape for inport 0 of Gain 'G': \(0,\)"):
        gain.get_matrices([(0,)], [(1,)])
    with pytest.raises(ValueError, match=r"Invalid shape for outport 0 of Gain 'G': \(-2,\)"):
        gain.get_matrices([(1,)], [(-2,)])


def test_evaluate_requires_inputs_and_states():
    gain = Gain(name="G", gain=2.0, inport_shapes=[(1,)], outport_shapes=[(1,)])
    with pytest.raises(ValueError, match="expects 1 inport value"):
        gain.evaluate(0.0)

    plant = StateSpaceModel(name="P", A=[[-1.0]], B=[[2.0]], C=[[3.0]], D=[[4.0]])
    with pytest.raises(ValueError, match="state vector x is required"):
        plant.evaluate(0.0, u=[1.0])


def test_linear_block_with_several_outports():
    class TwoOutLin(LinearControlBlock):
        def __init__(self, name):
            super().__init__(
                name=name, n_inports=1, n_outports=2, inport_shapes=[(1,)], outport_shapes=[(1,), (2,)]
            )

        def get_matrices_for(self, inport_shapes, outport_shapes):
            return None, None, None, [[1.0], [2.0], [3.0]]

    block = TwoOutLin(name="TL")
    ControlODE.check_equation_output(block, [(1,)], [(1,), (2,)])
    first, second = block.evaluate(0.0, u=[1.0])
    assert np.allclose(first, [1.0]) and np.allclose(second, [2.0, 3.0])
    sys = ControlODE.block_io_system(block, [(1,)], [(1,), (2,)])
    assert np.array_equal(sys.D, [[1.0], [2.0], [3.0]])
    assert list(sys.output_labels) == ["y1", "y2__0", "y2__1"]

