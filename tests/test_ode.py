import control
from types import SimpleNamespace
from typing import Dict

import pytest

from pecanet.base import ODE


class SimpleODE(ODE):
    """A simple concrete implementation of ODE for testing purposes."""

    def evaluate(self, t: float, states: Dict[str, float], inputs: Dict[str, float]) -> None:
        """Implement a simple ODE system: dx/dt = -x + u, y = x."""
        x = states.get('x', 0.0)
        u = inputs.get('u', 0.0)

        self.derivatives['x'] = -x + u
        self.output_eqs['y'] = x


def test_ode_initialization():
    """Test that an ODE system initializes with empty dictionaries."""
    sentinel_model = object()
    model = SimpleODE(sentinel_model)
    assert model.model is sentinel_model
    assert model.derivatives == {}
    assert model.output_eqs == {}


def test_ode_getters():
    """Test the getter methods for derivatives and outputs."""
    model = SimpleODE(object())
    states = {'x': 1.0}
    inputs = {'u': 2.0}

    model.evaluate(t=0.0, states=states, inputs=inputs)

    derivatives = model.get_derivatives()
    output_eqs = model.get_outputs()

    assert derivatives['x'] == 1.0
    assert output_eqs['y'] == 1.0


def test_ode_interconnect_io_systems_builds_system():
    """Test that ODE can build an interconnected IO system."""
    model = SimpleODE(object())

    sys1 = control.ss([], [], [], [[2.0]], name="G1", inputs=["u1"], outputs=["y1"])
    sys2 = control.ss([], [], [], [[3.0]], name="G2", inputs=["u2"], outputs=["y2"])

    overall = model._interconnect_io_systems(
        [sys1, sys2],
        connections=[[(1, 0), (0, 0)]],
        inplist_idx=[(0, 0)],
        outlist_idx=[(1, 0)],
        input_names=["u1"],
        output_names=["y2"],
        sys_name="combined_sys",
    )

    assert isinstance(overall, control.InputOutputSystem)
    assert overall.ninputs == 1
    assert overall.noutputs == 1
    assert overall.input_labels == ["u1"]
    assert overall.output_labels == ["y2"]


def test_check_x_init_counts_one_value_per_scalar_state():
    """_check_x_init counts the flattened states: an item with several states needs one value per state."""
    ode = SimpleODE(object())
    two_states = SimpleNamespace(name="two_states")  # e.g. a StateSpaceModel with 2 states or a 2-phase inductor
    one_state = SimpleNamespace(name="one_state")
    ode.states.extend_var(two_states, 0, "x1")
    ode.states.extend_var(two_states, 1, "x2")
    ode.states.extend_var(one_state, 2, "x")
    assert ode.states.idx == [[0, 1], 2]

    assert ode._check_x_init([1.0, 2.0, 3.0]) == [1.0, 2.0, 3.0]
    with pytest.raises(ValueError, match="has 3 state"):
        ode._check_x_init([1.0, 2.0])  # one value per item is not enough
