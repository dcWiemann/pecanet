"""State-space models of ElectricalODE checked against hand-derived models.

Every test builds a circuit with the ``ElectricalModel`` API, lets ``ElectricalODE``
compute its state-space model ``(A, B, C, D)`` at an operating point and compares
it with the model derived by hand for that circuit (see the ``expected_*``
functions; each one states its derivation).

Conventions of PECANET used in the derivations
-------------------------------------------
* ``add_component(comp, p=a, n=b)``: the component voltage is ``v = v_a - v_b``
  and its current ``i`` flows from ``a`` through the component to ``b``.
* ``VoltageSource`` from ``a`` to ``b``: ``v_a - v_b = V``. ``CurrentSource`` from
  ``a`` to ``b``: the current ``I`` flows from ``a`` through the source to ``b``,
  i.e. it is injected into node ``b``.
* States: inductor currents ``i_L`` and capacitor voltages ``v_C``. Inputs: source
  values. Outputs: meter readings (``Voltmeter``: ``v_p - v_n``, ``Ammeter``:
  current from ``p`` to ``n``).
* Natural-frame multi-phase models (``n_phases = 3``) are identical, decoupled
  copies of the single-phase circuit; in the dq frame ``DQInductor`` and
  ``DQCapacitor`` add the rotation terms ``+w_n x_q`` (d axis) and ``-w_n x_d``
  (q axis) to their state equations (see :func:`expand`).

How the models are compared
---------------------------
The expected model is written in a named order (component names; a multi-phase
component contributes one entry per phase). The model of ``ElectricalODE`` is read from
``ElectricalODE.io_system`` after ``ElectricalODE.update(t, x, u, sw)`` and permuted into that
order through ``ElectricalODE.states/inputs/outputs.name_to_idx_map``, so the tests do
not depend on the order in which ``ElectricalODE`` lists its variables.

Switch positions are passed to ``update()`` explicitly, and every combination is
checked. Diode modes are not set directly: they follow from the operating point
``(x, u)``, so the diode tests use operating points at which the conduction
modes are unambiguous.

When the tests were written, every expected model was cross-checked against an
independent numeric reference (modified nodal analysis with capacitors as
voltage sources and inductors as current sources, enumerating all diode modes
and keeping the consistent ones); that reference is not part of the suite.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pytest

from pecanet.electrical import (
    CircuitTopologyError,
    Ammeter,
    Capacitor,
    CurrentSource,
    Diode,
    DQCapacitor,
    DQInductor,
    Inductor,
    Meter,
    PowerSwitch,
    Resistor,
    VoltageSource,
    Voltmeter,
    ElectricalODE,
    ElectricalModel,
)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

#: Nominal angular frequency of the dq-frame models (rad/s).
W_N = 2.0 * np.pi * 50.0

#: Frames the circuits are built in: name -> (n_phases, ref_frame).
FRAMES: Dict[str, tuple] = {"1ph": (1, "natural"), "3ph": (3, "natural"), "dq": (2, "synchronous")}

#: Tolerances of the matrix comparison. The matrix entries are O(1e-2 .. 1e3);
#: the symbolic solution in floating point is exact to rounding, so the tolerances
#: only absorb rounding.
RTOL = 1e-9
ATOL = 1e-9

#: Exceptions accepted as "this circuit has no state-space model". The current
#: implementation raises CircuitTopologyError (sanity checks) or ValueError
#: (unsolvable circuit equations); RuntimeError is accepted for a failed mode
#: decision. A circuit without a state-space model must not yield one silently.
UNFEASIBLE_ERRORS = (ValueError, RuntimeError, CircuitTopologyError)



# ---------------------------------------------------------------------------
# Expected models
# ---------------------------------------------------------------------------


@dataclass
class StateSpaceModel:
    """State-space model ``dx/dt = A x + B u, y = C x + D u`` with named variables.

    The names are component names. Each component of an ``n_phases``-phase model
    contributes ``n_phases`` consecutive rows/columns (phase-minor order).
    """

    states: List[str]
    inputs: List[str]
    outputs: List[str]
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    n_phases: int = 1


def _matrix(values: Any, shape: tuple) -> np.ndarray:
    """Float matrix of ``shape`` from nested lists; ``None`` or empty gives zeros."""
    matrix = np.zeros(shape) if values is None else np.array(values, dtype=float)
    if matrix.size == 0:
        matrix = np.zeros(shape)
    assert matrix.shape == shape, f"matrix shape {matrix.shape}, expected {shape}"
    return matrix


def ss(
    states: Sequence[str],
    inputs: Sequence[str],
    outputs: Sequence[str],
    A: Any,
    B: Any = None,
    C: Any = None,
    D: Any = None,
) -> StateSpaceModel:
    """Single-phase :class:`StateSpaceModel` from nested lists (``None`` = zeros)."""
    n, m, p = len(states), len(inputs), len(outputs)
    return StateSpaceModel(
        list(states), list(inputs), list(outputs),
        _matrix(A, (n, n)), _matrix(B, (n, m)), _matrix(C, (p, n)), _matrix(D, (p, m)),
    )


_ROTATION = np.array([[0.0, 1.0], [-1.0, 0.0]])


def expand(model: StateSpaceModel, frame: str) -> StateSpaceModel:
    """Expand a single-phase model to ``frame`` (``"1ph"``, ``"3ph"`` or ``"dq"``).

    In the natural frame the phases are identical, decoupled copies of the
    single-phase circuit, so every matrix ``M`` becomes ``kron(M, I_n)``
    (component-major, phase-minor). The dq frame does the same with ``n = 2``
    and adds, for every state (all states are ``DQInductor`` currents or
    ``DQCapacitor`` voltages), the rotation terms of their equations:
    ``dx_d/dt += w_n x_q`` and ``dx_q/dt -= w_n x_d``.
    """
    n_phases = FRAMES[frame][0]
    eye = np.eye(n_phases)
    A = np.kron(model.A, eye)
    if frame == "dq":
        A = A + np.kron(np.eye(len(model.states)), W_N * _ROTATION)
    return StateSpaceModel(
        model.states, model.inputs, model.outputs,
        A, np.kron(model.B, eye), np.kron(model.C, eye), np.kron(model.D, eye), n_phases,
    )


# ---------------------------------------------------------------------------
# Building circuits and reading ElectricalODE's model
# ---------------------------------------------------------------------------


def new_model(name: str, frame: str = "1ph") -> ElectricalModel:
    """Empty ``ElectricalModel`` of ``frame`` with the ground node 0."""
    n_phases, ref_frame = FRAMES[frame]
    model = ElectricalModel(
        name, n_phases=n_phases, ref_frame=ref_frame, w_n=W_N if ref_frame == "synchronous" else None
    )
    model.add_node(0, is_ground=True)
    return model


def inductor(name: str, inductance: float, frame: str = "1ph") -> Inductor:
    """Inductor of ``frame``: a ``DQInductor`` in the dq frame, else an ``Inductor``."""
    return DQInductor(name, inductance) if frame == "dq" else Inductor(name, inductance)


def capacitor(name: str, capacitance: float, frame: str = "1ph") -> Capacitor:
    """Capacitor of ``frame``: a ``DQCapacitor`` in the dq frame, else a ``Capacitor``."""
    return DQCapacitor(name, capacitance) if frame == "dq" else Capacitor(name, capacitance)


def switch(name: str) -> PowerSwitch:
    """Power switch; its position is passed to ``ElectricalODE.update`` (the switch time is unused)."""
    return PowerSwitch(name, switch_time=1.0)


def _phase_indices(index: Any) -> List[int]:
    """Indices of one ``name_to_idx_map`` entry (an int, or a list for multi-phase items)."""
    if isinstance(index, (list, tuple)):
        return [int(i) for i in index]
    return [int(index)]


def _ordered_indices(varlist: Any, names: Sequence[str], n_phases: int, kind: str) -> np.ndarray:
    """Indices of the components ``names`` in an ElectricalODE VarList, component-major.

    Also checks that the VarList holds exactly these components with ``n_phases``
    entries each, so no state, input or output is missing or extra.
    """
    idx_map = varlist.name_to_idx_map
    assert set(idx_map) == set(names), f"ElectricalODE {kind} {sorted(idx_map)}, expected {sorted(names)}"
    indices: List[int] = []
    for name in names:
        phase_indices = _phase_indices(idx_map[name])
        assert len(phase_indices) == n_phases, f"{kind} of {name}: {phase_indices} for {n_phases} phases"
        indices.extend(phase_indices)
    return np.asarray(indices, dtype=int)


def _vector(varlist: Any, values: Optional[Mapping[str, Any]]) -> np.ndarray:
    """Vector in the order of an ElectricalODE VarList from values by component name.

    A value is a scalar (all phases) or a sequence with one value per phase;
    components that are not given are zero.
    """
    idx_map = varlist.name_to_idx_map
    vector = np.zeros(sum(len(_phase_indices(index)) for index in idx_map.values()))
    for name, value in (values or {}).items():
        indices = _phase_indices(idx_map[name])
        vector[indices] = np.broadcast_to(np.asarray(value, dtype=float), (len(indices),))
    return vector


def update_at(
    ode: ElectricalODE,
    x: Optional[Mapping[str, Any]] = None,
    u: Optional[Mapping[str, Any]] = None,
    sw: Optional[Mapping[str, int]] = None,
) -> ElectricalODE:
    """Call ``ode.update`` at the operating point ``(x, u, sw)``, given by component names.

    ``x`` holds state values, ``u`` source values and ``sw`` the switch positions
    (1 = closed); every switch of the model must be given.
    """
    switches = ode.electrical_model.find_switches()
    sw_list = [int(sw[s.name]) for s in switches] if switches else None
    ode.update(0.0, _vector(ode.states, x), _vector(ode.inputs, u), sw_list)
    return ode


def state_space_at(
    model: ElectricalModel,
    x: Optional[Mapping[str, Any]] = None,
    u: Optional[Mapping[str, Any]] = None,
    sw: Optional[Mapping[str, int]] = None,
) -> ElectricalODE:
    """New ``ElectricalODE`` of ``model``, initialized and updated at ``(x, u, sw)``.

    ``initialize()`` is called without arguments, as the engine does by default.
    """
    ode = ElectricalODE(model)
    ode.initialize()
    return update_at(ode, x, u, sw)


def actual_model(ode: ElectricalODE, expected: StateSpaceModel) -> StateSpaceModel:
    """The current model of ``ode`` (``ode.io_system``), permuted into the order of ``expected``."""
    system = ode.io_system
    n_phases = expected.n_phases
    xi = _ordered_indices(ode.states, expected.states, n_phases, "states")
    ui = _ordered_indices(ode.inputs, expected.inputs, n_phases, "inputs")
    yi = _ordered_indices(ode.outputs, expected.outputs, n_phases, "outputs")
    assert (system.nstates, system.ninputs, system.noutputs) == (len(xi), len(ui), len(yi))
    A = np.asarray(system.A, dtype=float).reshape(len(xi), len(xi))
    B = np.asarray(system.B, dtype=float).reshape(len(xi), len(ui))
    C = np.asarray(system.C, dtype=float).reshape(len(yi), len(xi))
    D = np.asarray(system.D, dtype=float).reshape(len(yi), len(ui))
    return StateSpaceModel(
        expected.states, expected.inputs, expected.outputs,
        A[np.ix_(xi, xi)], B[np.ix_(xi, ui)], C[np.ix_(yi, xi)], D[np.ix_(yi, ui)], n_phases,
    )


def assert_state_space(ode: ElectricalODE, expected: StateSpaceModel, context: str = "") -> None:
    """Assert that the current model of ``ode`` equals ``expected`` (A, B, C and D)."""
    actual = actual_model(ode, expected)
    for name in ("A", "B", "C", "D"):
        np.testing.assert_allclose(
            getattr(actual, name), getattr(expected, name), rtol=RTOL, atol=ATOL,
            err_msg=(
                f"{context} {name} differs (states {expected.states}, inputs {expected.inputs}, "
                f"outputs {expected.outputs})"
            ),
        )


# ---------------------------------------------------------------------------
# 1. Passive circuit: R, L, C, voltage and current source
# ---------------------------------------------------------------------------

PASSIVE = {"V1": 10.0, "R1": 2.0, "L1": 0.1, "C1": 1e-3, "R2": 5.0, "R3": 20.0, "I1": 1.0}


def build_passive(frame: str = "1ph") -> ElectricalModel:
    """Passive circuit with R, L, C, a voltage and a current source.

    ::

        V1: 1 -> 0      R1: 1 -> 2      L1: 2 -> 3      C1: 3 -> 4      R2: 4 -> 0
        I1: 0 -> 4 (into node 4)        R3: 3 -> 5, AM1: 5 -> 0         VM1: 4 -> 0
    """
    par = PASSIVE
    model = new_model(f"passive_{frame}", frame)
    model.add_component(VoltageSource("V1", voltage=par["V1"]), p=1, n=0)
    model.add_component(Resistor("R1", par["R1"]), p=1, n=2)
    model.add_component(inductor("L1", par["L1"], frame), p=2, n=3)
    model.add_component(capacitor("C1", par["C1"], frame), p=3, n=4)
    model.add_component(Resistor("R2", par["R2"]), p=4, n=0)
    model.add_component(CurrentSource("I1", current=par["I1"]), p=0, n=4)
    model.add_component(Resistor("R3", par["R3"]), p=3, n=5)
    model.add_component(Ammeter(name="AM1"), p=5, n=0)
    model.add_component(Voltmeter(name="VM1"), p=4, n=0)
    return model


def expected_passive(frame: str = "1ph") -> StateSpaceModel:
    """Model of :func:`build_passive`; x = [i_L1, v_C1], u = [V1, I1], y = [VM1, AM1].

    With ``S = R2 + R3``:

    * KCL node 4: ``i_C1 + I1 = v_4 / R2``; KCL node 3: ``i_L1 = i_C1 + v_3 / R3``;
      ``v_3 = v_C1 + v_4``. Hence ``i_C1 = (R3 i_L1 - v_C1 - R2 I1) / S``,
      ``v_3 = R3 (v_C1 + R2 i_L1 + R2 I1) / S`` and
      ``v_4 = R2 (R3 i_L1 - v_C1 + R3 I1) / S``.
    * ``L1 di_L1/dt = V1 - R1 i_L1 - v_3``, ``C1 dv_C1/dt = i_C1``.
    * ``VM1 = v_4``, ``AM1 = v_3 / R3``.
    """
    par = PASSIVE
    R1, R2, R3, L, C = par["R1"], par["R2"], par["R3"], par["L1"], par["C1"]
    S = R2 + R3
    A = [[-(R1 + R2 * R3 / S) / L, -(R3 / S) / L],
         [(R3 / S) / C, -(1 / S) / C]]
    B = [[1 / L, -(R2 * R3 / S) / L],
         [0.0, -(R2 / S) / C]]
    C_out = [[R2 * R3 / S, -R2 / S],
             [R2 / S, 1 / S]]
    D_out = [[0.0, R2 * R3 / S],
             [0.0, R2 / S]]
    return expand(ss(["L1", "C1"], ["V1", "I1"], ["VM1", "AM1"], A, B, C_out, D_out), frame)


@pytest.mark.parametrize("frame", list(FRAMES))
def test_passive_circuit(frame):
    """R-L-C circuit with a voltage and a current source (single-phase, three-phase, dq)."""
    ode = state_space_at(build_passive(frame), x={"L1": 0.5, "C1": 2.0}, u={"V1": 10.0, "I1": 1.0})
    assert_state_space(ode, expected_passive(frame))


# ---------------------------------------------------------------------------
# 2. Large passive circuit: >= 20 components, 5 states, series voltage sources,
#    parallel current sources
# ---------------------------------------------------------------------------

LARGE = {
    "V1": 1.0, "V2": 2.0, "V3": 3.0, "I1": 1.0, "I2": 2.0, "I3": 3.0,
    "R1": 1.0, "R2": 2.0, "R3": 10.0, "R4": 40.0, "R5": 3.0,
    "R6": 4.0, "R7": 6.0, "R8": 20.0, "R9": 8.0, "R10": 50.0,
    "L1": 0.01, "L2": 0.02, "L3": 0.05, "C1": 1e-3, "C2": 2e-3,
}


def build_large_passive(frame: str = "1ph") -> ElectricalModel:
    """Ladder network with 21 components plus 5 meters and 5 states.

    ::

        V1: 1 -> 0, V2: 2 -> 1, V3: 3 -> 2      series voltage sources (v_3 = V1 + V2 + V3)
        VM1: 3 -> 0, R10: 3 -> 13, AM2: 13 -> 0
        R1: 3 -> 4, L1: 4 -> 5, R2: 5 -> 6      branch 1
        C1: 6 -> 0, R3: 6 -> 0, R4: 6 -> 0      node 6 (v_6 = v_C1)
        L2: 6 -> 7, R5: 7 -> 8                  branch 2, bridged by R9: 6 -> 8
        C2: 8 -> 0, R8: 8 -> 11, AM1: 11 -> 0, VM3: 8 -> 0   node 8 (v_8 = v_C2)
        L3: 8 -> 9, R6: 9 -> 10, R7: 10 -> 0, VM2: 10 -> 0  branch 3
        I1, I2, I3: 0 -> 10                     parallel current sources into node 10
    """
    par = LARGE
    model = new_model(f"large_{frame}", frame)
    model.add_component(VoltageSource("V1", voltage=par["V1"]), p=1, n=0)
    model.add_component(VoltageSource("V2", voltage=par["V2"]), p=2, n=1)
    model.add_component(VoltageSource("V3", voltage=par["V3"]), p=3, n=2)
    model.add_component(Voltmeter(name="VM1"), p=3, n=0)
    model.add_component(Resistor("R10", par["R10"]), p=3, n=13)
    model.add_component(Ammeter(name="AM2"), p=13, n=0)
    model.add_component(Resistor("R1", par["R1"]), p=3, n=4)
    model.add_component(inductor("L1", par["L1"], frame), p=4, n=5)
    model.add_component(Resistor("R2", par["R2"]), p=5, n=6)
    model.add_component(capacitor("C1", par["C1"], frame), p=6, n=0)
    model.add_component(Resistor("R3", par["R3"]), p=6, n=0)
    model.add_component(Resistor("R4", par["R4"]), p=6, n=0)
    model.add_component(inductor("L2", par["L2"], frame), p=6, n=7)
    model.add_component(Resistor("R5", par["R5"]), p=7, n=8)
    model.add_component(Resistor("R9", par["R9"]), p=6, n=8)
    model.add_component(capacitor("C2", par["C2"], frame), p=8, n=0)
    model.add_component(Resistor("R8", par["R8"]), p=8, n=11)
    model.add_component(Ammeter(name="AM1"), p=11, n=0)
    model.add_component(Voltmeter(name="VM3"), p=8, n=0)
    model.add_component(inductor("L3", par["L3"], frame), p=8, n=9)
    model.add_component(Resistor("R6", par["R6"]), p=9, n=10)
    model.add_component(Resistor("R7", par["R7"]), p=10, n=0)
    model.add_component(Voltmeter(name="VM2"), p=10, n=0)
    model.add_component(CurrentSource("I1", current=par["I1"]), p=0, n=10)
    model.add_component(CurrentSource("I2", current=par["I2"]), p=0, n=10)
    model.add_component(CurrentSource("I3", current=par["I3"]), p=0, n=10)
    return model


def expected_large_passive(frame: str = "1ph") -> StateSpaceModel:
    """Model of :func:`build_large_passive`.

    x = [i_L1, v_C1, i_L2, v_C2, i_L3], u = [V1, V2, V3, I1, I2, I3],
    y = [VM1, AM2, VM3, AM1, VM2]; ``Vs = V1 + V2 + V3``, ``Is = I1 + I2 + I3``:

    * ``L1 di_L1/dt = Vs - (R1 + R2) i_L1 - v_C1``
    * ``C1 dv_C1/dt = i_L1 - v_C1/R3 - v_C1/R4 - (v_C1 - v_C2)/R9 - i_L2``
    * ``L2 di_L2/dt = v_C1 - R5 i_L2 - v_C2``
    * ``C2 dv_C2/dt = i_L2 + (v_C1 - v_C2)/R9 - v_C2/R8 - i_L3``
    * node 10: ``v_10 = R7 (i_L3 + Is)``, so
      ``L3 di_L3/dt = v_C2 - (R6 + R7) i_L3 - R7 Is``
    * ``VM1 = Vs``, ``AM2 = Vs/R10``, ``VM3 = v_C2``, ``AM1 = v_C2/R8``, ``VM2 = R7 (i_L3 + Is)``
    """
    par = LARGE
    R1, R2, R3, R4, R5 = (par[f"R{k}"] for k in range(1, 6))
    R6, R7, R8, R9, R10 = (par[f"R{k}"] for k in range(6, 11))
    L1, L2, L3, C1, C2 = par["L1"], par["L2"], par["L3"], par["C1"], par["C2"]
    g_c1 = 1 / R3 + 1 / R4 + 1 / R9  # conductances leaving node 6 except branch 2
    g_c2 = 1 / R8 + 1 / R9  # conductances leaving node 8 except branches 2 and 3
    A = [
        [-(R1 + R2) / L1, -1 / L1, 0, 0, 0],
        [1 / C1, -g_c1 / C1, -1 / C1, 1 / (R9 * C1), 0],
        [0, 1 / L2, -R5 / L2, -1 / L2, 0],
        [0, 1 / (R9 * C2), 1 / C2, -g_c2 / C2, -1 / C2],
        [0, 0, 0, 1 / L3, -(R6 + R7) / L3],
    ]
    B = [
        [1 / L1, 1 / L1, 1 / L1, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, -R7 / L3, -R7 / L3, -R7 / L3],
    ]
    C_out = [
        [0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0],
        [0, 0, 0, 1 / R8, 0],
        [0, 0, 0, 0, R7],
    ]
    D_out = [
        [1, 1, 1, 0, 0, 0],
        [1 / R10, 1 / R10, 1 / R10, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, R7, R7, R7],
    ]
    return expand(
        ss(
            ["L1", "C1", "L2", "C2", "L3"], ["V1", "V2", "V3", "I1", "I2", "I3"],
            ["VM1", "AM2", "VM3", "AM1", "VM2"], A, B, C_out, D_out,
        ),
        frame,
    )


@pytest.mark.parametrize("frame", list(FRAMES))
def test_large_passive_circuit(frame):
    """Ladder with >= 20 components and 5 states (single-phase, three-phase, dq)."""
    model = build_large_passive(frame)
    ode = state_space_at(model)
    assert len([c for c in model.components.items if not isinstance(c, Meter)]) >= 20
    assert len(ode.states.name_to_idx_map) == 5
    assert_state_space(ode, expected_large_passive(frame))


# ---------------------------------------------------------------------------
# 3. Series inductors and parallel capacitors (dependent states)
# ---------------------------------------------------------------------------
# Inductors in series (i_L1 = i_L2) and capacitors in parallel (v_C1 = v_C2)
# make two states linearly dependent. The tests only evaluate the model at
# states that satisfy the constraint, so they do not prescribe how the dependent
# state is represented, as long as ElectricalODE keeps one state per inductor/capacitor
# (a model that eliminates a state needs adapted index maps).

SERIES_L = {"V1": 10.0, "R1": 2.0, "L1": 0.1, "L2": 0.3, "C1": 1e-3}


def build_series_inductors() -> ElectricalModel:
    """V1: 1 -> 0, R1: 1 -> 2, L1: 2 -> 3, L2: 3 -> 4, C1: 4 -> 0, VM1: 2 -> 3 (across L1)."""
    par = SERIES_L
    model = new_model("series_inductors")
    model.add_component(VoltageSource("V1", voltage=par["V1"]), p=1, n=0)
    model.add_component(Resistor("R1", par["R1"]), p=1, n=2)
    model.add_component(Inductor("L1", par["L1"]), p=2, n=3)
    model.add_component(Inductor("L2", par["L2"]), p=3, n=4)
    model.add_component(Capacitor("C1", par["C1"]), p=4, n=0)
    model.add_component(Voltmeter(name="VM1"), p=2, n=3)
    return model


def test_series_inductors():
    """Series inductors act as one inductor L1 + L2 on the states with i_L1 = i_L2 = i.

    ``(L1 + L2) di/dt = V1 - R1 i - v_C1`` for both inductor currents,
    ``C1 dv_C1/dt = i`` and ``VM1 = v_L1 = L1 di/dt``.
    """
    par = SERIES_L
    ode = state_space_at(build_series_inductors())
    model = actual_model(ode, ss(["L1", "L2", "C1"], ["V1"], ["VM1"], None))
    for i, v_c, v_in in np.random.default_rng(0).normal(size=(3, 3)):
        x = np.array([i, i, v_c])
        u = np.array([v_in])
        di = (v_in - par["R1"] * i - v_c) / (par["L1"] + par["L2"])
        np.testing.assert_allclose(model.A @ x + model.B @ u, [di, di, i / par["C1"]], rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(model.C @ x + model.D @ u, [par["L1"] * di], rtol=RTOL, atol=ATOL)


PARALLEL_C = {"V1": 10.0, "R1": 2.0, "C1": 1e-3, "C2": 3e-3, "L1": 0.1, "R2": 5.0}


def build_parallel_capacitors() -> ElectricalModel:
    """V1: 1 -> 0, R1: 1 -> 2, C1: 2 -> 0, C2: 2 -> 3, AM1: 3 -> 0 (current of C2),
    L1: 2 -> 4, R2: 4 -> 0."""
    par = PARALLEL_C
    model = new_model("parallel_capacitors")
    model.add_component(VoltageSource("V1", voltage=par["V1"]), p=1, n=0)
    model.add_component(Resistor("R1", par["R1"]), p=1, n=2)
    model.add_component(Capacitor("C1", par["C1"]), p=2, n=0)
    model.add_component(Capacitor("C2", par["C2"]), p=2, n=3)
    model.add_component(Ammeter(name="AM1"), p=3, n=0)
    model.add_component(Inductor("L1", par["L1"]), p=2, n=4)
    model.add_component(Resistor("R2", par["R2"]), p=4, n=0)
    return model


def test_parallel_capacitors():
    """Parallel capacitors act as one capacitor C1 + C2 on the states with v_C1 = v_C2 = v.

    ``(C1 + C2) dv/dt = (V1 - v)/R1 - i_L1`` for both capacitor voltages,
    ``L1 di_L1/dt = v - R2 i_L1`` and ``AM1 = i_C2 = C2 dv/dt``.
    """
    par = PARALLEL_C
    ode = state_space_at(build_parallel_capacitors())
    model = actual_model(ode, ss(["C1", "C2", "L1"], ["V1"], ["AM1"], None))
    for v, i_l, v_in in np.random.default_rng(0).normal(size=(3, 3)):
        x = np.array([v, v, i_l])
        u = np.array([v_in])
        dv = ((v_in - v) / par["R1"] - i_l) / (par["C1"] + par["C2"])
        di = (v - par["R2"] * i_l) / par["L1"]
        np.testing.assert_allclose(model.A @ x + model.B @ u, [dv, dv, di], rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(model.C @ x + model.D @ u, [par["C2"] * dv], rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------------------
# 4. Unfeasible circuits: no state-space model exists, ElectricalODE must raise
# ---------------------------------------------------------------------------


def build_inductor_in_series_with_current_source() -> ElectricalModel:
    """I1: 0 -> 1, L1: 1 -> 2, R1: 2 -> 0 (the source forces i_L1 = I1)."""
    model = new_model("unfeasible_l_series_i")
    model.add_component(CurrentSource("I1", current=1.0), p=0, n=1)
    model.add_component(Inductor("L1", 0.1), p=1, n=2)
    model.add_component(Resistor("R1", 2.0), p=2, n=0)
    return model


def build_capacitor_parallel_to_voltage_source() -> ElectricalModel:
    """V1, C1 and R1 all from node 1 to ground (the source forces v_C1 = V1)."""
    model = new_model("unfeasible_c_parallel_v")
    model.add_component(VoltageSource("V1", voltage=10.0), p=1, n=0)
    model.add_component(Capacitor("C1", 1e-3), p=1, n=0)
    model.add_component(Resistor("R1", 2.0), p=1, n=0)
    return model


def build_diode_across_voltage_source() -> ElectricalModel:
    """V1: 1 -> 0 with D1: 1 -> 0 (anode at node 1) across it, R1: 1 -> 2, C1: 2 -> 0, VM1: 1 -> 0.

    Unfeasible for ``V1 > 0`` (the diode would have to conduct at a positive
    voltage); for ``V1 < 0`` the diode blocks.
    """
    model = new_model("diode_across_v")
    model.add_component(VoltageSource("V1", voltage=10.0), p=1, n=0)
    model.add_component(Diode("D1"), p=1, n=0)
    model.add_component(Resistor("R1", 2.0), p=1, n=2)
    model.add_component(Capacitor("C1", 1e-3), p=2, n=0)
    model.add_component(Voltmeter(name="VM1"), p=1, n=0)
    return model


def build_parallel_voltage_sources() -> ElectricalModel:
    """V1 and V2 in parallel from node 1 to ground, with R1."""
    model = new_model("unfeasible_parallel_v")
    model.add_component(VoltageSource("V1", voltage=10.0), p=1, n=0)
    model.add_component(VoltageSource("V2", voltage=5.0), p=1, n=0)
    model.add_component(Resistor("R1", 2.0), p=1, n=0)
    return model


def build_series_current_sources() -> ElectricalModel:
    """I1: 0 -> 1 and I2: 1 -> 2 in series (node 1 has no other branch), R1: 2 -> 0."""
    model = new_model("unfeasible_series_i")
    model.add_component(CurrentSource("I1", current=1.0), p=0, n=1)
    model.add_component(CurrentSource("I2", current=2.0), p=1, n=2)
    model.add_component(Resistor("R1", 2.0), p=2, n=0)
    return model


def build_voltage_source_shorted_by_ammeter() -> ElectricalModel:
    """V1: 1 -> 0 short-circuited by the ideal ammeter AM1: 1 -> 0, R1: 1 -> 0."""
    model = new_model("unfeasible_v_shorted")
    model.add_component(VoltageSource("V1", voltage=10.0), p=1, n=0)
    model.add_component(Ammeter(name="AM1"), p=1, n=0)
    model.add_component(Resistor("R1", 2.0), p=1, n=0)
    return model


def build_current_source_in_open_circuit() -> ElectricalModel:
    """I1: 0 -> 1 whose only other connection is the ideal voltmeter VM1: 1 -> 0."""
    model = new_model("unfeasible_i_open")
    model.add_component(CurrentSource("I1", current=1.0), p=0, n=1)
    model.add_component(Voltmeter(name="VM1"), p=1, n=0)
    return model


def build_current_source_through_diode() -> ElectricalModel:
    """I1: 0 -> 1 (into node 1) whose only path is D1: 2 -> 1 and C1: 0 -> 2; VM1: 0 -> 2.

    The diode current is ``i_D1 = -I1``: feasible (conducting) for ``I1 < 0``,
    unfeasible for ``I1 > 0`` (reverse current through the diode).
    """
    model = new_model("i_through_diode")
    model.add_component(CurrentSource("I1", current=1.0), p=0, n=1)
    model.add_component(Diode("D1"), p=2, n=1)
    model.add_component(Capacitor("C1", 1e-3), p=0, n=2)
    model.add_component(Voltmeter(name="VM1"), p=0, n=2)
    return model


def build_capacitor_voltage_source_loop() -> ElectricalModel:
    """V1: 1 -> 0, C1: 1 -> 2, C2: 2 -> 0, R1: 2 -> 0 (loop V1-C1-C2: v_C1 + v_C2 = V1)."""
    model = new_model("unfeasible_vcc_loop")
    model.add_component(VoltageSource("V1", voltage=10.0), p=1, n=0)
    model.add_component(Capacitor("C1", 1e-3), p=1, n=2)
    model.add_component(Capacitor("C2", 2e-3), p=2, n=0)
    model.add_component(Resistor("R1", 2.0), p=2, n=0)
    return model


def build_inductor_current_source_cutset() -> ElectricalModel:
    """I1: 0 -> 1, L1: 1 -> 2, R1: 2 -> 0, L2: 1 -> 3, R2: 3 -> 0 (KCL node 1: i_L1 + i_L2 = I1)."""
    model = new_model("unfeasible_ill_cutset")
    model.add_component(CurrentSource("I1", current=1.0), p=0, n=1)
    model.add_component(Inductor("L1", 0.1), p=1, n=2)
    model.add_component(Resistor("R1", 2.0), p=2, n=0)
    model.add_component(Inductor("L2", 0.2), p=1, n=3)
    model.add_component(Resistor("R2", 3.0), p=3, n=0)
    return model


@pytest.mark.parametrize(
    "build, u",
    [
        pytest.param(build_inductor_in_series_with_current_source, {"I1": 1.0},
                     id="inductor_in_series_with_current_source"),
        pytest.param(build_capacitor_parallel_to_voltage_source, {"V1": 10.0},
                     id="capacitor_parallel_to_voltage_source"),
        pytest.param(build_diode_across_voltage_source, {"V1": 10.0},
                     id="diode_forward_shorted_by_voltage_source"),
        pytest.param(build_parallel_voltage_sources, {"V1": 10.0, "V2": 5.0}, id="parallel_voltage_sources"),
        pytest.param(build_series_current_sources, {"I1": 1.0, "I2": 2.0}, id="series_current_sources"),
        pytest.param(build_voltage_source_shorted_by_ammeter, {"V1": 10.0},
                     id="voltage_source_shorted_by_ammeter"),
        pytest.param(build_current_source_in_open_circuit, {"I1": 1.0}, id="current_source_in_open_circuit"),
        pytest.param(build_current_source_through_diode, {"I1": 1.0},
                     id="current_source_reverse_through_diode"),
        pytest.param(build_capacitor_voltage_source_loop, {"V1": 10.0}, id="capacitor_voltage_source_loop"),
        pytest.param(build_inductor_current_source_cutset, {"I1": 1.0}, id="inductor_current_source_cutset"),
    ],
)
def test_unfeasible_circuit_raises(build: Callable[[], ElectricalModel], u: Dict[str, float]):
    """A circuit without a state-space model must raise instead of returning a model."""
    with pytest.raises(UNFEASIBLE_ERRORS):
        state_space_at(build(), u=u)


def test_diode_across_voltage_source_reverse_biased():
    """The circuit of the forward-shorted diode is feasible for V1 < 0: the diode blocks.

    x = [v_C1], u = [V1], y = [VM1]: ``C1 dv_C1/dt = (V1 - v_C1)/R1``, ``VM1 = V1``.
    """
    R1, C1 = 2.0, 1e-3
    ode = state_space_at(build_diode_across_voltage_source(), u={"V1": -10.0})
    assert_state_space(ode, ss(["C1"], ["V1"], ["VM1"], [[-1 / (R1 * C1)]], [[1 / (R1 * C1)]], [[0.0]], [[1.0]]))


def test_current_source_forward_through_diode():
    """The circuit of the reverse-biased diode is feasible for I1 < 0: the diode conducts.

    x = [v_C1], u = [I1], y = [VM1]: the diode current is ``-I1``, so
    ``C1 dv_C1/dt = -I1`` and ``VM1 = v_C1``. At the initialization point
    (``I1 = 0``) the diode is a tie; blocking would leave the current source in
    an open circuit, so the tie takes the conducting mode (F7).
    """
    C1 = 1e-3
    ode = state_space_at(build_current_source_through_diode(), u={"I1": -1.0})
    assert_state_space(ode, ss(["C1"], ["I1"], ["VM1"], [[0.0]], [[-1 / C1]], [[1.0]], [[0.0]]))


# ---------------------------------------------------------------------------
# 5. Floating nodes: two unconnected circuits in the same model
# ---------------------------------------------------------------------------

FLOATING = {"V1": 10.0, "R1": 2.0, "C1": 1e-3, "V2": 5.0, "R2": 4.0, "L1": 0.5, "C2": 2e-3, "I2": 1.0}


def build_two_circuits(second_ground: bool) -> ElectricalModel:
    """Two circuits without a component between them; the second one floats unless ``second_ground``.

    ::

        circuit 1 (ground node 0, from new_model()):  V1: 1 -> 0, R1: 1 -> 2, C1: 2 -> 0, VM1: 2 -> 0
        circuit 2 (nodes 10-12): V2: 11 -> 10, R2: 11 -> 12, L1: 12 -> 10, C2: 12 -> 10,
                                 I2: 10 -> 12 (into node 12), VM2: 11 -> 12

    With ``second_ground`` node 10 is a second ground node. All ground nodes are
    one electrical node (0 V), so the two circuits are then connected at ground;
    a single connection point carries no current, so the model is the same.
    """
    par = FLOATING
    model = new_model("floating_" + ("two_grounds" if second_ground else "island"))
    if second_ground:
        model.add_node(10, is_ground=True)
    model.add_component(VoltageSource("V1", voltage=par["V1"]), p=1, n=0)
    model.add_component(Resistor("R1", par["R1"]), p=1, n=2)
    model.add_component(Capacitor("C1", par["C1"]), p=2, n=0)
    model.add_component(Voltmeter(name="VM1"), p=2, n=0)
    model.add_component(VoltageSource("V2", voltage=par["V2"]), p=11, n=10)
    model.add_component(Resistor("R2", par["R2"]), p=11, n=12)
    model.add_component(Inductor("L1", par["L1"]), p=12, n=10)
    model.add_component(Capacitor("C2", par["C2"]), p=12, n=10)
    model.add_component(CurrentSource("I2", current=par["I2"]), p=10, n=12)
    model.add_component(Voltmeter(name="VM2"), p=11, n=12)
    return model


def expected_two_circuits() -> StateSpaceModel:
    """Block-diagonal model of :func:`build_two_circuits`.

    x = [v_C1, i_L1, v_C2], u = [V1, V2, I2], y = [VM1, VM2]:

    * ``C1 dv_C1/dt = (V1 - v_C1)/R1``, ``VM1 = v_C1``
    * ``L1 di_L1/dt = v_C2``, ``C2 dv_C2/dt = (V2 - v_C2)/R2 + I2 - i_L1``,
      ``VM2 = V2 - v_C2`` (voltage differences inside the floating circuit do not
      depend on its potential).
    """
    par = FLOATING
    R1, C1, R2, L1, C2 = par["R1"], par["C1"], par["R2"], par["L1"], par["C2"]
    A = [[-1 / (R1 * C1), 0, 0],
         [0, 0, 1 / L1],
         [0, -1 / C2, -1 / (R2 * C2)]]
    B = [[1 / (R1 * C1), 0, 0],
         [0, 0, 0],
         [0, 1 / (R2 * C2), 1 / C2]]
    C_out = [[1, 0, 0],
             [0, 0, -1]]
    D_out = [[0, 0, 0],
             [0, 1, 0]]
    return ss(["C1", "L1", "C2"], ["V1", "V2", "I2"], ["VM1", "VM2"], A, B, C_out, D_out)


@pytest.mark.parametrize(
    "second_ground",
    [
        pytest.param(False, id="floating_second_circuit"),
        pytest.param(True, id="two_grounded_circuits"),
    ],
)
def test_two_unconnected_circuits(second_ground):
    """Two circuits without a component between them give a block-diagonal model.

    The second circuit either floats (an island with its own reference) or has its
    own ground node; ground nodes are one electrical node, which connects the
    circuits at a single point, so both cases give the same model. The grounded case
    checks that every ground node is excluded from the KCL rows.
    """
    ode = state_space_at(build_two_circuits(second_ground), x={"C1": 1.0, "L1": 0.5, "C2": -2.0})
    assert_state_space(ode, expected_two_circuits())


# ---------------------------------------------------------------------------
# 6. Switches
# ---------------------------------------------------------------------------

SWITCH_POSITIONS = [pytest.param(0, id="open"), pytest.param(1, id="closed")]

SINGLE_SWITCH = {"V1": 10.0, "R1": 2.0, "L1": 0.1, "C1": 1e-3, "R2": 5.0, "R3": 10.0}


def build_single_switch(frame: str = "1ph") -> ElectricalModel:
    """S1 connects the load R3 across C1.

    ::

        V1: 1 -> 0, R1: 1 -> 2, L1: 2 -> 3, C1: 3 -> 0, R2: 3 -> 0
        S1: 3 -> 4, AM1: 4 -> 5, R3: 5 -> 0, VM1: 3 -> 4 (across S1)
    """
    par = SINGLE_SWITCH
    model = new_model(f"single_switch_{frame}", frame)
    model.add_component(VoltageSource("V1", voltage=par["V1"]), p=1, n=0)
    model.add_component(Resistor("R1", par["R1"]), p=1, n=2)
    model.add_component(inductor("L1", par["L1"], frame), p=2, n=3)
    model.add_component(capacitor("C1", par["C1"], frame), p=3, n=0)
    model.add_component(Resistor("R2", par["R2"]), p=3, n=0)
    model.add_component(switch("S1"), p=3, n=4)
    model.add_component(Ammeter(name="AM1"), p=4, n=5)
    model.add_component(Resistor("R3", par["R3"]), p=5, n=0)
    model.add_component(Voltmeter(name="VM1"), p=3, n=4)
    return model


def expected_single_switch(closed: int, frame: str = "1ph") -> StateSpaceModel:
    """Model of :func:`build_single_switch`; x = [i_L1, v_C1], u = [V1], y = [VM1, AM1].

    With ``s = 1`` for the closed switch, ``0`` for the open one:

    * ``L1 di_L1/dt = V1 - R1 i_L1 - v_C1``
    * ``C1 dv_C1/dt = i_L1 - v_C1/R2 - s v_C1/R3``
    * ``VM1 = (1 - s) v_C1`` (open: R3 carries no current, so v_4 = 0),
      ``AM1 = s v_C1/R3``
    """
    par = SINGLE_SWITCH
    R1, L, C, R2, R3 = par["R1"], par["L1"], par["C1"], par["R2"], par["R3"]
    s = float(closed)
    A = [[-R1 / L, -1 / L],
         [1 / C, -(1 / R2 + s / R3) / C]]
    B = [[1 / L], [0.0]]
    C_out = [[0.0, 1 - s],
             [0.0, s / R3]]
    return expand(ss(["L1", "C1"], ["V1"], ["VM1", "AM1"], A, B, C_out, None), frame)


@pytest.mark.parametrize("closed", SWITCH_POSITIONS)
@pytest.mark.parametrize("frame", list(FRAMES))
def test_single_switch(frame, closed):
    """One switch, each position (single-phase, three-phase, dq)."""
    ode = state_space_at(build_single_switch(frame), x={"L1": 1.0, "C1": 2.0}, sw={"S1": closed})
    assert_state_space(ode, expected_single_switch(closed, frame))


@pytest.mark.parametrize("frame", list(FRAMES))
def test_single_switch_toggled(frame):
    """Toggling the switch on one ElectricalODE gives the model of each position (cached or not)."""
    ode = ElectricalODE(build_single_switch(frame))
    ode.initialize()
    for closed in (0, 1, 0, 1):
        update_at(ode, sw={"S1": closed})
        assert_state_space(ode, expected_single_switch(closed, frame), context=f"S1={closed}:")


PARALLEL_SWITCHES = {"V1": 10.0, "R1": 2.0, "L1": 0.1, "C1": 1e-3, "R2": 5.0}


def build_parallel_switches() -> ElectricalModel:
    """S1 and S2 in parallel connect the load R2 across C1.

    ::

        V1: 1 -> 0, R1: 1 -> 2, L1: 2 -> 3, C1: 3 -> 0
        S1: 3 -> 4, S2: 3 -> 4, AM1: 4 -> 5, R2: 5 -> 0, VM1: 3 -> 4 (across the switches)

    The ammeter measures the sum of the switch currents; with both switches
    closed the split between them is undetermined but not observed.
    """
    par = PARALLEL_SWITCHES
    model = new_model("parallel_switches")
    model.add_component(VoltageSource("V1", voltage=par["V1"]), p=1, n=0)
    model.add_component(Resistor("R1", par["R1"]), p=1, n=2)
    model.add_component(Inductor("L1", par["L1"]), p=2, n=3)
    model.add_component(Capacitor("C1", par["C1"]), p=3, n=0)
    model.add_component(switch("S1"), p=3, n=4)
    model.add_component(switch("S2"), p=3, n=4)
    model.add_component(Ammeter(name="AM1"), p=4, n=5)
    model.add_component(Resistor("R2", par["R2"]), p=5, n=0)
    model.add_component(Voltmeter(name="VM1"), p=3, n=4)
    return model


def expected_parallel_switches(s1: int, s2: int) -> StateSpaceModel:
    """Model of :func:`build_parallel_switches`; x = [i_L1, v_C1], u = [V1], y = [VM1, AM1].

    With ``s = 1`` if at least one switch is closed:
    ``L1 di_L1/dt = V1 - R1 i_L1 - v_C1``, ``C1 dv_C1/dt = i_L1 - s v_C1/R2``,
    ``VM1 = (1 - s) v_C1``, ``AM1 = s v_C1/R2``.
    """
    par = PARALLEL_SWITCHES
    R1, L, C, R2 = par["R1"], par["L1"], par["C1"], par["R2"]
    s = 1.0 if (s1 or s2) else 0.0
    A = [[-R1 / L, -1 / L],
         [1 / C, -s / (R2 * C)]]
    B = [[1 / L], [0.0]]
    C_out = [[0.0, 1 - s],
             [0.0, s / R2]]
    return ss(["L1", "C1"], ["V1"], ["VM1", "AM1"], A, B, C_out, None)


@pytest.mark.parametrize(
    "s1, s2",
    [
        pytest.param(0, 0, id="open-open"),
        pytest.param(0, 1, id="open-closed"),
        pytest.param(1, 0, id="closed-open"),
        pytest.param(1, 1, id="closed-closed"),
    ],
)
def test_parallel_switches(s1, s2):
    """Two parallel switches, all four combinations."""
    ode = state_space_at(build_parallel_switches(), x={"L1": 1.0, "C1": 2.0}, sw={"S1": s1, "S2": s2})
    assert_state_space(ode, expected_parallel_switches(s1, s2))


def build_switch_shorting_voltage_source() -> ElectricalModel:
    """S1 across V1: closing it short-circuits the source.

    V1: 1 -> 0, S1: 1 -> 0, R1: 1 -> 2, C1: 2 -> 0, VM1: 2 -> 0.
    """
    model = new_model("switch_shorts_v")
    model.add_component(VoltageSource("V1", voltage=10.0), p=1, n=0)
    model.add_component(switch("S1"), p=1, n=0)
    model.add_component(Resistor("R1", 2.0), p=1, n=2)
    model.add_component(Capacitor("C1", 1e-3), p=2, n=0)
    model.add_component(Voltmeter(name="VM1"), p=2, n=0)
    return model


def expected_switch_shorting_voltage_source_open() -> StateSpaceModel:
    """Open S1: ``C1 dv_C1/dt = (V1 - v_C1)/R1``, ``VM1 = v_C1``."""
    R1, C1 = 2.0, 1e-3
    return ss(["C1"], ["V1"], ["VM1"], [[-1 / (R1 * C1)]], [[1 / (R1 * C1)]], [[1.0]], [[0.0]])


def build_switch_connecting_capacitor_to_voltage_source() -> ElectricalModel:
    """Closing S1 puts C1 in parallel with V1.

    V1: 1 -> 0, R1: 1 -> 0, S1: 1 -> 3, C1: 3 -> 0, R2: 3 -> 0, VM1: 3 -> 0.
    """
    model = new_model("switch_c_parallel_v")
    model.add_component(VoltageSource("V1", voltage=10.0), p=1, n=0)
    model.add_component(Resistor("R1", 2.0), p=1, n=0)
    model.add_component(switch("S1"), p=1, n=3)
    model.add_component(Capacitor("C1", 1e-3), p=3, n=0)
    model.add_component(Resistor("R2", 5.0), p=3, n=0)
    model.add_component(Voltmeter(name="VM1"), p=3, n=0)
    return model


def expected_switch_connecting_capacitor_open() -> StateSpaceModel:
    """Open S1: C1 discharges through R2, ``C1 dv_C1/dt = -v_C1/R2``, ``VM1 = v_C1``."""
    C1, R2 = 1e-3, 5.0
    return ss(["C1"], ["V1"], ["VM1"], [[-1 / (R2 * C1)]], [[0.0]], [[1.0]], [[0.0]])


@pytest.mark.parametrize(
    "build, expected_open",
    [
        pytest.param(build_switch_shorting_voltage_source, expected_switch_shorting_voltage_source_open,
                     id="closing_shorts_voltage_source"),
        pytest.param(build_switch_connecting_capacitor_to_voltage_source,
                     expected_switch_connecting_capacitor_open,
                     id="closing_puts_capacitor_parallel_to_voltage_source"),
    ],
)
def test_switch_unfeasible_when_closed(build, expected_open):
    """The closed position has no model and must raise; the open one stays correct.

    The open position is checked before and after the attempt to use the
    closed one.
    """
    ode = state_space_at(build(), x={"C1": 1.0}, u={"V1": 10.0}, sw={"S1": 0})
    assert_state_space(ode, expected_open(), context="open before closing:")
    with pytest.raises(UNFEASIBLE_ERRORS):
        update_at(ode, x={"C1": 1.0}, u={"V1": 10.0}, sw={"S1": 1})
    update_at(ode, x={"C1": 1.0}, u={"V1": 10.0}, sw={"S1": 0})
    assert_state_space(ode, expected_open(), context="open after closing:")


FLOATING_SWITCHES = {"V1": 10.0, "R1": 2.0, "C1": 1e-3, "R2": 4.0, "L2": 0.5, "R3": 8.0, "C2": 2e-3}


def build_floating_node_switches() -> ElectricalModel:
    """S1 and S2 connect the branch R2 - (L2 || R3) - C2 - AM1 between node 2 and ground.

    ::

        V1: 1 -> 0, R1: 1 -> 2, C1: 2 -> 0
        S1: 2 -> 3, R2: 3 -> 4, L2: 4 -> 5, R3: 4 -> 5, C2: 5 -> 6, AM1: 6 -> 7, S2: 7 -> 0
        VM1: 3 -> 4 (across R2)

    With both switches open, nodes 3 to 7 float (an island holding the loop L2-R3).
    """
    par = FLOATING_SWITCHES
    model = new_model("floating_node_switches")
    model.add_component(VoltageSource("V1", voltage=par["V1"]), p=1, n=0)
    model.add_component(Resistor("R1", par["R1"]), p=1, n=2)
    model.add_component(Capacitor("C1", par["C1"]), p=2, n=0)
    model.add_component(switch("S1"), p=2, n=3)
    model.add_component(Resistor("R2", par["R2"]), p=3, n=4)
    model.add_component(Inductor("L2", par["L2"]), p=4, n=5)
    model.add_component(Resistor("R3", par["R3"]), p=4, n=5)
    model.add_component(Capacitor("C2", par["C2"]), p=5, n=6)
    model.add_component(Ammeter(name="AM1"), p=6, n=7)
    model.add_component(switch("S2"), p=7, n=0)
    model.add_component(Voltmeter(name="VM1"), p=3, n=4)
    return model


def expected_floating_node_switches(s1: int, s2: int) -> StateSpaceModel:
    """Model of :func:`build_floating_node_switches`; x = [v_C1, i_L2, v_C2], u = [V1], y = [VM1, AM1].

    Both switches closed, with ``S = R2 + R3``: the branch current is
    ``i_b = (v_C1 + R3 i_L2 - v_C2)/S`` (loop node 2 -> ground with
    ``v_L2 = R3 (i_b - i_L2)``), so

    * ``C1 dv_C1/dt = (V1 - v_C1)/R1 - i_b``
    * ``L2 di_L2/dt = R3 (i_b - i_L2) = R3 (v_C1 - v_C2 - R2 i_L2)/S``
    * ``C2 dv_C2/dt = i_b``, ``VM1 = R2 i_b``, ``AM1 = i_b``

    Otherwise the branch carries no current: ``C1 dv_C1/dt = (V1 - v_C1)/R1``,
    ``L2 di_L2/dt = -R3 i_L2`` (loop L2-R3), ``dv_C2/dt = 0``, ``VM1 = AM1 = 0``.
    """
    par = FLOATING_SWITCHES
    R1, C1, R2, L2, R3, C2 = par["R1"], par["C1"], par["R2"], par["L2"], par["R3"], par["C2"]
    B = [[1 / (R1 * C1)], [0.0], [0.0]]
    if s1 and s2:
        S = R2 + R3
        A = [[-(1 / R1 + 1 / S) / C1, -(R3 / S) / C1, (1 / S) / C1],
             [R3 / (S * L2), -R2 * R3 / (S * L2), -R3 / (S * L2)],
             [(1 / S) / C2, (R3 / S) / C2, -(1 / S) / C2]]
        C_out = [[R2 / S, R2 * R3 / S, -R2 / S],
                 [1 / S, R3 / S, -1 / S]]
    else:
        A = [[-1 / (R1 * C1), 0.0, 0.0],
             [0.0, -R3 / L2, 0.0],
             [0.0, 0.0, 0.0]]
        C_out = None
    return ss(["C1", "L2", "C2"], ["V1"], ["VM1", "AM1"], A, B, C_out, None)


@pytest.mark.parametrize(
    "s1, s2",
    [
        pytest.param(0, 0, id="open-open"),
        pytest.param(0, 1, id="open-closed"),
        pytest.param(1, 0, id="closed-open"),
        pytest.param(1, 1, id="closed-closed"),
    ],
)
def test_switches_leaving_floating_nodes_when_open(s1, s2):
    """Two switches that leave a floating island when both are open, all combinations."""
    ode = state_space_at(
        build_floating_node_switches(), x={"C1": 1.0, "L2": 0.5, "C2": -1.0}, sw={"S1": s1, "S2": s2}
    )
    assert_state_space(ode, expected_floating_node_switches(s1, s2))


def test_switches_leaving_floating_nodes_toggled():
    """All switch combinations in sequence on one ElectricalODE."""
    ode = ElectricalODE(build_floating_node_switches())
    ode.initialize()
    for s1, s2 in [(1, 1), (0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]:
        update_at(ode, x={"C1": 1.0, "L2": 0.5, "C2": -1.0}, sw={"S1": s1, "S2": s2})
        assert_state_space(ode, expected_floating_node_switches(s1, s2), context=f"S1={s1}, S2={s2}:")


INDUCTOR_SWITCH = {"V1": 10.0, "R1": 2.0, "C1": 1e-3, "L1": 0.1, "R2": 5.0}


def build_inductor_behind_switch() -> ElectricalModel:
    """S1 in series with the branch L1 - R2 - AM1; open, it leaves L1 in an open circuit.

    V1: 1 -> 0, R1: 1 -> 2, C1: 2 -> 0, S1: 2 -> 3, L1: 3 -> 4, R2: 4 -> 5, AM1: 5 -> 0.
    """
    par = INDUCTOR_SWITCH
    model = new_model("inductor_behind_switch")
    model.add_component(VoltageSource("V1", voltage=par["V1"]), p=1, n=0)
    model.add_component(Resistor("R1", par["R1"]), p=1, n=2)
    model.add_component(Capacitor("C1", par["C1"]), p=2, n=0)
    model.add_component(switch("S1"), p=2, n=3)
    model.add_component(Inductor("L1", par["L1"]), p=3, n=4)
    model.add_component(Resistor("R2", par["R2"]), p=4, n=5)
    model.add_component(Ammeter(name="AM1"), p=5, n=0)
    return model


def test_inductor_behind_switch_closed():
    """Closed switch in series with an inductor (an extra case found while writing these tests).

    x = [v_C1, i_L1], u = [V1], y = [AM1]: ``C1 dv_C1/dt = (V1 - v_C1)/R1 - i_L1``,
    ``L1 di_L1/dt = v_C1 - R2 i_L1``, ``AM1 = i_L1``. The open switch is covered by
    the two tests below.
    """
    par = INDUCTOR_SWITCH
    R1, C1, L1, R2 = par["R1"], par["C1"], par["L1"], par["R2"]
    ode = state_space_at(build_inductor_behind_switch(), x={"C1": 1.0, "L1": 0.5}, sw={"S1": 1})
    expected = ss(
        ["C1", "L1"], ["V1"], ["AM1"],
        [[-1 / (R1 * C1), -1 / C1], [1 / L1, -R2 / L1]], [[1 / (R1 * C1)], [0.0]], [[0.0, 1.0]], [[0.0]],
    )
    assert_state_space(ode, expected)


def test_inductor_behind_switch_opened_at_zero_current():
    """Opening the switch at i_L1 = 0 holds the inductor current at zero.

    x = [v_C1, i_L1], u = [V1]: ``C1 dv_C1/dt = (V1 - v_C1)/R1``, ``di_L1/dt = 0``,
    ``AM1 = 0``. The model is only defined for i_L1 = 0 (the open switch forces
    it), so it is evaluated at such states rather than compared entry by entry.
    """
    par = INDUCTOR_SWITCH
    R1, C1 = par["R1"], par["C1"]
    ode = ElectricalODE(build_inductor_behind_switch())
    ode.initialize()
    update_at(ode, x={"C1": 1.0, "L1": 0.0}, u={"V1": 10.0}, sw={"S1": 1})
    update_at(ode, x={"C1": 1.0, "L1": 0.0}, u={"V1": 10.0}, sw={"S1": 0})
    model = actual_model(ode, ss(["C1", "L1"], ["V1"], ["AM1"], None))
    for v_c, v_in in [(1.0, 10.0), (-3.0, 2.0)]:
        x = np.array([v_c, 0.0])
        u = np.array([v_in])
        np.testing.assert_allclose(
            model.A @ x + model.B @ u, [(v_in - v_c) / (R1 * C1), 0.0], rtol=RTOL, atol=ATOL
        )
        np.testing.assert_allclose(model.C @ x + model.D @ u, [0.0], rtol=RTOL, atol=ATOL)
    np.testing.assert_array_equal(model.A[1], [0.0, 0.0])


def test_inductor_behind_switch_opened_under_load_raises():
    """Opening the switch while the inductor carries current would make i_L1 jump to zero."""
    ode = ElectricalODE(build_inductor_behind_switch())
    ode.initialize()
    update_at(ode, x={"C1": 1.0, "L1": 0.5}, u={"V1": 10.0}, sw={"S1": 1})
    with pytest.raises(ValueError, match=r"State discontinuity .*Inductor 'L1' .*no current path.* 0.5 A"):
        update_at(ode, x={"C1": 1.0, "L1": 0.5}, u={"V1": 10.0}, sw={"S1": 0})


def build_switch_across_capacitor() -> ElectricalModel:
    """S1 across C1: closing it short-circuits the capacitor.

    V1: 1 -> 0, R1: 1 -> 2, C1: 2 -> 0, S1: 2 -> 0, AM1 is not needed.
    """
    model = new_model("switch_across_c")
    model.add_component(VoltageSource("V1", voltage=10.0), p=1, n=0)
    model.add_component(Resistor("R1", 2.0), p=1, n=2)
    model.add_component(Capacitor("C1", 1e-3), p=2, n=0)
    model.add_component(switch("S1"), p=2, n=0)
    return model


def test_switch_closing_across_discharged_capacitor_holds_it_at_zero():
    """Closing S1 across C1 at v_C1 = 0 holds the capacitor voltage at zero: ``dv_C1/dt = 0``."""
    ode = state_space_at(build_switch_across_capacitor(), x={"C1": 0.0}, u={"V1": 10.0}, sw={"S1": 1})
    model = actual_model(ode, ss(["C1"], ["V1"], [], None))
    np.testing.assert_array_equal(model.A, [[0.0]])
    np.testing.assert_array_equal(model.B, [[0.0]])


def test_switch_closing_across_charged_capacitor_raises():
    """Closing S1 across a charged C1 would make v_C1 jump to zero."""
    ode = state_space_at(build_switch_across_capacitor(), x={"C1": 2.0}, u={"V1": 10.0}, sw={"S1": 0})
    with pytest.raises(ValueError, match=r"State discontinuity .*Capacitor 'C1' .*short-circuited.* 2 V"):
        update_at(ode, x={"C1": 2.0}, u={"V1": 10.0}, sw={"S1": 1})


# ---------------------------------------------------------------------------
# 7. Diodes
# ---------------------------------------------------------------------------
# Operating points are tuples (id, x, u, mode); the mode is the conduction mode
# the operating point implies and selects the expected model.


def _operating_points(points: Sequence[tuple]) -> List[Any]:
    """``pytest.param(x, u, mode)`` per operating point, with the point id as test id."""
    return [pytest.param(x, u, mode, id=point_id) for point_id, x, u, mode in points]


SINGLE_DIODE = {"V1": 10.0, "R1": 2.0, "C1": 1e-3, "R2": 5.0, "L1": 0.1, "R3": 1.0}


def build_single_diode() -> ElectricalModel:
    """Half-wave rectifier with an RC load and an RL branch.

    ::

        V1: 1 -> 0, D1: 1 -> 2, AM1: 2 -> 3, R1: 3 -> 4, C1: 4 -> 0, R2: 4 -> 0
        L1: 4 -> 5, R3: 5 -> 0, VM1: 1 -> 2 (across D1)

    D1 conducts iff ``V1 > v_C1``.
    """
    par = SINGLE_DIODE
    model = new_model("single_diode")
    model.add_component(VoltageSource("V1", voltage=par["V1"]), p=1, n=0)
    model.add_component(Diode("D1"), p=1, n=2)
    model.add_component(Ammeter(name="AM1"), p=2, n=3)
    model.add_component(Resistor("R1", par["R1"]), p=3, n=4)
    model.add_component(Capacitor("C1", par["C1"]), p=4, n=0)
    model.add_component(Resistor("R2", par["R2"]), p=4, n=0)
    model.add_component(Inductor("L1", par["L1"]), p=4, n=5)
    model.add_component(Resistor("R3", par["R3"]), p=5, n=0)
    model.add_component(Voltmeter(name="VM1"), p=1, n=2)
    return model


def expected_single_diode(conducting: bool) -> StateSpaceModel:
    """Model of :func:`build_single_diode`; x = [v_C1, i_L1], u = [V1], y = [VM1, AM1].

    With ``d = 1`` for the conducting diode, ``0`` for the blocking one:

    * ``C1 dv_C1/dt = d (V1 - v_C1)/R1 - v_C1/R2 - i_L1``, ``L1 di_L1/dt = v_C1 - R3 i_L1``
    * ``VM1 = (1 - d)(V1 - v_C1)`` (blocking: R1 carries no current),
      ``AM1 = d (V1 - v_C1)/R1``
    """
    par = SINGLE_DIODE
    R1, C1, R2, L1, R3 = par["R1"], par["C1"], par["R2"], par["L1"], par["R3"]
    d = 1.0 if conducting else 0.0
    A = [[-(d / R1 + 1 / R2) / C1, -1 / C1],
         [1 / L1, -R3 / L1]]
    B = [[d / (R1 * C1)], [0.0]]
    C_out = [[-(1 - d), 0.0],
             [-d / R1, 0.0]]
    D_out = [[1 - d], [d / R1]]
    return ss(["C1", "L1"], ["V1"], ["VM1", "AM1"], A, B, C_out, D_out)


SINGLE_DIODE_POINTS = [
    ("forward", {}, {"V1": 10.0}, True),
    ("reverse", {}, {"V1": -10.0}, False),
    ("forward_charged", {"C1": 2.0, "L1": 1.0}, {"V1": 10.0}, True),
    ("reverse_charged", {"C1": 10.0}, {"V1": 0.0}, False),
    ("reverse_charged_inductor_current", {"C1": 5.0, "L1": -2.0}, {"V1": 3.0}, False),
]


@pytest.mark.parametrize("x, u, conducting", _operating_points(SINGLE_DIODE_POINTS))
def test_single_diode(x, u, conducting):
    """Single diode, conducting and blocking operating points."""
    ode = state_space_at(build_single_diode(), x=x, u=u)
    assert_state_space(ode, expected_single_diode(conducting))


RECTIFIER = {"V1": 10.0, "R1": 2.0, "C1": 1e-3, "R2": 5.0}


def expected_rectifier(conducting: bool) -> StateSpaceModel:
    """Rectifier whose diodes act as one diode, RC load: x = [v_C1], u = [V1], y = [VM1, AM1].

    ``VM1`` measures across the diodes, ``AM1`` their total current. With
    ``d = 1`` for conducting, ``0`` for blocking diodes:
    ``C1 dv_C1/dt = d (V1 - v_C1)/R1 - v_C1/R2``, ``VM1 = (1 - d)(V1 - v_C1)``,
    ``AM1 = d (V1 - v_C1)/R1``.
    """
    par = RECTIFIER
    R1, C1, R2 = par["R1"], par["C1"], par["R2"]
    d = 1.0 if conducting else 0.0
    return ss(
        ["C1"], ["V1"], ["VM1", "AM1"],
        [[-(d / R1 + 1 / R2) / C1]], [[d / (R1 * C1)]], [[-(1 - d)], [-d / R1]], [[1 - d], [d / R1]],
    )


def _add_rectifier_load(model: ElectricalModel, node: int) -> None:
    """Add AM1: node -> 90, R1: 90 -> 91, C1: 91 -> 0 and R2: 91 -> 0 of :func:`expected_rectifier`."""
    par = RECTIFIER
    model.add_component(Ammeter(name="AM1"), p=node, n=90)
    model.add_component(Resistor("R1", par["R1"]), p=90, n=91)
    model.add_component(Capacitor("C1", par["C1"]), p=91, n=0)
    model.add_component(Resistor("R2", par["R2"]), p=91, n=0)


def build_series_diodes() -> ElectricalModel:
    """Three diodes in series: V1: 1 -> 0, D1: 1 -> 2, D2: 2 -> 3, D3: 3 -> 4, VM1: 1 -> 4, load at 4.

    Blocking, the nodes between the diodes float; VM1 measures across all three.
    """
    model = new_model("series_diodes")
    model.add_component(VoltageSource("V1", voltage=RECTIFIER["V1"]), p=1, n=0)
    model.add_component(Diode("D1"), p=1, n=2)
    model.add_component(Diode("D2"), p=2, n=3)
    model.add_component(Diode("D3"), p=3, n=4)
    model.add_component(Voltmeter(name="VM1"), p=1, n=4)
    _add_rectifier_load(model, 4)
    return model


def build_parallel_diodes() -> ElectricalModel:
    """Three diodes directly in parallel: V1: 1 -> 0, D1, D2, D3: 1 -> 2, VM1: 1 -> 2, load at 2.

    Conducting, the split of the current between the diodes is undetermined but
    not observed (AM1 measures the total current).
    """
    model = new_model("parallel_diodes")
    model.add_component(VoltageSource("V1", voltage=RECTIFIER["V1"]), p=1, n=0)
    model.add_component(Diode("D1"), p=1, n=2)
    model.add_component(Diode("D2"), p=1, n=2)
    model.add_component(Diode("D3"), p=1, n=2)
    model.add_component(Voltmeter(name="VM1"), p=1, n=2)
    _add_rectifier_load(model, 2)
    return model


RECTIFIER_POINTS = [
    ("forward", {}, {"V1": 10.0}, True),
    ("reverse", {}, {"V1": -10.0}, False),
    ("forward_charged", {"C1": 3.0}, {"V1": 10.0}, True),
    ("reverse_charged", {"C1": 10.0}, {"V1": 0.0}, False),
]


@pytest.mark.parametrize("x, u, conducting", _operating_points(RECTIFIER_POINTS))
def test_series_diodes(x, u, conducting):
    """Three diodes in series: all conduct or all block."""
    ode = state_space_at(build_series_diodes(), x=x, u=u)
    assert_state_space(ode, expected_rectifier(conducting))


@pytest.mark.parametrize("x, u, conducting", _operating_points(RECTIFIER_POINTS))
def test_parallel_diodes(x, u, conducting):
    """Three diodes directly in parallel act as one diode."""
    ode = state_space_at(build_parallel_diodes(), x=x, u=u)
    assert_state_space(ode, expected_rectifier(conducting))


PARALLEL_BRANCHES = {"V1": 10.0, "R1": 2.0, "R2": 4.0, "C1": 1e-3, "R3": 5.0}


def build_parallel_diode_branches() -> ElectricalModel:
    """Two parallel diode branches, each with its own series resistor.

    ::

        V1: 1 -> 0
        D1: 1 -> 2, AM1: 2 -> 3, R1: 3 -> 6
        D2: 1 -> 4, AM2: 4 -> 5, R2: 5 -> 6
        C1: 6 -> 0, R3: 6 -> 0
    """
    par = PARALLEL_BRANCHES
    model = new_model("parallel_diode_branches")
    model.add_component(VoltageSource("V1", voltage=par["V1"]), p=1, n=0)
    model.add_component(Diode("D1"), p=1, n=2)
    model.add_component(Ammeter(name="AM1"), p=2, n=3)
    model.add_component(Resistor("R1", par["R1"]), p=3, n=6)
    model.add_component(Diode("D2"), p=1, n=4)
    model.add_component(Ammeter(name="AM2"), p=4, n=5)
    model.add_component(Resistor("R2", par["R2"]), p=5, n=6)
    model.add_component(Capacitor("C1", par["C1"]), p=6, n=0)
    model.add_component(Resistor("R3", par["R3"]), p=6, n=0)
    return model


def expected_parallel_diode_branches(conducting: bool) -> StateSpaceModel:
    """Model of :func:`build_parallel_diode_branches`; x = [v_C1], u = [V1], y = [AM1, AM2].

    Both diodes conduct iff ``V1 > v_C1`` (``d = 1``), else both block (``d = 0``):
    ``C1 dv_C1/dt = d (V1 - v_C1)(1/R1 + 1/R2) - v_C1/R3``,
    ``AM1 = d (V1 - v_C1)/R1``, ``AM2 = d (V1 - v_C1)/R2``.
    """
    par = PARALLEL_BRANCHES
    R1, R2, C1, R3 = par["R1"], par["R2"], par["C1"], par["R3"]
    d = 1.0 if conducting else 0.0
    g = d * (1 / R1 + 1 / R2)
    return ss(
        ["C1"], ["V1"], ["AM1", "AM2"],
        [[-(g + 1 / R3) / C1]], [[g / C1]], [[-d / R1], [-d / R2]], [[d / R1], [d / R2]],
    )


@pytest.mark.parametrize("x, u, conducting", _operating_points(RECTIFIER_POINTS))
def test_parallel_diode_branches(x, u, conducting):
    """Two parallel diode branches with series resistors: both conduct or both block."""
    ode = state_space_at(build_parallel_diode_branches(), x=x, u=u)
    assert_state_space(ode, expected_parallel_diode_branches(conducting))


ANTIPARALLEL = {"V1": 10.0, "R1": 2.0, "C1": 1e-3, "R2": 5.0}


def build_antiparallel_diodes() -> ElectricalModel:
    """Antiparallel diodes between node 1 and node 3, each with an ammeter.

    ::

        V1: 1 -> 0
        D1: 1 -> 2, AM1: 2 -> 3      (conducts from node 1 to node 3)
        D2: 3 -> 4, AM2: 4 -> 1      (conducts from node 3 to node 1)
        R1: 3 -> 5, C1: 5 -> 0, R2: 5 -> 0, VM1: 1 -> 3 (across the pair)

    The ideal ammeters have no voltage, so nodes 2 and 3 resp. 4 and 1 are one
    electrical node each: D1 and D2 connect the same node pair with opposite
    polarity. The ammeters only measure each diode's current; the diode LCP
    (``M``, ``q``) is the same as with D1: 1 -> 3 and D2: 3 -> 1 directly.
    D1 conducts iff ``V1 > v_C1``, D2 iff ``V1 < v_C1``.
    """
    par = ANTIPARALLEL
    model = new_model("antiparallel_diodes")
    model.add_component(VoltageSource("V1", voltage=par["V1"]), p=1, n=0)
    model.add_component(Diode("D1"), p=1, n=2)
    model.add_component(Ammeter(name="AM1"), p=2, n=3)
    model.add_component(Diode("D2"), p=3, n=4)
    model.add_component(Ammeter(name="AM2"), p=4, n=1)
    model.add_component(Resistor("R1", par["R1"]), p=3, n=5)
    model.add_component(Capacitor("C1", par["C1"]), p=5, n=0)
    model.add_component(Resistor("R2", par["R2"]), p=5, n=0)
    model.add_component(Voltmeter(name="VM1"), p=1, n=3)
    return model


def expected_antiparallel_diodes(conducting: str) -> StateSpaceModel:
    """Model of :func:`build_antiparallel_diodes`; x = [v_C1], u = [V1], y = [VM1, AM1, AM2].

    Either diode short-circuits nodes 1 and 3: ``C1 dv_C1/dt = (V1 - v_C1)/R1 - v_C1/R2``
    and ``VM1 = 0``. ``conducting == "D1"``: ``AM1 = (V1 - v_C1)/R1``, ``AM2 = 0``;
    ``conducting == "D2"``: ``AM1 = 0``, ``AM2 = (v_C1 - V1)/R1``.
    """
    par = ANTIPARALLEL
    R1, C1, R2 = par["R1"], par["C1"], par["R2"]
    sign_d1 = 1.0 if conducting == "D1" else 0.0
    sign_d2 = 1.0 if conducting == "D2" else 0.0
    C_out = [[0.0], [-sign_d1 / R1], [sign_d2 / R1]]
    D_out = [[0.0], [sign_d1 / R1], [-sign_d2 / R1]]
    return ss(
        ["C1"], ["V1"], ["VM1", "AM1", "AM2"],
        [[-(1 / R1 + 1 / R2) / C1]], [[1 / (R1 * C1)]], C_out, D_out,
    )


ANTIPARALLEL_POINTS = [
    ("D1_forward_source", {}, {"V1": 10.0}, "D1"),
    ("D2_reverse_source", {}, {"V1": -10.0}, "D2"),
    ("D2_charged_capacitor", {"C1": 10.0}, {"V1": 0.0}, "D2"),
    ("D1_negatively_charged_capacitor", {"C1": -10.0}, {"V1": 0.0}, "D1"),
]


@pytest.mark.parametrize("x, u, conducting", _operating_points(ANTIPARALLEL_POINTS))
def test_antiparallel_diodes(x, u, conducting):
    """Antiparallel diodes: exactly one conducts, depending on the current direction."""
    ode = state_space_at(build_antiparallel_diodes(), x=x, u=u)
    assert_state_space(ode, expected_antiparallel_diodes(conducting))


@pytest.mark.parametrize(
    "build, expected, points",
    [
        pytest.param(build_single_diode, expected_single_diode, SINGLE_DIODE_POINTS, id="single_diode"),
        pytest.param(build_series_diodes, expected_rectifier, RECTIFIER_POINTS, id="series_diodes"),
        pytest.param(build_parallel_diodes, expected_rectifier, RECTIFIER_POINTS, id="parallel_diodes"),
        pytest.param(build_parallel_diode_branches, expected_parallel_diode_branches, RECTIFIER_POINTS,
                     id="parallel_diode_branches"),
        pytest.param(build_antiparallel_diodes, expected_antiparallel_diodes, ANTIPARALLEL_POINTS,
                     id="antiparallel_diodes"),
    ],
)
def test_diode_operating_point_sequence(build, expected, points):
    """All operating points of a diode circuit in sequence on one ElectricalODE (forth and back).

    The model at an operating point must not depend on the operating points
    visited before.
    """
    ode = ElectricalODE(build())
    ode.initialize()
    for point_id, x, u, mode in list(points) + list(reversed(points)):
        update_at(ode, x=x, u=u)
        assert_state_space(ode, expected(mode), context=f"{point_id}:")


# ---------------------------------------------------------------------------
# 8. Three-phase circuit with all kinds of components (and its single-phase twin)
# ---------------------------------------------------------------------------

ALL_COMPONENTS = {"V1": 10.0, "R1": 2.0, "C1": 1e-3, "R2": 5.0, "I1": 1.0, "L1": 0.1, "R3": 1.0, "R4": 10.0}


def build_all_components(frame: str) -> ElectricalModel:
    """Circuit with R, L, C, voltage and current source, switch, diode, voltmeter, ammeter.

    ::

        V1: 1 -> 0, D1: 1 -> 2, AM1: 2 -> 3, R1: 3 -> 4, VM1: 1 -> 2 (across D1)
        C1: 4 -> 0, R2: 4 -> 0, I1: 0 -> 4 (into node 4)
        S1: 4 -> 5, R4: 5 -> 0, L1: 5 -> 6, R3: 6 -> 0

    D1 conducts iff ``V1 > v_C1``. Natural frame only: a diode in the dq frame
    has no physical meaning.
    """
    par = ALL_COMPONENTS
    model = new_model(f"all_components_{frame}", frame)
    model.add_component(VoltageSource("V1", voltage=par["V1"]), p=1, n=0)
    model.add_component(Diode("D1"), p=1, n=2)
    model.add_component(Ammeter(name="AM1"), p=2, n=3)
    model.add_component(Resistor("R1", par["R1"]), p=3, n=4)
    model.add_component(Voltmeter(name="VM1"), p=1, n=2)
    model.add_component(Capacitor("C1", par["C1"]), p=4, n=0)
    model.add_component(Resistor("R2", par["R2"]), p=4, n=0)
    model.add_component(CurrentSource("I1", current=par["I1"]), p=0, n=4)
    model.add_component(switch("S1"), p=4, n=5)
    model.add_component(Resistor("R4", par["R4"]), p=5, n=0)
    model.add_component(Inductor("L1", par["L1"]), p=5, n=6)
    model.add_component(Resistor("R3", par["R3"]), p=6, n=0)
    return model


def expected_all_components(closed: int, conducting: bool, frame: str) -> StateSpaceModel:
    """Model of :func:`build_all_components`; x = [v_C1, i_L1], u = [V1, I1], y = [VM1, AM1].

    With ``s = 1`` for the closed switch and ``d = 1`` for the conducting diode
    (else 0):

    * ``C1 dv_C1/dt = d (V1 - v_C1)/R1 + I1 - v_C1/R2 - s (i_L1 + v_C1/R4)``
      (closed: node 5 is node 4, so R4 and the branch L1-R3 hang at node 4)
    * ``L1 di_L1/dt = s (v_C1 - R3 i_L1) - (1 - s)(R3 + R4) i_L1``
      (open: L1 circulates through R3 and R4)
    * ``VM1 = (1 - d)(V1 - v_C1)``, ``AM1 = d (V1 - v_C1)/R1``
    """
    par = ALL_COMPONENTS
    R1, C1, R2, L1, R3, R4 = par["R1"], par["C1"], par["R2"], par["L1"], par["R3"], par["R4"]
    s = float(closed)
    d = 1.0 if conducting else 0.0
    A = [[-(d / R1 + 1 / R2 + s / R4) / C1, -s / C1],
         [s / L1, -(R3 + (1 - s) * R4) / L1]]
    B = [[d / (R1 * C1), 1 / C1],
         [0.0, 0.0]]
    C_out = [[-(1 - d), 0.0],
             [-d / R1, 0.0]]
    D_out = [[1 - d, 0.0],
             [d / R1, 0.0]]
    return expand(ss(["C1", "L1"], ["V1", "I1"], ["VM1", "AM1"], A, B, C_out, D_out), frame)


# Per-phase values; all phases have the same diode mode at each point (V1 > v_C1
# in every phase, resp. V1 < v_C1). Single-phase uses the first phase. Phases in
# different modes: test_all_components_phases_in_different_modes.
ALL_COMPONENTS_POINTS = {
    "forward": ({"C1": [0.0, 1.0, 2.0], "L1": [0.5, -0.5, 1.0]},
                {"V1": [10.0, 8.0, 12.0], "I1": [1.0, 2.0, 3.0]}, True),
    "reverse": ({"C1": [0.0, 1.0, 2.0], "L1": [0.5, -0.5, 1.0]},
                {"V1": [-10.0, -8.0, -12.0], "I1": [1.0, 2.0, 3.0]}, False),
}


def _first_phase(values: Mapping[str, Sequence[float]], frame: str) -> Dict[str, Any]:
    """The per-phase ``values`` for ``frame``: unchanged for three phases, phase a for one."""
    if FRAMES[frame][0] == 1:
        return {name: value[0] for name, value in values.items()}
    return dict(values)


@pytest.mark.parametrize(
    "frame, point",
    [
        pytest.param("1ph", "forward", id="1ph-diode_forward"),
        pytest.param("1ph", "reverse", id="1ph-diode_reverse"),
        pytest.param("3ph", "forward", id="3ph-diode_forward"),
        pytest.param("3ph", "reverse", id="3ph-diode_reverse"),
    ],
)
@pytest.mark.parametrize("closed", SWITCH_POSITIONS)
def test_all_components(frame, point, closed):
    """Three-phase (and single-phase) circuit with all kinds of components except DQ ones."""
    x, u, conducting = ALL_COMPONENTS_POINTS[point]
    ode = state_space_at(
        build_all_components(frame), x=_first_phase(x, frame), u=_first_phase(u, frame), sw={"S1": closed}
    )
    assert_state_space(ode, expected_all_components(closed, conducting, frame))


def _per_phase(models: Sequence[StateSpaceModel]) -> StateSpaceModel:
    """Natural-frame model whose phase ``p`` is the single-phase model ``models[p]``.

    The phases of a natural-frame circuit are decoupled, so phase ``p`` of every
    matrix (component-major, phase-minor) is the matching entry of ``models[p]``.
    """
    n_phases = len(models)
    selectors = [np.diag(np.eye(n_phases)[phase]) for phase in range(n_phases)]

    def combine(name: str) -> np.ndarray:
        return sum(np.kron(getattr(model, name), selector) for model, selector in zip(models, selectors))

    first = models[0]
    return StateSpaceModel(
        first.states, first.inputs, first.outputs, combine("A"), combine("B"), combine("C"), combine("D"), n_phases
    )


@pytest.mark.parametrize("closed", SWITCH_POSITIONS)
def test_all_components_phases_in_different_modes(closed):
    """Three-phase circuit whose diode conducts in phases a and c and blocks in phase b.

    Every phase of a diode has its own conduction mode (the control value is a
    vector): phase b has ``V1 < v_C1``. Each phase follows the single-phase model
    of its mode.
    """
    x = {"C1": [0.0, 1.0, 2.0], "L1": [0.5, -0.5, 1.0]}
    u = {"V1": [10.0, -8.0, 12.0], "I1": [1.0, 2.0, 3.0]}
    model = build_all_components("3ph")
    ode = state_space_at(model, x=x, u=u, sw={"S1": closed})

    assert model.components.diodes[0].get_control_value().tolist() == [True, False, True]
    assert ode.event_names == ["D1[a]", "D1[b]", "D1[c]"]
    conducting = expected_all_components(closed, True, "1ph")
    blocking = expected_all_components(closed, False, "1ph")
    assert_state_space(ode, _per_phase([conducting, blocking, conducting]))
