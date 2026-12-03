# Power Electronics, Control and Networks

**pecanet** is a lightweight and extensible power-system simulation tool written in Python.

A simulation is described as a **System** made of two coupled layers:

- an **electrical layer** (`ElectricalModel`): the circuit as a graph of components between junction nodes, from which a (mode-dependent) ODE/state-space model is derived numerically (see [Circuit equations](#circuit-equations)), and
- a **control layer** (`ControlModel`): a block diagram of control blocks (gains, integrators, state-space blocks, sources, …) connected by signals.

The two layers are joined through named **control ports**: electrical sources and switches receive their commands from `OutPort` blocks, and meters feed their measurements back into `InPort` blocks. The `Engine` compiles both layers into one ODE system (`SystemODE`) and integrates it with SciPy solvers (RK45, BDF, …), re-deriving the circuit equations whenever a switch or diode changes state.

Supported features include single- and multi-phase circuits (including the synchronous d-q reference frame), ideal switches and diodes, meters, hierarchical control blocks, and small-signal (linearized) analysis.

## Installation

PECANET needs Python 3.10 or newer.

### From PyPI

```bash
python -m pip install pecanet
# optional: pypowsybl load-flow backend (large binary wheel)
python -m pip install "pecanet[powsybl]"
```

### From source

```bash
python3 -m venv .venv
source .venv/bin/activate

python -m pip install -e .          # editable install
# or, with test dependencies:
python -m pip install -e ".[test]"
# optional: pypowsybl load-flow backend (large binary wheel, Python >= 3.10)
python -m pip install -e ".[powsybl]"
```

### Run tests

```bash
pytest
```

## Package layout

| Subpackage | Contents |
|---|---|
| `pecanet.electrical` | `ElectricalModel`, components and junctions, `ElectricalODE` |
| `pecanet.control` | `ControlModel`, blocks, `ControlSignal`, `ControlODE` |
| `pecanet.network` | `NetworkModel` (buses, lines, generators, loads), optional pypowsybl adapter |
| `pecanet.system` | `System` (coupled control and electrical models), `SystemODE`, `SmallSignalModel` |
| `pecanet.engine` | `Engine`, `EngineSettings` |
| `pecanet.io` | `ParserJson` (circuit files) |
| `pecanet.base` | base classes shared by all domains: `Model`, `ODE`, `VarList`, `SimInfo`, `OperatingPoint` |

Import from the subpackages (`from pecanet.electrical import Resistor`) or use the package namespace (`import pecanet as pcn`; `pcn.electrical.Resistor`). The main classes are also available at the top level: `pcn.ElectricalModel`, `pcn.ControlModel`, `pcn.NetworkModel`, `pcn.System`, `pcn.Engine`, `pcn.EngineSettings`, `pcn.OperatingPoint`, `pcn.SmallSignalModel`, `pcn.ParserJson`.

## Quick start

An RC low-pass filter, driven by a 5 V source and measured with an ideal voltmeter:

```python
from pecanet.electrical import VoltageSource, Resistor, Capacitor, Voltmeter
from pecanet.control import Constant, OutPort
from pecanet.engine import Engine
from pecanet.system import System

sys = System("rc_lowpass")

# --- Electrical layer: vin -- R1 -- vout -- C1 -- gnd ---
sys.add_node(0, is_ground=True)   # ground reference (required)
sys.add_node(1)                   # vin
sys.add_node(2)                   # vout

V1 = VoltageSource("V1", control_port_name="V1_port")  # driven by the control layer
R1 = Resistor("R1", 1_000.0)
C1 = Capacitor("C1", 1e-3)
VM1 = Voltmeter(name="VM1")

sys.add_component(V1, [1, 0])                        # list style: [p, n]
sys.add_component(R1, p=1, n=2)                      # keyword style
sys.add_component(C1, terminals={"p": 2, "n": 0})    # dict style
sys.add_component(VM1, [2, 0])                       # voltmeter across the capacitor

# --- Control layer: a constant 5 V command into the source's port ---
v_ref = Constant(name="v_ref", value=5.0)
V1_port = OutPort(name="V1_port")
sys.connect(v_ref.out[0], V1_port.inp[0])

# --- Simulate ---
engine = Engine(sys)
engine.initialize()
engine.settings.max_step_size = 1e-3

result = engine.run_simulation(t_span=(0.0, 0.25))

print(result["data"].tail())      # labelled pandas DataFrame: t + all outputs
t = result["t"]                   # time vector
v_c = result["y"][0]              # capacitor voltage (first state)
```

## Building a System

### 1. Create a `System`

```python
from pecanet.system import System

sys = System("my_system")
```

`System(name, control_model=None, electrical_model=None, subsystems=None)` creates empty `ElectricalModel`/`ControlModel` instances when none are given; they are accessible as `sys.electrical_model` and `sys.control_model`. You can also build the two models separately and pass them to the `Engine` directly (see [Running a simulation](#3-running-a-simulation-with-the-engine)).

### 2. Electrical layer

**Nodes** (junctions) are added first; exactly one ground reference is required:

```python
sys.add_node(0, is_ground=True)
sys.add_node(1)
```

**Components** are added as edges between two nodes. Three equivalent terminal styles are supported, where `p` is the positive and `n` the negative terminal:

```python
sys.add_component(comp, [1, 0])                     # list [p, n]
sys.add_component(comp, p=1, n=0)                   # keywords
sys.add_component(comp, terminals={"p": 1, "n": 0}) # dict
```

Nodes referenced by a component are created automatically if missing. Component names must be unique within a model.

**Multi-phase circuits** are configured on the `ElectricalModel`:

```python
from pecanet.electrical import ElectricalModel

em = ElectricalModel(
    "elec",
    n_phases=2,               # number of phases (default 1)
    ref_frame="synchronous",  # "natural" (default) or "synchronous" (d-q)
    w_n=2 * 3.14159 * 50,     # nominal angular frequency (required for d-q components)
)
```

Default phase names are `d, q` (synchronous, 2 phases), `a, b` / `a, b, c` (natural), and can be overridden with `phase_names=[...]`. All per-component variables (currents, voltages, states) become per-phase vectors.

### 3. Control layer

Control blocks are connected outport → inport. Ports are addressed by index or by name via each block's `inp` / `out` accessors (long-form aliases: `inports` / `outports`):

```python
gain.inp[0]        # by index
gain.out["y"]      # by name
```

Two wiring styles are supported:

```python
# a) explicit connect() calls (works on System and ControlModel)
sys.connect(const.out[0], integ.inp[0])
sys.connect(integ.out[0], sin1.inp[0])

# b) ">>" operator inside a `with model:` context
with sys.control_model:
    const.out[0] >> integ.inp[0]
    integ.out[0] >> sin1.inp[0]
```

Inside a `with model:` context, newly created blocks are added to the model automatically (`auto_add_blocks=True`). Outside of it, blocks are added implicitly by `connect()`, or explicitly with `model.add(block1, block2, ...)` / `model.add_block(block)`.

Signal shapes normally propagate automatically from sources and the electrical interface. For unconnected boundary ports they can be set manually with `model.set_inport_shape(name, shape)` / `model.set_outport_shape(name, shape)`.

### 4. Coupling the two layers

The coupling is by **name**: an electrical component with `control_port_name="X"` is bound to the control-port block named `X` in the control model.

| Direction | Electrical side | Control side |
|---|---|---|
| Command → circuit | `VoltageSource` / `CurrentSource` / `PowerSwitch` with `control_port_name` | `OutPort` (1 inport, 0 outports) |
| Measurement → control | `Voltmeter` / `Ammeter` with `control_port_name` | `InPort` (0 inports, 1 outport) |

```python
V = VoltageSource("V", control_port_name="V_port")   # electrical source ...
V_port = OutPort(name="V_port")                      # ... driven by this port

I_meter = Ammeter(name="I", control_port_name="I_port")  # measurement ...
I_port = InPort(name="I_port")                            # ... available at this port
```

`System.initialize()` validates that every referenced control port exists and has the right direction, and sizes the ports to the number of electrical phases.

A `PowerSwitch` with a `control_port_name` is **gate-driven**: its `OutPort` carries one gate signal per phase, and a phase is closed while its gate signal is above 0.5 (`GATE_THRESHOLD` in `components`), open otherwise. A `FixedPWM` or `Step` (0/1) drives it directly; in a multi-phase model, `Mux` the per-phase gates:

```python
from pecanet.electrical import PowerSwitch
from pecanet.control import FixedPWM, OutPort

S1 = PowerSwitch("S1", control_port_name="S1_gate")   # no switch_time: the gate decides
sys.add_component(S1, p=1, n=2)
sys.connect(FixedPWM("pwm", duty_cycle=0.3, frequency=1e3).out[0], OutPort("S1_gate").inp[0])
```

The gate is read wherever the engine updates the circuit: at every step end and at every breakpoint. A gate that jumps at the sampling times of its source (the edges of a `FixedPWM` or `Step`) therefore switches exactly there; a gate that crosses 0.5 at any other time (e.g. a continuous signal) switches at the end of the step that crossed it, up to `max_step_size` late (gate crossings are not located as events).

Meters without a `control_port_name` are still recorded as simulation outputs; sources without a control port need a fixed value (e.g. `VoltageSource("V1", 5.0)`), which the JSON parser wires up via a `Constant` block automatically — when building programmatically, prefer the `Constant` → `OutPort` pattern shown in the quick start.

### 5. Running a simulation with the Engine

```python
from pecanet.engine import Engine

engine = Engine(sys)          # from a System
# or: engine = Engine(electrical_model, control_model)   # from separate models

engine.initialize()
result = engine.run_simulation(t_span=(0.0, 0.25))
```

Solver configuration lives on `engine.settings` (an `EngineSettings` Pydantic model):

| Setting | Default | Description |
|---|---|---|
| `solver` | `"RK45"` | One of `RK45`, `RK23`, `DOP853`, `Radau`, `BDF`, `LSODA` |
| `max_step_size` | `1e-3` | Maximum solver step (s); for a system without states, the interval at which the outputs are recorded (see *Results*) |
| `init_step_size` | `None` | Initial step size (s) |
| `rel_tol` | `1e-3` | Relative tolerance |
| `abs_tol` | `1e-6` | Absolute tolerance; the single absolute scale every other tolerance derives from |
| `event_detection` | `True` | Locate diode commutations inside a step (see below) |
| `event_tol` | `None` (= `abs_tol`) | Threshold (V or A) below which a diode slack counts as crossed |

`run_simulation(t_span, initial_conditions=None)` accepts `t_span` as `(t0, t_end)`; `initial_conditions` overrides the per-component initial states (`v_init`, `i_init`, `x_init`) for the full coupled state vector.

**Breakpoints.** The solver stops exactly at `engine.breakpoints(t0, t_end)`: the switch times of the power switches (`engine.all_switching_t`, the `switch_time` of every time-driven `PowerSwitch`) and the sampling times of the control blocks (`engine.all_sampling_t`, e.g. the `t0` of a `Step` and the edges of a `FixedPWM`). A switch therefore closes exactly at its `switch_time`, not at the end of the first step past it, a gate-driven switch toggles exactly at the edges of the `Step` or `FixedPWM` on its gate, and a source edge is not smeared over a step. Between two breakpoints the model is evaluated with the one-sided values of that interval, so an edge on a breakpoint takes effect exactly there, whatever the rounding of the edge time; at the breakpoint the switch positions and diode modes of the next interval are decided at its right limit and the solver is restarted. Two rows with the same time stamp are recorded at a breakpoint when the topology or an output changes there (the values just before and just after).

**Event detection.** Diode conduction modes are decided by a linear complementarity problem (LCP). The LCP is solved only when the modes can change: at the first step, after a switch toggled, and when a diode slack reports an inconsistent mode (see below); on an ordinary step the current modes are kept. Mode decisions have no tolerance setting: the LCP solver and the mode checks treat a value as zero only within its floating-point rounding allowance (a multiple of machine epsilon times the magnitudes the value is computed from, see `pecanet/electrical/lcp.py`), so every decided mode is consistent with its own slack up to rounding, at any scale. A diode whose current and reverse voltage are both within rounding of zero (a tie) is decided by how its slack changes (the first-order LCP) when that depends on the states only, e.g. a diode in series with an inductor at zero current conducts exactly when it is forward-biased; other ties keep their mode, unless the topology of that mode fails the sanity checks (then they take a mode whose topology passes). States and inputs count as exact, so a source that is zero by construction but evaluates to a rounding-level value is taken at face value: `cos(-pi/2)` and `cos(pi/2)` are both +6e-17 V, so at t = 0 a diode driven by `sin` is turned on in the first update, and one driven by `-sin` is turned on there and off again by an event located at t = 0, without effect on the states. Every phase of a diode has its own conduction mode. With `event_detection` on, the engine also evaluates one *event function* per diode and phase (`ElectricalODE.diode_event_values`): the diode current (A) while it conducts, or its reverse voltage (V) while it blocks (for a blocking diode that cuts off an inductor, whose reverse voltage cannot change, the rate of change of that voltage, in V/s); each stays non-negative exactly as long as the current modes are valid, and `event_tol` applies to both units just as `abs_tol` does to current and voltage states. When an entry crosses below `-event_tol` during a step, the crossing is located on the solver's dense output with a root finder (to machine precision), the step is truncated there, the new modes are decided just past the root (where every crossing slack is `0.1 * event_tol` below zero) and the solver is restarted from the switching instant. A crossing that stays within `event_tol` is not located; the modes are re-decided at the end of the step instead. Without event detection a commutation is only applied at the end of the step that crossed it, which lags by up to `max_step_size`. Every topology change, located or not, restarts the solver and records two rows with the same time stamp: the outputs just before and just after the change. Rescaling a problem (kA instead of A) only requires changing `abs_tol`; `event_tol` follows.

**Results** are returned as a dictionary:

| Key | Content |
|---|---|
| `t` | 1-D time array, shape `(n_steps,)` |
| `y` | State trajectories, shape `(n_states, n_steps)` |
| `out` | Output array, shape `(n_steps, n_outputs + 1)` with time in column 0, or `None` |
| `data` | Labelled `pandas.DataFrame` (`t` + one column per output), or `None` |
| `success` / `message` | Solver status |
| `t_events` | 1-D array of located commutation instants |
| `event_idx` | Per event, the indices (into `event_names`) of the diodes that commuted together |
| `event_names` | Names of the event functions (the diode names in `components.diodes` order; `D1[a]`, `D1[b]`, ... per phase in a multi-phase model) |
| `switchmap_size` | Number of cached switch topologies |

One row is recorded per accepted solver step, plus the second rows at switching instants and breakpoints described above. A system without states (e.g. a purely resistive circuit) has nothing to integrate, and a scipy solver would cross each interval between breakpoints in a single step, so its outputs would only be recorded at `t0`, `t_end` and the breakpoints. The engine steps such a system to the fixed times `t0 + k * max_step_size` instead: a row is recorded at each of these times, and the rows at diode events, topology changes and breakpoints come in addition without shifting them. The solver choice and `init_step_size` have no effect on such a system; a system with states is integrated by the configured solver.

For discrete-time control blocks, `sampling_t` (explicit time points) and `sampling_period` (periodic sampling) can be set on any block; `engine.all_sampling_t(t_start, t_end)` collects all sampling points in a span, and these points are solver breakpoints (see above), as are the switch times that `engine.all_switching_t(t_start, t_end)` collects.

## Electrical components

All components live in `pecanet.electrical`. Every component takes a unique `name` as its first argument (meters take it as a keyword: `Voltmeter(name="VM1")`) and an optional `control_port_name` keyword.

### Sources

| Component | Constructor | Description |
|---|---|---|
| `VoltageSource` | `VoltageSource(name, voltage=None, control_port_name=None, frequency=None, phase=None)` | Ideal voltage source. Either give a fixed `voltage` **or** a `control_port_name` to drive it from the control layer — not both. A fixed value is DC and currently works in single-phase models whose electrical sources are all fixed (`Engine.initialize()` rejects a model that mixes fixed and control-driven electrical sources); `frequency`/`phase` are accepted but not applied yet (for AC, drive the source from a `CosineSource`). |
| `CurrentSource` | `CurrentSource(name, current=None, control_port_name=None, frequency=None, phase=None)` | Ideal current source; same fixed-vs-controlled rule as `VoltageSource`. |

### Passive components

| Component | Constructor | Description |
|---|---|---|
| `Resistor` | `Resistor(name, resistance)` | Ohmic resistor, `v = R·i`. `R = 0` is treated as a short circuit, `R = inf` as an open circuit. |
| `Capacitor` | `Capacitor(name, capacitance, v_init=None)` | Ideal capacitor, `dv/dt = i/C`. Contributes one state per phase; `v_init` sets the initial voltage. |
| `Inductor` | `Inductor(name, inductance, i_init=None)` | Ideal inductor, `di/dt = v/L`. Contributes one state per phase; `i_init` sets the initial current. |
| `DQCapacitor` | `DQCapacitor(name, capacitance, ...)` | Capacitor in the synchronous d-q frame with cross-coupling terms `±ω_n·v_q/d`. Requires a two-phase model with `ref_frame="synchronous"` and `w_n` set. |
| `DQInductor` | `DQInductor(name, inductance, ...)` | Inductor in the synchronous d-q frame with cross-coupling terms `±ω_n·i_q/d`. Same model requirements as `DQCapacitor`. |

### Switching components

| Component | Constructor | Description |
|---|---|---|
| `PowerSwitch` | `PowerSwitch(name, switch_time=None, control_port_name=None)` | Ideal switch (short when closed, open otherwise), with one position per phase. Give exactly one of `switch_time` and `control_port_name`; the kind of drive is fixed at creation (an assignment that would set both or neither raises). Time-driven: closes in every phase at `t >= switch_time` (a solver breakpoint, so exactly then; a `switch_time` of 0 closes it at t = 0). Gate-driven: the `OutPort` named `control_port_name` drives the gate, one signal per phase; a phase is closed while its gate signal is above 0.5 (see *Coupling the two layers*). Topology changes are handled during integration; derived circuit modes are cached. |
| `Diode` | `Diode(name)` | Ideal diode. Its conducting/blocking mode, one per phase, is decided automatically during simulation (via a linear complementarity solver). |

### Meters

| Component | Constructor | Description |
|---|---|---|
| `Voltmeter` | `Voltmeter(name=..., control_port_name=None)` | Ideal voltmeter (infinite impedance). Measures the voltage across its terminals; appears as a simulation output and can feed an `InPort`. |
| `Ammeter` | `Ammeter(name=..., control_port_name=None)` | Ideal ammeter (zero voltage drop). Measures the current through its branch; appears as a simulation output and can feed an `InPort`. |

### Circuit equations

`ElectricalODE` assembles the circuit equations of the current switch/diode topology as one matrix, the *tableau matrix* `T` of Sparse Tableau Analysis, `T z = 0` over `z = [v_n; v_m; i_m; der(x)]` (node voltages, component voltages and currents, state derivatives):

```
B_G i_m = 0                               KCL (B_G: incidence matrix without the ground row)
B_G^T v_n - v_m = 0                       KVL
a_v v_m + a_i i_m + a_der der(x) = 0      one row per component except sources
```

Each component provides its coefficients `(a_v, a_i, a_der)` via `component.coefficients()` (one row per phase; e.g. a resistor `a_v = 1, a_i = -R`, an inductor `a_v = -1/L, a_der = 1`). Solving `T` numerically for everything except the states `x` and inputs `u` gives `der(x) = A x + B u` and `y = C x + D u` (`ElectricalODE.compute_state_space()`), cached per topology; the inputs `u` are the source values followed by the gate signals of the gate-driven switches, whose columns of `B` and `D` are zero (they select the topology instead); the diode LCP matrices `M`, `q` come from the same solve on a model with shunt resistors. No symbolic algebra is used. Islands behind open switches/blocking diodes get a reference node (`v_n = 0`). States that the topology makes dependent are found by graph analyses, per phase, and computed from the independent ones (`ElectricalODE.dependent_states`): inductor currents through inductor cut sets (an inductor cut off by an open switch or a blocking diode, inductors in series), capacitor voltages through capacitor loops (a short-circuited capacitor, capacitors in parallel). A voltage source in a loop of voltage sources, capacitors and short circuits, or a current source whose current would have to flow through inductors and current sources only, is a topology error. A switching that would make a dependent state jump (a switch opening an inductor branch under current, putting two inductors with different currents in series, closing across a charged capacitor, or connecting two capacitors with different voltages) raises an error. Variables the equations leave undetermined without affecting the model (the current split between closed parallel switches) are allowed. If no consistent diode modes exist, the error names the diodes. Every row and column is labelled (`ElectricalODE.assemble_tableau()` returns a `CircuitTableau`), so the equations can be rendered symbolically for debugging: `symbolic_tableau_equations()`, `symbolic_circuit_solution()`, `symbolic_derivatives()`, `symbolic_outputs()`, `CircuitTableau.describe()`; `component.equation()` renders a component's coefficients.

## Control blocks

All blocks live in `pecanet.control` (including the composite base class `CompositeBlock`). Common keyword options on every block: `inport_names` / `outport_names` (custom port names), `inport_shapes` / `outport_shapes` (per-port vector shapes; usually inferred), and `sampling_t` / `sampling_period` for discrete-time sampling. Blocks carry vector-valued signals; shapes propagate through connections at `initialize()` time.

### Boundary ports

| Block | Constructor | Description |
|---|---|---|
| `InPort` | `InPort(name)` | Entry point of the control layer (0 in / 1 out). Receives measurements from a meter with a matching `control_port_name`, or acts as an external system input. |
| `OutPort` | `OutPort(name)` | Exit point of the control layer (1 in / 0 out). Drives a source/switch with a matching `control_port_name`. Set `is_system_output=True` to record it as a simulation output. |
| `ControlPort` | `ControlPort(name, n_inports=1, n_outports=1)` | Generic unity-gain port; base class of `InPort`/`OutPort`. |

### Linear blocks

| Block | Constructor | Description |
|---|---|---|
| `Gain` | `Gain(name, gain=1.0, elementwise=True)` | Static gain. Scalar or elementwise array gain by default; with `elementwise=False`, `gain` acts as a matrix multiplication on the input vector. |
| `Sum` | `Sum(name, signs="++", n_inports=2)` | Signed summing junction, e.g. `signs="+-"` computes `u1 - u2`. Signs can also be given as a list (`[1, -1]`). With one vector inport, sums its elements to a scalar. |
| `Mux` | `Mux(name, n_inports=2)` | Stacks column-vector inports into one vector outport (e.g. to feed d and q commands into a two-phase source port). |
| `Integrator` | `Integrator(name, x_init=0.0, x_name=None)` | Pure integrator `y = ∫u dt` with initial state `x_init`. |
| `StateSpaceModel` | `StateSpaceModel(name, A, B, C, D, x_init=None, x_names=None)` | General LTI block `ẋ = Ax + Bu`, `y = Cx + Du`, with one vector inport/outport sized by the matrices. |
| `LinearControlBlock` | subclass and override `get_matrices_for(inport_shapes, outport_shapes)` | Base class for custom linear blocks; returns `(A, B, C, D)` for the resolved port shapes (see *Custom blocks*). |

### Nonlinear static blocks

| Block | Constructor | Description |
|---|---|---|
| `Sin` | `Sin(name)` | SISO block, `y = sin(u)`. |
| `Cos` | `Cos(name)` | SISO block, `y = cos(u)`. |
| `Product` | `Product(name, n_inports=2)` | Elementwise product of its inports; scalar inports broadcast against vector inports. |
| `NonLinearStaticBlock` | subclass and override `equation()` | Base class for custom stateless nonlinear blocks; `SISONonLinearStaticBlock` fixes the shapes to scalar in / scalar out (see *Custom blocks*). |

### Source blocks

| Block | Constructor | Description |
|---|---|---|
| `Constant` | `Constant(name, value)` | Constant output; `value` may be a scalar or an array (the outport shape follows it). |
| `Step` | `Step(name, t0=0.0, initial_value=0.0, final_value=1.0)` | Step at `t0` from `initial_value` to `final_value` (scalars or same-shape arrays); `t0` is declared as a sampling point, so the solver stops exactly on it. |
| `CosineSource` | `CosineSource(name, amplitude, omega, phase)` | Time-based waveform `amplitude · cos(omega·t + phase)`. |
| `FixedPWM` | `FixedPWM(name, duty_cycle, frequency)` | Rectangular PWM waveform (1 during the on-phase of every period, 0 otherwise); the switching edges are declared as sampling points, so the solver stops exactly on them. |
| `ControlSource` | subclass and override `equation()` | Base class for custom time-dependent sources `u(t)` (see *Custom blocks*). |

### Hierarchical blocks

| Block | Constructor | Description |
|---|---|---|
| `CompositeBlock` | subclass; override `_create_control_graph()` | Base class for composite blocks assembled from simpler blocks; `expand()` returns the internal wiring as a graph. |

### Custom blocks

A block declares its ports (counts, names, shapes) and defines its math in exactly one method:

- `equation()` returns the output equation as a callable `f(t, x, u) -> y`; nonlinear blocks and sources implement it. `u` is a list with one array per inport, already in the inport's shape (empty for sources); `x` is the flat state vector (`None` for stateless blocks). `f` returns the value of the single outport (scalar or array), or one value per outport.
- `get_matrices_for(inport_shapes, outport_shapes)` returns `(A, B, C, D)` for linear blocks; static blocks return `(None, None, None, D)`. `LinearControlBlock` derives `equation()` (`y = Cx + Du`) from the matrices.

`evaluate(t, x=None, u=None)` evaluates the equation, `equation()(t, x, u)`, with one value per inport; a scalar is passed as an array of shape `(1,)`, so `equation()` gets the same inputs as in a simulation. It is implemented once in `ControlBlock` and has the same signature as the electrical sources' `evaluate(t)`.

Shapes are resolved through one optional method, `get_outport_shapes_for(inport_shapes)`: it returns the outport shapes for the given inport shapes (by default the configured `outport_shapes`) and raises `ValueError` for inport shapes the block cannot accept. `pecanet.control.shapes` has the helpers that blocks, signals and models share for this: `infer_shape(value)` (a scalar has shape `(1,)`) and `normalize_shape_list(spec)` (a list with one shape tuple per port, or `-1` while unknown).

Blocks know nothing about python-control. `ControlODE` builds one IO system per block for its resolved port shapes (`ControlODE.block_io_system(block, inport_shapes, outport_shapes)`): a `StateSpace` from the matrices for linear blocks, a `NonlinearIOSystem` from `equation()` for nonlinear blocks, identity systems for ports, and none for sources, which are sampled with `evaluate(t)`.

Both are checked when the control system is assembled. For nonlinear blocks and sources, `ControlODE.check_equation_output(block, inport_shapes, outport_shapes, t=0.0)` evaluates `equation()` once with probe inputs and verifies that it returns one numeric value per outport in the outport's shape; `equation()` must therefore be evaluable at `t=0` and should be free of side effects. Linear blocks are checked through `LinearControlBlock.get_matrices(inport_shapes, outport_shapes)`, which completes static blocks and validates the matrix dimensions against `n_states` and the flattened port sizes.

```python
import numpy as np

from pecanet.control import ControlSource, LinearControlBlock, SISONonLinearStaticBlock


class Square(SISONonLinearStaticBlock):
    """y = u**2 (scalar in, scalar out)."""

    def __init__(self, name):
        super().__init__(name=name, n_inports=1, n_outports=1, inport_shapes=[(1,)], outport_shapes=[(1,)])

    def equation(self):
        return lambda t, x, u: u[0] ** 2


class Ramp(ControlSource):
    """y(t) = slope * t."""

    def __init__(self, name, slope=1.0):
        super().__init__(name=name)
        self.slope = slope

    def equation(self):
        return lambda t, x, u: self.slope * t


class Scale(LinearControlBlock):
    """y = k * u for a 2-vector input."""

    def __init__(self, name, k=2.0):
        super().__init__(name=name, n_inports=1, n_outports=1, inport_shapes=[(2,)], outport_shapes=[(2,)])
        self.k = k

    def get_matrices_for(self, inport_shapes, outport_shapes):
        return None, None, None, self.k * np.eye(2)


Square("sq").evaluate(0.0, u=[3.0])         # array([9.])  (the scalar inport gets an array of shape (1,))
Ramp("ramp", slope=2.0).evaluate(1.5)       # 3.0
Scale("sc").evaluate(0.0, u=[[1.0, 2.0]])   # array([2., 4.])  (one inport of shape (2,))
```

## A coupled example

A sinusoidal voltage (built from an integrator driving a sine block) applied to an R-L branch, with the current measured by an ammeter:

```python
import numpy as np

from pecanet.electrical import Ammeter, Inductor, Resistor, VoltageSource
from pecanet.control import Constant, Integrator, OutPort, Sin
from pecanet.engine import Engine
from pecanet.system import System

sys = System("rl_sine")

# Electrical layer
Vg = VoltageSource("Vg", control_port_name="Vg_port")
R = Resistor("R", 1.0)
L = Inductor("L", 0.01)
Am = Ammeter(name="Am")

sys.add_node(0, is_ground=True)
sys.add_component(Vg, [1, 0])
sys.add_component(R, [1, 2])
sys.add_component(L, [2, 3])
sys.add_component(Am, [3, 0])

# Control layer: sin(w_n * t) -> Vg
w_n = 2 * np.pi * 50
const_w = Constant(name="const_w", value=w_n)
integ = Integrator(name="integ")
sin1 = Sin(name="sin1")
Vg_port = OutPort(name="Vg_port")

with sys.control_model:
    const_w.out[0] >> integ.inp[0]
    integ.out[0] >> sin1.inp[0]
    sin1.out[0] >> Vg_port.inp[0]

engine = Engine(sys)
engine.initialize()
result = engine.run_simulation(t_span=(0.0, 0.1))

print(result["data"].head())   # columns: t, <ammeter current>
```

For larger reference models (d-q lines, VSG with an infinite bus, droop control, …) see the scripts in [examples/](examples/).

## Loading a circuit from JSON

Circuits exported from the graphical editor (see `test_data/*.json`) can be parsed into models directly:

```python
import json

from pecanet.engine import Engine
from pecanet.electrical import ElectricalModel
from pecanet.control import ControlModel
from pecanet.io import ParserJson

with open("test_data/test_rc.json") as f:
    circuit_json = json.load(f)

graph, control_graph = ParserJson().parse(circuit_json)

electrical_model = ElectricalModel("example_electrical_model", graph)
control_model = ControlModel("example_control_model", control_graph)

engine = Engine(electrical_model, control_model)
engine.initialize()
result = engine.run_simulation(t_span=(0.0, 0.1))
```

There is also a convenience wrapper that parses, runs, and (optionally) plots:

```python
from pecanet.run_simulation import run_simulation, run_simulation_from_file

result = run_simulation(circuit_json, t_span=(0.0, 0.1), plot_results=False)
result = run_simulation_from_file("test_data/test_rlc.json", t_span=(0.0, 2.0))
```

## Beyond time-domain simulation

- **Small-signal analysis** — `pecanet.system.SmallSignalModel` linearizes a coupled control/electrical system around an operating point into a `python-control` state-space model (see `examples/dq_inf_bus_rl_vsg.py`).
- **Serialization** — `ElectricalModel.model_dump()` / `ElectricalModel.from_dict()` round-trip a circuit (components, terminals, junctions) through plain dictionaries/JSON.
- **Grid model and load flow (optional)** — `pecanet.network.NetworkModel` is an abstract bus/line grid model (generator and load *types* shared by *units* on buses). With the optional `pypowsybl` backend (`pip install -e ".[powsybl]"`), `pecanet.network.powsybl_adapter` converts it to an IIDM network and runs an AC/DC load flow with OpenLoadFlow; the solved state is written back onto the model.

```python
from pecanet.network import NetworkModel, Generator, GeneratorUnit, Load, LoadUnit

grid = NetworkModel("two_bus")
grid.add_bus("B1", base_kV=110.0, is_slack=True)
grid.add_bus("B2", base_kV=110.0)
grid.add_generator("B1", GeneratorUnit(name="G1", generator=Generator(name="Slack", p_n_MW=20.0, v_n_pu=1.0)))
grid.add_load("B2", LoadUnit(name="Ld1", load=Load(name="PQ", p_n_MW=20.0, q_n_MVAr=10.0)))
grid.add_line("L1", "B1", "B2", length_km=10.0, R=0.1, X=0.4)   # Ohm/km

result = grid.run_loadflow()               # AC load flow; run_loadflow(dc=True) for DC
print(result.converged, result.buses)      # DataFrames keyed by PECANET names
print(grid.get_bus("B2").solution.v_pu)    # solved values live on the model, too
```

  Generator units with a voltage set-point (`v_pu`) regulate voltage (PV), the others hold P/Q; `Bus.is_slack` pins the slack bus. The adapter tests in `tests/test_powsybl_adapter.py` skip automatically when `pypowsybl` is not installed.

## Releasing

The package is published on PyPI as [`pecanet`](https://pypi.org/project/pecanet/) by
`.github/workflows/release.yml`, which uses PyPI
[trusted publishing](https://docs.pypi.org/trusted-publishers/): the upload is authorized by a
short-lived OIDC token from GitHub Actions, so no API token is stored in the repository.

One-time setup, once per index:

1. On PyPI (<https://pypi.org/manage/account/publishing/>), add a *pending publisher* for the
   project name `pecanet`: owner `dcWiemann`, repository `pecanet`, workflow `release.yml`,
   environment `pypi`. The PyPI account needs 2FA enabled. Repeat on
   [TestPyPI](https://test.pypi.org/manage/account/publishing/) with environment `testpypi` if
   you want to rehearse there (TestPyPI is a separate account).
2. On GitHub, create the environments `pypi` and, for rehearsals, `testpypi`
   (Settings -> Environments), and add deployment protection rules there if the upload should
   need an approval.

For each release:

1. Bump `__version__` in `pecanet/__init__.py`. It is the only place the version is written;
   `pyproject.toml` reads it from there (`[tool.setuptools.dynamic]`).
2. Commit and push the bump.
3. Optional rehearsal: Actions -> Release -> "Run workflow", with the package index set to
   `testpypi`.
4. Publish a GitHub release whose tag is `v<version>` (`v0.1.0` for version `0.1.0`). The
   workflow then runs the test suite on Python 3.10-3.13, builds the sdist and the wheel,
   checks that the tag matches `__version__`, imports the built wheel, and uploads both files
   to PyPI.

A file on PyPI can be deleted but never replaced, so a botched upload needs a new version
number; rehearse on TestPyPI when in doubt.

To build and check the distributions locally:

```bash
python -m pip install build twine
python -m build                       # writes dist/pecanet-<version>.tar.gz and ...-py3-none-any.whl
python -m twine check --strict dist/*
```

## License

Apache License 2.0. See `LICENSE` and `NOTICE` for details.
