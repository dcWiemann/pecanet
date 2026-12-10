# AGENTS

## Repo map
- Primary work areas: `pecanet/` and `tests/`.
- Package layout (one subpackage per domain; dependencies point one way:
  `base` <- `electrical`, `control`, `network` <- `system` <- `engine`; `io` uses `electrical` and `control`):
  - `pecanet/base/`: base classes shared by all domains: `Model` (`model.py`), `ODE` (`ode.py`), `VarList` and
    `ODEVarList` (`var_list.py`), `SimInfo` (`sim_info.py`), `OperatingPoint` (`operating_point.py`). It imports
    no domain package.
  - `pecanet/electrical/`: `ElectricalModel` (`model.py`), components and junctions (`components.py`),
    `ElectricalODE` (`ode.py`), `CircuitTableau` (`tableau.py`), `CircuitSanityChecker` (`sanity_checker.py`), `LCP`
    (`lcp.py`), `ElectricalVarList` (`var_list.py`), `ElectricalSimInfo` (`sim_info.py`), the wire-format schema (`schema.py`).
  - `pecanet/control/`: `ControlModel` (`model.py`), all blocks incl. `CompositeBlock` (`blocks.py`),
    `ControlSignal` (`signal.py`), `ControlODE` (`ode.py`), `IORef`/`IOBank` (`io_primitives.py`), shape helpers
    (`shapes.py`), `ControlVarList` (`var_list.py`), `ControlSimInfo` (`sim_info.py`).
  - `pecanet/network/`: `NetworkModel` and its buses, lines, types and units (`model.py`), the optional pypowsybl
    adapter (`powsybl_adapter.py`).
  - `pecanet/system/`: `System` (`model.py`), `SystemODE` (`ode.py`), `SmallSignalModel` (`small_signal.py`).
  - `pecanet/engine/`: `Engine` (`engine.py`), `EngineSettings` (`settings.py`).
  - `pecanet/io/`: `CircuitParser`, `ParserJson` (`parser.py`).
  - `pecanet/run_simulation.py`: `run_simulation()` / `run_simulation_from_file()` for JSON circuit files; run it
    as `python3 -m pecanet.run_simulation` (running the file directly puts `pecanet/` on `sys.path`, where
    `pecanet/control/` shadows the python-control package `control`).
- Public API: each subpackage's `__init__.py` re-exports its user-facing classes (`__all__`); `pecanet/__init__.py`
  imports the subpackages and re-exports the main classes (`pcn.ElectricalModel`, `pcn.Engine`, ...). Internal
  helpers (tableau, LCP, sanity checker, the domain VarLists and SimInfos, shapes, IO primitives) are imported
  from their modules.
- Imports: absolute imports only (`from pecanet.electrical.components import Resistor`). Inside the package,
  import from the defining module, never from a subpackage `__init__` (avoids circular imports); tests,
  examples and docs import public names from the subpackage (`from pecanet.electrical import Resistor`).
- Class names stay unique across the package (no `electrical.Model` next to `control.Model`).
- Public names spell domain words out: `ElectricalModel`, `ElectricalODE`, `ControlVarList`, `System.control_model`,
  `System.electrical_model` (not `Elec...`, `Ctrl...`, `ctrl_model`). Only standard abbreviations stay short (ODE,
  LCP, PWM, DQ); local variables may be short (`ctrl_ode`).
- Naming: the package is `pecanet`, abbreviated `pcn` (e.g. `import pecanet as pcn`); in prose the project is
  called PECANET.

## Environment
- Dependencies are listed only in `pyproject.toml` (`dependencies` and the `test` / `powsybl` extras; no
  `requirements.txt`). The pip-audit workflow and the cloud environment's setup script read them from there.
  Every dependency needs a version requirement (GitHub's dependency graph skips the ones without); the
  minimums of numpy, pandas, sympy, scipy, networkx and matplotlib are the oldest releases the test suite
  passes with on Python 3.13 (rationale in the comment in `pyproject.toml`).
- Cloud sessions (claude.ai/code, `CLAUDE_CODE_REMOTE=true`) run in the personal cloud environment
  `pecanet`, whose setup script installs the package with its `test` and `powsybl` extras
  (`python3 -m pip install -e ./pecanet[test]`, from the directory holding the checkout) into the system
  `python3`, so use `python3` directly.

## Git
- Pushing to any branch other than `main` on `origin` is routine and allowed, including creating new remote branches.
- Never push to `main` and never force-push; changes reach `main` only via pull request.

## Packaging and release
- The package is published on PyPI as `pecanet` (same name as the import). `pyproject.toml` holds all
  packaging metadata; there is no `setup.py` / `setup.cfg`.
- The version lives in exactly one place: `__version__` in `pecanet/__init__.py`. `pyproject.toml` declares
  `dynamic = ["version"]` and reads it from there (`[tool.setuptools.dynamic]`, read statically from the
  source, so building needs no dependencies installed). Never add a second version string.
- License metadata follows PEP 639: the SPDX expression `license = "Apache-2.0"` plus
  `license-files = ["LICENSE", "NOTICE"]` (no `License ::` classifier, which setuptools rejects next to the
  expression). Hence `requires = ["setuptools>=77"]` in `[build-system]`.
- The distributions ship the `pecanet` package only: `[tool.setuptools.packages.find]` keeps `tests/`,
  `performance/` and `examples/` out of the wheel, and `MANIFEST.in` (`prune tests`) keeps the test modules
  out of the sdist, where they could not run without `test_data/`.
- The `Programming Language :: Python :: 3.x` classifiers are a claim about the versions the suite is run on
  (3.10-3.13, the matrix of the release workflow). Extend the classifiers and that matrix together.
- Build and check locally: `python3 -m pip install build twine && python3 -m build &&
  python3 -m twine check --strict dist/*`.
- Releasing: bump `__version__` in `pecanet/__init__.py`, push, then publish a GitHub release tagged
  `v<version>` (`v0.1.0` for version `0.1.0`). `.github/workflows/release.yml` runs the suite on Python
  3.10-3.13, builds and checks the distributions, verifies that the tag matches `__version__`, imports the
  built wheel, and uploads to PyPI. A manual run of the workflow ("Run workflow" on the Actions tab) builds
  and checks without uploading, or uploads to TestPyPI for a rehearsal. A file on PyPI can be deleted but
  never replaced, so a botched upload needs a new version number.
- The upload uses PyPI trusted publishing (OIDC), so no API token is stored in the repo. Set up once per
  index, outside the repo: a pending publisher on PyPI (<https://pypi.org/manage/account/publishing/>) for
  project `pecanet`, owner `dcWiemann`, repository `pecanet`, workflow `release.yml`, environment `pypi`
  (the PyPI account needs 2FA); plus a GitHub environment of that name under Settings -> Environments, whose
  protection rules decide who may release. Same again on test.pypi.org with environment `testpypi` for
  rehearsals (a separate account).

## Tests
- Run tests from the repo root: `python3 -m pytest tests/`. The package does not need to be installed;
  running from the repo root puts `pecanet` on the import path. `testpaths = ["tests"]` in `pyproject.toml`
  makes a bare `pytest` run the same suite and nothing outside `tests/` (e.g. local scripts in the
  gitignored `debug/`).

## Performance benchmark
- Run from the repo root: `echo "<label>" | python3 performance/run_performance_benchmark.py`
  (the script prompts for a label on stdin).
- It simulates every model in `BENCHMARK_MODULES` (`performance/benchmark_models/`) over `T_SPAN = (0, 1)`
  with the `SOLVER` solver (LSODA) and appends `label, datetime, filename, wall_time_seconds` to
  `performance/results.csv` (gitignored); a failed run is logged as `-1`.
- The wall time covers `run_simulation()` only, not model building or `initialize()`.

## Modeling APIs for test cases

### VarList ordering
- A model's VarLists (`ControlModel.blocks` / `signals`, `ElectricalModel.components` / `junctions`) fix the
  order of its items. Every other class (`ControlODE`, `ElectricalODE`, `SystemODE`, `System`, `SmallSignalModel`, ...)
  obeys that order: iterate the VarLists, or map by name through them (e.g. an ODE's `inputs` / `states`
  `ODEVarList` and its `name_to_idx_map`). Do not build a separate ordering of the same items.
- `ControlModel` builds its VarLists in evaluation order: every block comes after the blocks that drive it
  through direct feedthrough (`ControlBlock.direct_feedthrough`), so the block outputs can be evaluated in
  VarList order, each from the outputs of earlier blocks. Blocks without direct feedthrough (InPorts, sources,
  `StateSpaceModel` with `D = 0`, `Integrator`) need no earlier block. Ties keep the order in which the blocks
  were added. Signals are ordered by their source block's position, then source port, destination position
  and destination port. An algebraic loop (a cycle of direct-feedthrough blocks) has no such order and is
  rejected with a `ValueError` when the VarLists are built (`initialize()`).
- A new block whose outputs depend on its state only overrides `direct_feedthrough` to return `False`;
  otherwise feedback loops closed through it are rejected as algebraic loops.
- `ControlODE` follows the block VarList for its subsystems and states, and numbers its overall inputs
  (InPorts and connected sources, one per scalar element) and outputs (OutPorts) in the order in which those
  blocks appear in the block VarList.
- Initial values: `ControlModel.x_init` and `ElectricalModel.x_init` list one value per state, iterating the
  model's `states` VarList (blocks: `block.x_init` flattened, zeros for a block without one; components: `x_init`,
  one value per phase). `ControlODE.x_init` / `ElectricalODE.x_init` read these lists and check their length against the
  flattened `states` of the ODE, one entry per scalar state (ElectricalODE raises `RuntimeError` before `initialize()`);
  `SystemODE.x_init` joins the child lists in `odes` order (control, then electrical). `Engine.solve_ode` starts
  from `ode.x_init` unless it gets an `OperatingPoint`.

### ControlModel
- Construct with `ControlModel(name, graph=None, submodels=None)`.
- Add blocks with `add_block(block)` or `add(block1, block2, ...)` (accepts sequences).
- Connect blocks via either:
  - `connect(src_block, src_output, dst_block, dst_input, signal=None)` (block-based), or
  - IORef style: `with model:` then `src.outputs[...] >> dst.inputs[...]` (IORef-based).
- Signals are auto-created if `signal=None`; names must be unique in the model.
- A `ControlSignal` expression string (e.g. a source `value` from a circuit file) is never evaluated as code:
  `pecanet.control.signal.parse_expression()` builds the sympy expression from the syntax tree and accepts only
  numbers, `t`, `pi`, `e`, `+ - * / **` (`^` is read as `**`) and the functions in `EXPRESSION_FUNCTIONS`;
  anything else raises `ValueError`. Do not pass such strings to `sympify` / `eval`.
- Use `initialize()` to attach sim info, build varlists, and propagate signal shapes.
- Helpful accessors: `blocks`, `signals`, `port_blocks()`, `set_inport_shape()`, `set_outport_shape()`.
- Subsets of `blocks` (`ControlVarList`s in block VarList order): `inports` (the InPort blocks), `outports` (the
  OutPort blocks) and `states` (the blocks with states). Iterate `states` for anything per state (e.g. `x_init`).
- Small-signal model: `ControlODE(model).linearize(op)` takes an `OperatingPoint` (names = overall input/state
  labels, e.g. from `find_steady_state()`) and returns a `control.StateSpace`. Linear blocks keep their
  matrices; each `NonLinearStaticBlock` is replaced by `D = block.linearize(u_op)` (one value per inport at
  the operating point, D shaped (flat outputs, flat inputs)). The block inputs at the operating point come
  from one pass over `blocks` in evaluation order. A new nonlinear block must implement `linearize()`.

### ElectricalModel
- Construct with `ElectricalModel(name, graph=None, n_phases=1, submodels=None)`.
- Add junctions with `add_node(node_id, is_ground=False)`.
- Add components with `add_component(component, terminals=[n1, n2])`,
  `add_component(component, terminals={"p": n1, "n": n2})`, or `add_component(component, p=n1, n=n2)`.
  Nodes are auto-created when missing, and component names must be unique.
- Use `initialize()` to attach sim info, build varlists, and compute the incidence matrix.
- Helpful accessors: `junctions`, `components`, `state_vars`, `input_vars`, `output_vars`,
  plus `find_switches()` / `find_diodes()` when needed.
- Subsets of `components` (`ElectricalVarList`s in component VarList order): `inports` (the input components driven
  by a control port), `outports` (the output components that report to a control port) and `states` (the
  components with states, e.g. inductors and capacitors). Iterate `states` for anything per state (e.g. `x_init`).

### Electrical equations (ElectricalODE)
- No symbolic algebra in the equation procedure: `ElectricalODE.assemble_tableau()` builds the numeric tableau matrix
  `T` (`pecanet.electrical.tableau.CircuitTableau`: `T`, labelled `variables` = `[v_n; v_m; i_m; der(x)]` and `equations` =
  KCL / KVL / component / reference / cutset / cycle rows); `compute_state_space()` solves it for `(A, B, C, D)`;
  `compute_diode_lcp_matrices()` gets `M`, `q = Q [x; u]` from the shunt model's tableau.
- The state, input and output order of all matrices is that of the VarLists `initialize()` builds from the
  model; `compute_state_space()`, the diode LCP and the symbolic views raise `RuntimeError` before `initialize()`
  (nothing builds its own variable lists).
- `CircuitTableau.solve(known, required)` returns `TableauSolution(G, undetermined, implied)`: unknowns the
  equations leave undetermined (e.g. the current split of closed parallel switches) are allowed unless
  `required` (ElectricalODE requires the state derivatives and outputs); surplus rows (e.g. the KVL row of two closed
  parallel switches) are dropped, never cut-set or cycle rows.
- Components define `coefficients() -> ComponentCoefficients(a_v, a_i, a_der)` (each `n_phases x n_phases`,
  `a_v v + a_i i + a_der der(x) = 0`; `_coefficient_matrices()` expands a scalar `c` to `c * I`) and the class
  attributes `state_quantity` / `input_quantity` / `output_quantity`: which variable (`"v"` or `"i"`, else `None`)
  is the state / input / output; `state_var` / `input_var` / `output_var` are derived from them. The values are
  checked when the class is defined; that a component with states declares `state_quantity` is checked when it
  is created. `equation()` is the symbolic rendering derived from `coefficients()`.
- Modes, not states: a topology is a combination of switch positions and diode modes. Every phase of a switch
  has its own position and every phase of a diode its own conduction mode: both are `SwitchingComponent`s, whose
  `get_control_value()` is a read-only bool vector (one entry per phase; `set_control_value()` accepts a vector or
  a scalar for all phases), and the topology key packs one bit per switch entry and per diode entry.
  `is_short_circuit(phase)` / `is_open_circuit(phase)` take a phase (all components; `None` = in every phase), and
  the diode LCP, the event functions (`event_names` `D1` single-phase, `D1[a]`... multi-phase) and
  `detect_diode_states()` (one bool vector per diode) work per diode entry (diode and phase).
- Switch drive: a `PowerSwitch` is time-driven (`switch_time`: closed for `t >= switch_time`, so 0 closes it at
  t = 0) or gate-driven (`control_port_name`), exactly one of them: checked in `model_post_init` (so also by
  `component_from_dict`) and in `__setattr__` (an assignment that would set both or neither raises and leaves the
  switch unchanged, so the kind of drive is fixed at creation). `PowerSwitch.position(t, gate=None)` gives the
  per-phase position without side effects; a gate holds one value per phase and a phase is closed above
  `GATE_THRESHOLD` (0.5).
- Gates are ElectricalODE inputs like the source values: `PowerSwitch.input_var` gives the gate variables
  (`<model>__<switch>__g(t)`, `..._g_a(t)` per phase; `input_quantity` stays `None`), and `ElectricalODE.inputs` lists the
  source values first (controlled, then fixed sources), then the gates of the gate-driven switches in switch
  VarList order. A gate has no tableau column (`_ode_columns(tableau, "input")` skips it; `_circuit_input_idx` are
  the source entries) and zero columns in `B`, `D` and the LCP's `Q`, `F`. `ElectricalODE.update(t, x, u, sw=None)`:
  explicit `sw` (one entry per switch, a scalar or one per phase) overrides, else `switch_positions(t, u)` reads the
  gates from `u`. SystemODE has no gate logic: it wires the gate inputs to their OutPorts by `control_port_name`
  like any other ElectricalODE input. Gate crossings are no event functions: the gate is read at every step end and
  breakpoint.
- Dependent inductor currents (inductor without current path, inductors in series, ...): per phase,
  `CircuitSanityChecker._inductor_analysis` merges the islands (connected components of the circuit without
  inductors, current sources and open circuits, `p'`); a spanning forest of the merged graph (inductors in reverse
  model order) gives the dependent inductors, `p' - p` of them (`p`: components of the current-carrying circuit),
  and the KCL of each independent island is a cut set (`InductorCutSet`). A current source between two islands is
  a topology error (open circuit, series current sources, or in series with inductors).
- Dependent capacitor voltages (short-circuited capacitor, capacitors in parallel, capacitor loops): per phase,
  `CircuitSanityChecker._capacitor_analysis` builds a separate graph `H` of the capacitors, voltage sources and
  short circuits, merges the nodes of the short circuits (capacitors and sources between merged nodes become
  self-loops) and counts its independent loops `k_c = m_c - n_c' + p_c'`. For `k_c > 0`, a spanning forest
  (voltage sources first, then capacitors in model order): a voltage source in a loop is a topology error
  (self-loop: short-circuited; with sources only: in parallel; with capacitors: C-V loop); the links are the
  dependent capacitors, each with the KVL of its loop (`CapacitorCycle`; a short-circuited capacitor is a
  self-loop, `v_C = 0`). These checks replace the former short-circuited/parallel voltage source checks and the
  shorted-capacitor constraint.
- `CircuitSanityChecker.get_state_dependencies()` -> `StateDependencies` (`dependent` per state entry, ODE state
  order; `cut_sets`; `cycles`). In ElectricalODE the dependent states are unknowns of the tableau, each cut set adds a
  row `sum(c_L der(i_L)) = 0` (kind `CUTSET`) and each loop a row `sum(c_C der(v_C)) = 0` (kind `CYCLE`), `A`/`C`
  have zero columns for dependent states (the ODE keeps one state per inductor and capacitor),
  `_Topology.projection` gives `x = P x` for consistent states, and `ElectricalODE.dependent_states` names them (`L2`,
  or `C2[b]` per phase); islands get reference rows per phase. `update()` raises `ValueError` when a switching
  (or the first update) would make a dependent state jump (`x != P x` beyond `ElectricalODE.continuity_atol`, set to the
  engine's `abs_tol`). A diode LCP without solution raises `ValueError` naming the diode entries (no "all
  blocking" fallback).
- The original model decides the diode modes, the LCP proposes them. `_detect_diode_states_lcp` first tests the
  committed modes against the original model (`_mode_feasible`) and keeps them when they still fit it; only when
  they do not is the LCP solved. A mode combination fits when its own topology can be committed (it passes the
  sanity checks and its equations determine the derivatives, outputs and dependent states - two antiparallel
  diodes conducting do not), the states and inputs satisfy what that topology imposes on them (a dependent
  state must follow from the independent ones, an implied equation such as `I1 = 0` for a cut-off current
  source must hold), and every entry satisfies the sign condition of its mode: `i_D >= 0` conducting, `v_D <= 0`
  blocking, no condition where the equations leave that quantity open (the voltage split of blocking diodes in
  series, the current split of conducting diodes in parallel). The tests allow the rounding of the terms the
  value was computed from and at least `continuity_atol`, since diode currents and dependent states are states
  and carry the integrator's resolution. `_mode_feasibility` solves each combination's tableau once and caches
  the maps, so a test is a few matrix-vector products.
- An LCP solution is a tie in an entry whose current and reverse voltage are both within rounding of zero (e.g.
  at `x = 0, u = 0`): it satisfies both modes, so the LCP does not decide it, and the shunt model cannot - a
  diode carrying an inductor's only current path has `w = R_shunt (i_D - i_L) = 0` for every source value,
  because its shunt resistor carries the inductor current. `_feasible_tie_modes` takes the first combination of
  the tie entries that fits the original model, in order of preference: the committed modes, then the
  combinations by rising number of conducting ties (so a tie conducts only where nothing with fewer conducting
  ties fits, which decides a three-phase diode at `[+3, -3, +3] V` as a and c conducting, b blocking). The
  combinations are enumerated up to `MAX_EXHAUSTIVE_TIE_ENTRIES` tie entries; beyond that the committed modes,
  all blocking, the candidate and all conducting are tried. For the diode in series with an inductor at
  `i_L = 0` the original model has `der(i_L) = 0`, hence `v_L = 0` and `v_D = V1`: blocking contradicts
  `v_D <= 0` as soon as the source turns positive, so the diode turns on there, with no first-order reasoning.
- Everything evaluated on the shunt model (`diode_event_values`, its rounding band, `M` and `q`) takes the
  states as consistent with the committed topology (`_projected_state`: `x = P x`): the shunt model reads a frozen
  inductor current's residue as a diode voltage of `R_shunt i_L`, which would report a healthy blocking diode
  for the rest of the interval. That is the topology's constraint on its own states, not a mode decision -
  `_mode_feasible` tests the states as they are.
- `LCP` (Lemke, `pecanet/electrical/lcp.py`): when the artificial variable ties in the minimum-ratio test, it leaves the basis
  (degenerate LCPs such as antiparallel diodes otherwise end in ray termination).
- Symbolic views for debugging only: `symbolic_tableau_equations()`, `symbolic_circuit_solution()`,
  `symbolic_derivatives()`, `symbolic_outputs()`.
- `ElectricalModel.compute_incidence_matrix()` returns a numpy array.

### Engine time stepping (breakpoints)
- `Engine.run_simulation()` stops the solver exactly at `Engine.breakpoints(t0, t_end)`: the union of
  `all_sampling_t()` (control-block `sampling_t` / `sampling_period`, e.g. `Step.t0` and the `FixedPWM` edges) and
  `all_switching_t()` (`PowerSwitch.switching_t`, i.e. the `switch_time` of a time-driven switch, which closes at
  `t >= switch_time`, so a `switch_time` of 0 closes it at t = 0; a gate-driven switch has none: the sampling times
  of the blocks driving its gate are breakpoints already).
- `solve_ode(ode, t_span, op_init=None, breakpoints=None)` integrates segment by segment between the breakpoints and
  restarts the solver at each one. Inside a segment the time passed to the ODE (dynamics, outputs, events,
  `update()`) is kept one `_same_instant_window` (`64 EPS (1 + |t|)` seconds) inside the bounding breakpoints, so
  a jump on a breakpoint acts exactly there whatever the rounding of its time; at a breakpoint `update()` runs at
  the right limit and a second row is recorded when the topology or the outputs changed. Breakpoints within 4
  windows (`_BREAKPOINT_MERGE_WINDOWS`, a count of windows: `256 EPS (1 + |t|)` seconds) count as one instant
  (`_split_breakpoints`), and an event located within one window before a breakpoint is processed at the
  breakpoint (LSODA cannot start on an interval of 1-2 ulps). Without breakpoints the run is one segment.
- A new source block whose output jumps in time declares the jump times as `sampling_t` (optionally with
  `sampling_period`); otherwise the solver steps across the jump.
- An ODE without states (e.g. a purely resistive circuit) is not given a scipy solver, whose `step()` jumps straight
  to `t_bound` when there are no states: `_make_solver` returns a `_StatelessStepper`, whose steps end at the fixed
  times `run_t0 + k * settings.max_step_size` (`run_t0` = start time of the run, passed by `solve_ode`, so restarts
  at events, topology changes and breakpoints do not shift them; a step time within one `_same_instant_window` of
  the step start or of `t_bound` is skipped). Runs with states are unchanged.

### NetworkModel
- Abstract, topology-only representation of a power grid (buses + lines) on an `nx.MultiDiGraph`,
  meant to be converted later into an `ElectricalModel`/`ControlModel` (choice of reference frame,
  PI/RL/lossless lines) or a `pypowsybl` power-flow case. No simulation logic lives here.
- Construct with `NetworkModel(name, graph=None)`.
- Add buses with `add_bus("B1", base_kV=110.0, base_MVA=100.0, is_slack=False, generators=None, loads=None)`
  or `add_bus(Bus(...))`. `base_kV` (the voltage level) is required when adding by name.
- Add lines with `add_line("L1", from_bus, to_bus, length_km=..., R=..., X=..., B=0.0, G=0.0)`
  or `add_line(Line(...), from_bus, to_bus)`. Both buses must already exist (they are NOT auto-created),
  and a line may only connect two buses of the **same** voltage level (`base_kV`). `R`/`X` are Ohm/km,
  `B`/`G` are S/km; totals are `Line.r_total`/`x_total`/`b_total`/`g_total` (per-length × `length_km`),
  with `series_impedance`/`shunt_admittance` complex convenience properties. Transformers are not modelled.
- Generators/loads use a **type / unit** split:
  - `Generator` / `Load` are reusable *types* holding the `emt_system` dict (keyed by model name) plus
    nominal values (`p_n_MW`, `q_n_MVAr`, `v_n_pu`) and, for generators, optional load-flow limits
    `p_min_MW` / `p_max_MW`. They are shared by reference — editing a type updates
    every unit that references it. (Called *type*, not *model*, to avoid clashing with PECANET's `Model`.)
  - `GeneratorUnit` / `LoadUnit` are the actual devices on a bus: a network-unique `name`, a reference to
    one type (`generator=` / `load=`), and set-points (`p_set_MW`, `q_set_MVAr`, `v_set_pu`) that default to
    the type's nominal via the resolved `p_MW` / `q_MVAr` / `v_pu` properties (unset ⇒ live fallback to the
    type's nominal).
- Attach units with `Bus.add_generator(GeneratorUnit(...))` / `Bus.add_load(LoadUnit(...))` (primitives);
  `NetworkModel.add_generator(bus, unit)` / `add_load(bus, unit)` delegate and enforce network-wide rules.
  Register a type explicitly with `add_generator_type()` / `add_load_type()`, or let it be auto-collected
  from attached units.
- Uniqueness: **unit** names are unique across the whole network (generators and loads share one
  namespace, so a unit belongs to one bus); a **type** name identifies one type object (same object may be
  reused by many units — even twice on one bus — but a different object may not reuse a type name).
- Helpful accessors: `buses`, `lines`, `generator_units`, `load_units`, `generator_types`, `load_types`,
  `slack_buses`, `get_bus()`, `get_line()`, `line_endpoints()`, `bus_of(unit)`; `validate()` re-checks the
  name, voltage-level rule, unit-name uniqueness (per-bus + network-wide), and type-name consistency;
  `to_dict()`/`from_dict()` round-trip the model (types emitted once in a catalog; units reference them by
  name; shared types rebuilt as single objects).
- Solved state: `Bus.solution` (`BusSolution`: `v_pu`, `angle_deg`, `v_kV`), `Line.solution`
  (`BranchSolution`: `p1_MW`, `q1_MVAr`, `p2_MW`, `q2_MVAr`, `p_loss_MW`; side 1 = `from_bus`) and
  `GeneratorUnit`/`LoadUnit.solution` (`InjectionSolution`: `p_MW`, `q_MVAr`; generation resp. consumption
  positive). All default to `None`; a load flow fills them, `clear_solution()` resets them, and
  `to_dict()`/`from_dict()` carry them along.
- A unit with a resolved voltage set-point (`v_pu is not None`) is a PV (voltage-regulating) unit in a load
  flow; otherwise it is a PQ unit. All PV units on one bus must share one voltage set-point (the adapter's
  pre-flight rejects different ones).

### pypowsybl adapter (optional)
- `pecanet/network/powsybl_adapter.py` converts a `NetworkModel` to a pypowsybl/IIDM network and runs
  OpenLoadFlow. pypowsybl is an optional extra (`pip install -e ".[powsybl]"`, binary wheel only); the
  adapter imports it lazily and **must never be imported from `pecanet/network/__init__.py` or
  `pecanet/__init__.py`** (`tests/test_powsybl_adapter.py` checks that `import pecanet` does not load pypowsybl).
- Public API: `to_powsybl(model)`, `run_loadflow(model, dc=False, distributed_slack=False,
  all_components=False, parameters=None, write_results=True) -> LoadFlowResult`; the model wrappers
  `NetworkModel.to_powsybl()` / `run_loadflow(**kwargs)` delegate to them.
- Mapping: one synthetic substation `S_<bus>` + bus/breaker voltage level `VL_<bus>` (`nominal_v = base_kV`)
  per bus; IIDM ids equal PECANET names (so bus, line and unit names plus the synthetic ids must be pairwise
  distinct); line totals `r = R·L`, `x = X·L`, shunt split 50/50 per π end; `Bus.is_slack` pinned via the
  `slackTerminal` extension (one slack per connected component, on a bus with at least one line or unit).
- `LoadFlowResult` holds `converged`, `status`, `iterations`, `reference_bus`, `slack_buses`,
  `slack_mismatch_MW`, the raw `components`, DataFrames `buses` / `lines` / `generators` / `loads` keyed by
  PECANET names, and the pypowsybl `network`. By default the result is also written onto the model's
  `solution` slots (elements outside the solved components get `None`; a non-converged run writes nothing).
  A component OpenLoadFlow does not calculate (`NO_CALCULATION`, e.g. an island without a voltage-regulating
  generator) counts as unsolved, not as non-converged.
  Slack-bus generation is recomputed from the bus power balance (OpenLoadFlow leaves generators at their
  set-points); after a DC run the DC assumptions (1 p.u. voltages, zero reactive power) fill the NaNs.
- Named constants only (no magic numbers): `SUBSTATION_ID_PREFIX`, `VOLTAGE_LEVEL_ID_PREFIX`,
  `UNSPECIFIED_Q_MVAR`, and the default generator limits in `generator_limits()` (derived from the set-point
  and the bus `base_MVA`); each carries its rationale in a comment/docstring.
- Tests: `tests/test_powsybl_adapter.py` and `tests/test_ieee9_loadflow.py` (IEEE 9-bus vs. the published
  MATPOWER `soln9_pf` / `soln9_dcpf` (AC / DC) and Anderson & Fouad results); tests needing the engine use the `pp` fixture
  (`pytest.importorskip`), so the suite passes without the extra. The embedded Java engine writes to the
  OS temp dir when solving, so load-flow tests need that directory writable.

## Documentation
- Always add docstrings to new methods and update them whenever behavior changes.
