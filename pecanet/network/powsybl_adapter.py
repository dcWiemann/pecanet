"""Bridge between :class:`~pecanet.network.model.NetworkModel` and pypowsybl.

`pypowsybl <https://pypowsybl.readthedocs.io>`_ is an **optional** dependency
(``pip install -e ".[powsybl]"``); it ships as a large binary wheel that embeds
the PowSyBl Java engine, so this module imports it lazily and the rest of pecanet
never depends on it. Do **not** import this module from ``pecanet/network/__init__.py``
or ``pecanet/__init__.py``.

Public API:

* :func:`to_powsybl` — build an in-memory IIDM ``Network`` from a ``NetworkModel``.
  Every IIDM element id equals the PECANET name, so pypowsybl DataFrames can be
  read with PECANET names directly.
* :func:`run_loadflow` — run an AC (or DC) load flow with OpenLoadFlow and return
  a :class:`LoadFlowResult`; by default the solved state is also written back
  onto the model (``Bus.solution``, ``Line.solution``, unit ``solution``).

Mapping summary (PECANET → IIDM):

* each bus becomes one ``Substation`` + one bus/breaker ``VoltageLevel`` (carrying
  ``nominal_v = base_kV``) + one bus, with deterministic ids derived from the bus
  name (:data:`SUBSTATION_ID_PREFIX`, :data:`VOLTAGE_LEVEL_ID_PREFIX`);
* a line's per-km parameters are multiplied by ``length_km``; the total shunt
  admittance is split 50/50 between the two π-model ends;
* a generator unit with a voltage set-point regulates voltage (PV), otherwise it
  holds P and Q (PQ); a load unit becomes a constant-power load;
* buses flagged ``is_slack`` are pinned through the IIDM ``slackTerminal`` extension.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

import networkx as nx
import numpy as np
import pandas as pd

from pecanet.network.model import (
    BranchSolution,
    Bus,
    BusSolution,
    GeneratorUnit,
    InjectionSolution,
    NetworkModel,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Named constants
# ---------------------------------------------------------------------------
#: IIDM requires every voltage level to sit in a substation and every bus to sit
#: in a voltage level (which carries ``nominal_v``). PECANET has neither concept, so
#: one substation + one voltage level is synthesized per bus, with ids derived
#: from the bus name so that repeated exports produce identical, diffable ids.
SUBSTATION_ID_PREFIX = "S_"
VOLTAGE_LEVEL_ID_PREFIX = "VL_"

#: Topology kind of the synthesized voltage levels. PECANET buses are plain
#: electrical nodes, so the simplest IIDM topology (no breakers/switches) is used.
BUS_BREAKER_TOPOLOGY = "BUS_BREAKER"

#: IIDM needs ``q0`` on every load and ``target_q`` on every non-regulating
#: generator. A unit without a reactive set-point is taken to exchange no
#: reactive power.
UNSPECIFIED_Q_MVAR = 0.0

#: IIDM extension that designates the load-flow slack bus of a voltage level.
SLACK_TERMINAL_EXTENSION = "slackTerminal"

#: The DC approximation assumes a flat voltage profile and ignores reactive
#: power. OpenLoadFlow therefore leaves ``v_mag`` and every ``q`` NaN after a DC
#: run; the adapter writes the assumed values instead so that solved elements
#: carry a complete solution.
DC_FLAT_VOLTAGE_PU = 1.0
DC_REACTIVE_POWER_MVAR = 0.0

#: Status OpenLoadFlow reports for a component it did not calculate at all, e.g.
#: an island without a voltage-regulating generator when every component is
#: solved (``all_components=True``). Such a component is unsolved, not failed:
#: it does not make the run non-converged, and its elements get no solution.
NOT_CALCULATED_STATUS = "NO_CALCULATION"


# ---------------------------------------------------------------------------
# Lazy import
# ---------------------------------------------------------------------------
def _pp():
    """Import pypowsybl lazily and return the module.

    Kept as a function (not a module-level import) so that ``pecanet``
    works without pypowsybl and so that tests can simulate its absence through
    ``sys.modules``.

    Raises:
        ImportError: with installation instructions when pypowsybl is missing.
    """
    try:
        import pypowsybl as pp
    except ImportError as exc:
        raise ImportError(
            "Load flow requires the optional dependency pypowsybl: run "
            "`pip install -e \".[powsybl]\"` (a binary wheel must exist for your "
            "Python version, OS and architecture; there is no pure-Python fallback)."
        ) from exc
    return pp


# ---------------------------------------------------------------------------
# Id helpers
# ---------------------------------------------------------------------------
def _bus_name(bus: Union[Bus, str]) -> str:
    """Resolve a ``Bus`` instance or bus name to the bus name."""
    return bus.name if isinstance(bus, Bus) else str(bus)


def substation_id(bus: Union[Bus, str]) -> str:
    """Return the synthetic IIDM substation id of a bus (``S_<bus name>``)."""
    return f"{SUBSTATION_ID_PREFIX}{_bus_name(bus)}"


def voltage_level_id(bus: Union[Bus, str]) -> str:
    """Return the synthetic IIDM voltage-level id of a bus (``VL_<bus name>``)."""
    return f"{VOLTAGE_LEVEL_ID_PREFIX}{_bus_name(bus)}"


# ---------------------------------------------------------------------------
# Pre-flight checks
# ---------------------------------------------------------------------------
def generator_limits(unit: GeneratorUnit, bus: Bus) -> tuple:
    """Return the ``(min_p, max_p)`` [MW] to export for a generator unit.

    Explicit limits on the generator *type* (``p_min_MW`` / ``p_max_MW``) always
    win. IIDM requires finite limits, so a missing limit is derived from the
    unit's active-power set-point ``p`` and the bus power base ``base_MVA``
    (the only MVA scale the model carries):

    * ``min_p = min(p, 0)`` — the unit is not assumed to absorb power;
    * ``max_p = max(p, 0) + base_MVA`` — the set-point lies inside the range
      with one power base of headroom, so a distributed-slack run can let the
      unit participate. Single-slack solves (the default) never use the limits.

    Args:
        unit: The generator unit (its ``p_MW`` must be resolved).
        bus: The bus hosting the unit.

    Returns:
        ``(min_p, max_p)`` in MW.
    """
    p = unit.p_MW
    gen = unit.generator
    p_min = gen.p_min_MW if gen.p_min_MW is not None else min(p, 0.0)
    p_max = gen.p_max_MW if gen.p_max_MW is not None else max(p, 0.0) + bus.base_MVA
    return p_min, p_max


def _check_loadflow_ready(model: NetworkModel) -> None:
    """Validate that ``model`` can be exported to IIDM and solved.

    All problems are collected and reported in one ``ValueError`` so the user
    can fix them in a single pass. Conditions that OpenLoadFlow tolerates but
    that usually indicate a modelling mistake are only logged as warnings.

    Errors:
        * the model has no buses;
        * an IIDM id would not be unique — IIDM ids are global, so bus, line and
          unit names plus the synthetic substation/voltage-level ids must be
          pairwise distinct (PECANET itself lets a unit share a name with a line);
        * a generator or load unit without a resolved active-power set-point;
        * a generator set-point outside its explicit ``p_min_MW``/``p_max_MW``;
        * voltage-regulating generator units on one bus with different voltage
          set-points (OpenLoadFlow holds a bus at one voltage: it keeps the first
          unit's target and drops the others, with a warning only for large
          differences). Set-points equal up to floating-point round-off
          (:func:`math.isclose` defaults) are one set-point;
        * more than one slack bus in one connected component (OpenLoadFlow
          allows a single slack bus per component);
        * a slack bus with no line, generator or load attached (IIDM pins the
          slack bus through the terminal of a connected element, so a bus
          without any element cannot be one).

    Warnings:
        * no slack bus at all (OpenLoadFlow picks one; see
          :attr:`LoadFlowResult.slack_buses`);
        * a slack bus without a voltage-regulating generator;
        * a connected component without any voltage-regulating generator
          (OpenLoadFlow cannot solve it).
    """
    problems: List[str] = []
    buses = model.buses
    if not buses:
        problems.append("the model has no buses")

    # Global IIDM id uniqueness.
    ids: Dict[str, str] = {}
    def claim(identifier: str, what: str) -> None:
        other = ids.get(identifier)
        if other is not None:
            problems.append(f"IIDM id '{identifier}' is used by both {other} and {what}")
        else:
            ids[identifier] = what
    for bus in buses:
        claim(bus.name, f"bus '{bus.name}'")
        claim(substation_id(bus), f"the synthetic substation of bus '{bus.name}'")
        claim(voltage_level_id(bus), f"the synthetic voltage level of bus '{bus.name}'")
    for line in model.lines:
        claim(line.name, f"line '{line.name}'")
    for bus in buses:
        for unit in bus.generators:
            claim(unit.name, f"generator unit '{unit.name}'")
        for unit in bus.loads:
            claim(unit.name, f"load unit '{unit.name}'")

    # Set-points and limits.
    for bus in buses:
        for unit in bus.generators:
            if unit.p_MW is None:
                problems.append(f"generator unit '{unit.name}' has no active-power set-point (p_set_MW or type p_n_MW)")
                continue
            gen = unit.generator
            if gen.p_min_MW is not None and unit.p_MW < gen.p_min_MW:
                problems.append(f"generator unit '{unit.name}': set-point {unit.p_MW} MW is below p_min_MW={gen.p_min_MW}")
            if gen.p_max_MW is not None and unit.p_MW > gen.p_max_MW:
                problems.append(f"generator unit '{unit.name}': set-point {unit.p_MW} MW exceeds p_max_MW={gen.p_max_MW}")
        v_setpoints = [(unit.name, unit.v_pu) for unit in bus.generators if unit.v_pu is not None]
        if any(not math.isclose(v, v_setpoints[0][1]) for _, v in v_setpoints[1:]):
            listing = ", ".join(f"{name}: {v} p.u." for name, v in v_setpoints)
            problems.append(
                f"bus '{bus.name}' has voltage-regulating generator units with different voltage set-points "
                f"({listing}); OpenLoadFlow holds a bus at one voltage and keeps only the first"
            )
        for unit in bus.loads:
            if unit.p_MW is None:
                problems.append(f"load unit '{unit.name}' has no active-power set-point (p_set_MW or type p_n_MW)")

    # Slack buses per connected component.
    undirected = model.graph.to_undirected(as_view=True)
    for component in nx.connected_components(undirected):
        members = [model.get_bus(str(n)) for n in sorted(component, key=str)]
        slack = [b.name for b in members if b.is_slack]
        if len(slack) > 1:
            problems.append(
                f"buses {slack} are all flagged is_slack but lie in the same connected component; "
                "OpenLoadFlow supports one slack bus per component"
            )
        regulating = [u.name for b in members for u in b.generators if u.v_pu is not None]
        if not regulating:
            logger.warning(
                "NetworkModel '%s': component %s has no voltage-regulating generator; "
                "OpenLoadFlow cannot solve it", model.name, [b.name for b in members],
            )

    # Slack buses must carry an element whose terminal the slackTerminal extension can use.
    for bus in model.slack_buses:
        if not bus.generators and not bus.loads and model.graph.degree(bus.name) == 0:
            problems.append(
                f"slack bus '{bus.name}' has no line, generator or load attached; "
                "IIDM pins the slack bus through the terminal of a connected element"
            )

    if problems:
        raise ValueError(
            f"NetworkModel '{model.name}' is not ready for a load flow:\n - " + "\n - ".join(problems)
        )

    if not model.slack_buses:
        logger.warning(
            "NetworkModel '%s' has no slack bus; OpenLoadFlow will choose one (see LoadFlowResult.slack_buses)",
            model.name,
        )
    for bus in model.slack_buses:
        if not any(u.v_pu is not None for u in bus.generators):
            logger.warning(
                "slack bus '%s' of NetworkModel '%s' has no voltage-regulating generator", bus.name, model.name
            )


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def to_powsybl(model: NetworkModel):
    """Build a pypowsybl ``Network`` from a :class:`NetworkModel`.

    See the module docstring for the mapping. Element ids in the returned
    network equal the PECANET names (buses, lines, generator/load units); the
    synthetic substation and voltage-level ids are ``S_<bus>`` / ``VL_<bus>``.

    Args:
        model: The network model to export. Checked with the pre-flight rules of
            this module first (see :func:`run_loadflow` for the list).

    Returns:
        A ``pypowsybl.network.Network``.

    Raises:
        ImportError: if pypowsybl is not installed.
        ValueError: if the model fails the pre-flight checks.
    """
    pp = _pp()
    _check_loadflow_ready(model)

    net = pp.network.create_empty(model.name)
    buses = model.buses

    net.create_substations(id=[substation_id(b) for b in buses])
    net.create_voltage_levels(
        id=[voltage_level_id(b) for b in buses],
        substation_id=[substation_id(b) for b in buses],
        topology_kind=[BUS_BREAKER_TOPOLOGY] * len(buses),
        nominal_v=[b.base_kV for b in buses],
    )
    net.create_buses(id=[b.name for b in buses], voltage_level_id=[voltage_level_id(b) for b in buses])

    _create_lines(net, model)
    _create_generators(net, model)
    _create_loads(net, model)
    _pin_slack(net, model)
    return net


def _create_lines(net, model: NetworkModel) -> None:
    """Create the IIDM lines of ``model`` in ``net`` (one vectorised call).

    Per-km ``R``/``X``/``B``/``G`` are multiplied by ``length_km``; the total shunt
    admittance is split equally between the two π-model ends (``g1=g2``, ``b1=b2``).
    """
    lines = model.lines
    if not lines:
        return
    endpoints = [model.line_endpoints(line.name) for line in lines]
    net.create_lines(
        id=[line.name for line in lines],
        voltage_level1_id=[voltage_level_id(u) for u, _ in endpoints],
        bus1_id=[u for u, _ in endpoints],
        voltage_level2_id=[voltage_level_id(v) for _, v in endpoints],
        bus2_id=[v for _, v in endpoints],
        r=[line.r_total for line in lines],
        x=[line.x_total for line in lines],
        g1=[line.g_total / 2 for line in lines],
        b1=[line.b_total / 2 for line in lines],
        g2=[line.g_total / 2 for line in lines],
        b2=[line.b_total / 2 for line in lines],
    )


def _create_generators(net, model: NetworkModel) -> None:
    """Create the IIDM generators of ``model`` in ``net`` (one vectorised call).

    A unit with a resolved voltage set-point regulates its bus voltage
    (``voltage_regulator_on=True``, ``target_v = v_pu * base_kV``); otherwise it
    is a PQ unit. IIDM validates ``target_v > 0`` even when the regulator is off,
    so the bus nominal voltage is passed as a placeholder in that case (it does
    not influence the solve).
    """
    rows = [(bus, unit) for bus in model.buses for unit in bus.generators]
    if not rows:
        return
    limits = [generator_limits(unit, bus) for bus, unit in rows]
    net.create_generators(
        id=[unit.name for _, unit in rows],
        voltage_level_id=[voltage_level_id(bus) for bus, _ in rows],
        bus_id=[bus.name for bus, _ in rows],
        target_p=[unit.p_MW for _, unit in rows],
        target_q=[unit.q_MVAr if unit.q_MVAr is not None else UNSPECIFIED_Q_MVAR for _, unit in rows],
        target_v=[unit.v_pu * bus.base_kV if unit.v_pu is not None else bus.base_kV for bus, unit in rows],
        voltage_regulator_on=[unit.v_pu is not None for _, unit in rows],
        min_p=[p_min for p_min, _ in limits],
        max_p=[p_max for _, p_max in limits],
    )


def _create_loads(net, model: NetworkModel) -> None:
    """Create the IIDM loads of ``model`` in ``net`` (one vectorised call)."""
    rows = [(bus, unit) for bus in model.buses for unit in bus.loads]
    if not rows:
        return
    net.create_loads(
        id=[unit.name for _, unit in rows],
        voltage_level_id=[voltage_level_id(bus) for bus, _ in rows],
        bus_id=[bus.name for bus, _ in rows],
        p0=[unit.p_MW for _, unit in rows],
        q0=[unit.q_MVAr if unit.q_MVAr is not None else UNSPECIFIED_Q_MVAR for _, unit in rows],
    )


def bus_view_ids(net) -> pd.Series:
    """Map PECANET bus names to pypowsybl *bus-view* ids.

    pypowsybl exposes two bus views: the bus/breaker view (configured buses,
    indexed by the PECANET names in an exported network) and the bus view
    (electrical buses, with generated ids such as ``VL_B1_0``). Load-flow
    results and slack-bus ids refer to the bus view, hence this lookup.

    Args:
        net: A network produced by :func:`to_powsybl`.

    Returns:
        A ``pd.Series`` indexed by PECANET bus name with the bus-view id as value.
    """
    return net.get_bus_breaker_view_buses()["bus_id"]


def _pin_slack(net, model: NetworkModel) -> None:
    """Designate the model's ``is_slack`` buses as load-flow slack buses.

    Uses the IIDM ``slackTerminal`` extension (honoured by
    ``Parameters(read_slack_bus=True)``, the default), one per slack bus / voltage
    level. The extension expects the *bus-view* id of the bus, which exists only
    for a bus with at least one connected element (the pre-flight checks reject
    a slack bus without one).
    """
    slack = model.slack_buses
    if not slack:
        return
    view_ids = bus_view_ids(net)
    net.create_extensions(
        SLACK_TERMINAL_EXTENSION,
        voltage_level_id=[voltage_level_id(b) for b in slack],
        bus_id=[view_ids.loc[b.name] for b in slack],
    )


# ---------------------------------------------------------------------------
# Load flow
# ---------------------------------------------------------------------------
@dataclass
class LoadFlowResult:
    """Outcome of :func:`run_loadflow`, keyed by PECANET names.

    Attributes:
        converged: ``True`` if OpenLoadFlow calculated at least one component and
            every calculated component converged. A component it did not
            calculate (:data:`NOT_CALCULATED_STATUS`) is unsolved, not failed.
        status: Status of the main component (``CONVERGED``, ``FAILED``,
            ``MAX_ITERATION_REACHED``, ``NO_CALCULATION`` …).
        iterations: Newton-Raphson iterations of the main component.
        reference_bus: PECANET name of the angle-reference bus of the main component.
        slack_buses: PECANET names of the slack buses actually used (all components).
        slack_mismatch_MW: Remaining active-power mismatch at the main slack bus [MW].
        components: The raw pypowsybl ``ComponentResult`` list (one per component).
        buses: ``DataFrame`` indexed by bus name: ``v_kV``, ``v_pu``, ``angle_deg``.
        lines: ``DataFrame`` indexed by line name: ``p1_MW``, ``q1_MVAr``, ``p2_MW``,
            ``q2_MVAr`` (power entering each end; side 1 = ``from_bus``) and
            ``p_loss_MW``.
        generators: ``DataFrame`` indexed by unit name: ``p_MW``, ``q_MVAr``
            (generation positive). Units on a slack bus include their share of
            the slack-bus mismatch (see :func:`_assign_slack_generation`).
        loads: ``DataFrame`` indexed by unit name: ``p_MW``, ``q_MVAr``
            (consumption positive).
        network: The pypowsybl ``Network`` that was solved (for further analysis).

    Values are ``NaN`` for elements outside the solved component(s). After a DC
    run the voltage magnitudes and reactive powers are the DC assumptions
    (:data:`DC_FLAT_VOLTAGE_PU`, :data:`DC_REACTIVE_POWER_MVAR`).
    """

    converged: bool
    status: str
    iterations: int
    reference_bus: Optional[str]
    slack_buses: List[str]
    slack_mismatch_MW: float
    components: List[Any] = field(repr=False)
    buses: pd.DataFrame = field(repr=False)
    lines: pd.DataFrame = field(repr=False)
    generators: pd.DataFrame = field(repr=False)
    loads: pd.DataFrame = field(repr=False)
    network: Any = field(repr=False)


def run_loadflow(
    model: NetworkModel,
    *,
    dc: bool = False,
    distributed_slack: bool = False,
    all_components: bool = False,
    parameters: Any = None,
    write_results: bool = True,
) -> LoadFlowResult:
    """Run a load flow on ``model`` with pypowsybl/OpenLoadFlow.

    The model is exported with :func:`to_powsybl`, solved, and the solved state
    is collected into a :class:`LoadFlowResult`. With ``write_results=True`` the
    state is also written onto the model: ``Bus.solution``, ``Line.solution``,
    ``GeneratorUnit.solution`` and ``LoadUnit.solution`` (elements outside the
    solved components get ``None``, including components OpenLoadFlow did not
    calculate; a non-converged run leaves every ``solution`` as ``None``).

    Args:
        model: The network model to solve.
        dc: Run a DC (linear, lossless) load flow instead of AC.
        distributed_slack: Spread the slack mismatch over the generators instead
            of assigning it to the slack bus only (OpenLoadFlow default balance
            type). Off by default so that ``Bus.is_slack`` means a classic
            single slack bus.
        all_components: Solve every connected component (island) instead of only
            the main one. Each island then needs its own slack bus (or
            OpenLoadFlow picks one). An island OpenLoadFlow cannot calculate
            (no voltage-regulating generator) stays unsolved without making the
            run non-converged.
        parameters: A ready ``pypowsybl.loadflow.Parameters``; when given it is
            used as-is and ``distributed_slack`` / ``all_components`` are ignored.
        write_results: Write the solution onto the model (default) or leave the
            model untouched.

    Returns:
        A :class:`LoadFlowResult`.

    Raises:
        ImportError: if pypowsybl is not installed.
        ValueError: if the model fails the pre-flight checks (see
            :func:`to_powsybl`).
    """
    pp = _pp()
    net = to_powsybl(model)
    if parameters is None:
        mode = pp.loadflow.ComponentMode.ALL_CONNECTED if all_components else pp.loadflow.ComponentMode.MAIN_CONNECTED
        parameters = pp.loadflow.Parameters(
            distributed_slack=distributed_slack,
            read_slack_bus=True,
            write_slack_bus=False,
            component_mode=mode,
        )
    runner = pp.loadflow.run_dc if dc else pp.loadflow.run_ac
    components = runner(net, parameters=parameters)
    result = _collect_result(model, net, components, dc=dc)
    if write_results:
        _write_solution(model, result)
    return result


def _collect_result(model: NetworkModel, net, components: List[Any], dc: bool = False) -> LoadFlowResult:
    """Read the solved state of ``net`` into a :class:`LoadFlowResult` keyed by PECANET names.

    IIDM reports injections in the receptor (load) sign convention, so generator
    powers are negated to make generation positive; loads are left as consumed.
    After a DC run (``dc=True``) the NaN voltage magnitudes and reactive powers
    of solved elements are replaced by the DC assumptions. Finally the slack-bus
    generation is corrected with :func:`_assign_slack_generation`.
    """
    view_ids = bus_view_ids(net)
    name_of_view_id = {view_id: name for name, view_id in view_ids.items()}

    main = components[0] if components else None
    calculated = [c for c in components if c.status.name != NOT_CALCULATED_STATUS]
    converged = bool(calculated) and all(c.status.name == "CONVERGED" for c in calculated)
    status = main.status.name if main is not None else "NO_CALCULATION"
    iterations = int(main.iteration_count) if main is not None else 0
    reference_bus = name_of_view_id.get(main.reference_bus_id) if main is not None else None
    slack_buses = [
        name_of_view_id.get(s.id, s.id) for c in components for s in c.slack_bus_results
    ]
    slack_mismatch = (
        float(main.slack_bus_results[0].active_power_mismatch)
        if main is not None and main.slack_bus_results
        else float("nan")
    )

    bus_names = [b.name for b in model.buses]
    bb = net.get_bus_breaker_view_buses()
    base_kv = pd.Series({b.name: b.base_kV for b in model.buses}, dtype=float)
    buses = pd.DataFrame(index=pd.Index(bus_names, name="bus"))
    buses["v_kV"] = bb["v_mag"].reindex(bus_names).astype(float).values
    buses["v_pu"] = buses["v_kV"] / base_kv.reindex(bus_names).values
    buses["angle_deg"] = bb["v_angle"].reindex(bus_names).astype(float).values

    # reindex() keeps the columns of an element type even when the model has none
    # of it, so the frames below have the same columns and dtypes when empty.
    line_names = [line.name for line in model.lines]
    lines = pd.DataFrame(index=pd.Index(line_names, name="line"))
    ln = net.get_lines().reindex(line_names)
    lines["p1_MW"] = ln["p1"].astype(float).values
    lines["q1_MVAr"] = ln["q1"].astype(float).values
    lines["p2_MW"] = ln["p2"].astype(float).values
    lines["q2_MVAr"] = ln["q2"].astype(float).values
    lines["p_loss_MW"] = lines["p1_MW"] + lines["p2_MW"]

    gen_names = [u.name for u in model.generator_units]
    generators = pd.DataFrame(index=pd.Index(gen_names, name="unit"))
    g = net.get_generators().reindex(gen_names)
    generators["p_MW"] = -g["p"].astype(float).values
    generators["q_MVAr"] = -g["q"].astype(float).values

    load_names = [u.name for u in model.load_units]
    loads = pd.DataFrame(index=pd.Index(load_names, name="unit"))
    ld = net.get_loads().reindex(load_names)
    loads["p_MW"] = ld["p"].astype(float).values
    loads["q_MVAr"] = ld["q"].astype(float).values

    if dc:
        solved = buses["angle_deg"].notna()
        buses.loc[solved, "v_pu"] = DC_FLAT_VOLTAGE_PU
        buses.loc[solved, "v_kV"] = DC_FLAT_VOLTAGE_PU * base_kv.reindex(bus_names)[solved.values]
        lines.loc[lines["p1_MW"].notna(), ["q1_MVAr", "q2_MVAr"]] = DC_REACTIVE_POWER_MVAR
        generators.loc[generators["p_MW"].notna(), "q_MVAr"] = DC_REACTIVE_POWER_MVAR
        loads.loc[loads["p_MW"].notna(), "q_MVAr"] = DC_REACTIVE_POWER_MVAR

    _assign_slack_generation(model, slack_buses, lines, generators, loads)

    return LoadFlowResult(
        converged=converged,
        status=status,
        iterations=iterations,
        reference_bus=reference_bus,
        slack_buses=slack_buses,
        slack_mismatch_MW=slack_mismatch,
        components=list(components),
        buses=buses,
        lines=lines,
        generators=generators,
        loads=loads,
        network=net,
    )


def _assign_slack_generation(
    model: NetworkModel,
    slack_buses: List[str],
    lines: pd.DataFrame,
    generators: pd.DataFrame,
    loads: pd.DataFrame,
) -> None:
    """Make the generators of each slack bus supply the slack-bus power balance.

    OpenLoadFlow reports a generator's active power as its set-point and leaves
    the slack-bus mismatch (losses plus any imbalance) in
    ``slack_bus_results[].active_power_mismatch`` unless the slack is
    distributed. Physically that power comes out of the slack bus, so the
    generation of a slack bus is recomputed from the bus power balance — the
    sum of the active power entering its lines plus its loads — which holds
    exactly for the solved state. The difference to the reported generation is
    shared among the bus's generator units in proportion to their ``max_p``
    (OpenLoadFlow's default participation rule, see
    :func:`generator_limits`), or equally when no unit has positive headroom.
    A slack bus without generators is left as is (its mismatch stays in
    :attr:`LoadFlowResult.slack_mismatch_MW`) with a warning. ``lines``,
    ``generators`` and ``loads`` are modified in place.
    """
    endpoints = {line.name: model.line_endpoints(line.name) for line in model.lines}
    for bus_name in dict.fromkeys(slack_buses):  # unique, order preserved
        bus = model.get_bus(bus_name)
        if not bus.generators:
            logger.warning(
                "slack bus '%s' of NetworkModel '%s' has no generator unit to absorb the slack mismatch",
                bus_name, model.name,
            )
            continue
        balance = 0.0
        for line_name, (u, v) in endpoints.items():
            if u == bus_name:
                balance += float(lines.loc[line_name, "p1_MW"])
            if v == bus_name:
                balance += float(lines.loc[line_name, "p2_MW"])
        for unit in bus.loads:
            balance += float(loads.loc[unit.name, "p_MW"])
        if np.isnan(balance):
            continue  # component not solved
        names = [unit.name for unit in bus.generators]
        extra = balance - float(generators.loc[names, "p_MW"].sum())
        weights = np.array([generator_limits(unit, bus)[1] for unit in bus.generators], dtype=float)
        if weights.sum() > 0:
            shares = weights / weights.sum()
        else:
            shares = np.full(len(names), 1.0 / len(names))
        generators.loc[names, "p_MW"] = generators.loc[names, "p_MW"].values + extra * shares


def _write_solution(model: NetworkModel, result: LoadFlowResult) -> None:
    """Write ``result`` onto the model's ``solution`` slots.

    Previous solutions are discarded first. If the load flow did not converge,
    nothing is written (every ``solution`` stays ``None``) so that a diverged
    iterate cannot be mistaken for a solution; the raw values remain available
    in the result's DataFrames. An element whose row contains a NaN (not part of
    the solved component) gets ``solution=None``.
    """
    model.clear_solution()
    if not result.converged:
        return

    def row_or_none(frame: pd.DataFrame, name: str) -> Optional[pd.Series]:
        if name not in frame.index:
            return None
        row = frame.loc[name]
        return None if row.isna().any() else row

    for bus in model.buses:
        row = row_or_none(result.buses, bus.name)
        if row is not None:
            bus.solution = BusSolution(v_pu=float(row["v_pu"]), angle_deg=float(row["angle_deg"]), v_kV=float(row["v_kV"]))
        for unit in bus.generators:
            row = row_or_none(result.generators, unit.name)
            if row is not None:
                unit.solution = InjectionSolution(p_MW=float(row["p_MW"]), q_MVAr=float(row["q_MVAr"]))
        for unit in bus.loads:
            row = row_or_none(result.loads, unit.name)
            if row is not None:
                unit.solution = InjectionSolution(p_MW=float(row["p_MW"]), q_MVAr=float(row["q_MVAr"]))
    for line in model.lines:
        row = row_or_none(result.lines, line.name)
        if row is not None:
            line.solution = BranchSolution(
                p1_MW=float(row["p1_MW"]), q1_MVAr=float(row["q1_MVAr"]),
                p2_MW=float(row["p2_MW"]), q2_MVAr=float(row["q2_MVAr"]),
            )
