"""
Circuit sanity checker for detecting common electrical circuit topology issues.

This module provides comprehensive sanity checks for electrical circuits represented
as NetworkX graphs, using efficient NetworkX subgraph filtering methods. It also
finds the dependent states of a topology: inductor currents fixed by inductor cut
sets and capacitor voltages fixed by capacitor loops
(:meth:`CircuitSanityChecker.get_state_dependencies`).
"""

import logging
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Set, Tuple
import networkx as nx
from pecanet.electrical.components import (
    Component,
    VoltageSource,
    CurrentSource,
    Inductor,
    Capacitor,
    ElectricalJunction,
)
from pecanet.electrical.model import ElectricalModel

class CircuitTopologyError(Exception):
    """Exception raised for circuit topology errors."""
    pass


class InductorCutSet(NamedTuple):
    """KCL of an island of the inductor analysis: ``sum(coefficients[L] * i_L) = 0``.

    An island is a connected node set of the circuit without its inductors,
    current sources and open circuits (:meth:`CircuitSanityChecker._inductor_analysis`);
    only inductors cross its boundary, so its KCL holds inductor currents only.

    Attributes:
        phase: Phase of the inductor currents.
        nodes: Nodes of the island (sorted).
        coefficients: Inductor name -> ``+1`` for a current that leaves the island
            (the inductor's ``p`` terminal inside it), ``-1`` for one that enters it.
    """

    phase: int
    nodes: Tuple[Any, ...]
    coefficients: Dict[str, float]


class CapacitorCycle(NamedTuple):
    """KVL of a loop of capacitors: ``sum(coefficients[C] * v_C) = 0``.

    The loop is closed by a capacitor that is no edge of the spanning forest of
    the capacitor graph (a link, ``dependent``) and runs through forest
    capacitors and short circuits (:meth:`CircuitSanityChecker._capacitor_analysis`).
    A short-circuited capacitor is a loop of itself: ``v_C = 0``.

    Attributes:
        phase: Phase of the capacitor voltages.
        dependent: Name of the link capacitor, whose voltage the loop determines.
        coefficients: Capacitor name -> ``+1`` or ``-1``, the sign of its voltage
            going round the loop in the direction of the link (from its ``p`` to
            its ``n`` terminal); the link has ``+1``.
    """

    phase: int
    dependent: str
    coefficients: Dict[str, float]


class StateDependencies(NamedTuple):
    """Dependent states of a topology (:meth:`CircuitSanityChecker.get_state_dependencies`).

    Attributes:
        dependent: One entry per state entry (state items x phases, item-major:
            the order of the ODE states): True for a dependent inductor current
            or capacitor voltage.
        cut_sets: One KCL row per independent island of the inductor analysis;
            together they determine the dependent inductor currents.
        cycles: One KVL row per dependent capacitor; together they determine the
            dependent capacitor voltages.
    """

    dependent: List[bool]
    cut_sets: List[InductorCutSet]
    cycles: List[CapacitorCycle]


class _InductorAnalysis(NamedTuple):
    """Result of :meth:`CircuitSanityChecker._inductor_analysis` for the modes of one phase.

    Attributes:
        dependent: Names of the dependent inductors (the tree of the merged islands).
        cut_sets: ``(island nodes, coefficients)`` of every independent island.
        errors: Messages of the current sources between two islands.
        n_components: Connected components of the current-carrying circuit (``p``).
        n_islands: Islands (``p'``).
    """

    dependent: List[str]
    cut_sets: List[Tuple[Tuple[Any, ...], Dict[str, float]]]
    errors: List[str]
    n_components: int
    n_islands: int


class _CapacitorAnalysis(NamedTuple):
    """Result of :meth:`CircuitSanityChecker._capacitor_analysis` for the modes of one phase.

    Attributes:
        dependent: Names of the dependent capacitors (the links of the forest).
        cycles: ``(link capacitor, coefficients)`` of every capacitor loop.
        errors: Messages of the voltage sources in loops.
        n_loops: Independent loops of the merged capacitor graph (``k_c``).
    """

    dependent: List[str]
    cycles: List[Tuple[str, Dict[str, float]]]
    errors: List[str]
    n_loops: int

class _UnionFind:
    """Disjoint sets of hashable items (union-find with path halving)."""

    def __init__(self, items: Iterable[Any]):
        """Start with one set per item."""
        self._parent = {item: item for item in items}

    def find(self, item: Any) -> Any:
        """The root of the set that holds ``item``."""
        parent = self._parent
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(self, item_a: Any, item_b: Any) -> bool:
        """Join the sets of ``item_a`` and ``item_b``; False if they are one set already."""
        root_a, root_b = self.find(item_a), self.find(item_b)
        if root_a == root_b:
            return False
        self._parent[root_a] = root_b
        return True


class CircuitSanityChecker:
    """
    Performs comprehensive sanity checks on electrical circuit graphs.
    Uses NetworkX subgraph filtering for efficient path analysis.

    The checks that depend on the component modes run per phase, because a
    diode has a conduction mode per phase (:meth:`phase_groups`). Phases whose
    components are in the same modes share one run; a message names the phases
    it applies to when that is not all of them.

    Inductor currents that the topology makes dependent (an inductor without
    current path, inductors in series) are found by one graph analysis
    (:meth:`_inductor_analysis`), which also finds the current sources without
    a current path other than through inductors and current sources. Its dual
    (:meth:`_capacitor_analysis`) finds the dependent capacitor voltages (a
    short-circuited capacitor, capacitors in parallel) and the voltage sources
    in loops of voltage sources, capacitors and short circuits.
    """
    
    def __init__(self, model: ElectricalModel):
        """
        Initialize the sanity checker for an electrical model.

        Args:
            model: ElectricalModel to analyze (its graph is not modified).
        """
        self.model = model
        self.warnings = []
        self.errors = []
        # Results of _carrying_components(), _inductor_analysis() and
        # _capacitor_analysis() per phase signature (the component modes of a phase)
        self._carrying_memo: Dict[Tuple, List[Set[Any]]] = {}
        self._inductor_memo: Dict[Tuple, _InductorAnalysis] = {}
        self._capacitor_memo: Dict[Tuple, _CapacitorAnalysis] = {}
        self._ground: Optional[Set[Any]] = None

    @property
    def n_phases(self) -> int:
        """Number of phases of the model."""
        return int(getattr(self.model, "n_phases", 1) or 1)

    def _components(self) -> List[Component]:
        """Components of the graph, in edge order."""
        return [data.get("component") for _, _, data in self.model.graph.edges(data=True) if data.get("component")]

    def _phase_signature(self, phase: Optional[int]) -> Tuple:
        """Open/short state of every component in ``phase``: phases with equal signatures have one topology."""
        return tuple(
            (component.is_open_circuit(phase), component.is_short_circuit(phase)) for component in self._components()
        )

    def _ground_nodes(self) -> Set[Any]:
        """Nodes whose junction is a ground node (computed once per checker)."""
        if self._ground is None:
            self._ground = {
                node for node, data in self.model.graph.nodes(data=True)
                if isinstance(data.get("junction"), ElectricalJunction) and data["junction"].is_ground
            }
        return self._ground

    def _carrying_components(self, phase: Optional[int]) -> List[Set[Any]]:
        """Connected components (node sets) of the current-carrying circuit in ``phase``.

        The current-carrying circuit is the graph of the components that are not
        open circuits in ``phase`` (``None``: not open in every phase). Shared by
        the floating-node check, :meth:`detect_islands` and
        :meth:`_inductor_analysis`; memoized per phase signature.
        """
        signature = (phase is None,) + self._phase_signature(phase)
        cached = self._carrying_memo.get(signature)
        if cached is None:
            carrying = nx.MultiGraph()
            carrying.add_nodes_from(self.model.graph.nodes())
            for node_a, node_b, data in self.model.graph.edges(data=True):
                component = data.get("component")
                if component is not None and not component.is_open_circuit(phase):
                    carrying.add_edge(node_a, node_b)
            cached = [set(nodes) for nodes in nx.connected_components(carrying)]
            self._carrying_memo[signature] = cached
        return cached

    def phase_groups(self) -> List[Tuple[int, List[int]]]:
        """Phases grouped by the modes of their components.

        Returns:
            One ``(representative phase, phases)`` pair per distinct topology, in
            phase order; a single group for a model whose components have the same
            mode in every phase.
        """
        groups: Dict[Tuple, Tuple[int, List[int]]] = {}
        for phase in range(self.n_phases):
            group = groups.setdefault(self._phase_signature(phase), (phase, []))
            group[1].append(phase)
        return list(groups.values())

    def _phase_label(self, phases: List[int]) -> str:
        """Suffix naming ``phases`` in a message; empty when they are all phases of the model."""
        if len(phases) == self.n_phases:
            return ""
        names = list(getattr(self.model, "phase_names", None) or [])
        labels = [names[phase] if phase < len(names) and names[phase] else str(phase) for phase in phases]
        return f" in phase {', '.join(labels)}"
        
    def check_all(self, raise_on_error: bool = True) -> Dict[str, List[str]]:
        """
        Run all sanity checks on the circuit.
        
        Args:
            raise_on_error: If True, raise exception on first error found
            
        Returns:
            Dictionary with 'errors' and 'warnings' lists
        """
        self.warnings.clear()
        self.errors.clear()

        # Run all checks (ground check first since others depend on it); the
        # mode-dependent checks once per group of phases with the same modes.
        self._check_ground_node()
        for phase, phases in self.phase_groups():
            errors, warnings = len(self.errors), len(self.warnings)
            self._check_inductor_cut_sets(phase)
            self._check_capacitor_cycles(phase)
            self._check_floating_nodes(phase)
            label = self._phase_label(phases)
            if label:
                self.errors[errors:] = [f"{message}{label}" for message in self.errors[errors:]]
                self.warnings[warnings:] = [f"{message}{label}" for message in self.warnings[warnings:]]
        
        result = {
            'errors': self.errors.copy(),
            'warnings': self.warnings.copy()
        }
        
        if self.errors and raise_on_error:
            error_msg = "Circuit topology errors found:\n" + "\n".join(self.errors)
            raise CircuitTopologyError(error_msg)
            
        return result
    
    def _check_ground_node(self):
        """Check that the circuit has at least one ground reference node."""
        if not self._ground_nodes():
            self.errors.append(
                "Circuit has no ground reference node. "
                "At least one ground node is required for circuit analysis."
            )

    def _check_floating_nodes(self, phase: int = 0):
        """Check for nodes that are not connected to ground (through current paths in ``phase``)."""
        ground_nodes = self._ground_nodes()
        if not ground_nodes:
            # No ground - this is now caught by _check_ground_node()
            return
        floating_nodes = set().union(
            *(nodes for nodes in self._carrying_components(phase) if not nodes & ground_nodes)
        )

        if floating_nodes:
            self.warnings.append(
                f"Floating nodes detected (not connected to ground): {sorted(floating_nodes)}"
            )
    
    def _inductor_analysis(self, phase: int = 0) -> _InductorAnalysis:
        """Dependent inductor currents in the modes of ``phase`` (memoized per phase signature).

        1. The components that are not open circuits form the current-carrying
           circuit; ``p`` is the number of its connected components.
        2. Without its inductors and current sources it falls apart into the
           islands, the ``p'`` connected components of that subgraph ``H``.
        3. Merging every island into one node leaves a graph of ``p'`` nodes
           whose edges are the inductors and current sources. The KCL of an
           island holds the currents of the inductors and current sources that
           cross its boundary, and nothing else.
        4. A current source between two different islands has a current path
           only through inductors and current sources, or none: its current
           would fix theirs. That is a topology error (:meth:`_current_source_error`).
        5. A spanning forest of the merged graph: its inductors (the tree edges)
           are the dependent ones, ``p' - p`` of them. The inductors are added in
           reverse model order, so that of a set of dependent inductors the first
           one in the model stays independent.
        6. The KCL of every island except one per connected component of the
           merged graph (the one with a ground node, else the first) is a cut set.
           These rows are independent and determine the dependent currents from
           the independent ones.

        Args:
            phase: Phase whose component modes count.

        Returns:
            The :class:`_InductorAnalysis` of the phase.

        Raises:
            RuntimeError: If the forest does not have ``p' - p`` inductors (an
                internal inconsistency; current-source errors excepted).
        """
        signature = self._phase_signature(phase)
        cached = self._inductor_memo.get(signature)
        if cached is not None:
            return cached
        graph = self.model.graph
        rest = nx.Graph()  # H: without inductors, current sources and open circuits
        rest.add_nodes_from(graph.nodes())
        inductors: List[Tuple[Any, Any, Component]] = []
        sources: List[Tuple[Any, Any, Component]] = []
        for node_a, node_b, data in graph.edges(data=True):
            component = data.get("component")
            if component is None or component.is_open_circuit(phase):
                continue
            if isinstance(component, Inductor):
                inductors.append((node_a, node_b, component))
            elif isinstance(component, CurrentSource):
                sources.append((node_a, node_b, component))
            else:
                rest.add_edge(node_a, node_b)
        n_components = len(self._carrying_components(phase))
        islands = [frozenset(nodes) for nodes in nx.connected_components(rest)]
        island_of = {node: index for index, nodes in enumerate(islands) for node in nodes}

        errors: List[str] = []
        for node_a, node_b, source in sources:
            if island_of[node_a] != island_of[node_b]:
                message = self._current_source_error(source, node_a, node_b, inductors, sources, island_of)
                if message not in errors:
                    errors.append(message)

        # Spanning forest of the merged islands
        forest = _UnionFind(range(len(islands)))
        dependent = [
            inductor.name
            for node_a, node_b, inductor in reversed(inductors)
            if forest.union(island_of[node_a], island_of[node_b])
        ]
        if not errors and len(dependent) != len(islands) - n_components:
            raise RuntimeError(
                f"Inductor analysis: {len(dependent)} dependent inductors, expected p' - p = "
                f"{len(islands)} - {n_components}"
            )

        ground = self._ground_nodes()
        members: Dict[int, List[int]] = {}
        for index in range(len(islands)):
            members.setdefault(forest.find(index), []).append(index)
        cut_sets: List[Tuple[Tuple[Any, ...], Dict[str, float]]] = []
        for group in members.values():
            if len(group) == 1:
                continue
            reference = next((index for index in group if islands[index] & ground), group[0])
            for index in group:
                if index == reference:
                    continue
                coefficients: Dict[str, float] = {}
                for node_a, node_b, inductor in inductors:
                    leaves, enters = island_of[node_a] == index, island_of[node_b] == index
                    if leaves != enters:
                        coefficients[inductor.name] = coefficients.get(inductor.name, 0.0) + (1.0 if leaves else -1.0)
                cut_sets.append((tuple(sorted(islands[index], key=str)), coefficients))

        analysis = _InductorAnalysis(dependent, cut_sets, errors, n_components, len(islands))
        self._inductor_memo[signature] = analysis
        return analysis

    @staticmethod
    def _current_source_error(
        source: Component,
        node_a: Any,
        node_b: Any,
        inductors: List[Tuple[Any, Any, Component]],
        sources: List[Tuple[Any, Any, Component]],
        island_of: Dict[Any, int],
    ) -> str:
        """Message for a current source between two islands (see :meth:`_inductor_analysis`).

        Without the source, its islands are either not connected at all (the
        source is in open circuit) or only through current sources (series
        current sources) or through inductors (its current would fix the
        inductor currents).
        """
        merged = nx.MultiGraph()
        merged.add_nodes_from(set(island_of.values()))
        for other_a, other_b, component in inductors + sources:
            if component is not source and island_of[other_a] != island_of[other_b]:
                merged.add_edge(island_of[other_a], island_of[other_b], component=component)
        island_a, island_b = island_of[node_a], island_of[node_b]
        if not nx.has_path(merged, island_a, island_b):
            return (
                f"Current source '{source.name}' is in open circuit "
                f"(no current path between nodes {node_a}-{node_b})"
            )
        path = nx.shortest_path(merged, island_a, island_b)
        on_path = [
            next(iter(merged.get_edge_data(first, second).values()))["component"]
            for first, second in zip(path, path[1:])
        ]
        path_inductors = [component.name for component in on_path if isinstance(component, Inductor)]
        if path_inductors:
            return (
                f"Current source '{source.name}' has a current path only through inductors and current sources "
                f"({[component.name for component in on_path]}): its current would fix the current of "
                f"{path_inductors} (a dependent inductor current driven by an input)"
            )
        names = sorted({source.name} | {component.name for component in on_path})
        return (
            f"Current sources {names} connected in series "
            f"(series current sources are not allowed regardless of current values)"
        )

    def _check_inductor_cut_sets(self, phase: int = 0):
        """Current sources in inductor cut sets (errors) and dependent inductor currents (warnings) in ``phase``.

        See :meth:`_inductor_analysis`. A cut set of one inductor is an inductor
        without current path: its current is held at zero.
        """
        analysis = self._inductor_analysis(phase)
        self.errors.extend(analysis.errors)
        dependent = set(analysis.dependent)
        for nodes, coefficients in analysis.cut_sets:
            names = sorted(coefficients)
            if len(names) == 1:
                self.warnings.append(
                    f"Inductor '{names[0]}' is in open circuit (it is the only current path of nodes {list(nodes)}): "
                    f"its current is held at i_L = 0 (dependent state). "
                    f"Check for current discontinuities in initial conditions."
                )
            else:
                self.warnings.append(
                    f"Inductors {names} form a cut set (the KCL of nodes {list(nodes)}): "
                    f"dependent states {sorted(dependent.intersection(names))}"
                )

    def _capacitor_analysis(self, phase: int = 0) -> _CapacitorAnalysis:
        """Dependent capacitor voltages in the modes of ``phase`` (memoized per phase signature).

        1. ``H`` holds the capacitors, the voltage sources and the components that
           are short circuits in ``phase``, as a separate graph: the circuit graph
           itself is not modified.
        2. The nodes that short circuits connect are merged into one node and the
           short circuits dropped; capacitors and voltage sources between merged
           nodes become self-loops.
        3. ``H`` has ``k_c = m_c - n_c' + p_c'`` independent loops (``m_c``
           capacitors and voltage sources, ``n_c'`` nodes and ``p_c'`` connected
           components after merging).
        4. For ``k_c > 0``, a spanning forest of ``H``: voltage sources first, then
           the capacitors in model order, so that of a set of dependent capacitors
           the first one in the model stays independent.
        5. Every voltage source must be a bridge of ``H``. One in a loop is a
           topology error (:meth:`_voltage_source_loop_error`): a self-loop (the
           source is short-circuited), a loop of voltage sources only (sources in
           parallel), or a loop with capacitors (its KVL would fix their voltages).
           The voltage sources are bridges otherwise and close no loop.
        6. The links of the forest are the capacitors with dependent voltages; each
           closes one loop through the forest, whose KVL (``CapacitorCycle``)
           determines its voltage from the others. A short-circuited capacitor is
           a self-loop: ``v_C = 0``.

        Args:
            phase: Phase whose component modes count.

        Returns:
            The :class:`_CapacitorAnalysis` of the phase.

        Raises:
            RuntimeError: If the forest does not leave ``k_c`` links (an internal
                inconsistency).
        """
        signature = self._phase_signature(phase)
        cached = self._capacitor_memo.get(signature)
        if cached is not None:
            return cached
        graph = self.model.graph
        merged = _UnionFind(graph.nodes())  # over a copy of the node ids
        sources: List[Tuple[Any, Any, Component]] = []
        capacitors: List[Tuple[Any, Any, Component]] = []
        for node_a, node_b, data in graph.edges(data=True):
            component = data.get("component")
            if component is None:
                continue
            if isinstance(component, VoltageSource):
                sources.append((node_a, node_b, component))
            elif isinstance(component, Capacitor):
                capacitors.append((node_a, node_b, component))
            elif component.is_short_circuit(phase):
                merged.union(node_a, node_b)
        edges = [(node_a, node_b, merged.find(node_a), merged.find(node_b), component)
                 for node_a, node_b, component in sources + capacitors]
        h_graph = nx.MultiGraph()
        h_graph.add_nodes_from({merged.find(node) for node in graph.nodes()})
        h_graph.add_edges_from((root_a, root_b) for _, _, root_a, root_b, _ in edges)
        n_loops = len(edges) - h_graph.number_of_nodes() + nx.number_connected_components(h_graph)
        if n_loops == 0:
            analysis = _CapacitorAnalysis([], [], [], 0)
            self._capacitor_memo[signature] = analysis
            return analysis

        forest = nx.Graph()
        forest.add_nodes_from(h_graph.nodes())
        trees = _UnionFind(h_graph.nodes())
        links = []
        for node_a, node_b, root_a, root_b, component in edges:  # voltage sources first
            if trees.union(root_a, root_b):
                forest.add_edge(root_a, root_b, component=component, p=root_a)
            else:
                links.append((node_a, node_b, root_a, root_b, component))
        if len(links) != n_loops:
            raise RuntimeError(f"Capacitor analysis: {len(links)} links, expected k_c = {n_loops}")

        errors: List[str] = []
        dependent: List[str] = []
        cycles: List[Tuple[str, Dict[str, float]]] = []
        for node_a, node_b, root_a, root_b, link in links:
            loop: List[Tuple[Component, float]] = [(link, 1.0)]
            path = nx.shortest_path(forest, root_b, root_a) if root_a != root_b else [root_a]
            for first, second in zip(path, path[1:]):
                data = forest.edges[first, second]
                loop.append((data["component"], 1.0 if data["p"] == first else -1.0))
            if any(isinstance(component, VoltageSource) for component, _ in loop):
                message = self._voltage_source_loop_error(loop, node_a, node_b)
                if message not in errors:
                    errors.append(message)
                continue
            coefficients: Dict[str, float] = {}
            for component, sign in loop:
                coefficients[component.name] = coefficients.get(component.name, 0.0) + sign
            dependent.append(link.name)
            cycles.append((link.name, coefficients))

        analysis = _CapacitorAnalysis(dependent, cycles, errors, n_loops)
        self._capacitor_memo[signature] = analysis
        return analysis

    @staticmethod
    def _voltage_source_loop_error(loop: List[Tuple[Component, float]], node_a: Any, node_b: Any) -> str:
        """Message for a loop of the capacitor analysis that holds a voltage source (see :meth:`_capacitor_analysis`).

        Args:
            loop: ``(component, sign)`` of the loop, the link first.
            node_a: ``p`` terminal of the link.
            node_b: ``n`` terminal of the link.
        """
        sources = sorted(component.name for component, _ in loop if isinstance(component, VoltageSource))
        loop_capacitors = sorted(component.name for component, _ in loop if isinstance(component, Capacitor))
        if len(loop) == 1:
            return (
                f"Voltage source '{sources[0]}' is short-circuited "
                f"(nodes {node_a}-{node_b} connected by short circuit path)"
            )
        if not loop_capacitors:
            return (
                f"Voltage sources {sources} connected in parallel "
                f"(parallel voltage sources are not allowed regardless of voltage values)"
            )
        return (
            f"Voltage source(s) {sources} in a loop with capacitors {loop_capacitors} (and short circuits): "
            f"its KVL would fix the capacitor voltages (a dependent capacitor voltage driven by an input)"
        )

    def _check_capacitor_cycles(self, phase: int = 0):
        """Voltage sources in capacitor loops (errors) and dependent capacitor voltages (warnings) in ``phase``.

        See :meth:`_capacitor_analysis`. A loop of one capacitor is a
        short-circuited capacitor: its voltage is held at zero.
        """
        analysis = self._capacitor_analysis(phase)
        self.errors.extend(analysis.errors)
        for name, coefficients in analysis.cycles:
            if len(coefficients) == 1:
                self.warnings.append(
                    f"Capacitor '{name}' is in short circuit (its terminals are connected by a short circuit "
                    f"path): its voltage is held at v_C = 0 (dependent state)."
                )
            else:
                self.warnings.append(
                    f"Capacitors {sorted(coefficients)} form a loop (KVL): '{name}' is a dependent state"
                )

    def get_state_dependencies(self) -> StateDependencies:
        """Dependent states of the current modes and the equations that determine them.

        Runs :meth:`_inductor_analysis` and :meth:`_capacitor_analysis` for every
        phase (a diode has a mode per phase). The topology errors they find
        (current sources in inductor cut sets, voltage sources in capacitor loops)
        are not reported here (:meth:`check_all` does).

        Returns:
            The :class:`StateDependencies`, with one ``dependent`` entry per state
            entry (state items x phases, item-major).
        """
        if not getattr(self.model, "initialized", False):
            self.model.initialize()
        n_phases = self.n_phases
        state_items = self.model.components.state_items
        position = {component.name: index for index, component in enumerate(state_items)}
        dependent = [False] * (len(state_items) * n_phases)
        cut_sets: List[InductorCutSet] = []
        cycles: List[CapacitorCycle] = []
        for phase in range(n_phases):
            inductors = self._inductor_analysis(phase)
            capacitors = self._capacitor_analysis(phase)
            for name in inductors.dependent + capacitors.dependent:
                dependent[position[name] * n_phases + phase] = True
            cut_sets.extend(InductorCutSet(phase, nodes, coefficients) for nodes, coefficients in inductors.cut_sets)
            cycles.extend(CapacitorCycle(phase, name, coefficients) for name, coefficients in capacitors.cycles)
        return StateDependencies(dependent, cut_sets, cycles)

    def detect_islands(self, phase: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Detect electrical islands (circuit sections not connected to ground).

        Args:
            phase: Phase whose component modes define the current paths (a diode
                has a mode per phase); ``None`` treats a component as open only if
                it is open in every phase.

        An island is a group of nodes that:
        - Are connected to each other through current-carrying paths
        - Are NOT connected to any ground node through current-carrying paths

        For each island, this method identifies:
        - Nodes in the island
        - Components internal to the island (both terminals in island)
        - Components on the boundary (connecting island to external circuit)

        Boundary components are typically open circuits (open switches, blocking diodes)
        that prevent current flow between the island and the rest of the circuit.

        Returns:
            List of dictionaries, each containing:
            - 'island_id': Integer ID for the island (0-indexed)
            - 'nodes': Set of node IDs in the island
            - 'node_count': Number of nodes in the island
            - 'internal_components': List of (source, target, component) tuples for components
              with both terminals in the island
            - 'boundary_components': List of (source, target, component) tuples for components
              connecting the island to external nodes or other islands

        Example:
            >>> checker = CircuitSanityChecker(model)
            >>> islands = checker.detect_islands()
            >>> for island in islands:
            >>>     print(f"Island {island['island_id']}: {island['node_count']} nodes")
            >>>     print(f"  Nodes: {island['nodes']}")
            >>>     print(f"  Boundary components:")
            >>>     for src, tgt, comp in island['boundary_components']:
            >>>         print(f"    {comp.name} ({src} -> {tgt})")
        """
        ground_nodes = self._ground_nodes()
        connected_components = self._carrying_components(phase)

        # Identify islands (components not connected to ground)
        islands = []
        island_id = 0

        for component_nodes in connected_components:
            # Check if this component is connected to ground
            if not (component_nodes & ground_nodes):  # Intersection is empty
                # This is an island - not connected to ground (a copy: the components are memoized)
                island_nodes = set(component_nodes)

                # Find internal and boundary components by examining ALL edges in original graph
                internal_components = []
                boundary_components = []

                for source, target, edge_data in self.model.graph.edges(data=True):
                    component = edge_data.get('component')
                    if not component:
                        continue

                    source_in_island = source in island_nodes
                    target_in_island = target in island_nodes

                    if source_in_island and target_in_island:
                        # Both terminals in island - internal component
                        internal_components.append((source, target, component))
                    elif source_in_island or target_in_island:
                        # One terminal in island, one outside - boundary component
                        # These are typically open circuits isolating the island
                        boundary_components.append((source, target, component))

                islands.append({
                    'island_id': island_id,
                    'nodes': island_nodes,
                    'node_count': len(island_nodes),
                    'internal_components': internal_components,
                    'boundary_components': boundary_components
                })

                island_id += 1

        return islands

    def log_results(self):
        """Log the sanity check results."""
        if self.errors:
            logging.error("Circuit topology errors:")
            for error in self.errors:
                logging.error(f"  - {error}")
        
        if self.warnings:
            logging.warning("Circuit topology warnings:")  
            for warning in self.warnings:
                logging.warning(f"  - {warning}")
        
        if not self.errors and not self.warnings:
            logging.info("Circuit topology checks passed successfully")
