"""Abstract network model for electrical power grids.

This module provides :class:`NetworkModel`, a high-level, topology-only
representation of a power grid built on a NetworkX ``MultiDiGraph`` (mirroring
:class:`~pecanet.electrical.model.ElectricalModel` and
:class:`~pecanet.control.model.ControlModel`).

The purpose of the network model is to be an *abstract* description of the grid
that can subsequently be converted into different concrete models depending on
the goal of a study, e.g.:

* an :class:`ElectricalModel` in the natural or synchronous (dq) reference frame,
* PI-section lines vs. RL lines vs. lossless lines,
* a power-flow case for `pypowsybl <https://pypowsybl.readthedocs.io>`_
  (see :mod:`pecanet.network.powsybl_adapter`, an optional dependency).

No simulation functionality is implemented here — only the data model, a
model-building API, and ``solution`` slots that a load flow fills in.

Generators and loads use a **type / unit** split:

* a :class:`Generator` (resp. :class:`Load`) is a reusable *type* — it carries the
  ``emt_system`` behaviour and nominal values (``p_n_MW`` …). It is shared by
  reference: editing a type updates every unit that references it.
* a :class:`GeneratorUnit` (resp. :class:`LoadUnit`) is the *actual device*
  connected to a bus. It has a network-unique name, references one type, and
  carries the operating set-points (``p_set_MW`` …), which default to the type's
  nominal values when left unset.

This lets the same type be connected several times, even to the same bus (each
unit has its own unique name), and removes the ambiguity of two different devices
sharing a name (unit names are unique network-wide; a type name identifies a
single type object). ``Generator``/``Load`` is called a *type* rather than a
*model* to avoid confusion with the PECANET ``Model`` hierarchy
(Network/Electrical/Control).

Transformers are intentionally *not* modelled by :class:`Line`; a line always
connects two buses at the same voltage level.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Set, Union

import networkx as nx
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from pecanet.base.model import Model

# Names must start with a letter and contain only letters, numbers and single
# underscores. This matches Model._validate_name, which also forbids the double
# underscore reserved as the IO-system path separator, so that network element
# names map cleanly onto IO-system names later. Written without look-ahead because
# pydantic v2 validates patterns with the Rust `regex` engine (no look-around):
# a letter, then any number of "optional-single-underscore + alphanumeric" groups,
# with an optional single trailing underscore — which makes "__" unmatchable.
_NAME_PATTERN = r"^[A-Za-z](?:_?[A-Za-z0-9])*_?$"

BusRef = Union["Bus", str]
LineRef = Union["Line", str]


class BusSolution(BaseModel):
    """Solved (load-flow) state of a bus.

    Written by a load-flow run (see :mod:`pecanet.network.powsybl_adapter`);
    ``None`` on a bus that has not been solved. Kept as a separate object so that
    authored data (set-points, parameters) and computed data never mix.
    """

    model_config = ConfigDict(validate_assignment=True)

    v_pu: float = Field(..., description="Voltage magnitude [p.u. of the bus base_kV]")
    angle_deg: float = Field(..., description="Voltage angle [degrees]")
    v_kV: float = Field(..., description="Voltage magnitude [kV]")


class BranchSolution(BaseModel):
    """Solved (load-flow) power flow through a branch (line).

    Side 1 is the ``from_bus`` end, side 2 the ``to_bus`` end. Flows are positive
    when entering the branch at that side, so the losses are ``p1_MW + p2_MW``.
    """

    model_config = ConfigDict(validate_assignment=True)

    p1_MW: float = Field(..., description="Active power entering at side 1 (from_bus) [MW]")
    q1_MVAr: float = Field(..., description="Reactive power entering at side 1 (from_bus) [MVAr]")
    p2_MW: float = Field(..., description="Active power entering at side 2 (to_bus) [MW]")
    q2_MVAr: float = Field(..., description="Reactive power entering at side 2 (to_bus) [MVAr]")

    @property
    def p_loss_MW(self) -> float:
        """Active-power losses in the branch ``p1_MW + p2_MW`` [MW]."""
        return self.p1_MW + self.p2_MW


class InjectionSolution(BaseModel):
    """Solved (load-flow) power of a generator or load unit.

    Sign convention follows the unit's nature: a generator's ``p_MW`` is positive
    when it *produces*, a load's ``p_MW`` is positive when it *consumes*.
    """

    model_config = ConfigDict(validate_assignment=True)

    p_MW: float = Field(..., description="Active power [MW] (generation or consumption, see class doc)")
    q_MVAr: float = Field(..., description="Reactive power [MVAr] (generation or consumption, see class doc)")


class Generator(BaseModel):
    """A generator *type* — a reusable behavioural model plus nominal values.

    A :class:`Generator` describes what *kind* of generator something is: its
    electromagnetic-transient behaviour (``emt_system``) and its nominal
    operating point (``p_n_MW`` …). One :class:`Generator` may back any number of
    :class:`GeneratorUnit` devices (the same type object attached to one or more
    buses). Because units hold a *reference* to the type, editing the type — for
    instance mutating ``emt_system`` or a nominal value — updates every unit that
    uses it.

    ``emt_system`` is deliberately a free-form ``dict`` so that *different* EMT
    representations can be stored side by side and selected later, when the
    network model is converted into an electrical/control model (e.g. a
    grid-forming VSG, a grid-following converter, or a synchronous machine)::

        Generator(name="VSG_50MW", p_n_MW=50.0, emt_system={
            "vsg": {"J": 2.0, "D": 20.0},
            "grid_following": {"kp": 0.5, "ki": 10.0},
        })

    The interpretation of ``emt_system`` is left entirely to the converter.
    """

    model_config = ConfigDict(validate_assignment=True, arbitrary_types_allowed=True)

    name: str = Field(..., pattern=_NAME_PATTERN, description="Generator-type identifier (unique in the type catalog)")
    p_n_MW: Optional[float] = Field(None, description="Nominal active power [MW]")
    q_n_MVAr: Optional[float] = Field(None, description="Nominal reactive power [MVAr]")
    v_n_pu: Optional[float] = Field(None, gt=0, description="Nominal voltage set-point [p.u. of the bus base_kV]")
    p_min_MW: Optional[float] = Field(None, description="Minimum active power [MW] (load-flow limit)")
    p_max_MW: Optional[float] = Field(None, description="Maximum active power [MW] (load-flow limit)")
    emt_system: Dict[str, Any] = Field(
        default_factory=dict,
        description="EMT model specification(s); a dict so different models can be selected later",
    )

    @model_validator(mode="after")
    def _validate_p_limits(self) -> "Generator":
        """Ensure ``p_min_MW <= p_max_MW`` when both limits are given."""
        if self.p_min_MW is not None and self.p_max_MW is not None and self.p_min_MW > self.p_max_MW:
            raise ValueError(
                f"Generator '{self.name}': p_min_MW ({self.p_min_MW}) must not exceed "
                f"p_max_MW ({self.p_max_MW})"
            )
        return self


class Load(BaseModel):
    """A load *type* — a reusable behavioural model plus nominal values.

    Mirrors :class:`Generator`: it carries the ``emt_system`` behaviour and the
    nominal consumption, and is shared by reference across :class:`LoadUnit`
    devices. See :class:`Generator` for the rationale behind the type/unit split
    and the ``emt_system`` dictionary.
    """

    model_config = ConfigDict(validate_assignment=True, arbitrary_types_allowed=True)

    name: str = Field(..., pattern=_NAME_PATTERN, description="Load-type identifier (unique in the type catalog)")
    p_n_MW: Optional[float] = Field(None, description="Nominal active power [MW]")
    q_n_MVAr: Optional[float] = Field(None, description="Nominal reactive power [MVAr]")
    emt_system: Dict[str, Any] = Field(
        default_factory=dict,
        description="EMT model specification(s); a dict so different models can be selected later",
    )


class GeneratorUnit(BaseModel):
    """The actual generator connected to a bus.

    A :class:`GeneratorUnit` is a physical device: it has a name that is unique
    across the whole network, references exactly one :class:`Generator` type, and
    is attached to exactly one bus. Its operating set-points (``p_set_MW`` …)
    default to the type's nominal values when left ``None`` — the resolved values
    are exposed as the read-only properties :attr:`p_MW`, :attr:`q_MVAr` and
    :attr:`v_pu`, which fall back to the referenced type's nominal values live (so
    editing a type's nominal updates every unit that did not override it).
    """

    model_config = ConfigDict(validate_assignment=True, arbitrary_types_allowed=True)

    name: str = Field(..., pattern=_NAME_PATTERN, description="Device identifier (unique across the network)")
    generator: Generator = Field(..., description="The generator type this unit is an instance of")
    p_set_MW: Optional[float] = Field(None, description="Active-power set-point [MW]; defaults to the type's p_n_MW")
    q_set_MVAr: Optional[float] = Field(None, description="Reactive-power set-point [MVAr]; defaults to the type's q_n_MVAr")
    v_set_pu: Optional[float] = Field(None, gt=0, description="Voltage set-point [p.u.]; defaults to the type's v_n_pu")
    solution: Optional[InjectionSolution] = Field(
        None, description="Solved power after a load flow (generation positive); None if unsolved"
    )

    @property
    def p_MW(self) -> Optional[float]:
        """Effective active-power set-point [MW] (``p_set_MW`` or the type's ``p_n_MW``)."""
        return self.p_set_MW if self.p_set_MW is not None else self.generator.p_n_MW

    @property
    def q_MVAr(self) -> Optional[float]:
        """Effective reactive-power set-point [MVAr] (``q_set_MVAr`` or the type's ``q_n_MVAr``)."""
        return self.q_set_MVAr if self.q_set_MVAr is not None else self.generator.q_n_MVAr

    @property
    def v_pu(self) -> Optional[float]:
        """Effective voltage set-point [p.u.] (``v_set_pu`` or the type's ``v_n_pu``).

        A unit with a voltage set-point (``v_pu is not None``) regulates its bus
        voltage in a load flow (a PV unit); without one it is a PQ unit that holds
        ``p_MW`` / ``q_MVAr``.
        """
        return self.v_set_pu if self.v_set_pu is not None else self.generator.v_n_pu


class LoadUnit(BaseModel):
    """The actual load connected to a bus.

    Mirrors :class:`GeneratorUnit`: a network-unique name, a reference to one
    :class:`Load` type, and set-points (``p_set_MW`` / ``q_set_MVAr``) that default
    to the type's nominal values via the resolved :attr:`p_MW` / :attr:`q_MVAr`
    properties.
    """

    model_config = ConfigDict(validate_assignment=True, arbitrary_types_allowed=True)

    name: str = Field(..., pattern=_NAME_PATTERN, description="Device identifier (unique across the network)")
    load: Load = Field(..., description="The load type this unit is an instance of")
    p_set_MW: Optional[float] = Field(None, description="Active-power set-point [MW]; defaults to the type's p_n_MW")
    q_set_MVAr: Optional[float] = Field(None, description="Reactive-power set-point [MVAr]; defaults to the type's q_n_MVAr")
    solution: Optional[InjectionSolution] = Field(
        None, description="Solved power after a load flow (consumption positive); None if unsolved"
    )

    @property
    def p_MW(self) -> Optional[float]:
        """Effective active-power set-point [MW] (``p_set_MW`` or the type's ``p_n_MW``)."""
        return self.p_set_MW if self.p_set_MW is not None else self.load.p_n_MW

    @property
    def q_MVAr(self) -> Optional[float]:
        """Effective reactive-power set-point [MVAr] (``q_set_MVAr`` or the type's ``q_n_MVAr``)."""
        return self.q_set_MVAr if self.q_set_MVAr is not None else self.load.q_n_MVAr


# A unit is any device instance that can be attached to a bus.
Unit = Union[GeneratorUnit, LoadUnit]


def _unique_objects(objects: Iterable[Any]) -> List[Any]:
    """Return ``objects`` without repeats of the *same* object, in first-seen order.

    Uniqueness is by identity, not equality: two equal but distinct type objects
    are different types, while one type object is one type whatever its name.
    """
    seen: Set[int] = set()
    unique: List[Any] = []
    for obj in objects:
        if id(obj) not in seen:
            seen.add(id(obj))
            unique.append(obj)
    return unique


class Bus(BaseModel):
    """A bus (node) in the abstract network model.

    The ``base_kV`` attribute defines the *voltage level* of the bus; only buses
    of the same voltage level may be connected by a :class:`Line`
    (see :meth:`NetworkModel.add_line`).

    A bus owns its generator and load *units*. Unit names must be unique *within*
    a bus (a generator unit and a load unit may not share a name on the same bus);
    :class:`NetworkModel` additionally enforces uniqueness across the whole
    network. Use :meth:`add_generator` / :meth:`add_load` to attach units.
    """

    model_config = ConfigDict(validate_assignment=True, arbitrary_types_allowed=True)

    name: str = Field(..., pattern=_NAME_PATTERN, description="Unique bus identifier")
    base_kV: float = Field(..., gt=0, description="Nominal voltage level [kV] (defines the voltage level)")
    base_MVA: float = Field(100.0, gt=0, description="Power base [MVA]")
    is_slack: bool = Field(False, description="Whether this bus is the slack/reference bus")
    generators: List[GeneratorUnit] = Field(default_factory=list, description="Generator units attached to this bus")
    loads: List[LoadUnit] = Field(default_factory=list, description="Load units attached to this bus")
    solution: Optional[BusSolution] = Field(None, description="Solved voltage after a load flow; None if unsolved")

    @model_validator(mode="after")
    def _validate_unique_unit_names(self) -> "Bus":
        """Ensure no two units attached to this bus share a name."""
        seen: Set[str] = set()
        for unit in (*self.generators, *self.loads):
            if unit.name in seen:
                raise ValueError(
                    f"Duplicate unit name '{unit.name}' on bus '{self.name}': "
                    "generator/load unit names must be unique within their bus"
                )
            seen.add(unit.name)
        return self

    def unit_names(self) -> Set[str]:
        """Return the set of generator and load unit names attached to this bus."""
        return {unit.name for unit in (*self.generators, *self.loads)}

    def add_generator(self, unit: GeneratorUnit) -> GeneratorUnit:
        """Attach a :class:`GeneratorUnit` to this bus.

        Raises ``ValueError`` if a unit with the same name is already attached to
        this bus.

        Args:
            unit: The generator unit to attach.

        Returns:
            The attached :class:`GeneratorUnit`.
        """
        if unit.name in self.unit_names():
            raise ValueError(f"Unit '{unit.name}' already exists on bus '{self.name}'")
        self.generators.append(unit)
        return unit

    def add_load(self, unit: LoadUnit) -> LoadUnit:
        """Attach a :class:`LoadUnit` to this bus.

        Raises ``ValueError`` if a unit with the same name is already attached to
        this bus.

        Args:
            unit: The load unit to attach.

        Returns:
            The attached :class:`LoadUnit`.
        """
        if unit.name in self.unit_names():
            raise ValueError(f"Unit '{unit.name}' already exists on bus '{self.name}'")
        self.loads.append(unit)
        return unit


class Line(BaseModel):
    """A line (edge) connecting two buses of the same voltage level.

    Electrical parameters are given *per unit length*. Total line quantities are
    the per-length value multiplied by :attr:`length_km`:

    * ``R``, ``X`` are the series resistance/reactance in **Ohm/km**,
    * ``G``, ``B`` are the shunt conductance/susceptance in **S/km**.

    This mirrors the units implied by the length being expressed in kilometres.
    No transformer behaviour is modelled here.
    """

    model_config = ConfigDict(validate_assignment=True, arbitrary_types_allowed=True)

    name: str = Field(..., pattern=_NAME_PATTERN, description="Unique line identifier")
    length_km: float = Field(..., gt=0, description="Line length [km]")
    R: float = Field(..., ge=0, description="Series resistance per length [Ohm/km]")
    X: float = Field(..., ge=0, description="Series reactance per length [Ohm/km]")
    B: float = Field(0.0, ge=0, description="Shunt susceptance per length [S/km]")
    G: float = Field(0.0, ge=0, description="Shunt conductance per length [S/km]")
    solution: Optional[BranchSolution] = Field(None, description="Solved flows after a load flow; None if unsolved")

    @property
    def r_total(self) -> float:
        """Total series resistance [Ohm] (``R * length_km``)."""
        return self.R * self.length_km

    @property
    def x_total(self) -> float:
        """Total series reactance [Ohm] (``X * length_km``)."""
        return self.X * self.length_km

    @property
    def b_total(self) -> float:
        """Total shunt susceptance [S] (``B * length_km``)."""
        return self.B * self.length_km

    @property
    def g_total(self) -> float:
        """Total shunt conductance [S] (``G * length_km``)."""
        return self.G * self.length_km

    @property
    def series_impedance(self) -> complex:
        """Total series impedance ``Z = r_total + j*x_total`` [Ohm]."""
        return complex(self.r_total, self.x_total)

    @property
    def shunt_admittance(self) -> complex:
        """Total shunt admittance ``Y = g_total + j*b_total`` [S]."""
        return complex(self.g_total, self.b_total)


class NetworkModel(Model):
    """Abstract representation of an electrical power grid.

    The grid topology is stored in a NetworkX :class:`~networkx.MultiDiGraph`:

    * each **node** carries a ``bus`` attribute (a :class:`Bus`),
    * each **edge** carries a ``line`` attribute (a :class:`Line`), keyed by the
      line name, and directed from the ``from_bus`` to the ``to_bus``.

    Generator/load *units* live on their :class:`Bus`; the generator/load *types*
    they reference are auto-collected into a per-network catalog (see
    :attr:`generator_types` / :attr:`load_types`).

    The API mirrors :class:`ElectricalModel` / :class:`ControlModel`:
    :meth:`add_bus` corresponds to ``add_node``/``add_block`` and :meth:`add_line`
    corresponds to ``add_component``/``connect``. :meth:`add_generator` /
    :meth:`add_load` attach a unit to a bus (delegating to :class:`Bus`) and
    register its type.

    Uniqueness rules:

    * **bus** and **line** names are each unique (and do not clash with one another);
    * **unit** names are unique across the whole network (generators and loads share
      one namespace) — so a unit is attached to exactly one bus;
    * a **type** name identifies a single type object: the same type may be reused
      by many units, but a *different* type object may not reuse an existing name.
      Types are tracked by identity, so renaming a type (assigning ``name``) keeps
      it a single type; :meth:`validate` re-checks that no two types share a name
      after such a rename.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    graph: nx.MultiDiGraph = Field(default_factory=nx.MultiDiGraph)

    # Registered types, tracked by identity: a type's ``name`` is a mutable field,
    # so a catalog keyed by name would go stale when a type is renamed.
    _generator_types: List[Generator] = PrivateAttr(default_factory=list)
    _load_types: List[Load] = PrivateAttr(default_factory=list)

    def __init__(self, name: str, graph: Optional[nx.MultiDiGraph] = None, **kwargs: Any):
        """Initialise the network model.

        Args:
            name: Human-readable identifier for the network model.
            graph: Optional pre-built MultiDiGraph of buses/lines. A fresh empty
                graph is created when omitted.
            **kwargs: Forwarded to the :class:`Model` base (e.g. ``submodels``).
        """
        if graph is not None:
            kwargs["graph"] = graph
        super().__init__(name=name, **kwargs)

    # ------------------------------------------------------------------
    # Name / lookup helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _bus_name(bus: BusRef) -> str:
        """Resolve a bus reference (``Bus`` instance or name) to its name string."""
        return bus.name if isinstance(bus, Bus) else str(bus)

    def _existing_bus_names(self) -> Set[str]:
        """Return the set of bus names currently present in the graph."""
        return {
            data["bus"].name
            for _, data in self.graph.nodes(data=True)
            if isinstance(data.get("bus"), Bus)
        }

    def _existing_line_names(self) -> Set[str]:
        """Return the set of line names currently present in the graph."""
        return {
            data["line"].name
            for _, _, data in self.graph.edges(data=True)
            if isinstance(data.get("line"), Line)
        }

    def _existing_unit_names(self) -> Set[str]:
        """Return the set of all generator/load unit names across every bus."""
        names: Set[str] = set()
        for bus in self.buses:
            names.update(unit.name for unit in (*bus.generators, *bus.loads))
        return names

    def _raise_if_bus_name_exists(self, name: str) -> None:
        """Ensure a bus name is unique and does not clash with a line name."""
        if name in self._existing_bus_names():
            raise ValueError(f"Bus '{name}' already exists in NetworkModel '{self.name}'")
        if name in self._existing_line_names():
            raise ValueError(f"Bus name '{name}' conflicts with an existing line in NetworkModel '{self.name}'")

    def _raise_if_line_name_exists(self, name: str) -> None:
        """Ensure a line name is unique and does not clash with a bus name."""
        if name in self._existing_line_names():
            raise ValueError(f"Line '{name}' already exists in NetworkModel '{self.name}'")
        if name in self._existing_bus_names():
            raise ValueError(f"Line name '{name}' conflicts with an existing bus in NetworkModel '{self.name}'")

    def _raise_if_unit_name_exists(self, name: str) -> None:
        """Ensure a unit name is unique across the whole network."""
        if name in self._existing_unit_names():
            raise ValueError(f"Unit '{name}' already exists in NetworkModel '{self.name}'")

    def _raise_if_type_name_taken(self, type_obj: Union[Generator, Load], known: List[Any], kind: str) -> None:
        """Raise if a *different* type in ``known`` currently has the name of ``type_obj``.

        Args:
            type_obj: The type about to be registered.
            known: The types to check against, compared by their current names.
            kind: ``"generator"`` or ``"load"``, for the error message.
        """
        for existing in known:
            if existing is not type_obj and existing.name == type_obj.name:
                raise ValueError(
                    f"A different {kind} type named '{type_obj.name}' already exists in "
                    f"NetworkModel '{self.name}'. Reuse the same type object, or choose a unique name."
                )

    def _register_type(
        self, catalog: List[Any], known: List[Any], type_obj: Union[Generator, Load], kind: str
    ) -> None:
        """Add ``type_obj`` to ``catalog`` once (by identity) after the name check.

        Args:
            catalog: The catalog to extend (``_generator_types`` or ``_load_types``).
            known: Every type of that kind in the network (catalog and unit types).
            type_obj: The type to register.
            kind: ``"generator"`` or ``"load"``, for the error message.
        """
        self._raise_if_type_name_taken(type_obj, known, kind)
        if not any(entry is type_obj for entry in catalog):
            catalog.append(type_obj)

    def _register_generator_type(self, generator: Generator) -> None:
        """Register a generator type, rejecting a *different* type that reuses its name."""
        self._register_type(self._generator_types, self.generator_types, generator, kind="generator")

    def _register_load_type(self, load: Load) -> None:
        """Register a load type, rejecting a *different* type that reuses its name."""
        self._register_type(self._load_types, self.load_types, load, kind="load")

    def _require_bus(self, name: str) -> Bus:
        """Return the :class:`Bus` with ``name`` or raise ``KeyError``."""
        if not self.graph.has_node(name):
            raise KeyError(f"Bus '{name}' not found in NetworkModel '{self.name}'")
        bus = self.graph.nodes[name].get("bus")
        if not isinstance(bus, Bus):
            raise TypeError(f"Graph node '{name}' does not contain a Bus")
        return bus

    @staticmethod
    def _raise_if_different_voltage_level(bus_a: Bus, bus_b: Bus) -> None:
        """Raise unless two buses share the same voltage level (``base_kV``)."""
        if not math.isclose(bus_a.base_kV, bus_b.base_kV, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                "Lines may only connect buses of the same voltage level: "
                f"'{bus_a.name}' ({bus_a.base_kV} kV) vs '{bus_b.name}' ({bus_b.base_kV} kV). "
                "Bridging voltage levels requires a transformer, which is not yet supported."
            )

    # ------------------------------------------------------------------
    # Model-building API
    # ------------------------------------------------------------------
    def add_bus(
        self,
        bus: BusRef,
        base_kV: Optional[float] = None,
        base_MVA: float = 100.0,
        is_slack: bool = False,
        generators: Optional[List[GeneratorUnit]] = None,
        loads: Optional[List[LoadUnit]] = None,
    ) -> Bus:
        """Add a bus to the network.

        Two calling styles are supported (mirroring ``System.add_node``):

        * by attributes: ``add_bus("B1", base_kV=110.0)`` — ``base_kV`` is required;
        * by instance: ``add_bus(Bus(name="B1", base_kV=110.0))`` — the remaining
          keyword arguments are ignored.

        Any generator/load units already attached to the bus have their names
        checked for network-wide uniqueness and their types registered. Every
        unit is checked before anything is registered, so a rejected bus leaves
        the network (including the type catalogs) unchanged.

        Args:
            bus: A :class:`Bus` instance, or a bus name string.
            base_kV: Nominal voltage level [kV]; required when ``bus`` is a name.
            base_MVA: Power base [MVA].
            is_slack: Whether the bus is the slack/reference bus.
            generators: Optional list of :class:`GeneratorUnit` on the bus.
            loads: Optional list of :class:`LoadUnit` on the bus.

        Returns:
            The :class:`Bus` that was added.
        """
        if isinstance(bus, Bus):
            bus_obj = bus
        else:
            if base_kV is None:
                raise ValueError("base_kV is required when adding a bus by name")
            bus_obj = Bus(
                name=str(bus),
                base_kV=base_kV,
                base_MVA=base_MVA,
                is_slack=is_slack,
                generators=list(generators) if generators is not None else [],
                loads=list(loads) if loads is not None else [],
            )

        self._raise_if_bus_name_exists(bus_obj.name)
        # Units carried on the bus must be unique network-wide, and their types may
        # not clash by name with the network's types or with each other. Check all
        # of them first so that a rejected bus registers nothing.
        for unit in (*bus_obj.generators, *bus_obj.loads):
            self._raise_if_unit_name_exists(unit.name)
        known_generator_types = self.generator_types
        for unit in bus_obj.generators:
            self._raise_if_type_name_taken(unit.generator, known_generator_types, kind="generator")
            known_generator_types.append(unit.generator)
        known_load_types = self.load_types
        for unit in bus_obj.loads:
            self._raise_if_type_name_taken(unit.load, known_load_types, kind="load")
            known_load_types.append(unit.load)

        for unit in bus_obj.generators:
            self._register_generator_type(unit.generator)
        for unit in bus_obj.loads:
            self._register_load_type(unit.load)
        self.graph.add_node(bus_obj.name, bus=bus_obj)
        return bus_obj

    def add_line(
        self,
        line: LineRef,
        from_bus: BusRef,
        to_bus: BusRef,
        length_km: Optional[float] = None,
        R: Optional[float] = None,
        X: Optional[float] = None,
        B: float = 0.0,
        G: float = 0.0,
    ) -> Line:
        """Add a line between two existing buses of the same voltage level.

        Two calling styles are supported (mirroring ``ElectricalModel.add_component``):

        * by attributes: ``add_line("L1", "B1", "B2", length_km=10, R=0.1, X=0.4)``
          — ``length_km``, ``R`` and ``X`` are required;
        * by instance: ``add_line(Line(name="L1", ...), "B1", "B2")``.

        Both endpoints must already be present in the network (they are not
        auto-created) so that their voltage levels can be compared.

        Args:
            line: A :class:`Line` instance, or a line name string.
            from_bus: Source bus (``Bus`` instance or name).
            to_bus: Target bus (``Bus`` instance or name).
            length_km: Line length [km]; required when ``line`` is a name.
            R: Series resistance per length [Ohm/km]; required when ``line`` is a name.
            X: Series reactance per length [Ohm/km]; required when ``line`` is a name.
            B: Shunt susceptance per length [S/km].
            G: Shunt conductance per length [S/km].

        Returns:
            The :class:`Line` that was added.
        """
        from_name = self._bus_name(from_bus)
        to_name = self._bus_name(to_bus)
        from_bus_obj = self._require_bus(from_name)
        to_bus_obj = self._require_bus(to_name)
        self._raise_if_different_voltage_level(from_bus_obj, to_bus_obj)

        if isinstance(line, Line):
            line_obj = line
        else:
            if length_km is None or R is None or X is None:
                raise ValueError("length_km, R and X are required when adding a line by name")
            line_obj = Line(name=str(line), length_km=length_km, R=R, X=X, B=B, G=G)

        self._raise_if_line_name_exists(line_obj.name)
        self.graph.add_edge(from_name, to_name, key=line_obj.name, line=line_obj)
        return line_obj

    def add_generator(self, bus: BusRef, unit: GeneratorUnit) -> GeneratorUnit:
        """Attach a :class:`GeneratorUnit` to an existing bus.

        Enforces network-wide unit-name uniqueness, registers the unit's
        :class:`Generator` type (rejecting a different type that reuses a type
        name), then delegates to :meth:`Bus.add_generator`.

        Args:
            bus: Target bus (``Bus`` instance or name).
            unit: The generator unit to attach.

        Returns:
            The attached :class:`GeneratorUnit`.
        """
        bus_obj = self._require_bus(self._bus_name(bus))
        self._raise_if_unit_name_exists(unit.name)
        self._register_generator_type(unit.generator)
        return bus_obj.add_generator(unit)

    def add_load(self, bus: BusRef, unit: LoadUnit) -> LoadUnit:
        """Attach a :class:`LoadUnit` to an existing bus.

        See :meth:`add_generator`; delegates to :meth:`Bus.add_load`.

        Args:
            bus: Target bus (``Bus`` instance or name).
            unit: The load unit to attach.

        Returns:
            The attached :class:`LoadUnit`.
        """
        bus_obj = self._require_bus(self._bus_name(bus))
        self._raise_if_unit_name_exists(unit.name)
        self._register_load_type(unit.load)
        return bus_obj.add_load(unit)

    def add_generator_type(self, generator: Generator) -> Generator:
        """Register a :class:`Generator` type in the catalog (optional pre-registration).

        Types are also auto-registered when a unit referencing them is attached; this
        method is only needed to declare a type before it is used. Raises if a
        *different* type object already uses the same name.
        """
        self._register_generator_type(generator)
        return generator

    def add_load_type(self, load: Load) -> Load:
        """Register a :class:`Load` type in the catalog (optional pre-registration).

        See :meth:`add_generator_type`.
        """
        self._register_load_type(load)
        return load

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------
    @property
    def buses(self) -> List[Bus]:
        """List of all :class:`Bus` in the network."""
        return [
            data["bus"]
            for _, data in self.graph.nodes(data=True)
            if isinstance(data.get("bus"), Bus)
        ]

    @property
    def lines(self) -> List[Line]:
        """List of all :class:`Line` in the network."""
        return [
            data["line"]
            for _, _, data in self.graph.edges(data=True)
            if isinstance(data.get("line"), Line)
        ]

    @property
    def generator_units(self) -> List[GeneratorUnit]:
        """List of all :class:`GeneratorUnit` devices across all buses."""
        return [unit for bus in self.buses for unit in bus.generators]

    @property
    def load_units(self) -> List[LoadUnit]:
        """List of all :class:`LoadUnit` devices across all buses."""
        return [unit for bus in self.buses for unit in bus.loads]

    @property
    def generator_types(self) -> List[Generator]:
        """List of the unique :class:`Generator` types (catalog + those used by units).

        Types are unique by identity, so a renamed type is still listed once.
        """
        return _unique_objects([*self._generator_types, *(unit.generator for unit in self.generator_units)])

    @property
    def load_types(self) -> List[Load]:
        """List of the unique :class:`Load` types (catalog + those used by units).

        Types are unique by identity, so a renamed type is still listed once.
        """
        return _unique_objects([*self._load_types, *(unit.load for unit in self.load_units)])

    @property
    def slack_buses(self) -> List[Bus]:
        """List of buses flagged as slack/reference (``is_slack=True``)."""
        return [bus for bus in self.buses if bus.is_slack]

    def get_bus(self, name: str) -> Bus:
        """Return the :class:`Bus` named ``name`` (raises ``KeyError`` if absent)."""
        return self._require_bus(str(name))

    def get_line(self, name: str) -> Line:
        """Return the :class:`Line` named ``name`` (raises ``KeyError`` if absent)."""
        for _, _, data in self.graph.edges(data=True):
            line = data.get("line")
            if isinstance(line, Line) and line.name == str(name):
                return line
        raise KeyError(f"Line '{name}' not found in NetworkModel '{self.name}'")

    def line_endpoints(self, name: str) -> tuple[str, str]:
        """Return the ``(from_bus, to_bus)`` names for the line named ``name``."""
        for u, v, data in self.graph.edges(data=True):
            line = data.get("line")
            if isinstance(line, Line) and line.name == str(name):
                return str(u), str(v)
        raise KeyError(f"Line '{name}' not found in NetworkModel '{self.name}'")

    def bus_of(self, unit: Union[Unit, str]) -> Bus:
        """Return the :class:`Bus` a generator/load unit is attached to.

        Args:
            unit: A :class:`GeneratorUnit` / :class:`LoadUnit`, or a unit name.

        Returns:
            The bus hosting the unit.

        Raises:
            KeyError: if no unit matches.
        """
        target_name = unit.name if isinstance(unit, (GeneratorUnit, LoadUnit)) else str(unit)
        for bus in self.buses:
            for candidate in (*bus.generators, *bus.loads):
                if candidate.name == target_name:
                    return bus
        raise KeyError(f"Unit '{target_name}' not found in NetworkModel '{self.name}'")

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def validate(self) -> None:
        """Validate the network model name, topology, and device consistency.

        Checks the model name (via :meth:`Model._validate_name`), that every line
        connects two buses of the same voltage level, that unit names are unique
        both within each bus and across the network, and that no two different
        type objects (registered in the catalog or referenced by a unit) currently
        share a name. This is the authoritative check for models built by calling
        :meth:`Bus.add_generator` / :meth:`Bus.add_load` directly (bypassing the
        network-level guards) and for types renamed after registration.
        """
        self._validate_name()
        for u, v, data in self.graph.edges(data=True):
            line = data.get("line")
            if not isinstance(line, Line):
                continue
            self._raise_if_different_voltage_level(self._require_bus(str(u)), self._require_bus(str(v)))

        unit_names: Set[str] = set()
        for bus in self.buses:
            on_bus: Set[str] = set()
            for unit in (*bus.generators, *bus.loads):
                self._check_unit_name(unit.name, bus, on_bus, unit_names)

        # Every type, registered or referenced by a unit, under its current name.
        gen_types: Dict[str, Generator] = {}
        for gen_type in self.generator_types:
            self._check_type_object(gen_type, gen_types, kind="generator")
        load_types: Dict[str, Load] = {}
        for load_type in self.load_types:
            self._check_type_object(load_type, load_types, kind="load")

    def _check_unit_name(self, name: str, bus: Bus, on_bus: Set[str], seen: Set[str]) -> None:
        """Verify a unit name is unique within its bus and across the network."""
        if name in on_bus:
            raise ValueError(f"Duplicate unit name '{name}' on bus '{bus.name}' in NetworkModel '{self.name}'")
        on_bus.add(name)
        if name in seen:
            raise ValueError(f"Duplicate unit name '{name}' across buses in NetworkModel '{self.name}'")
        seen.add(name)

    def _check_type_object(self, type_obj: Union[Generator, Load], seen: Dict[str, Any], kind: str) -> None:
        """Verify a type name maps to a single (shared) type object."""
        previous = seen.get(type_obj.name)
        if previous is None:
            seen[type_obj.name] = type_obj
        elif previous is not type_obj:
            raise ValueError(
                f"Two different {kind} types share the name '{type_obj.name}' in NetworkModel "
                f"'{self.name}'; a type name must identify a single (possibly shared) object."
            )

    # ------------------------------------------------------------------
    # Load flow (optional pypowsybl backend)
    # ------------------------------------------------------------------
    def clear_solution(self) -> None:
        """Reset the ``solution`` of every bus, line and unit to ``None``.

        Call this to drop the results of a previous load flow, e.g. after editing
        set-points, so that stale solved values cannot be mistaken for fresh ones.
        """
        for bus in self.buses:
            bus.solution = None
            for unit in (*bus.generators, *bus.loads):
                unit.solution = None
        for line in self.lines:
            line.solution = None

    def to_powsybl(self):
        """Build a pypowsybl ``Network`` from this model.

        Thin wrapper around :func:`pecanet.network.powsybl_adapter.to_powsybl`;
        the adapter (and pypowsybl) is imported lazily so the rest of pecanet does not
        depend on it. Requires ``pip install -e ".[powsybl]"``.

        Returns:
            The pypowsybl ``Network`` whose element ids equal the PECANET names.
        """
        from pecanet.network.powsybl_adapter import to_powsybl

        return to_powsybl(self)

    def run_loadflow(self, **kwargs):
        """Run a load flow with pypowsybl and write the results onto this model.

        Thin wrapper around :func:`pecanet.network.powsybl_adapter.run_loadflow`;
        all keyword arguments (``dc``, ``distributed_slack``, ``all_components``,
        ``parameters``, ``write_results``) are forwarded. Requires
        ``pip install -e ".[powsybl]"``.

        Returns:
            A :class:`~pecanet.network.powsybl_adapter.LoadFlowResult`.
        """
        from pecanet.network.powsybl_adapter import run_loadflow

        return run_loadflow(self, **kwargs)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    @staticmethod
    def _dump_generator_unit(unit: GeneratorUnit) -> dict:
        """Serialize a generator unit, referencing its type by name."""
        return {
            "name": unit.name,
            "generator": unit.generator.name,
            "p_set_MW": unit.p_set_MW,
            "q_set_MVAr": unit.q_set_MVAr,
            "v_set_pu": unit.v_set_pu,
            "solution": unit.solution.model_dump() if unit.solution is not None else None,
        }

    @staticmethod
    def _dump_load_unit(unit: LoadUnit) -> dict:
        """Serialize a load unit, referencing its type by name."""
        return {
            "name": unit.name,
            "load": unit.load.name,
            "p_set_MW": unit.p_set_MW,
            "q_set_MVAr": unit.q_set_MVAr,
            "solution": unit.solution.model_dump() if unit.solution is not None else None,
        }

    def to_dict(self) -> dict:
        """Serialize the network model to a plain dictionary.

        Generator/load *types* are emitted once each in top-level ``generator_types``
        / ``load_types`` catalogs; bus units reference their type by name. Line
        entries include ``from_bus`` / ``to_bus`` endpoint names. Buses, lines and
        units carry a ``solution`` entry (``None`` unless a load flow wrote one).
        Round-trips with :meth:`from_dict`, which rebuilds each shared type as a
        single object.
        """
        bus_entries = []
        for _, data in self.graph.nodes(data=True):
            bus = data.get("bus")
            if not isinstance(bus, Bus):
                continue
            bus_entries.append(
                {
                    "name": bus.name,
                    "base_kV": bus.base_kV,
                    "base_MVA": bus.base_MVA,
                    "is_slack": bus.is_slack,
                    "generators": [self._dump_generator_unit(u) for u in bus.generators],
                    "loads": [self._dump_load_unit(u) for u in bus.loads],
                    "solution": bus.solution.model_dump() if bus.solution is not None else None,
                }
            )

        line_entries = []
        for u, v, data in self.graph.edges(data=True):
            line = data.get("line")
            if not isinstance(line, Line):
                continue
            entry = line.model_dump()
            entry["from_bus"] = str(u)
            entry["to_bus"] = str(v)
            line_entries.append(entry)

        return {
            "name": self.name,
            "generator_types": [t.model_dump() for t in self.generator_types],
            "load_types": [t.model_dump() for t in self.load_types],
            "buses": bus_entries,
            "lines": line_entries,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "NetworkModel":
        """Reconstruct a :class:`NetworkModel` from a :meth:`to_dict` dictionary.

        Type catalogs are rebuilt first; each unit then references its type *by
        name*, so a type used by several units becomes a single shared object
        (restoring the by-reference sharing lost to value-based serialization).
        """
        model = cls(name=data["name"])

        gen_types: Dict[str, Generator] = {}
        for spec in data.get("generator_types", []):
            gen_type = Generator(**spec)
            model.add_generator_type(gen_type)
            gen_types[gen_type.name] = gen_type

        load_types: Dict[str, Load] = {}
        for spec in data.get("load_types", []):
            load_type = Load(**spec)
            model.add_load_type(load_type)
            load_types[load_type.name] = load_type

        # Add buses without their units first, so a shared type can back units on
        # several buses by reference.
        pending = []  # (bus_name, generator_unit_specs, load_unit_specs)
        for bus_data in data.get("buses", []):
            bus_data = dict(bus_data)
            gen_specs = list(bus_data.pop("generators", []) or [])
            load_specs = list(bus_data.pop("loads", []) or [])
            model.add_bus(Bus(**bus_data))
            pending.append((bus_data["name"], gen_specs, load_specs))

        for bus_name, gen_specs, load_specs in pending:
            for spec in gen_specs:
                spec = dict(spec)
                type_name = spec.pop("generator")
                if type_name not in gen_types:
                    raise ValueError(f"Generator unit references unknown type '{type_name}'")
                model.add_generator(bus_name, GeneratorUnit(generator=gen_types[type_name], **spec))
            for spec in load_specs:
                spec = dict(spec)
                type_name = spec.pop("load")
                if type_name not in load_types:
                    raise ValueError(f"Load unit references unknown type '{type_name}'")
                model.add_load(bus_name, LoadUnit(load=load_types[type_name], **spec))

        for line_data in data.get("lines", []):
            line_data = dict(line_data)
            from_bus = line_data.pop("from_bus")
            to_bus = line_data.pop("to_bus")
            model.add_line(Line(**line_data), from_bus=from_bus, to_bus=to_bus)

        return model

    def __repr__(self) -> str:
        return (
            f"NetworkModel(name='{self.name}', buses={len(self.buses)}, "
            f"lines={len(self.lines)}, generator_units={len(self.generator_units)}, "
            f"load_units={len(self.load_units)}, slack={len(self.slack_buses)})"
        )
