from abc import ABC
from typing import Any, ClassVar, Literal, NamedTuple, Optional, List, Union, Sequence
import numpy as np
from pydantic import BaseModel, Field, PrivateAttr, computed_field, model_serializer, model_validator
from pydantic import ConfigDict
from sympy import Eq, Function, symbols, Symbol
from sympy.abc import t
from pecanet.electrical.tableau import symbolic_rows
from pecanet.base.sim_info import SimInfo


Quantity = Literal["v", "i"]
"""A component variable: ``"v"`` (the voltage across the component) or ``"i"`` (the current through it)."""

QUANTITIES = ("v", "i")
"""The allowed values of :data:`Quantity`, for runtime checks."""


class ComponentCoefficients(NamedTuple):
    """Coefficients of a component's linear circuit equation.

    The equation of the component's phases reads::

        a_v @ v + a_i @ i + a_der @ der(x) = 0

    with ``v`` and ``i`` the per-phase voltage and current of the component and
    ``der(x)`` the time derivative of its per-phase state (the current of an
    inductor, the voltage of a capacitor). Each array has shape
    ``(n_phases, n_phases)``: one row per phase equation, one column per phase
    of the variable. ``a_der`` is all zeros for components without states.
    """

    a_v: np.ndarray
    a_i: np.ndarray
    a_der: np.ndarray


class Component(BaseModel, ABC):
    """
    Abstract base class for all circuit components.

    A component declares its structure via fields (states, inputs, outputs,
    control port) and defines its circuit equation in one method:

    - coefficients() returns the numeric coefficients ``(a_v, a_i, a_der)`` of
      its linear equation ``a_v v + a_i i + a_der der(x) = 0``, one row per
      phase. Every component except the sources implements it; the value of a
      source is an input of the electrical system.

    equation() renders the same equation symbolically (for debugging and
    study); it is derived from coefficients(), so the two cannot disagree.

    Every component has two variables per phase, its voltage ``v`` and its
    current ``i``. The fields ``n_states``, ``n_inputs`` and ``n_outputs`` say
    how many states, inputs and outputs a component has; the class attributes
    ``state_quantity``, ``input_quantity`` and ``output_quantity`` say which of
    the two variables each of them is (see their descriptions), and
    ``state_var``, ``input_var`` and ``output_var`` are derived from them (a
    gate-driven PowerSwitch overrides ``input_var``: its input is its gate signal,
    which is no circuit variable). The
    attribute values (``"v"``, ``"i"`` or ``None``) are checked when a component
    class is defined; that a component with states declares its
    ``state_quantity`` is checked when it is created.

    Components know nothing about how the circuit is solved: ElectricalODE
    assembles their coefficients with the KCL and KVL equations of the
    circuit into the circuit tableau and solves it numerically.
    """

    state_quantity: ClassVar[Optional[Quantity]] = None
    """Which variable of the component is its state: ``"v"`` (a capacitor's
    voltage) or ``"i"`` (an inductor's current); ``None`` for components without
    states. ElectricalODE uses it to place the state ``x`` among the circuit variables
    (it is a known variable of the tableau) and to name ``der(x)``."""

    input_quantity: ClassVar[Optional[Quantity]] = None
    """Which variable of the component is set by its input value: ``"v"`` (a
    voltage source's voltage) or ``"i"`` (a current source's current); ``None``
    for components whose value is not an input of the circuit equations (a
    switch's gate input sets its mode, not one of its variables; ElectricalODE gives
    such an input zero columns in ``B`` and ``D``)."""

    output_quantity: ClassVar[Optional[Quantity]] = None
    """Which variable of the component is its measured output: ``"v"`` (a
    voltmeter's voltage) or ``"i"`` (an ammeter's current); ``None`` for
    components without outputs."""

    model_config: ConfigDict = ConfigDict(
        validate_assignment=True,
        frozen=False,
        arbitrary_types_allowed=True,
    )
    
    name: str = Field(..., description="Unique identifier for the component", pattern=r"^[A-Za-z].*")
    n_inputs: int = Field(0, description="Number of input variables (e.g. voltage, current)", ge=0)
    n_outputs: int = Field(0, description="Number of output variables (e.g. measurements)", ge=0)
    n_states: int = Field(0, description="Number of state variables", ge=0)
    sim_info: Optional[SimInfo] = Field(None, description="Simulation information for the component")
    control_port_name: Optional[str] = Field(None, description="Name of control port if this component is controlled by or sends measurement data to the control model")
    _x_init: Optional[np.ndarray] = PrivateAttr(default=None)

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs) -> None:
        """Check the quantity class attributes of a newly defined component class.

        Raises:
            TypeError: If ``state_quantity``, ``input_quantity`` or
                ``output_quantity`` is not ``"v"``, ``"i"`` or ``None``.
        """
        super().__pydantic_init_subclass__(**kwargs)
        for attribute in ("state_quantity", "input_quantity", "output_quantity"):
            value = getattr(cls, attribute)
            if value is not None and value not in QUANTITIES:
                raise TypeError(f"{cls.__name__}.{attribute} must be 'v', 'i' or None, got {value!r}")

    @model_validator(mode="after")
    def _check_state_quantity(self) -> "Component":
        """Check that a component with states declares which variable its state is."""
        if self.n_states > 0 and self.state_quantity not in QUANTITIES:
            raise ValueError(
                f"{type(self).__name__} '{self.name}' has states but no state_quantity ('v' or 'i')"
            )
        return self

    def __init__(self, **data):
        """Initialize component metadata and capture optional initial state values."""
        sentinel = object()
        x_init = data.pop("x_init", sentinel)
        super().__init__(**data)
        if x_init is not sentinel:
            self.x_init = x_init

    @property
    def x_init(self) -> np.ndarray:
        """Return the initial state column vector, defaulting to zeros when unset."""
        n_phases = self.sim_info.n_phases if self.sim_info is not None else 1
        if self._x_init is None:
            return np.zeros((n_phases, 1), dtype=float)
        if self.sim_info is not None and self._x_init.shape != (n_phases, 1):
            raise ValueError(
                f"Component '{self.name}' expects x_init shape ({n_phases}, 1), got {self._x_init.shape}"
            )
        return self._x_init

    @x_init.setter
    def x_init(self, value: Optional[Union[Sequence[float], np.ndarray, float]]) -> None:
        """Set the initial state column vector for stateful components."""
        if self.n_states <= 0:
            raise ValueError(f"Component '{self.name}' does not have state variables")
        if value is None:
            self._x_init = None
            return
        x_init = np.asarray(value, dtype=float)
        if x_init.ndim == 0:
            x_init = x_init.reshape(1, 1)
        elif x_init.ndim == 1:
            x_init = x_init.reshape(x_init.shape[0], 1)
        self._x_init = x_init

    def set_control_value(self, control_value: bool):
        """Set the control value in the sim_info."""
        if not isinstance(self.sim_info, SimInfo):
            raise TypeError("sim_info must be a SimInfo instance")
        self.sim_info.control_value = control_value
    
    def get_control_value(self) -> bool:
        """Get the control value from the sim_info."""
        return self.sim_info.control_value

    def set_sim_info(self, sim_info: SimInfo):
        """Set the simulation information for the component."""
        self.sim_info = sim_info

    def is_short_circuit(self, phase: Optional[int] = None) -> bool:
        """Return True if the component behaves as a short circuit (zero impedance).

        Args:
            phase: Phase index. Only a component with a mode per phase (a diode)
                can differ between phases; ``None`` asks whether it is a short
                circuit in every phase.
        """
        return False

    def is_open_circuit(self, phase: Optional[int] = None) -> bool:
        """Return True if the component behaves as an open circuit (infinite impedance).

        Args:
            phase: Phase index; ``None`` asks whether it is an open circuit in
                every phase (see :meth:`is_short_circuit`).
        """
        return False

    @property
    def n_phases(self) -> int:
        """Number of phases of the component (from sim_info; 1 without sim_info)."""
        return getattr(self.sim_info, "n_phases", 1)

    def coefficients(self) -> ComponentCoefficients:
        """
        Return the coefficients ``(a_v, a_i, a_der)`` of the component's equation.

        The equation reads ``a_v @ v + a_i @ i + a_der @ der(x) = 0`` per phase,
        see :class:`ComponentCoefficients`. Every component except the sources
        implements it. Switching components (PowerSwitch, Diode) return the
        coefficients of their current mode, which is set by the control value in
        sim_info.
        """
        raise NotImplementedError(f"coefficients() not implemented for {self.__class__.__name__}")

    def _coefficient_matrices(
        self,
        a_v: Union[float, np.ndarray] = 0.0,
        a_i: Union[float, np.ndarray] = 0.0,
        a_der: Union[float, np.ndarray] = 0.0,
    ) -> ComponentCoefficients:
        """The coefficients as ``(n_phases, n_phases)`` matrices.

        A scalar ``c`` stands for ``c * I`` (the same equation in every phase,
        no coupling between phases); an omitted coefficient is zero. A matrix is
        taken as given and must already have that shape.

        Raises:
            ValueError: If a matrix does not have shape ``(n_phases, n_phases)``.
        """
        n_phases = self.n_phases
        matrices = []
        for coefficient, value in (("a_v", a_v), ("a_i", a_i), ("a_der", a_der)):
            if np.isscalar(value):
                matrices.append(float(value) * np.eye(n_phases))
                continue
            matrix = np.asarray(value, dtype=float)
            if matrix.shape != (n_phases, n_phases):
                raise ValueError(
                    f"Component '{self.name}': {coefficient} has shape {matrix.shape}, "
                    f"expected ({n_phases}, {n_phases})"
                )
            matrices.append(matrix)
        return ComponentCoefficients(*matrices)

    def equation(self) -> List[Symbol]:
        """
        Return the circuit equation of the component symbolically, one entry per phase.

        Derived from coefficients() (for debugging and study; the simulation uses
        the numeric coefficients). The entries are sympy objects in the
        component's voltage and current variables (voltage_var, current_var);
        each entry is either
            - an expression expr, which stands for the algebraic constraint
              expr = 0 (e.g. v - R*i for a resistor, v for a closed switch), or
            - for a component with states, sympy.Eq(Derivative(x, t), rhs):
              the state equation of the phase's state variable x (state_var),
              with ``rhs = -a_der^-1 (a_v v + a_i i)``.
        """
        a_v, a_i, a_der = self.coefficients()
        variables = list(self.voltage_var) + list(self.current_var)
        if self.n_states > 0:
            a_der_inv = np.linalg.inv(a_der)
            rhs = symbolic_rows(-a_der_inv @ np.hstack([a_v, a_i]), variables)
            return [Eq(x.diff(t), expr) for x, expr in zip(self.state_var, rhs)]
        return symbolic_rows(np.hstack([a_v, a_i]), variables)

    _SERIALIZATION_EXCLUDED: frozenset = frozenset({
        "n_inputs", "n_outputs", "n_states",
        "sim_info",
        "req_ref_frame", "req_n_phases",
    })

    @model_serializer(mode="plain")
    def _serialize(self) -> dict:
        result = {}
        for name, field_info in type(self).model_fields.items():
            if name in self._SERIALIZATION_EXCLUDED or field_info.exclude:
                continue
            value = getattr(self, name)
            if value is None:
                continue
            result[name] = value
        return result

    def __hash__(self):
        """Make components hashable by using name."""
        return hash(self.name)

    def __eq__(self, other):
        """Components are equal if they have the same name."""
        if not isinstance(other, Component):
            return False
        return self.name == other.name

    def var_names(self, suffix: str) -> List[str]:
        """Per-phase variable names (strings) using sim_info scoping and phase names.

        Args:
            suffix: Quantity suffix, ``"v"`` (voltage) or ``"i"`` (current).

        Returns:
            One name per phase, e.g. ``["model__R1__i"]``; these are the names of
            the sympy variables returned by voltage_var/current_var.
        """
        if not isinstance(self.sim_info, SimInfo):
            raise TypeError("sim_info must be a SimInfo instance")
        phase_names = getattr(self.sim_info, "phase_names", None)
        if phase_names is not None:
            phase_suffixes = [
                suffix if not phase_name else f"{suffix}_{phase_name}"
                for phase_name in phase_names
            ]
        else:
            phase_suffixes = [
                suffix if phase_idx == 0 else f"{suffix}_{phase_idx}"
                for phase_idx in range(self.sim_info.n_phases)
            ]
        return [self.sim_info.get_var(phase_suffix) for phase_suffix in phase_suffixes]

    def _build_var_from_sim_info(self, suffix: str) -> List[Symbol]:
        """Create per-phase variable symbols using sim_info scoping and phase names."""
        return [symbols(name) for name in self.var_names(suffix)]

    @computed_field(repr=False)
    @property
    def current_var(self) -> List[Symbol]:
        """Returns the per-phase current variable symbols for this component."""
        if not self.sim_info:
            raise ValueError("sim_info is not set")
        return self._build_var_from_sim_info("i")

    @computed_field(repr=False)
    @property
    def voltage_var(self) -> List[Symbol]:
        """Returns the per-phase voltage variable symbols for this component."""
        if not self.sim_info:
            raise ValueError("sim_info is not set")
        return self._build_var_from_sim_info("v")

    def _quantity_vars(self, quantity: Optional[Quantity]) -> List[Symbol]:
        """The variables named by a quantity attribute: ``voltage_var`` for ``"v"``, ``current_var`` for ``"i"``.

        Returns an empty list for ``None``.
        """
        if quantity == "v":
            return self.voltage_var
        if quantity == "i":
            return self.current_var
        return []

    @computed_field(repr=False)
    @property
    def state_var(self) -> List[Symbol]:
        """Per-phase state variables: the variables named by ``state_quantity`` (empty without states)."""
        return self._quantity_vars(self.state_quantity)

    @computed_field(repr=False)
    @property
    def input_var(self) -> List[Symbol]:
        """Per-phase input variables: the variables named by ``input_quantity`` (empty without inputs)."""
        return self._quantity_vars(self.input_quantity)

    @computed_field(repr=False)
    @property
    def output_var(self) -> List[Symbol]:
        """Per-phase output variables: the variables named by ``output_quantity`` (empty without outputs)."""
        return self._quantity_vars(self.output_quantity)

    @computed_field(repr=False)
    @property
    def n_outports(self) -> int:
        return getattr(self, "_n_outports", 0)
    
    @computed_field(repr=False)
    @property
    def n_inports(self) -> int:
        return getattr(self, "_n_inports", 0)


class Resistor(Component):
    """Resistor component."""

    type: Literal["Resistor"] = "Resistor"
    resistance: float = Field(..., description="Resistance value in ohms")

    def __init__(self, name: str, resistance: float, **data):
        """Initialize resistor with positional arguments support."""
        super().__init__(name=name, resistance=resistance, **data)

    def is_short_circuit(self, phase: Optional[int] = None) -> bool:
        """Resistor is short circuit if R = 0."""
        return self.resistance == 0.0

    def is_open_circuit(self, phase: Optional[int] = None) -> bool:
        """Resistor is open circuit if R approaches infinity."""
        return self.resistance == float('inf')

    def coefficients(self) -> ComponentCoefficients:
        """Ohm's law per phase: ``v - R i = 0`` (``i = 0`` for an infinite resistance)."""
        if self.is_open_circuit():
            return self._coefficient_matrices(a_i=1.0)
        return self._coefficient_matrices(a_v=1.0, a_i=-self.resistance)


class Capacitor(Component):
    """Capacitor component."""

    type: Literal["Capacitor"] = "Capacitor"
    state_quantity: ClassVar[Optional[Quantity]] = "v"
    capacitance: float = Field(..., description="Capacitance value in farads", ge=0)
    n_states: int = Field(1, description="Capacitors contribute one state variable", ge=0)
    v_init: Optional[Union[float, Sequence[float]]] = Field(
        None, description="Initial voltage (sets _x_init)"
    )

    def __init__(self, name: str, capacitance: float, **data):
        """Initialize capacitor with positional arguments support."""
        super().__init__(name=name, capacitance=capacitance, **data)
        if self.v_init is not None:
            self.x_init = self.v_init

    def is_short_circuit(self, phase: Optional[int] = None) -> bool:
        """Capacitor is short circuit if C approaches infinity."""
        return self.capacitance == float('inf')

    def is_open_circuit(self, phase: Optional[int] = None) -> bool:
        """Capacitor is open circuit if C = 0."""
        return self.capacitance == 0.0

    def coefficients(self) -> ComponentCoefficients:
        """Capacitor per phase: ``der(v) - 1/C i = 0`` (the state is the voltage)."""
        return self._coefficient_matrices(a_i=-1.0 / self.capacitance, a_der=1.0)

    @computed_field(repr=False)
    @property
    def voltage_var(self) -> List[Symbol]:
        """Returns the per-phase voltage variable as a function of time for this component."""
        return [Function(str(v_var))(t) for v_var in self._build_var_from_sim_info("v")]


class DQCapacitor(Capacitor):
    """Capacitor in the synchronous d-q reference frame."""

    type: Literal["DQCapacitor"] = "DQCapacitor"
    req_ref_frame: str = Field(
        "synchronous",
        description="Required reference frame for this component",
    )
    req_n_phases: int = Field(
        2,
        description="Required number of phases for this component",
        ge=1,
    )

    def coefficients(self) -> ComponentCoefficients:
        """Linearized d-q capacitor equations.

        d v_d/dt = 1/C * i_d + w_n * v_q and d v_q/dt = 1/C * i_q - w_n * v_d,
        using the nominal angular frequency w_n and neglecting the small-signal
        w component; as coefficients (rows: d, q equation; columns: d, q
        variable)::

            a_v   = [[0, -w_n], [w_n, 0]]
            a_i   = [[-1/C, 0], [0, -1/C]]
            a_der = [[1, 0], [0, 1]]
        """
        if not self.sim_info or self.sim_info.w is None:
            raise ValueError("DQCapacitor requires sim_info.w (nominal angular frequency)")
        if self.n_phases != 2:
            raise ValueError("DQCapacitor requires two-phase d-q variables")
        w_n = self.sim_info.w
        inv_c = 1.0 / self.capacitance
        return ComponentCoefficients(
            a_v=np.array([[0.0, -w_n], [w_n, 0.0]]),
            a_i=np.array([[-inv_c, 0.0], [0.0, -inv_c]]),
            a_der=np.array([[1.0, 0.0], [0.0, 1.0]]),
        )


class Inductor(Component):
    """Inductor component."""

    type: Literal["Inductor"] = "Inductor"
    state_quantity: ClassVar[Optional[Quantity]] = "i"
    inductance: float = Field(..., description="Inductance value in henries", ge=0)
    n_states: int = Field(1, description="Inductors contribute one state variable", ge=0)
    i_init: Optional[Union[float, Sequence[float]]] = Field(
        None, description="Initial current (sets _x_init)"
    )

    def __init__(self, name: str, inductance: float, **data):
        """Initialize inductor with positional arguments support."""
        super().__init__(name=name, inductance=inductance, **data)
        if self.i_init is not None:
            self.x_init = self.i_init

    def is_short_circuit(self, phase: Optional[int] = None) -> bool:
        """Inductor is short circuit if L = 0."""
        return self.inductance == 0.0

    def is_open_circuit(self, phase: Optional[int] = None) -> bool:
        """Inductor is open circuit if L approaches infinity."""
        return self.inductance == float('inf')

    def coefficients(self) -> ComponentCoefficients:
        """Inductor per phase: ``der(i) - 1/L v = 0`` (the state is the current)."""
        return self._coefficient_matrices(a_v=-1.0 / self.inductance, a_der=1.0)

    @computed_field(repr=False)
    @property
    def current_var(self) -> List[Symbol]:
        """Returns the per-phase current variable as a function of time for this component."""
        return [Function(str(i_var))(t) for i_var in self._build_var_from_sim_info("i")]


class DQInductor(Inductor):
    """Inductor in the synchronous d-q reference frame."""

    type: Literal["DQInductor"] = "DQInductor"
    req_ref_frame: str = Field(
        "synchronous",
        description="Required reference frame for this component",
    )
    req_n_phases: int = Field(
        2,
        description="Required number of phases for this component",
        ge=1,
    )

    def coefficients(self) -> ComponentCoefficients:
        """Linearized d-q inductor equations.

        d i_d/dt = 1/L * v_d + w_n * i_q and d i_q/dt = 1/L * v_q - w_n * i_d,
        using the nominal angular frequency w_n and neglecting the small-signal
        w component; as coefficients (rows: d, q equation; columns: d, q
        variable)::

            a_v   = [[-1/L, 0], [0, -1/L]]
            a_i   = [[0, -w_n], [w_n, 0]]
            a_der = [[1, 0], [0, 1]]
        """
        if not self.sim_info or self.sim_info.w is None:
            raise ValueError("DQInductor requires sim_info.w (nominal angular frequency)")
        if self.n_phases != 2:
            raise ValueError("DQInductor requires two-phase d-q variables")
        w_n = self.sim_info.w
        inv_l = 1.0 / self.inductance
        return ComponentCoefficients(
            a_v=np.array([[-inv_l, 0.0], [0.0, -inv_l]]),
            a_i=np.array([[0.0, -w_n], [w_n, 0.0]]),
            a_der=np.array([[1.0, 0.0], [0.0, 1.0]]),
        )


class SwitchingComponent(Component):
    """Component that is a short circuit or an open circuit in each phase, set by its mode.

    Every phase has its own mode: the control value is a boolean vector with one
    entry per phase (True = a short circuit in that phase, i.e. a closed switch or
    a conducting diode; False = an open circuit, i.e. an open switch or a
    blocking diode). PowerSwitch and Diode share this; ElectricalODE packs the modes of
    all their phases into the topology key.
    """

    def set_control_value(self, control_value: Union[bool, Sequence[bool], np.ndarray]):
        """Set the mode of every phase.

        Args:
            control_value: One boolean per phase (True = short circuit); a scalar
                sets all phases.

        Raises:
            ValueError: If the vector does not have one entry per phase.
        """
        super().set_control_value(self._phase_modes(control_value))

    def get_control_value(self) -> np.ndarray:
        """Mode per phase: read-only boolean vector of length ``n_phases`` (True = short circuit).

        A scalar control value (e.g. the initial ``False`` of the sim info) stands
        for the same mode in every phase.
        """
        control_value = self.sim_info.control_value
        if type(control_value) is np.ndarray and not control_value.flags.writeable:
            return control_value  # stored by set_control_value: already normalized
        return self._phase_modes(control_value)

    def _phase_modes(self, control_value: Union[bool, Sequence[bool], np.ndarray, None]) -> np.ndarray:
        """Normalize a control value to a new read-only boolean vector with one entry per phase.

        Raises:
            ValueError: If a vector does not have one entry per phase.
        """
        modes = np.array(control_value, dtype=bool)
        if modes.ndim == 0:
            modes = np.full(self.n_phases, bool(modes))
        elif modes.shape != (self.n_phases,):
            raise ValueError(
                f"{type(self).__name__} '{self.name}': control value needs one mode per phase ({self.n_phases}), "
                f"got shape {modes.shape}"
            )
        modes.setflags(write=False)
        return modes

    def is_short_circuit(self, phase: Optional[int] = None) -> bool:
        """Short circuit in its closed (conducting) mode: in ``phase``, or in every phase for ``None``."""
        modes = self.get_control_value()
        return bool(modes.all() if phase is None else modes[phase])

    def is_open_circuit(self, phase: Optional[int] = None) -> bool:
        """Open circuit in its open (blocking) mode: in ``phase``, or in every phase for ``None``."""
        modes = self.get_control_value()
        return bool(not modes.any() if phase is None else not modes[phase])

    def coefficients(self) -> ComponentCoefficients:
        """Per phase: closed (conducting) ``v = 0``, open (blocking) ``i = 0`` (diagonal coefficients)."""
        closed = self.get_control_value().astype(float)
        return self._coefficient_matrices(a_v=np.diag(closed), a_i=np.diag(1.0 - closed))


GATE_THRESHOLD = 0.5
"""Gate threshold of a gate-driven PowerSwitch: a phase is closed while its gate
signal is above this value and open otherwise. It lies halfway between the
logical levels 0 and 1 that the gate sources emit (FixedPWM, Step, Constant), so
rounding noise on a 0 or a 1 cannot toggle a switch."""


_SWITCH_DRIVE_FIELDS = ("switch_time", "control_port_name")
"""The PowerSwitch fields that select its drive; exactly one of them is set."""


class PowerSwitch(SwitchingComponent):
    """Ideal power switch: a short circuit when closed, an open circuit when open.

    A switch is driven in one of two ways. Exactly one of ``switch_time`` and
    ``control_port_name`` is set, when the switch is created and after every
    assignment to one of them (:meth:`__setattr__`):

    - Time-driven (``switch_time``): the switch closes in every phase at
      ``switch_time`` and stays closed; a ``switch_time`` of 0 closes it at t = 0.
    - Gate-driven (``control_port_name``): the ``OutPort`` of that name in the
      control model drives the gate, one signal per phase. A phase is closed while
      its gate signal is above :data:`GATE_THRESHOLD` (0.5) and open otherwise,
      so every phase has its own position. The gate signals are the switch's
      input (:attr:`input_var`): inputs of the electrical ODE, which sets the
      switch positions from them, but no circuit variables.

    :meth:`position` gives the position at a time. ElectricalODE sets the switch
    positions in ``update()``, which the engine calls at every step end and at
    every breakpoint (the switch times and the sampling times of the control
    blocks, e.g. the FixedPWM edges); a gate that jumps at a sampling time
    therefore switches exactly there, while a gate that crosses the threshold at
    any other time switches at the end of the step that crossed it (gate
    crossings are no event functions).
    """

    type: Literal["PowerSwitch"] = "PowerSwitch"
    control_port_name: Optional[str] = Field(
        None, description="Name of the control OutPort that drives the gate of a gate-driven switch"
    )
    switch_time: Optional[float] = Field(
        None, description="Time (s) at which a time-driven switch closes (0: at t = 0); None for a gate-driven switch"
    )
    n_inputs: int = Field(1, description="Power switches have one gate input", ge=0)

    def __init__(self, name: str, switch_time: Optional[float] = None, **data):
        """Initialize power switch with positional arguments support.

        Args:
            name: Switch identifier.
            switch_time: Time (s) at which a time-driven switch closes (0: at t = 0).
            control_port_name: Name of the control OutPort that drives the gate of
                a gate-driven switch (keyword).

        Raises:
            ValueError: If both or neither of switch_time and control_port_name
                are given (:meth:`model_post_init`).
        """
        super().__init__(name=name, switch_time=switch_time, **data)

    @staticmethod
    def _drive_error(switch_time: Optional[float], control_port_name: Optional[str]) -> Optional[str]:
        """Why a switch with these values has no valid drive, or None when it has one.

        Exactly one of ``switch_time`` (time-driven) and ``control_port_name``
        (gate-driven) must be set.
        """
        if switch_time is not None and control_port_name is not None:
            return "control_port_name cannot be combined with switch_time"
        if switch_time is None and control_port_name is None:
            return "either switch_time or control_port_name must be provided"
        return None

    def model_post_init(self, context) -> None:
        """Check that the switch is either time-driven or gate-driven (:meth:`_drive_error`).

        Runs after construction and after ``model_validate`` (deserialization);
        :meth:`__setattr__` checks the assignments.

        Raises:
            ValueError: If both or neither of ``switch_time`` and
                ``control_port_name`` are set.
        """
        super().model_post_init(context)
        error = self._drive_error(self.switch_time, self.control_port_name)
        if error is not None:
            raise ValueError(f"PowerSwitch '{self.name}': {error}")

    def __setattr__(self, name: str, value: Any) -> None:
        """Assign an attribute; an assignment to ``switch_time`` or ``control_port_name`` must keep a valid drive.

        A time-driven switch can get another ``switch_time`` and a gate-driven
        switch another ``control_port_name``. An assignment that would set both or
        neither of them (:meth:`_drive_error`) raises and leaves the switch
        unchanged, so the kind of drive is fixed when the switch is created: create
        a new PowerSwitch to change it.

        Raises:
            ValueError: If the assignment would set both or neither of
                ``switch_time`` and ``control_port_name``.
        """
        if name in _SWITCH_DRIVE_FIELDS:
            drive = {"switch_time": self.switch_time, "control_port_name": self.control_port_name, name: value}
            error = self._drive_error(**drive)
            if error is not None:
                raise ValueError(
                    f"PowerSwitch '{self.name}': cannot set {name} to {value!r}: {error} (the kind of drive is "
                    "fixed when the switch is created; create a new PowerSwitch to change it)"
                )
        super().__setattr__(name, value)

    @property
    def is_gate_driven(self) -> bool:
        """Whether the switch follows the gate signal of its control port (else its switch_time)."""
        return self.control_port_name is not None

    @computed_field(repr=False)
    @property
    def input_var(self) -> List[Symbol]:
        """Per-phase input variables: the gate signals of a gate-driven switch, none for a time-driven one.

        The gate is the input of a gate-driven switch, one signal per phase
        (``<model>__<switch>__g(t)``, with the phase name in a multi-phase model,
        e.g. ``..._g_a(t)``), but no circuit variable (``input_quantity`` is None):
        ElectricalODE takes the gate signals as inputs and sets the switch positions from
        them; they do not enter the circuit equations.
        """
        if not self.is_gate_driven:
            return []
        if not self.sim_info:
            raise ValueError("sim_info is not set")
        return [Function(str(symbol))(t) for symbol in self._build_var_from_sim_info("g")]

    def position(self, t: float, gate: Optional[Union[float, Sequence[float], np.ndarray]] = None) -> np.ndarray:
        """Position of the switch in every phase at time ``t``: read-only boolean vector (True = closed).

        A gate-driven switch is closed in the phases whose gate signal is above
        :data:`GATE_THRESHOLD`; a time-driven switch is closed in every phase for
        ``t >= switch_time``. The method has no side effects: ElectricalODE sets the
        positions (``set_control_value``).

        Args:
            t: Time (s); only a time-driven switch uses it.
            gate: Gate signal, one value per phase; required for a gate-driven
                switch, unused for a time-driven one.

        Raises:
            ValueError: If a gate-driven switch gets no gate signal, not one value
                per phase, or a NaN.
        """
        if not self.is_gate_driven:
            return self._phase_modes(t >= self.switch_time)
        if gate is None:
            raise ValueError(
                f"PowerSwitch '{self.name}' is gate-driven (control port '{self.control_port_name}') "
                "and needs a gate signal"
            )
        values = np.asarray(gate, dtype=float).reshape(-1)
        if values.size != self.n_phases:
            raise ValueError(
                f"PowerSwitch '{self.name}': gate signal needs one value per phase ({self.n_phases}), "
                f"got {values.size}"
            )
        if np.isnan(values).any():
            raise ValueError(f"PowerSwitch '{self.name}': gate signal is NaN: {values.tolist()}")
        return self._phase_modes(values > GATE_THRESHOLD)

    @property
    def switching_t(self) -> np.ndarray:
        """Time points (s) at which the switch changes position by itself.

        A time-driven switch closes at ``switch_time`` (:meth:`position`). A
        gate-driven switch has none: it switches when its gate signal crosses the
        threshold, and the sampling times of the control blocks that produce the
        gate (e.g. the FixedPWM edges) are breakpoints already
        (``Engine.all_sampling_t``). ``Engine.all_switching_t`` collects these
        points, and the engine ends an integration step exactly at each of them.
        """
        if self.is_gate_driven:
            return np.empty(0, dtype=float)
        return np.array([float(self.switch_time)])


class Diode(SwitchingComponent):
    """Diode component.

    Every phase of a diode has its own conduction mode: the control value is a
    boolean vector with one entry per phase (True = conducting, a short circuit
    in that phase; False = blocking, an open circuit; see
    :class:`SwitchingComponent`). ElectricalODE decides it with the diode LCP, one
    complementarity pair per diode and phase.
    """

    type: Literal["Diode"] = "Diode"

    def __init__(self, name: str, **data):
        """Initialize diode with positional arguments support."""
        super().__init__(name=name, **data)


class Source(Component):
    """Source component with either a control port or a fixed waveform."""

    control_port_name: Optional[str] = None
    n_inputs: int = Field(1, description="Sources have one input", ge=0)

    amplitude: Optional[float] = Field(
        None,
        description=(
            "Primary source magnitude for fixed sources; required when control_port_name is not set. "
            "VoltageSource/CurrentSource map their convenience fields to this value."
        ),
    )

    frequency: Optional[float] = Field(
        None,
        description="Frequency of the source in hertz (optional for fixed sources only)",
    )

    phase: Optional[float] = Field(
        None,
        description="Phase angle of the source in degrees (optional for fixed sources only)",
    )

    def __init__(self, **data):
        """Initialize source settings and set control inports.

        Args:
            name: Source identifier.
            control_port_name: External control port name for driven sources.
            amplitude: Fixed source magnitude when control_port_name is not set.
            frequency: Optional fixed source frequency in hertz.
            phase: Optional fixed source phase angle in degrees.

        Raises:
            ValueError: If control_port_name is provided alongside fixed waveform inputs.
            ValueError: If neither control_port_name nor amplitude is provided.
        """
        control_port_name = data.get("control_port_name")
        amplitude = data.get("amplitude")
        frequency = data.get("frequency")
        phase = data.get("phase")

        has_value = any(value is not None for value in (amplitude, frequency, phase))
        if control_port_name is not None and has_value:
            raise ValueError(
                "control_port_name cannot be combined with amplitude, frequency, or phase"
            )
        if control_port_name is None and amplitude is None:
            raise ValueError("Either control_port_name or amplitude must be provided")

        super().__init__(**data)

    @property
    def _n_inports(self) -> int:
        return 1 if self.control_port_name is not None else 0

    @property
    def input_value(self) -> Optional[float]:
        """Fixed source value (the amplitude); None when no fixed value is set.

        Not used when control_port_name is set (the control layer drives the
        source then).

        VoltageSource and CurrentSource override this to return their voltage
        or current. It is a property, not a field, so the subclass properties
        are not shadowed by a pydantic field default.
        """
        return self.amplitude

    @input_value.setter
    def input_value(self, value: Optional[float]) -> None:
        """Set the fixed source value (the amplitude)."""
        self.amplitude = value

    def evaluate(self, t: float) -> Optional[Union[float, Sequence[float]]]:
        """Evaluate the source value at time t.

        Same signature as ControlSource.evaluate(t), so SystemODE samples
        control and electrical sources alike. A fixed source returns its
        constant input_value; frequency and phase are not applied yet.

        Args:
            t: Time value for evaluation (unused by fixed sources).

        Returns:
            The input_value (None if the source has no fixed value).
        """
        return self.input_value

    def coefficients(self) -> ComponentCoefficients:
        """
        Sources have no circuit equation: this raises NotImplementedError.

        The source value (the voltage of a VoltageSource, the current of a
        CurrentSource) is an input of the electrical system, given by
        evaluate(t) or by the control layer, so ElectricalODE does not solve for it.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} '{self.name}' is a source; "
            "its value is an input of the electrical system"
        )


class VoltageSource(Source):
    """Voltage source component (voltage is a convenience wrapper for amplitude)."""

    type: Literal["VoltageSource"] = "VoltageSource"
    input_quantity: ClassVar[Optional[Quantity]] = "v"
    amplitude: Optional[float] = Field(None, exclude=True, description="Excluded; use voltage instead")
    voltage: Optional[float] = Field(
        None,
        description=(
            "Voltage value in volts (convenience wrapper for amplitude; kept for backward "
            "compatibility)."
        ),
    )
    
    def is_short_circuit(self, phase: Optional[int] = None) -> bool:
        """Voltage source is short circuit if voltage = 0; None means no fixed value."""
        if self.voltage is None:
            return False
        return self.voltage == 0.0

    def __init__(self, name: str, voltage: Optional[float] = None, **data):
        """Initialize voltage source with positional arguments support.

        Raises:
            ValueError: If control_port_name is provided alongside fixed values.
            ValueError: If neither control_port_name nor amplitude/voltage is provided.
            ValueError: If a current value is provided.
        """
        if "current" in data:
            raise ValueError("VoltageSource does not accept current; use CurrentSource instead")

        control_port_name = data.pop("control_port_name", None)
        amplitude = data.pop("amplitude", None)
        frequency = data.pop("frequency", None)
        phase = data.pop("phase", None)
        if control_port_name is not None and any(
            value is not None for value in (voltage, amplitude, frequency, phase)
        ):
            raise ValueError(
                "control_port_name cannot be combined with amplitude, frequency, phase, or voltage"
            )

        if amplitude is not None and voltage is not None and amplitude != voltage:
            raise ValueError("VoltageSource amplitude must match voltage")
        if amplitude is None and voltage is not None:
            amplitude = voltage
        elif voltage is None and amplitude is not None:
            voltage = amplitude

        init_kwargs = {
            "name": name,
            "control_port_name": control_port_name,
            **data,
        }
        if amplitude is not None:
            init_kwargs["amplitude"] = amplitude
        if frequency is not None:
            init_kwargs["frequency"] = frequency
        if phase is not None:
            init_kwargs["phase"] = phase

        super().__init__(**init_kwargs)
        self.voltage = voltage

    @computed_field(repr=False)
    @property
    def voltage_var(self) -> List[Symbol]:
        """Returns the per-phase voltage variable as a function of time."""
        if self.sim_info:
            phase_symbols = self._build_var_from_sim_info("v")
        else:
            phase_symbols = [symbols(f"v_{self.name}")]
        return [Function(str(symbol))(t) for symbol in phase_symbols]


    @property
    def input_value(self) -> Optional[float]:
        """Get input_value (voltage for VoltageSource)."""
        return self.voltage

    @input_value.setter
    def input_value(self, value: Optional[float]) -> None:
        """Set input_value (voltage for VoltageSource)."""
        self.voltage = value


class CurrentSource(Source):
    """Current source component (current is a convenience wrapper for amplitude)."""

    type: Literal["CurrentSource"] = "CurrentSource"
    input_quantity: ClassVar[Optional[Quantity]] = "i"
    amplitude: Optional[float] = Field(None, exclude=True, description="Excluded; use current instead")
    current: Optional[float] = Field(
        None,
        description=(
            "Current value in amperes (convenience wrapper for amplitude; kept for backward "
            "compatibility)."
        ),
    )

    def is_open_circuit(self, phase: Optional[int] = None) -> bool:
        """Current source is open circuit if current = 0; None means no fixed value."""
        if self.current is None:
            return False
        return self.current == 0.0

    def __init__(self, name: str, current: Optional[float] = None, **data):
        """Initialize current source with positional arguments support.

        Raises:
            ValueError: If control_port_name is provided alongside fixed values.
            ValueError: If neither control_port_name nor amplitude/current is provided.
            ValueError: If a voltage value is provided.
        """
        if "voltage" in data:
            raise ValueError("CurrentSource does not accept voltage; use VoltageSource instead")

        control_port_name = data.pop("control_port_name", None)
        amplitude = data.pop("amplitude", None)
        frequency = data.pop("frequency", None)
        phase = data.pop("phase", None)
        if control_port_name is not None and any(
            value is not None for value in (current, amplitude, frequency, phase)
        ):
            raise ValueError(
                "control_port_name cannot be combined with amplitude, frequency, phase, or current"
            )

        if amplitude is not None and current is not None and amplitude != current:
            raise ValueError("CurrentSource amplitude must match current")
        if amplitude is None and current is not None:
            amplitude = current
        elif current is None and amplitude is not None:
            current = amplitude

        init_kwargs = {
            "name": name,
            "control_port_name": control_port_name,
            **data,
        }
        if amplitude is not None:
            init_kwargs["amplitude"] = amplitude
        if frequency is not None:
            init_kwargs["frequency"] = frequency
        if phase is not None:
            init_kwargs["phase"] = phase

        super().__init__(**init_kwargs)
        self.current = current

    @computed_field(repr=False)
    @property
    def current_var(self) -> List[Symbol]:
        """Returns the per-phase current variable as a function of time."""
        if self.sim_info:
            phase_symbols = self._build_var_from_sim_info("i")
        else:
            phase_symbols = [symbols(f"i_{self.name}")]
        return [Function(str(symbol))(t) for symbol in phase_symbols]


    @property
    def input_value(self) -> Optional[float]:
        """Get input_value (current for CurrentSource)."""
        return self.current

    @input_value.setter
    def input_value(self, value: Optional[float]) -> None:
        """Set input_value (current for CurrentSource)."""
        self.current = value


class Meter(Component):
    """Meter component."""

    control_port_name: Optional[str] = None
    n_outputs: int = Field(1, description="Meters have one output", ge=0)

    @property
    def _n_outports(self) -> int:
        return len(self.control_port_name) if self.control_port_name else 0

class Ammeter(Meter):
    """Ammeter component."""

    type: Literal["Ammeter"] = "Ammeter"
    output_quantity: ClassVar[Optional[Quantity]] = "i"

    def is_short_circuit(self, phase: Optional[int] = None) -> bool:
        """Ideal ammeter has zero voltage drop (short circuit)."""
        return True

    def __init__(self, **data):
        super().__init__(**data)

    def coefficients(self) -> ComponentCoefficients:
        """Ideal ammeter: zero voltage drop, ``v = 0`` (per phase)."""
        return self._coefficient_matrices(a_v=1.0)


class Voltmeter(Meter):
    """Voltmeter component."""

    type: Literal["Voltmeter"] = "Voltmeter"
    output_quantity: ClassVar[Optional[Quantity]] = "v"

    def is_open_circuit(self, phase: Optional[int] = None) -> bool:
        """Ideal voltmeter has infinite impedance (open circuit)."""
        return True

    def __init__(self, **data):
        super().__init__(**data)

    def coefficients(self) -> ComponentCoefficients:
        """Ideal voltmeter: zero current, ``i = 0`` (per phase)."""
        return self._coefficient_matrices(a_i=1.0)


class ElectricalJunction(BaseModel):
    """Electrical junction component."""
    model_config: ConfigDict = ConfigDict(arbitrary_types_allowed=True)

    name: int = Field(..., description="Unique identifier for the junction")
    is_ground: bool = Field(False, description="Whether the junction is a ground")

    sim_info: Optional[SimInfo] = Field(None, description="Simulation information for the component")

    def set_sim_info(self, sim_info: SimInfo):
        """Set the simulation information for the component."""
        self.sim_info = sim_info

    def voltage_var_names(self) -> List[str]:
        """Per-phase names (strings) of the junction voltage variables.

        A ground junction has no voltage variable (its voltage is 0); its names
        are returned all the same.
        """
        if not self.sim_info:
            raise ValueError("sim_info is not set")
        phase_suffixes = [
            "v" if phase_idx == 0 else f"v_{phase_idx}"
            for phase_idx in range(self.sim_info.n_phases)
        ]
        return [self.sim_info.get_var(phase_suffix) for phase_suffix in phase_suffixes]

    @computed_field(repr=False)
    @property
    def voltage_var(self) -> List[Symbol]:
        """Returns the per-phase voltage variable symbols for this junction (0 for ground)."""
        if not self.sim_info:
            raise ValueError("sim_info is not set")
        if self.is_ground:
            return [0 for _ in range(self.sim_info.n_phases)]
        return [symbols(name) for name in self.voltage_var_names()]


class Terminal(ElectricalJunction):
    """Electrical terminal node."""
    pass


_COMPONENT_REGISTRY: dict = {
    "Resistor": Resistor,
    "Capacitor": Capacitor,
    "DQCapacitor": DQCapacitor,
    "Inductor": Inductor,
    "DQInductor": DQInductor,
    "PowerSwitch": PowerSwitch,
    "Diode": Diode,
    "VoltageSource": VoltageSource,
    "CurrentSource": CurrentSource,
    "Ammeter": Ammeter,
    "Voltmeter": Voltmeter,
}


def component_from_dict(data: dict) -> Component:
    """Reconstruct a Component subclass from a serialized dict (as produced by model_dump())."""
    comp_type = data.get("type")
    cls = _COMPONENT_REGISTRY.get(comp_type)
    if cls is None:
        raise ValueError(
            f"Unknown component type: {comp_type!r}. "
            f"Known types: {sorted(_COMPONENT_REGISTRY)}"
        )
    return cls.model_validate(data)
