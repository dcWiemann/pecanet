from abc import ABC
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from sympy import Symbol

from pecanet.base.var_list import ODEVarList

try:
    from control import InputOutputSystem
except Exception:  # pragma: no cover - fallback for optional control import
    InputOutputSystem = object  # type: ignore[misc,assignment]


class ODE(ABC):
    """Abstract base class for Ordinary Differential Equation (ODE) models.
    
    This class defines the interface that all ODE systems must implement.
    An ODE system consists of differential equations (derivatives) and algebraic equations (outputs);
    subclasses provide them as a numeric input/output system (``io_system``).

    Attributes:
        model (Any): Underlying model instance backing this ODE system.
        derivatives (Dict[str, float]): Optional symbolic state equations by state variable name.
            Empty unless a subclass fills it; ElectricalODE and ControlODE do not (ElectricalODE renders its
            equations with ``symbolic_derivatives()``).
        output_eqs (Dict[Symbol, Symbol]): Optional symbolic output equations, like ``derivatives``
            (ElectricalODE: ``symbolic_outputs()``).
        io_system (Optional[InputOutputSystem]): Cached input/output system representation
    """
    
    def __init__(self, model: Any):
        """Initialize the ODE system with a model and empty equation dictionaries."""
        self.model = model
        self.derivatives: Dict[str, float] = {}
        self.output_eqs: Dict[Symbol, Symbol] = {}
        self._io_system: Optional[InputOutputSystem] = None
        self._inputs: Optional[ODEVarList] = None
        self._outputs: Optional[ODEVarList] = None
        self._states: Optional[ODEVarList] = None
    
    
    def get_derivatives(self) -> Dict[str, float]:
        """Get the optional symbolic state equations (:attr:`derivatives`).

        Returns:
            Dict[str, float]: Dictionary mapping state variable names to their derivatives;
            empty unless a subclass fills it (ElectricalODE and ControlODE do not).
        """
        return self.derivatives
    
    def get_outputs(self) -> Dict[Symbol, Symbol]:
        """Get the optional symbolic output equations (:attr:`output_eqs`).

        Returns:
            Dict[Symbol, Symbol]: Dictionary mapping output variables to equations; empty unless
            a subclass fills it (ElectricalODE and ControlODE do not).
        """
        return self.output_eqs

    @property
    def inputs(self) -> ODEVarList:
        """VarList of input variables for this ODE system.

        Subclasses should populate _inputs with input variable names and
        their associated items (e.g., source components or inport blocks).
        """
        if self._inputs is None:
            self._inputs = ODEVarList()
        return self._inputs

    @property
    def outputs(self) -> ODEVarList:
        """VarList of output variables for this ODE system.

        Subclasses should populate _outputs with output variable names and
        their associated items (e.g., meter components or outport blocks).
        """
        if self._outputs is None:
            self._outputs = ODEVarList()
        return self._outputs

    @property
    def states(self) -> ODEVarList:
        """VarList of state variables for this ODE system.

        Subclasses should populate _states with state variable names and
        their associated items (e.g., inductors, capacitors, or integrators).
        """
        if self._states is None:
            self._states = ODEVarList()
        return self._states

    @property
    def x_init(self) -> List[float]:
        """Initial values of the states, one per state, in the order of :attr:`states`.

        ControlODE and ElectricalODE read them from their model (``ControlModel.x_init``,
        ``ElectricalModel.x_init``); SystemODE joins the lists of its child ODEs.
        """
        raise NotImplementedError("Subclasses must implement x_init.")

    def _check_x_init(self, values: Sequence[float]) -> List[float]:
        """Return ``values`` as a list of floats, checked to hold one value per scalar state.

        The count is that of the flattened :attr:`states`: an item with one
        state has a single index, an item with several states or phases (a
        StateSpaceModel, a multi-phase inductor) a list of indices, one per
        scalar state. Only the total is checked here: ``ControlModel.x_init``
        checks the count of each block, and the ``x_init`` of a component
        holds one value per phase.

        Raises:
            ValueError: If the number of values differs from the number of scalar states.
        """
        n_states = sum(
            len(idx) if isinstance(idx, (list, tuple, np.ndarray)) else 1 for idx in self.states.idx
        )
        checked = [float(value) for value in values]
        if len(checked) != n_states:
            raise ValueError(
                f"{type(self).__name__} has {n_states} state(s) but {len(checked)} initial value(s) "
                "were given"
            )
        return checked

    @property
    def io_system(self) -> Optional[InputOutputSystem]:
        """Return the cached input/output system representation, if any."""
        return self._io_system

    @io_system.setter
    def io_system(self, io_system: Optional[InputOutputSystem]) -> None:
        """Set the cached input/output system representation."""
        self._io_system = io_system

    def update(self, t: Any, x: Any, u: Any, sw: Any = None) -> bool:
        """Update the ODE system and return whether the IO system changed.

        Subclasses that model discrete modes (switch and diode topologies) decide
        the mode at ``(t, x, u)`` here. The event functions returned by
        :meth:`event_values` are defined relative to the mode set by the most
        recent call, so a change reported here redefines them.
        """
        raise NotImplementedError("Subclasses must implement update().")

    @property
    def event_names(self) -> List[str]:
        """Names of the event functions, in the order of :meth:`event_values`.

        The default ODE has no events.
        """
        return []

    def event_values(self, t: Any, x: Any, u: Any) -> np.ndarray:
        """Evaluate the event (zero-crossing) functions at ``(t, x, u)``.

        Event functions are consistency slacks of the current discrete mode:
        each one is non-negative for as long as the mode chosen by the last
        :meth:`update` is valid and crosses below zero at the instant the mode
        has to change. The engine locates that instant to root-finder precision
        and calls :meth:`update` just past it. They must be pure functions of the
        arguments and of the frozen ``io_system`` (no side effects), because they
        are evaluated on the solver's dense output inside a step.

        Returns:
            Array of shape ``(len(event_names),)``; empty for ODEs without events.
        """
        return np.empty(0, dtype=float)

    def _interconnect_io_systems(
        self,
        syslist: Sequence[InputOutputSystem],
        connections: Optional[Sequence[Sequence[Tuple[int, int]]]],
        inplist_idx: Sequence[Union[Tuple[int, int], Sequence[Tuple[int, int]]]],
        outlist_idx: Sequence[Tuple[int, int]],
        input_names: Sequence[str],
        output_names: Sequence[str],
        sys_name: Optional[str],
    ) -> InputOutputSystem:
        """Build an interconnected control IO system with strict validation.

        inplist_idx entries may be tuples or sequences of tuples to represent
        a single overall input fanning out to multiple subsystem inputs.
        """
        if len(inplist_idx) != len(input_names):
            raise ValueError(
                f"len(inplist_idx)={len(inplist_idx)} must match len(input_names)={len(input_names)}"
            )
        if len(outlist_idx) != len(output_names):
            raise ValueError(
                f"len(outlist_idx)={len(outlist_idx)} must match len(output_names)={len(output_names)}"
            )

        if sys_name is None or not isinstance(sys_name, str) or not sys_name.strip():
            raise ValueError("sys_name must be a non-empty string")

        if connections is None:
            connections = []

        if len(connections) == 0:
            connections = False

        def _flatten_inplist(items: Sequence[Union[Tuple[int, int], Sequence[Tuple[int, int]]]]) -> list:
            flattened = []
            for entry in items:
                if isinstance(entry, (list, tuple)) and entry and isinstance(entry[0], tuple):
                    flattened.extend(entry)
                else:
                    flattened.append(entry)
            return flattened

        inplist_flat = _flatten_inplist(inplist_idx)

        for idx, conn in enumerate(connections or []):
            if len(conn) != 2:
                raise ValueError(f"connections[{idx}] must have exactly two elements")
            for endpoint_idx, endpoint in enumerate(conn):
                if not isinstance(endpoint, tuple):
                    raise TypeError(
                        f"connections[{idx}][{endpoint_idx}] must be a tuple of two ints"
                    )
                if len(endpoint) != 2:
                    raise ValueError(
                        f"connections[{idx}][{endpoint_idx}] must be a tuple of length 2"
                    )
                if not all(isinstance(item, int) for item in endpoint):
                    raise TypeError(
                        f"connections[{idx}][{endpoint_idx}] must contain only ints"
                    )
            if conn[0] in inplist_flat:
                raise ValueError(
                    f"connections[{idx}][0] must not be an element of inplist_idx"
                )

        import control

        return control.interconnect(
            syslist,
            connections=connections,
            inplist=inplist_idx,
            outlist=outlist_idx,
            inputs=input_names,
            outputs=output_names,
            name=sys_name,
            dt=0,
            params=None,
            check_unused=(connections is not False),
            add_unused=False,
            ignore_inputs=None,
            ignore_outputs=None,
            warn_duplicate=True,
        )
