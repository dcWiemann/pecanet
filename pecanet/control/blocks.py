from __future__ import annotations

from math import cos, floor, prod, ulp
from typing import Annotated, Any, Callable, List, Optional, Sequence, Tuple, Union

import networkx as nx
import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
)

from pecanet.control.io_primitives import IOBank, _active_model
from pecanet.control.shapes import Shape, ShapeList, infer_shape, normalize_shape_list
from pecanet.control.sim_info import ControlSimInfo

# An output equation f(t, x, u) -> y: x is the flat state vector (None for
# stateless blocks), u holds one array per inport in that inport's shape, and
# y is the value of the single outport (or one value per outport).
Equation = Callable[[float, Optional[np.ndarray], List[np.ndarray]], Any]


class ControlBlock(BaseModel):
    """
    Base class for control blocks.

    A block declares its structure via fields (ports, states, shapes, names)
    and defines its numerical behavior in exactly one method:

    - equation() returns the output equation as a callable f(t, x, u) -> y.
      This is what a nonlinear block or a source implements.
    - Linear blocks implement get_matrices_for() instead (see
      LinearControlBlock); their equation() is derived from the matrices.

    Blocks whose outport shapes depend on their inport shapes also override
    get_outport_shapes_for(), which validates the inport shapes as well.

    evaluate(t, x, u) evaluates the equation. Blocks know nothing about IO
    systems: ControlODE builds them from equation() or get_matrices_for().
    """
    name: str
    n_inports: Annotated[int, Field(ge=0)] = 0
    n_outports: Annotated[int, Field(ge=0)] = 0
    n_states: Annotated[int, Field(ge=0)] = 0
    inport_shapes: Union[Annotated[int, Field(ge=-1)], ShapeList] = -1
    outport_shapes: Union[Annotated[int, Field(ge=-1)], ShapeList] = -1
    inport_names: Optional[List[str]] = None
    outport_names: Optional[List[str]] = None
    state_names: Optional[List[str]] = None
    sim_info: Optional[ControlSimInfo] = Field(None, description="Simulation information for the control block")
    sampling_t: Optional[np.ndarray] = Field(None, description="Sampling time points of this block in ascending order")
    sampling_period: Optional[float] = Field(None, description="If specified, sampling happens periodically with sampling_period centered around sampling_t")

    _inports: IOBank = PrivateAttr(default=None)
    _outports: IOBank = PrivateAttr(default=None)

    model_config = ConfigDict(arbitrary_types_allowed=True, validate_assignment=True, extra="allow")

    def model_post_init(self, __context: Any) -> None:
        """
        Finalize IO metadata and auto-register with an active ControlModel.

        When constructed inside a ``with ControlModel(...)`` context and that
        model has ``auto_add_blocks=True``, the block is automatically added to
        the model graph.
        """
        if self.inport_names is None:
            self.inport_names = self._default_names(self.n_inports, "u")
        if len(self.inport_names) != self.n_inports:
            raise ValueError(f"Expected {self.n_inports} inport names, got {len(self.inport_names)}")

        if self.outport_names is None:
            self.outport_names = self._default_names(self.n_outports, "y")
        if len(self.outport_names) != self.n_outports:
            raise ValueError(f"Expected {self.n_outports} outport names, got {len(self.outport_names)}")

        if self.state_names is None:
            self.state_names = self._default_names(self.n_states, "x")
        if len(self.state_names) != self.n_states:
            raise ValueError(f"Expected {self.n_states} state names, got {len(self.state_names)}")

        self._refresh_io_banks()
        self._auto_register_with_active_model()

    def _auto_register_with_active_model(self) -> None:
        """Register this block with the active ControlModel when enabled."""
        model = _active_model.get()
        if model is None:
            return
        if not getattr(model, "auto_add_blocks", False):
            return
        add_block = getattr(model, "add_block", None)
        if add_block is None:
            return
        add_block(self)

    @field_validator("name", mode="after")
    def _validate_name(cls, value: str) -> str:
        """Ensure name does not contain double underscores."""
        if "__" in value:
            raise ValueError(f"name must not contain double underscores '__': {value}")
        return value

    @field_validator("inport_names", "outport_names", "state_names", mode="after")
    def _validate_name_list(cls, value: Optional[List[str]]) -> Optional[List[str]]:
        """Ensure IO name list values do not contain double underscores."""
        if value is None:
            return value
        for item in value:
            if "__" in item:
                raise ValueError(f"name must not contain double underscores '__': {item}")
        return value

    @field_validator("inport_shapes", "outport_shapes", mode="before")
    def _normalize_shapes_field(cls, value: Any) -> Any:
        """Coerce shape specs into list-of-tuples form."""
        return normalize_shape_list(value)

    @field_validator("sampling_t", mode="before")
    def _normalize_sampling_t(cls, value: Any) -> Optional[np.ndarray]:
        """Coerce sampling_t into a 1D float array in ascending order."""
        if value is None:
            return None
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        if arr.ndim != 1:
            raise ValueError("sampling_t must be a scalar or a 1D sequence of floats")
        if arr.size == 0:
            return None
        if not np.all(np.isfinite(arr)):
            raise ValueError("sampling_t values must be finite")
        if np.any(np.diff(arr) <= 0):
            raise ValueError("sampling_t values must be in strictly ascending order")
        return arr

    @field_validator("sampling_period", mode="before")
    def _validate_sampling_period(cls, value: Any) -> Optional[float]:
        """Ensure sampling_period is a positive finite float when provided."""
        if value is None:
            return None
        rate = float(value)
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("sampling_period must be a positive finite float")
        return rate

    def set_sim_info(self, sim_info: ControlSimInfo) -> None:
        """Attach simulation info to the control block."""
        self.sim_info = sim_info

    def set_inherited_shapes(
        self,
        inport_shapes: Optional[Union[int, Sequence[int], Sequence[Shape]]] = None,
    ) -> None:
        """
        Set inport shapes inherited from the surrounding system.

        The inport shapes are checked against the configured inport_shapes and
        validated by get_outport_shapes_for() before they are stored in
        sim_info, so shapes the block rejects are never stored. The outport
        shapes are then inferred from the stored inport shapes
        (get_inherited_outport_shapes()) and checked against the configured
        outport_shapes; if that check fails, the new inport shapes stay
        stored and sim_info.outport_shapes keeps its previous value.
        """
        if self.sim_info is None:
            raise ValueError("sim_info must be set to update inherited shapes")

        if inport_shapes is not None:
            if self.sim_info.inport_shapes is not None:
                if self.inport_shapes != -1 and self.inport_shapes != self.sim_info.inport_shapes:
                    raise ValueError("inport_shapes do not match sim_info inport_shapes")
            normalized_inport_shapes = normalize_shape_list(inport_shapes)
            if self.inport_shapes != -1 and self.inport_shapes != normalized_inport_shapes:
                raise ValueError("inport_shapes do not match block configuration")
            self.get_outport_shapes_for(normalized_inport_shapes)  # validate before storing
            self.sim_info.inport_shapes = normalized_inport_shapes

        self.sim_info.outport_shapes = self.get_inherited_outport_shapes()

    def get_inherited_outport_shapes(self) -> Union[int, ShapeList]:
        """
        Infer outport shapes from inherited inport shapes stored in sim_info.

        The inferred outport shapes are validated against the block's configured
        outport_shapes if it is not the sentinel -1.
        """
        if self.sim_info is None:
            raise ValueError("sim_info must be set to infer outport shapes")

        inport_shapes = normalize_shape_list(self.sim_info.inport_shapes)

        inherited_outport_shapes = self.get_outport_shapes_for(inport_shapes)

        if self.outport_shapes != -1 and self.outport_shapes != inherited_outport_shapes:
            raise ValueError("outport_shapes do not match block configuration")

        return inherited_outport_shapes

    def equation(self) -> Equation:
        """
        Return the output equation of the block as a callable f(t, x, u) -> y.

        The only numerical method a nonlinear block or a source implements.
        The returned callable takes:
            t: Time value.
            x: Flat state vector (None for stateless blocks).
            u: One array per inport, each in the shape of that inport (an
               empty list for blocks without inports).
        and returns the value of the single outport (scalar or array), or one
        value per outport for blocks with several outports.
        """
        raise NotImplementedError(f"equation() not implemented for {self.__class__.__name__}")

    def evaluate(
        self,
        t: float,
        x: Optional[Any] = None,
        u: Optional[Sequence[Any]] = None,
    ) -> Any:
        """
        Evaluate the output equation at time t: equation()(t, x, u).

        Args:
            t: Time value for evaluation.
            x: Flat state vector (required for blocks with states).
            u: One value per inport, in the shape of that inport (None for
               blocks without inports). Each value is converted to a plain
               ndarray (subclasses such as np.matrix are not kept) and a
               scalar becomes an array of shape (1,), the shape of a scalar
               port, so equation() gets the same inputs as in a simulation.

        Returns:
            The value of the single outport, or one value per outport.

        Raises:
            ValueError: If u does not hold exactly one value per inport, or x
                is missing for a block with states.
        """
        block = f"{self.__class__.__name__} '{self.name}'"
        inputs = [] if u is None else [np.atleast_1d(np.asarray(value)) for value in u]
        if len(inputs) != self.n_inports:
            raise ValueError(f"{block} expects {self.n_inports} inport value(s) in u, got {len(inputs)}")
        if x is None and self.n_states:
            raise ValueError(f"{block} has {self.n_states} state(s); the state vector x is required")
        return self.equation()(t, None if x is None else np.asarray(x), inputs)

    @property
    def direct_feedthrough(self) -> bool:
        """
        Whether the block's outputs depend directly (algebraically) on its inputs.

        ControlModel orders its block VarList so that every block comes after
        the blocks that drive it through direct feedthrough, and rejects a
        loop of such dependencies (an algebraic loop). A block without
        inports has no feedthrough. The default assumes feedthrough for every
        block with inports, including a sink such as OutPort, whose input is
        the system output. Blocks whose outputs depend on their state only
        return False; their place in the evaluation order does not depend on
        their inputs. StateSpaceModel (and Integrator) override this with
        D != 0, so a StateSpaceModel with D = 0 returns False.
        """
        return self.n_inports > 0

    @staticmethod
    def _default_names(n: int, prefix: str) -> List[str]:
        """
        Generate default names with given prefix.
        e.g. prefix='u' and n=3 -> ['u1', 'u2', 'u3']
        """
        if n <= 0:
            return []
        if n == 1:
            return [prefix]
        return [f"{prefix}{i}" for i in range(1, n + 1)]

    def _refresh_io_banks(self) -> None:
        """Update the I/O accessors to reflect current inport/outport naming."""
        
        self._inports = IOBank(self, "in", names=self.inport_names)
        self._outports = IOBank(self, "out", names=self.outport_names)

    @property
    def inports(self) -> IOBank:
        """IOBank accessor for this block's inports."""
        return self._inports

    @inports.setter
    def inports(self, value: IOBank) -> None:
        self._inports = value

    @property
    def outports(self) -> IOBank:
        """IOBank accessor for this block's outports."""
        return self._outports

    @property
    def inp(self) -> IOBank:
        """Convenience alias for inports."""
        return self._inports

    @inp.setter
    def inp(self, value: IOBank) -> None:
        self._inports = value

    @property
    def out(self) -> IOBank:
        """Convenience alias for outports."""
        return self._outports

    @out.setter
    def out(self, value: IOBank) -> None:
        self._outports = value

    @outports.setter
    def outports(self, value: IOBank) -> None:
        self._outports = value

    def get_outport_shapes_for(
        self, inport_shapes: Optional[Union[int, Sequence[Shape]]] = None
    ) -> Union[int, ShapeList]:
        """
        Return the outport shapes for the given inport shapes.

        The shape rule of a block, overridden by blocks whose outport shapes
        depend on their inport shapes. It also validates the inport shapes
        and raises ValueError if the block cannot accept them. When the
        inport shapes are not known yet (None or -1), it returns what can be
        inferred without them, usually the configured outport_shapes. A block
        with inports may reject an empty list with ValueError.

        By default this returns the configured outport_shapes and ignores
        the inport shapes.
        """
        return self.outport_shapes

class ControlPort(ControlBlock):
    """Control port block with unity gain between paired inports and outports."""

    def __init__(
        self,
        name: str,
        *,
        n_inports: int = 1,
        n_outports: int = 1,
        inport_names: Optional[List[str]] = None,
        outport_names: Optional[List[str]] = None,
        **data: Any,
    ):
        if inport_names is not None and len(inport_names) != n_inports:
            raise ValueError(f"ControlPort expects {n_inports} inport name(s)")
        if outport_names is not None and len(outport_names) != n_outports:
            raise ValueError(f"ControlPort expects {n_outports} outport name(s)")

        if n_inports > 0 and n_outports > 0:
            if n_inports != n_outports:
                raise ValueError("ControlPort requires matching nonzero inport/outport counts")

            inport_shapes = data.get("inport_shapes", -1)
            outport_shapes = data.get("outport_shapes", -1)
            normalized_inports = normalize_shape_list(inport_shapes)
            normalized_outports = normalize_shape_list(outport_shapes)

            if normalized_inports != -1 and len(normalized_inports) != n_inports:
                raise ValueError(f"ControlPort expects {n_inports} inport shape(s)")
            if normalized_outports != -1 and len(normalized_outports) != n_outports:
                raise ValueError(f"ControlPort expects {n_outports} outport shape(s)")

            if normalized_inports == -1 and normalized_outports != -1:
                data["inport_shapes"] = normalized_outports
            elif normalized_outports == -1 and normalized_inports != -1:
                data["outport_shapes"] = normalized_inports
            elif (
                normalized_inports != -1
                and normalized_outports != -1
                and normalized_inports != normalized_outports
            ):
                raise ValueError("ControlPort inport_shapes must match outport_shapes")

        super().__init__(
            name=name,
            n_inports=n_inports,
            n_outports=n_outports,
            n_states=0,
            inport_names=inport_names,
            outport_names=outport_names,
            **data,
        )

    def get_outport_shapes_for(
        self, inport_shapes: Optional[Union[int, Sequence[Shape]]] = None
    ) -> Union[int, ShapeList]:
        """Outport shapes equal the paired inport shapes (unity gain)."""
        if self.n_outports == 0:
            return self.outport_shapes
        if inport_shapes is None:
            return self.outport_shapes
        if inport_shapes == -1:
            return self.outport_shapes
        if not inport_shapes:
            return self.outport_shapes
        normalized_inports = normalize_shape_list(inport_shapes)
        if normalized_inports == -1 or not normalized_inports:
            return self.outport_shapes
        if self.n_inports != self.n_outports:
            raise ValueError("ControlPort expects matching inport/outport counts to infer shapes")
        if len(normalized_inports) != self.n_inports:
            raise ValueError(f"ControlPort expects {self.n_inports} inport shape(s)")
        return normalized_inports

    def equation(self) -> Equation:
        """
        Identity: every outport returns its paired inport unchanged.

        One-sided boundary ports (InPort/OutPort) have no equation of their
        own; their value comes from the connected system. They raise
        NotImplementedError, which SystemODE uses to report unconnected InPorts.
        """
        if self.n_inports == 0 or self.n_outports == 0:
            raise NotImplementedError(
                f"{self.__class__.__name__} '{self.name}' is a boundary port; "
                "its value is supplied by the connected system"
            )
        if self.n_inports == 1:
            return lambda t, x, u: u[0]
        return lambda t, x, u: list(u)


class InPort(ControlPort):
    """
    Input block for the control layer.

    Used by Meters to report measured values back to the control system.
    This port has 0 inports and 1 outport with default IO names.
    """

    def __init__(self, name: str, **data: Any):
        if "inport_names" in data or "outport_names" in data:
            raise ValueError("InPort uses default IO names and does not accept inport_names/outport_names")
        inport_shapes = data.pop("inport_shapes", None)
        outport_shapes = data.get("outport_shapes", None)
        if inport_shapes is not None:
            if outport_shapes is None:
                data["outport_shapes"] = inport_shapes
            else:
                normalized_inports = normalize_shape_list(inport_shapes)
                normalized_outports = normalize_shape_list(outport_shapes)
                if normalized_inports != normalized_outports:
                    raise ValueError("InPort inport_shapes must match outport_shapes")
        super().__init__(
            name=name,
            n_inports=0,
            n_outports=1,
            **data,
        )


class OutPort(ControlPort):
    """
    Output block for the control layer.

    Used by Sources and Switches to receive control signals from the control system.
    This port has 1 inport and 0 outports with default IO names.
    """
    is_system_output: bool = False

    def __init__(self, name: str, **data: Any):
        if "inport_names" in data or "outport_names" in data:
            raise ValueError("OutPort uses default IO names and does not accept inport_names/outport_names")
        outport_shapes = data.pop("outport_shapes", None)
        inport_shapes = data.get("inport_shapes", None)
        if outport_shapes is not None:
            if inport_shapes is None:
                data["inport_shapes"] = outport_shapes
            else:
                normalized_inports = normalize_shape_list(inport_shapes)
                normalized_outports = normalize_shape_list(outport_shapes)
                if normalized_inports != normalized_outports:
                    raise ValueError("OutPort outport_shapes must match inport_shapes")
        super().__init__(
            name=name,
            n_inports=1,
            n_outports=0,
            **data,
        )


class LinearControlBlock(ControlBlock):
    """
    Base class for linear control blocks described by state-space matrices.

    A linear block implements get_matrices_for(inport_shapes, outport_shapes)
    returning (A, B, C, D) for the resolved port shapes; static blocks return
    (None, None, None, D). get_matrices() completes and validates them; ControlODE
    builds the block's StateSpace system from it, and equation() is derived
    from it (y = C x + D u), so evaluate() works like for any other block.
    The built-in linear blocks have a single outport; a block with several
    outports gets the flat output split along its outports.
    """

    def get_matrices_for(
        self, inport_shapes: ShapeList, outport_shapes: ShapeList
    ) -> Tuple[Any, Any, Any, Any]:
        """
        Return the state-space matrices (A, B, C, D) for the given port shapes.

        The only numerical method a linear block has to implement. Static
        (stateless) blocks return (None, None, None, D); get_matrices() then
        fills in empty A, B and C.

        Args:
            inport_shapes: Resolved shape of every inport.
            outport_shapes: Resolved shape of the outport.

        Returns:
            (A, B, C, D) with A (n_states, n_states), B (n_states, n_in),
            C (n_out, n_states) and D (n_out, n_in), where n_in and n_out are
            the flattened port sizes.
        """
        raise NotImplementedError(f"get_matrices_for() not implemented for {self.__class__.__name__}")

    def get_matrices(
        self, inport_shapes: ShapeList, outport_shapes: ShapeList
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Return the validated 2-D (A, B, C, D) matrices for the given port shapes.

        Completes static blocks (A, B and C empty) and checks the matrices for
        mutual consistency, that A has n_states rows, that the B/D column
        count equals the flattened inport size and that the C/D row count
        equals the flattened outport size.

        Raises:
            ValueError: If a shape list is missing or does not match the port
                count, or a matrix dimension does not fit.
        """
        block = f"{self.__class__.__name__} '{self.name}'"
        n_in = self._flat_port_size(inport_shapes, self.n_inports, "inport")
        n_out = self._flat_port_size(outport_shapes, self.n_outports, "outport")
        A, B, C, D = self.get_matrices_for(inport_shapes, outport_shapes)
        if A is None:  # static block: no states
            D = np.atleast_2d(np.asarray(D))
            A, B, C = np.zeros((0, 0)), np.zeros((0, D.shape[1])), np.zeros((D.shape[0], 0))
        A, B, C, D = (np.atleast_2d(np.asarray(matrix)) for matrix in (A, B, C, D))
        if A.shape[0] != A.shape[1]:
            raise ValueError(f"A must be square, got shape {A.shape} for {block}")
        if B.shape[0] != A.shape[0]:
            raise ValueError(f"B.shape[0] ({B.shape[0]}) must equal A.shape[0] ({A.shape[0]}) for {block}")
        if B.shape[1] != D.shape[1]:
            raise ValueError(f"B.shape[1] ({B.shape[1]}) must equal D.shape[1] ({D.shape[1]}) for {block}")
        if C.shape[0] != D.shape[0]:
            raise ValueError(f"C.shape[0] ({C.shape[0]}) must equal D.shape[0] ({D.shape[0]}) for {block}")
        if A.shape[0] != self.n_states:
            raise ValueError(f"A.shape[0] ({A.shape[0]}) must equal n_states ({self.n_states}) for {block}")
        if D.shape[1] != n_in:
            raise ValueError(
                f"B/D column count ({D.shape[1]}) must equal the flattened inport size ({n_in}) for {block}"
            )
        if D.shape[0] != n_out:
            raise ValueError(
                f"C/D row count ({D.shape[0]}) must equal the flattened outport size ({n_out}) for {block}"
            )
        return A, B, C, D

    def _flat_port_size(self, shapes: Any, count: int, label: str) -> int:
        """Total number of elements of `count` ports with the given shapes (validated)."""
        block = f"{self.__class__.__name__} '{self.name}'"
        if shapes is None or shapes == -1:
            if count == 0:
                return 0
            raise ValueError(f"{label}_shapes must be set to get the matrices of {block}")
        if len(shapes) != count:
            raise ValueError(f"len({label}_shapes)={len(shapes)} must match n_{label}s={count} for {block}")
        total = 0
        for port, shape in enumerate(shapes):
            dims = tuple(int(dim) for dim in shape)
            if not dims or any(dim < 1 for dim in dims):
                raise ValueError(f"Invalid shape for {label} {port} of {block}: {dims}")
            total += prod(dims)
        return total

    def equation(self) -> Equation:
        """
        Linear output equation y = C x + D u, derived from get_matrices().

        The callable takes the port shapes from its inputs u and builds the
        matrices on every call. It serves evaluate(); simulations use the
        StateSpace system that ControlODE builds from get_matrices(). It returns
        the outport value in its shape, or one shaped value per outport for a
        block with several outports.
        """
        def output(t: float, x: Optional[np.ndarray], u: List[np.ndarray]) -> Any:
            inport_shapes = [infer_shape(value) for value in u]
            outport_shapes = self.get_outport_shapes_for(inport_shapes)
            _, _, C, D = self.get_matrices(inport_shapes, outport_shapes)
            y = D @ (np.concatenate([np.ravel(value) for value in u]) if u else np.zeros(D.shape[1]))
            if self.n_states > 0:
                y = y + C @ np.ravel(x)
            if self.n_outports == 1:
                return y.reshape(outport_shapes[0])
            values, start = [], 0
            for shape in outport_shapes:
                values.append(y[start:start + prod(shape)].reshape(shape))
                start += prod(shape)
            return values

        return output


class NonLinearStaticBlock(ControlBlock):
    """
    Base class for nonlinear static control blocks (no state).

    Subclasses implement equation() and, where needed, the shape rule
    get_outport_shapes_for(). ControlODE builds a NonlinearIOSystem from
    equation(). For small-signal analysis (ControlODE.linearize()) they also
    implement linearize(), the Jacobian of the output at an operating point.
    """

    def linearize(self, u_op: Sequence[Any]) -> np.ndarray:
        """
        Return the small-signal feedthrough D of the block at the input operating point u_op.

        A static block y = f(u) linearized around u_op is delta_y = D delta_u
        with D = df/du evaluated at u_op.

        Args:
            u_op: One value per inport at the operating point, in the shape of
                that inport (the same convention as the u argument of
                equation()).

        Returns:
            D with shape (n_out, n_in), where n_in and n_out are the flattened
            (row-major) inport and outport sizes; column order follows the
            inports, row order the outports.
        """
        raise NotImplementedError(f"linearize() not implemented for {self.__class__.__name__}")


class SISONonLinearStaticBlock(NonLinearStaticBlock):
    """Base class for SISO nonlinear static blocks (no state)."""

    def get_outport_shapes_for(
        self, inport_shapes: Optional[Union[int, Sequence[Shape]]] = None
    ) -> Union[int, ShapeList]:
        """Scalar in, scalar out: the single inport must be (1,), the outport is (1,)."""
        if inport_shapes is not None and inport_shapes != -1 and inport_shapes:
            if len(inport_shapes) != 1:
                raise ValueError(f"{self.__class__.__name__} expects exactly 1 inport shape")
            if inport_shapes[0] != (1,):
                raise ValueError(f"{self.__class__.__name__} expects inport_shapes == (1,)")
        return [(1,)]


class Gain(LinearControlBlock):
    """Static gain block."""

    def __init__(
        self,
        name: str,
        gain: float = 1.0,
        *,
        inport_names: Optional[List[str]] = None,
        outport_names: Optional[List[str]] = None,
        elementwise: bool = True,
        **data: Any,
    ):
        n_inports = 1
        n_outports = 1
        if inport_names is not None and len(inport_names) != n_inports:
            raise ValueError("Gain expects exactly 1 inport")
        if outport_names is not None and len(outport_names) != n_outports:
            raise ValueError("Gain expects exactly 1 outport")
        super().__init__(
            name=name,
            n_inports=n_inports,
            n_outports=n_outports,
            n_states=0,
            inport_names=inport_names,
            outport_names=outport_names,
            gain=gain,
            elementwise=elementwise,
            **data,
        )
        self.gain = gain
        self.elementwise = elementwise

    def get_outport_shapes_for(
        self, inport_shapes: Optional[Union[int, Sequence[Shape]]] = None
    ) -> Union[int, ShapeList]:
        """
        A scalar (1,) inport gives the gain shape in both modes (it scales
        the whole gain). Otherwise: elementwise -> the inport shape, which
        must equal the shape of a non-scalar gain; matrix gain -> (gain rows,
        inport columns), with a 1D gain or inport treated as a column.
        Raises ValueError if the inport shape does not fit the gain.
        """
        if inport_shapes is None:
            return self.outport_shapes
        if inport_shapes == -1:
            return self.outport_shapes
        if not inport_shapes:
            raise ValueError("Gain expects inport_shapes for 1 inport")
        if len(inport_shapes) != 1:
            raise ValueError("Gain expects exactly 1 inport shape")
        input_shape = inport_shapes[0]
        input_is_scalar = input_shape == (1,)
        gain_shape = infer_shape(self.gain)
        gain_is_scalar = np.asarray(self.gain).ndim == 0
        if self.elementwise:
            if input_is_scalar and not gain_is_scalar:
                return [gain_shape]
            if not gain_is_scalar and input_shape != gain_shape:
                raise ValueError("Gain elementwise inport_shapes must match gain shape")
            return inport_shapes
        if input_is_scalar:
            return [gain_shape]
        if len(input_shape) == 1:
            input_shape = (input_shape[0], 1)
        elif len(input_shape) != 2:
            raise ValueError("Non-elementwise Gain requires 1D or 2D inport_shapes")
        if len(gain_shape) == 1:
            gain_shape = (gain_shape[0], 1)
        elif len(gain_shape) != 2:
            raise ValueError("Gain shape must be 1D or 2D for matrix multiplication")
        if gain_shape[1] != input_shape[0]:
            raise ValueError("Gain shape does not align with inport_shape")
        output_shape = (gain_shape[0], input_shape[1])
        return [output_shape]

    def get_matrices_for(
        self, inport_shapes: ShapeList, outport_shapes: ShapeList
    ) -> Tuple[Any, Any, Any, Any]:
        """Return the feedthrough D applying the gain to the flattened inport (static block)."""
        input_shape = tuple(inport_shapes[0])
        n_in = prod(input_shape)

        gain_arr = np.asarray(self.gain)
        gain_is_scalar = gain_arr.ndim == 0

        if self.elementwise:
            if input_shape == (1,) and not gain_is_scalar:
                D = gain_arr.reshape(-1, 1)
            elif gain_is_scalar:
                D = gain_arr * np.eye(n_in)
            else:
                gain_flat = gain_arr.reshape(-1)
                if gain_flat.size != n_in:
                    raise ValueError("Gain elementwise inport_shapes must match gain shape")
                D = np.diag(gain_flat)
        elif input_shape == (1,):
            D = gain_arr.reshape(-1, 1)
        else:
            if len(input_shape) == 1:
                input_shape = (input_shape[0], 1)
            elif len(input_shape) != 2:
                raise ValueError("Non-elementwise Gain requires 1D or 2D inport_shapes")

            if gain_arr.ndim == 0:
                gain_mat = gain_arr.reshape((1, 1))
            elif gain_arr.ndim == 1:
                gain_mat = gain_arr.reshape((-1, 1))
            elif gain_arr.ndim == 2:
                gain_mat = gain_arr
            else:
                raise ValueError("Gain shape must be 1D or 2D for matrix multiplication")

            # Row-major vectorization: vec(Y) = kron(G, I) @ vec(U).
            D = np.kron(gain_mat, np.eye(int(input_shape[1])))

        return None, None, None, D


class Sum(LinearControlBlock):
    """Summing junction with sign pattern, reducing single-inport vectors to scalars."""

    def __init__(
        self,
        name: str,
        signs: Optional[List[int]] = "++",
        n_inports: Optional[int] = 2,
        *,
        inport_names: Optional[List[str]] = None,
        outport_names: Optional[List[str]] = None,
        **data: Any,
    ):
        # convert signs to list of ints (+1/-1 for '+'/'-')
        if isinstance(signs, str):
            out = []
            for ch in signs:
                if ch == '+':
                    out.append(1)
                elif ch == '-':
                    out.append(-1)
                else:
                    raise ValueError("Invalid sign character " + ch)
            signs = out
        
        if n_inports is not None and signs and len(signs) != n_inports:
            raise ValueError(f"Expected {n_inports} signs, got {len(signs)}")
        if n_inports is None and not signs:
            raise ValueError("Either n_inports or signs must be provided")

        resolved_n_inports = len(signs) if signs and n_inports is None else n_inports
        if inport_names is not None and resolved_n_inports != len(inport_names):
            raise ValueError(
                f"n_inports ({resolved_n_inports}) must match len(inport_names) ({len(inport_names)})"
            )
        if resolved_n_inports < 1:
            raise ValueError("n_inports must be >= 1")
        if outport_names is not None and len(outport_names) != 1:
            raise ValueError("Sum expects exactly 1 outport")

        super().__init__(
            name=name,
            n_inports=resolved_n_inports,
            n_outports=1,
            n_states=0,
            inport_names=inport_names,
            outport_names=outport_names,
            **data,
        )
        self.signs = signs if signs else [1 for _ in range(resolved_n_inports)]


    def get_outport_shapes_for(
        self, inport_shapes: Optional[Union[int, Sequence[Shape]]] = None
    ) -> Union[int, ShapeList]:
        """
        All inports must share one shape, which is the outport shape. A single
        inport is summed to a scalar, so the outport is (1,).
        """
        if self.n_inports == 1:
            if inport_shapes is None or inport_shapes == -1:
                return [(1,)]
            if not inport_shapes:
                raise ValueError("Sum expects inport_shapes for all inports")
            if len(inport_shapes) != self.n_inports:
                raise ValueError("Sum inport_shapes length must match n_inports")
            return [(1,)]
        if inport_shapes is None:
            return self.outport_shapes
        if inport_shapes == -1:
            return self.outport_shapes
        if not inport_shapes:
            raise ValueError("Sum expects inport_shapes for all inports")
        if len(inport_shapes) != self.n_inports:
            raise ValueError("Sum inport_shapes length must match n_inports")
        # validate that all inport_shapes are the same
        first_input_shape = inport_shapes[0]
        for shape in inport_shapes[1:]:
            if shape != first_input_shape:
                raise ValueError("All inport_shapes must be the same for Sum block. Got " + str(inport_shapes))
        return [first_input_shape]

    def get_matrices_for(
        self, inport_shapes: ShapeList, outport_shapes: ShapeList
    ) -> Tuple[Any, Any, Any, Any]:
        """Return the feedthrough D applying the sign pattern to the flattened inports (static block)."""
        n = prod(outport_shapes[0])
        if self.n_inports == 1:
            # A single vector inport is reduced to a signed scalar sum.
            D = self.signs[0] * np.ones((n, prod(inport_shapes[0])))
        else:
            D = np.hstack([sign * np.eye(n) for sign in self.signs])
        return None, None, None, D


class Sin(SISONonLinearStaticBlock):
    """Sine block."""

    def __init__(
        self,
        name: str,
        *,
        inport_names: Optional[List[str]] = None,
        outport_names: Optional[List[str]] = None,
        **data: Any,
    ):
        n_inports = 1
        n_outports = 1
        if inport_names is not None and len(inport_names) != n_inports:
            raise ValueError("Sin expects exactly 1 inport")
        if outport_names is not None and len(outport_names) != n_outports:
            raise ValueError("Sin expects exactly 1 outport")
        data.setdefault("outport_shapes", [(1,)])
        super().__init__(
            name=name,
            n_inports=n_inports,
            n_outports=n_outports,
            n_states=0,
            inport_names=inport_names,
            outport_names=outport_names,
            **data,
        )

    def equation(self) -> Equation:
        """Return f(t, x, u) = sin(u) of the single inport."""
        return lambda t, x, u: np.sin(u[0])

    def linearize(self, u_op: Sequence[Any]) -> np.ndarray:
        """Return D = cos(u_op), the derivative of sin(u) at the operating point."""
        return np.diag(np.cos(np.ravel(np.asarray(u_op[0], dtype=float))))


class Cos(SISONonLinearStaticBlock):
    """Cosine block."""

    def __init__(
        self,
        name: str,
        *,
        inport_names: Optional[List[str]] = None,
        outport_names: Optional[List[str]] = None,
        **data: Any,
    ):
        n_inports = 1
        n_outports = 1
        if inport_names is not None and len(inport_names) != n_inports:
            raise ValueError("Cos expects exactly 1 inport")
        if outport_names is not None and len(outport_names) != n_outports:
            raise ValueError("Cos expects exactly 1 outport")
        data.setdefault("outport_shapes", [(1,)])
        super().__init__(
            name=name,
            n_inports=n_inports,
            n_outports=n_outports,
            n_states=0,
            inport_names=inport_names,
            outport_names=outport_names,
            **data,
        )

    def equation(self) -> Equation:
        """Return f(t, x, u) = cos(u) of the single inport."""
        return lambda t, x, u: np.cos(u[0])

    def linearize(self, u_op: Sequence[Any]) -> np.ndarray:
        """Return D = -sin(u_op), the derivative of cos(u) at the operating point."""
        return np.diag(-np.sin(np.ravel(np.asarray(u_op[0], dtype=float))))


class Product(NonLinearStaticBlock):
    """Elementwise product of multiple inports."""

    def __init__(
        self,
        name: str,
        n_inports: int = 2,
        *,
        inport_names: Optional[List[str]] = None,
        outport_names: Optional[List[str]] = None,
        elementwise: bool = True,
        **data: Any,
    ):
        if n_inports < 1:
            raise ValueError("n_inports must be >= 1")
        if inport_names is not None and len(inport_names) != n_inports:
            raise ValueError(
                f"n_inports ({n_inports}) must match len(inport_names) ({len(inport_names)})"
            )
        if outport_names is not None and len(outport_names) != 1:
            raise ValueError("Product expects exactly 1 outport")

        if elementwise is False:
            raise NotImplementedError("Product block only supports elementwise=True")

        super().__init__(
            name=name,
            n_inports=n_inports,
            n_outports=1,
            n_states=0,
            inport_names=inport_names,
            outport_names=outport_names,
            elementwise=elementwise,
            **data,
        )
        self.elementwise = elementwise

    def get_outport_shapes_for(
        self, inport_shapes: Optional[Union[int, Sequence[Shape]]] = None
    ) -> Union[int, ShapeList]:
        """Inports share one shape or are scalar (1,); the outport has the shared shape."""
        if inport_shapes is None:
            return self.outport_shapes
        if inport_shapes == -1:
            return self.outport_shapes
        if not inport_shapes:
            raise ValueError("Product expects inport_shapes for all inports")
        if len(inport_shapes) != self.n_inports:
            raise ValueError("Product inport_shapes length must match n_inports")
        if not self.elementwise:
            raise NotImplementedError("Product block only supports elementwise=True")

        base_shape: Optional[Shape] = None
        for shape in inport_shapes:
            if shape == (1,):
                continue
            if base_shape is None:
                base_shape = shape
            elif shape != base_shape:
                raise ValueError(
                    "All inport_shapes must be the same or scalar (1,) for Product block. Got "
                    + str(inport_shapes)
                )

        if base_shape is None:
            base_shape = (1,)

        return [base_shape]

    def equation(self) -> Equation:
        """Return f(t, x, u) = elementwise product of all inports; scalar (1,) inports broadcast."""
        def output(t: float, x: Optional[np.ndarray], u: List[np.ndarray]) -> np.ndarray:
            y = u[0]
            for value in u[1:]:
                y = y * value
            return y

        return output

    def linearize(self, u_op: Sequence[Any]) -> np.ndarray:
        """
        Return D = [dy/du_1, ..., dy/du_k] of the elementwise product at u_op.

        The derivative with respect to inport k is the product of all other
        inports (computed directly, so zero-valued inports are handled). An
        inport of the outport's shape contributes the diagonal block
        diag(prod_{j != k} u_j); a scalar (1,) inport that is broadcast over a
        larger outport contributes the column prod_{j != k} u_j.
        """
        values = [np.asarray(value, dtype=float) for value in u_op]
        if len(values) != self.n_inports:
            raise ValueError(
                f"Product '{self.name}' expects {self.n_inports} inport value(s) in u_op, got {len(values)}"
            )
        out_shape = np.broadcast_shapes(*(value.shape for value in values))
        n_out = prod(out_shape)
        columns = []
        for k, value in enumerate(values):
            others = np.ones(out_shape)
            for j, other in enumerate(values):
                if j != k:
                    others = others * other
            others = others.reshape(-1)
            if value.size == n_out:
                columns.append(np.diag(others))
            else:  # scalar inport broadcast over the outport
                columns.append(others.reshape(-1, 1))
        return np.hstack(columns)


class Mux(LinearControlBlock):
    """Multiplexer block that stacks multiple inports vertically.

    All inports must be 1D column vectors; the outport is the 1D vector of
    their summed length. D is the identity matrix (pure feedthrough).
    """

    def __init__(
        self,
        name: str,
        n_inports: int = 2,
        *,
        inport_names: Optional[List[str]] = None,
        outport_names: Optional[List[str]] = None,
        **data: Any,
    ):
        if n_inports < 1:
            raise ValueError("n_inports must be >= 1")
        if inport_names is not None and len(inport_names) != n_inports:
            raise ValueError(
                f"n_inports ({n_inports}) must match len(inport_names) ({len(inport_names)})"
            )
        if outport_names is not None and len(outport_names) != 1:
            raise ValueError("Mux expects exactly 1 outport")

        super().__init__(
            name=name,
            n_inports=n_inports,
            n_outports=1,
            n_states=0,
            inport_names=inport_names,
            outport_names=outport_names,
            **data,
        )

    def get_outport_shapes_for(
        self, inport_shapes: Optional[Union[int, Sequence[Shape]]] = None
    ) -> Union[int, ShapeList]:
        """1D inports of lengths n_1, ..., n_k give the outport shape (n_1 + ... + n_k,)."""
        if inport_shapes is None:
            return self.outport_shapes
        if inport_shapes == -1:
            return self.outport_shapes
        if not inport_shapes:
            raise ValueError("Mux expects inport_shapes for all inports")
        if len(inport_shapes) != self.n_inports:
            raise ValueError("Mux inport_shapes length must match n_inports")

        # All inports must be single column vectors (1D shapes)
        for i, shape in enumerate(inport_shapes):
            if len(shape) != 1:
                raise ValueError(
                    f"Mux inports must be single column vectors. "
                    f"Inport {i} has shape {shape}."
                )

        # Sum up all rows (first dimension of each shape)
        total_rows = sum(shape[0] for shape in inport_shapes)

        return [(total_rows,)]

    def get_matrices_for(
        self, inport_shapes: ShapeList, outport_shapes: ShapeList
    ) -> Tuple[Any, Any, Any, Any]:
        """Return the identity feedthrough stacking the flattened inports into the outport (static block)."""
        return None, None, None, np.eye(prod(outport_shapes[0]))


class StateSpaceModel(LinearControlBlock):
    """Full state-space block."""

    _x_init: Optional[np.ndarray] = PrivateAttr(default=None)

    def __init__(
        self,
        name: str,
        A=np.asarray([-1]),
        B=np.asarray([1]),
        C=np.asarray([1]),
        D=np.asarray([0]),
        x_init: Optional[Any] = None,
        x_names: Optional[List[str]] = None,
        *,
        inport_names: Optional[List[str]] = None,
        outport_names: Optional[List[str]] = None,
        **data: Any,
    ):
        A_arr = np.atleast_2d(np.asarray(A))
        B_arr = np.atleast_2d(np.asarray(B))
        C_arr = np.atleast_2d(np.asarray(C))
        D_arr = np.atleast_2d(np.asarray(D))

        n_states = A_arr.shape[0]
        
        # inport/outport vector size will be inferred by inport/outport_shapes
        n_inports = 1
        n_outports = 1

        super().__init__(
            name=name,
            n_inports=n_inports,
            n_outports=n_outports,
            n_states=n_states,
            inport_names=inport_names,
            outport_names=outport_names,
            state_names=x_names,
            **data,
        )

        self.A = A_arr
        self.B = B_arr
        self.C = C_arr
        self.D = D_arr

        self._x_init = None
        self.x_init = x_init
        self.x_names = list(self.state_names) if self.state_names is not None else []

    @property
    def x_init(self) -> np.ndarray:
        """Return the initial state vector, defaulting to zeros when unset."""
        if self._x_init is None:
            return np.zeros((self.A.shape[0], 1))
        return self._x_init

    @x_init.setter
    def x_init(self, x_init: Optional[Any]) -> None:
        """Set the initial state vector, enforcing size compatibility with A."""
        if x_init is None:
            self._x_init = None
            return

        x_arr = np.asarray(x_init)
        if x_arr.ndim == 0:
            x_arr = x_arr.reshape(1)
        if x_arr.ndim == 2 and 1 in x_arr.shape:
            x_arr = x_arr.reshape(-1)
        if x_arr.ndim != 1:
            raise ValueError("StateSpaceModel x_init must be a vector")

        n_states = self.A.shape[0]
        if x_arr.shape[0] != n_states:
            raise ValueError(
                f"StateSpaceModel x_init length ({x_arr.shape[0]}) must match A.shape[0] ({n_states})"
            )
        self._x_init = x_arr.reshape(n_states, 1)

    @property
    def direct_feedthrough(self) -> bool:
        """True if D has a nonzero entry; with D = 0 the output y = C x depends on the state only."""
        return bool(np.any(self.D))

    def get_outport_shapes_for(
        self, inport_shapes: Optional[Union[int, Sequence[Shape]]] = None
    ) -> Union[int, ShapeList]:
        """
        The outport is the 1D vector (C.shape[0],). A known inport must have
        B.shape[1] == D.shape[1] elements.
        """
        if inport_shapes is not None and inport_shapes != -1:
            if not inport_shapes:
                raise ValueError("StateSpaceModel expects inport_shapes for 1 inport")
            if len(inport_shapes) != 1:
                raise ValueError("StateSpaceModel expects exactly 1 inport shape")

            n_inports_from_shape = int(np.prod(inport_shapes[0], dtype=np.int64))

            # Input size must match second dimension of B and D
            if n_inports_from_shape != self.B.shape[1]:
                raise ValueError(
                    f"StateSpaceModel inport size ({n_inports_from_shape}) must match B.shape[1] ({self.B.shape[1]})"
                )
            if n_inports_from_shape != self.D.shape[1]:
                raise ValueError(
                    f"StateSpaceModel inport size ({n_inports_from_shape}) must match D.shape[1] ({self.D.shape[1]})"
                )

        # Output size is determined by first dimension of C and D
        output_shape = self.C.shape[0]
        return [(output_shape,)]

    def get_matrices_for(
        self, inport_shapes: ShapeList, outport_shapes: ShapeList
    ) -> Tuple[Any, Any, Any, Any]:
        """Return the configured A, B, C, D matrices."""
        return self.A, self.B, self.C, self.D


class Integrator(StateSpaceModel):
    """Integrator block modeled as a state-space system (A=D=0, B=C=1)."""

    def __init__(
        self,
        name: str,
        x_init: float = 0.0,
        x_name: Optional[str] = None,
        *,
        inport_names: Optional[List[str]] = None,
        outport_names: Optional[List[str]] = None,
        **data: Any,
    ):
        n_inports = 1
        n_outports = 1
        if inport_names is not None and len(inport_names) != n_inports:
            raise ValueError("Integrator expects exactly 1 inport")
        if outport_names is not None and len(outport_names) != n_outports:
            raise ValueError("Integrator expects exactly 1 outport")
        state_names = [x_name] if x_name is not None else None
        super().__init__(
            name=name,
            A=0.0,
            B=1.0,
            C=1.0,
            D=0.0,
            x_init=x_init,
            x_names=state_names,
            inport_names=inport_names,
            outport_names=outport_names,
            **data,
        )


class ControlSource(ControlBlock):
    """
    Base class for source blocks u(t): no inports, one outport.

    Subclasses implement equation(), returning f(t, x, u): the source value
    at time t (a scalar or an array in the configured outport shape); x and u
    are unused. Sources contribute no IO subsystem: the ODE layers sample
    them with evaluate(t).
    """

    def __init__(self, name: str, outport_names: Optional[List[str]] = None, **data: Any):
        if "outport_shapes" not in data:
            data["outport_shapes"] = [(1,)]
        super().__init__(
            name=name,
            n_inports=0,
            n_outports=1,
            n_states=0,
            inport_names=[],
            outport_names=outport_names,
            **data,
        )


class Step(ControlSource):
    """Step source block.

    ``t0`` is declared as a sampling point (``sampling_t`` defaults to ``[t0]``),
    so the Engine steps onto the jump exactly.
    """

    def __init__(
        self,
        name: str,
        t0: float = 0.0,
        initial_value: float = 0.0,
        final_value: float = 1.0,
        *,
        outport_names: Optional[List[str]] = None,
        **data: Any,
    ):
        data.pop("outport_shapes", None)
        initial_shape = infer_shape(initial_value)
        final_shape = infer_shape(final_value)
        if initial_shape != final_shape:
            raise ValueError(
                "Step initial_value and final_value must have the same dimension "
                f"(got {initial_shape} and {final_shape})"
            )
        data.setdefault("sampling_t", [float(t0)])
        super().__init__(name=name, outport_names=outport_names, outport_shapes=[initial_shape], **data)
        self.t0 = t0
        self.initial_value = initial_value
        self.final_value = final_value

    def equation(self) -> Equation:
        """Return f(t) = initial_value before t0 and final_value from t0 on."""
        return lambda t, x, u: self.initial_value if t < self.t0 else self.final_value


class Constant(ControlSource):
    """Constant output source."""

    def __init__(self, name: str, value: Any, *, outport_names: Optional[List[str]] = None, **data: Any):
        data.pop("outport_shapes", None)
        output_shape = infer_shape(value)
        super().__init__(name=name, outport_names=outport_names, outport_shapes=[output_shape], **data)
        self.value = value

    def equation(self) -> Equation:
        """Return f(t) = the constant value."""
        return lambda t, x, u: self.value


class CosineSource(ControlSource):
    """Cosine source block with fixed amplitude, omega, and phase."""

    def __init__(self, name: str, amplitude: float, omega: float, phase: float, **data: Any):
        """Initialize a cosine source with amplitude, angular frequency, and phase."""
        super().__init__(name=name, **data)
        self.amplitude = float(amplitude)
        self.omega = float(omega)
        self.phase = float(phase)

    def equation(self) -> Equation:
        """Return f(t) = amplitude * cos(omega * t + phase)."""
        return lambda t, x, u: self.amplitude * cos(self.omega * t + self.phase)


class FixedPWM(ControlSource):
    """PWM source with fixed duty cycle and frequency.

    Each period starts with the on-phase: the output is 1.0 for
    t in [k/frequency, (k + duty_cycle)/frequency) and 0.0 for the rest of
    the period, for every integer k. The switching edges are declared as
    sampling specifications (sampling_t anchors at the rising and falling
    edge, repeated with sampling_period = 1/frequency) so the Engine steps
    onto them exactly.
    """

    def __init__(self, name: str, duty_cycle: float, frequency: float, **data: Any):
        """Initialize a PWM source with duty cycle in [0, 1] and frequency in Hz."""
        duty_cycle = float(duty_cycle)
        frequency = float(frequency)
        if not 0.0 <= duty_cycle <= 1.0:
            raise ValueError(f"FixedPWM duty_cycle must be within [0, 1], got {duty_cycle}")
        if frequency <= 0.0:
            raise ValueError(f"FixedPWM frequency must be positive, got {frequency}")
        if 0.0 < duty_cycle < 1.0:
            data.setdefault("sampling_t", [0.0, duty_cycle / frequency])
            data.setdefault("sampling_period", 1.0 / frequency)
        super().__init__(name=name, **data)
        self.duty_cycle = duty_cycle
        self.frequency = frequency

    def equation(self) -> Equation:
        """Return f(t) = 1.0 during the on-phase of the current period, else 0.0."""
        def output(t: float, x: Optional[np.ndarray], u: List[np.ndarray]) -> float:
            cycles = t * self.frequency
            phase = cycles - floor(cycles)
            # floor() lands one period low when accumulated rounding puts
            # t*frequency a few ulps below an integer edge (e.g. 0.3*10 ==
            # 2.9999999999999996): computing the edge time as k*(1/f) and mapping
            # back costs at most ~3 rounding errors. Snap only that representation
            # noise; the window scales with float resolution, never physical time,
            # so it stays far inside the offset at which the Engine evaluates the
            # one-sided limits of a breakpoint (Engine._same_instant_window).
            if 1.0 - phase <= 4.0 * ulp(max(1.0, abs(cycles))):
                phase = 0.0
            return 1.0 if phase < self.duty_cycle else 0.0

        return output


class CompositeBlock(ControlBlock):
    """
    Base class for composite control blocks assembled from simpler ControlBlocks.

    Concrete subclasses implement wiring between contained blocks in _create_control_graph().
    """

    def __init__(
        self,
        name: str,
        blocks: Optional[Sequence[ControlBlock]] = None,
        *,
        inport_names: Optional[List[str]] = None,
        outport_names: Optional[List[str]] = None,
        input_dtype: Any = None,
        output_dtype: Any = None,
        inport_shapes: Union[int, List[Tuple[int, ...]]] = -1,
        outport_shapes: Union[int, List[Tuple[int, ...]]] = -1,
    ) -> None:
        super().__init__(
            name=name,
            inport_names=inport_names,
            outport_names=outport_names,
            input_dtype=input_dtype,
            output_dtype=output_dtype,
            inport_shapes=inport_shapes,
            outport_shapes=outport_shapes,
        )
        self.blocks: List[ControlBlock] = list(blocks) if blocks is not None else []

    def expand(self) -> nx.MultiDiGraph:
        """
        Assemble a NetworkX MultiDiGraph from the contained blocks.

        Wiring is defined by subclasses; this delegates to _create_control_graph().
        """
        return self._create_control_graph()

    def _create_control_graph(self) -> nx.MultiDiGraph:
        """
        Create the control graph describing how contained blocks are wired together.

        Subclasses should override this to implement their specific wiring logic.
        """
        return nx.MultiDiGraph()
