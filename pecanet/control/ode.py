"""Control-layer ODE wrapper."""

import logging
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, TYPE_CHECKING, Union

import control
import numpy as np

from pecanet.control.blocks import (
    ControlBlock,
    ControlPort,
    ControlSource,
    LinearControlBlock,
    NonLinearStaticBlock,
)
from pecanet.base.ode import ODE
from pecanet.base.operating_point import OperatingPoint

if TYPE_CHECKING:
    from pecanet.control.model import ControlModel


class ControlODE(ODE):
    """
    ODE system wrapper for ControlModel interconnection and evaluation.

    Control blocks only describe their math (equation() or, for linear
    blocks, get_matrices_for()). ControlODE turns each block into a
    python-control IO system for its resolved port shapes (see
    block_io_system()) and interconnects them into the overall system.

    Control blocks declare no event functions yet, so :meth:`event_values` and
    :attr:`event_names` inherit the empty defaults from :class:`ODE`. Blocks
    with state-dependent discontinuities (comparators, relays) will contribute
    their zero-crossing functions here.
    """

    def __init__(self, control_model: "ControlModel"):
        """Initialize a control ODE wrapper for a ControlModel.

        Args:
            control_model: ControlModel instance backing this ODE system.
        """
        super().__init__(control_model)
        self.control_model = control_model
        self.initialized = False
        self._overall_io_system: Optional[control.InputOutputSystem] = None
        # Interconnection spec of the overall system (see interconnect_overall_io_system()):
        # its syslist holds the blocks with an IO system, in the order of control_model.blocks.
        self._interconnection: Optional[Dict[str, Any]] = None

    def initialize(self) -> None:
        """
        Initialize the control ODE system by building the overall IO system.

        interconnect_overall_io_system() also builds the inputs, outputs and
        states VarLists of this ODE, in the order of the model's block VarList.
        """
        self.interconnect_overall_io_system()
        self.initialized = True

    @staticmethod
    def _expand_port_labels(port_name: str, shape: Tuple[int, ...]) -> List[str]:
        """Expand a block port name into one scalar label per port element."""
        shape_tuple = tuple(int(dim) for dim in shape)
        if not shape_tuple:
            return [port_name]
        size = int(np.prod(shape_tuple, dtype=np.int64))
        if size == 1:
            return [port_name]
        labels: List[str] = []
        for idx in np.ndindex(shape_tuple):
            idx_suffix = ",".join(str(i) for i in idx)
            labels.append(f"{port_name}__{idx_suffix}")
        return labels

    @staticmethod
    def _flatten_ode_labels(labels: List[Any]) -> List[str]:
        """Flatten ODEVarList labels into scalar IO system labels."""
        flattened: List[str] = []
        for label in labels:
            if isinstance(label, (list, tuple, np.ndarray)):
                flat_labels = np.asarray(label).reshape(-1, order="C")
                flattened.extend(str(item) for item in flat_labels)
            else:
                flattened.append(str(label))
        return flattened

    def _set_io_system_labels(self, io_system: control.InputOutputSystem) -> None:
        """Assign IO system labels from ControlODE input/output/state metadata."""
        input_labels = self._flatten_ode_labels(self.inputs.labels)
        output_labels = self._flatten_ode_labels(self.outputs.labels)
        state_labels: List[str] = []
        for name, labels in zip(self.states.names, self.states.labels):
            for label in self._flatten_ode_labels([labels]):
                state_labels.append(f"{name}_{label}")

        if io_system.ninputs is not None and len(input_labels) == io_system.ninputs:
            io_system.set_inputs(input_labels)
        if io_system.noutputs is not None and len(output_labels) == io_system.noutputs:
            io_system.set_outputs(output_labels)
        if io_system.nstates is not None and len(state_labels) == io_system.nstates:
            io_system.set_states(state_labels)

    @property
    def overall_io_system(self) -> control.InputOutputSystem:
        """
        Get the overall interconnected IO system for the control model.

        If the system has not been built yet, this will initialize the model
        and build the interconnected system.

        Returns:
            The interconnected InputOutputSystem.
        """
        if self._overall_io_system is None:
            if not self.control_model.initialized:
                self.control_model.initialize()
            self.interconnect_overall_io_system()
        return self._overall_io_system

    @property
    def io_system(self) -> control.InputOutputSystem:
        """Return the overall interconnected IO system."""
        return self.overall_io_system

    @io_system.setter
    def io_system(self, io_system: Optional[control.InputOutputSystem]) -> None:
        """Set the cached overall IO system."""
        self._overall_io_system = io_system
        self._io_system = io_system

    @property
    def x_init(self) -> List[float]:
        """
        Initial values of the ODE states, one per state: the control model's ``x_init``.

        The control model lists them in the order of its block VarList, which
        is the order of this ODE's states (see interconnect_overall_io_system()).
        The overall IO system, and with it the states VarList, is built first
        if it does not exist yet.

        Raises:
            ValueError: If the number of values differs from the number of states.
        """
        if self._overall_io_system is None:
            _ = self.overall_io_system  # builds the IO system and the states VarList
        return self._check_x_init(self.control_model.x_init)

    def update(self, t: Any, x: Any, u: Any, sw: Any = None) -> bool:
        """Control IO system updates do not change during runtime."""
        return False

    @staticmethod
    def _port_idx_map(block: ControlBlock, shapes: Any, count: int, label: str) -> List[np.ndarray]:
        """Index arrays for `count` ports of `block` with the given shapes (see block_idx_maps())."""
        if count == 0:
            if shapes is None or shapes == -1 or len(shapes) == 0:
                return []
            raise ValueError(
                f"len({label}_shapes)={len(shapes)} must match n_{label}s=0 for block '{block.name}'"
            )
        if shapes is None or shapes == -1:
            raise ValueError(f"{label}_shapes of block '{block.name}' must be resolved to build its IO system")
        if len(shapes) != count:
            raise ValueError(
                f"len({label}_shapes)={len(shapes)} must match n_{label}s={count} for block '{block.name}'"
            )
        idx_map: List[np.ndarray] = []
        start = 0
        for port_idx, shape in enumerate(shapes):
            shape = tuple(int(dim) for dim in shape)
            if any(dim <= 0 for dim in shape):
                raise ValueError(f"Invalid shape for {label} {port_idx} of block '{block.name}': {shape}")
            size = int(np.prod(shape, dtype=np.int64))
            idx_map.append(np.arange(start, start + size, dtype=np.int64).reshape(shape, order="C"))
            start += size
        return idx_map

    @classmethod
    def block_idx_maps(
        cls, block: ControlBlock, inport_shapes: Any, outport_shapes: Any
    ) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Flat index maps of a block's ports for the given resolved port shapes.

        Entry k of each list is an integer array in the shape of port k that
        holds the positions of the port's elements in the block's flat input
        (or output) vector, in row-major order. A one-sided ControlPort
        (InPort/OutPort) is an identity system over its single side, so that
        side's map is used for both.

        Returns:
            (inport_idx_map, outport_idx_map)
        """
        inport_idx_map = cls._port_idx_map(block, inport_shapes, block.n_inports, "inport")
        outport_idx_map = cls._port_idx_map(block, outport_shapes, block.n_outports, "outport")
        if isinstance(block, ControlPort):
            if block.n_inports == 0:
                inport_idx_map = list(outport_idx_map)
            if block.n_outports == 0:
                outport_idx_map = list(inport_idx_map)
        return inport_idx_map, outport_idx_map

    @classmethod
    def block_io_system(
        cls, block: ControlBlock, inport_shapes: Any, outport_shapes: Any
    ) -> Optional[control.InputOutputSystem]:
        """
        Build the python-control IO system of one block for its resolved port shapes.

        - ControlSource: None; sources are sampled as inputs with evaluate(t).
        - ControlPort: identity StateSpace (a one-sided port passes its single
          side through).
        - LinearControlBlock: StateSpace from get_matrices(), which validates
          the matrix dimensions against n_states and the port sizes.
        - NonLinearStaticBlock: NonlinearIOSystem whose output function splits
          the flat input per inport, applies equation() and flattens the result.

        For sources and nonlinear blocks, check_equation_output() runs first,
        so a wrong-sized output is reported when the control system is
        assembled. Inputs, outputs and states are labelled with the block's
        port and state names (one label per scalar element).

        Raises:
            ValueError: If the shapes, matrices or equation output do not fit.
            NotImplementedError: For any other block type.
        """
        inport_idx_map, outport_idx_map = cls.block_idx_maps(block, inport_shapes, outport_shapes)
        return cls._build_block_io_system(block, inport_shapes, outport_shapes, inport_idx_map, outport_idx_map)

    @classmethod
    def _build_block_io_system(
        cls,
        block: ControlBlock,
        inport_shapes: Any,
        outport_shapes: Any,
        inport_idx_map: List[np.ndarray],
        outport_idx_map: List[np.ndarray],
    ) -> Optional[control.InputOutputSystem]:
        """block_io_system() for precomputed index maps (see block_idx_maps())."""
        if isinstance(block, (ControlSource, NonLinearStaticBlock)):
            cls._check_equation_output(block, inport_idx_map, outport_idx_map)
        if isinstance(block, ControlSource):
            return None
        n_in = sum(idx.size for idx in inport_idx_map)
        n_out = sum(idx.size for idx in outport_idx_map)
        if isinstance(block, ControlPort):
            if block.n_inports > 0 and block.n_outports > 0 and list(inport_shapes) != list(outport_shapes):
                raise ValueError(
                    f"ControlPort '{block.name}' inport_shapes {inport_shapes} must match "
                    f"outport_shapes {outport_shapes}"
                )
            io_system = control.ss(
                np.zeros((0, 0)), np.zeros((0, n_in)), np.zeros((n_out, 0)), np.eye(n_in), name=block.name
            )
        elif isinstance(block, LinearControlBlock):
            io_system = control.ss(*block.get_matrices(inport_shapes, outport_shapes), name=block.name)
        elif isinstance(block, NonLinearStaticBlock):
            io_system = control.NonlinearIOSystem(
                None,
                cls._flat_output_function(block, inport_idx_map),
                inputs=n_in,
                outputs=n_out,
                name=block.name,
                dt=0,
            )
        else:
            raise NotImplementedError(
                f"ControlODE cannot build an IO system for {block.__class__.__name__} '{block.name}'"
            )
        cls._set_block_labels(io_system, block, inport_shapes, outport_shapes)
        return io_system

    @classmethod
    def check_equation_output(
        cls, block: ControlBlock, inport_shapes: Any, outport_shapes: Any, t: float = 0.0
    ) -> None:
        """
        Verify that block.equation() returns one value per outport in the outport's shape.

        Evaluates the equation once at time t with probe inputs (an array of
        ones per inport) and a zero state vector, and checks that equation()
        returns a callable and that the number, the shape and the numeric type
        of the returned values match the given outport shapes. A numeric scalar
        is accepted for an outport of size 1.

        block_io_system() runs this check for nonlinear blocks and sources, so a
        wrong-sized output is reported when the control system is assembled
        rather than when it is simulated. equation() must therefore be
        evaluable at the probe time (t=0 by default) and should be free of side
        effects: the probe call is an extra evaluation that happens on every
        build of the control system.

        Raises:
            ValueError: If equation() raises (NotImplementedError passes
                through) or does not return a callable, if the callable
                raises at the probe time, or if it returns a number of values
                that does not match n_outports, a non-numeric value, or a value
                that does not have its outport's shape.
        """
        inport_idx_map, outport_idx_map = cls.block_idx_maps(block, inport_shapes, outport_shapes)
        cls._check_equation_output(block, inport_idx_map, outport_idx_map, t)

    @staticmethod
    def _check_equation_output(
        block: ControlBlock,
        inport_idx_map: List[np.ndarray],
        outport_idx_map: List[np.ndarray],
        t: float = 0.0,
    ) -> None:
        """check_equation_output() for precomputed index maps (see block_idx_maps())."""
        name = f"{block.__class__.__name__} '{block.name}'"
        try:
            equation = block.equation()
        except NotImplementedError:
            raise
        except Exception as exc:
            raise ValueError(
                f"{name}.equation() raised {type(exc).__name__}: {exc} while building the output equation; "
                "equation() must return a callable f(t, x, u)"
            ) from exc
        if not callable(equation):
            raise ValueError(
                f"{name}.equation() must return a callable f(t, x, u), got {type(equation).__name__}"
            )
        inputs = [np.ones(idx.shape) for idx in inport_idx_map] if block.n_inports else []
        x = np.zeros(block.n_states) if block.n_states else None
        try:
            with np.errstate(all="ignore"):
                y = equation(t, x, inputs)
        except NotImplementedError:
            raise
        except Exception as exc:
            raise ValueError(
                f"{name}.equation() raised {type(exc).__name__}: {exc} during the output check at t={t}; "
                "equation() must be evaluable at the probe time (see ControlODE.check_equation_output())"
            ) from exc

        if block.n_outports == 1:
            values = [y]
        else:
            try:
                values = list(y)
            except TypeError:
                raise ValueError(
                    f"{name}.equation() must return one value per outport "
                    f"({block.n_outports}), got {type(y).__name__}"
                ) from None
            if len(values) != block.n_outports:
                raise ValueError(
                    f"{name}.equation() must return one value per outport "
                    f"({block.n_outports}), got {len(values)}"
                )

        for port, (value, idx) in enumerate(zip(values, outport_idx_map)):
            arr = np.asarray(value)
            if not (np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_)):
                raise ValueError(
                    f"{name}.equation() returned a non-numeric value of type "
                    f"{type(value).__name__} for outport {port}"
                )
            if arr.shape == idx.shape or (arr.ndim == 0 and idx.size == 1):
                continue
            raise ValueError(
                f"{name}.equation() returned shape {arr.shape} for outport {port}; expected {idx.shape}"
            )

    @staticmethod
    def _flat_output_function(block: ControlBlock, inport_idx_map: List[np.ndarray]) -> Callable[..., np.ndarray]:
        """
        Wrap block.equation() into the flat output function of a NonlinearIOSystem.

        The returned outfcn(t, x, u, params) splits the flat input u into one
        array per inport (in the inport's shape, via inport_idx_map), applies
        the equation and returns the outport values as one flat vector. The
        system is static, so the equation gets x=None, as in evaluate().
        """
        equation = block.equation()
        if block.n_outports == 1:
            def outfcn(t, x, u, params=None):
                return np.ravel(equation(t, None, [u[idx] for idx in inport_idx_map]))
        else:
            def outfcn(t, x, u, params=None):
                outputs = equation(t, None, [u[idx] for idx in inport_idx_map])
                return np.concatenate([np.ravel(value) for value in outputs])
        return outfcn

    @classmethod
    def _set_block_labels(
        cls, io_system: control.InputOutputSystem, block: ControlBlock, inport_shapes: Any, outport_shapes: Any
    ) -> None:
        """
        Label a block's IO system with its port and state names.

        python-control expects one label per scalar channel, so every port
        name is expanded across its shape (see _expand_port_labels()). A side
        without port names (e.g. the input of an InPort) keeps generic labels.

        Raises:
            ValueError: If the number of port names does not match the number
                of port shapes, or a label count does not match the system.
        """
        def port_labels(names: Optional[List[str]], shapes: Any) -> List[str]:
            if not names:
                return []
            if shapes is None or shapes == -1:
                shapes = []  # unresolved only for a side without ports (see block_idx_maps())
            if len(names) != len(shapes):
                raise ValueError(
                    f"{block.__class__.__name__} '{block.name}' has {len(names)} port name(s) "
                    f"{list(names)} for {len(shapes)} port shape(s)"
                )
            return [label for name, shape in zip(names, shapes) for label in cls._expand_port_labels(name, shape)]

        input_labels = port_labels(block.inport_names, inport_shapes)
        output_labels = port_labels(block.outport_names, outport_shapes)
        state_labels = list(block.state_names or [])
        for kind, labels, count in (
            ("Input", input_labels, io_system.ninputs),
            ("Output", output_labels, io_system.noutputs),
            ("State", state_labels, io_system.nstates),
        ):
            if labels and len(labels) != count:
                raise ValueError(
                    f"{kind} label count {len(labels)} does not match system n{kind.lower()}s {count} "
                    f"for block '{block.name}'"
                )
        io_system.set_inputs(input_labels or io_system.ninputs)
        io_system.set_outputs(output_labels or io_system.noutputs)
        io_system.set_states(state_labels or io_system.nstates)

    def interconnect_overall_io_system(self) -> control.InputOutputSystem:
        """
        Build an overall interconnected IO system for the control model.

        Everything follows the order of the model's VarLists (evaluation
        order, see ControlModel._evaluation_order()): the subsystems and the
        states follow the block VarList, the connections the signal VarList,
        and the overall inputs (InPorts and connected sources, one per scalar
        element) and outputs (OutPorts) are numbered in the order in which
        their blocks appear in the block VarList. A source drives its
        destinations through a single overall input (fan-out); a source
        without outgoing signals is not an input. The inputs, outputs and
        states VarLists of this ODE are rebuilt, so calling this again gives
        the same result.

        Returns:
            The interconnected InputOutputSystem.
        """
        model = self.control_model
        model._ensure_varlists()
        # Rebuild the input/output VarLists from scratch: extend_var() below appends
        # to them, so entries left by an earlier call would misalign idx/labels
        # with their items.
        self._inputs = None
        self._outputs = None

        syslist: List[control.InputOutputSystem] = []
        block_index: Dict[str, int] = {}
        input_idx_maps: Dict[str, List[np.ndarray]] = {}
        output_idx_maps: Dict[str, List[np.ndarray]] = {}

        skipped = 0
        all_blocks = []
        for idx, block in enumerate(model.blocks.items):
            sim_info = block.sim_info
            if sim_info is None:
                raise ValueError(f"sim_info must be set for block '{block.name}' to build its IO system")
            inport_shapes, outport_shapes = sim_info.inport_shapes, sim_info.outport_shapes
            input_idx_map, output_idx_map = self.block_idx_maps(block, inport_shapes, outport_shapes)
            block_sys = self._build_block_io_system(
                block, inport_shapes, outport_shapes, input_idx_map, output_idx_map
            )
            sim_info.inport_idx_map = input_idx_map
            sim_info.outport_idx_map = output_idx_map
            sim_info.io_system = block_sys
            all_blocks.append(block.name)
            input_idx_maps[block.name] = input_idx_map
            output_idx_maps[block.name] = output_idx_map
            if block_sys is None:
                skipped += 1
            else:
                block_index[block.name] = idx - skipped
                syslist.append(block_sys)

        connections: List[List[Tuple[int, int]]] = []
        inplist_idx: List[Union[Tuple[int, int], List[Tuple[int, int]]]] = []
        outlist_idx: List[Tuple[int, int]] = []
        input_names: List[str] = []
        output_names: List[str] = []

        global_input_blocks = model.inports.items + model.sources.items
        global_output_blocks = model.outports.items

        global_input_block_names = {block.name for block in global_input_blocks}
        global_output_block_names = {block.name for block in global_output_blocks}
        
        global_input_idx = 0
        global_output_idx = 0
        # (source name, outport, element) -> overall input; its inplist entry
        # collects the source's destinations while the signals are wired.
        global_input_fanout: Dict[Tuple[str, int, int], int] = {}

        def add_global_inputs(block_name: str, block: Any, sys_idx: int) -> None:
            nonlocal global_input_idx
            input_ports = input_idx_maps[block_name]
            for idx_map in input_ports:
                idx_map_arr = np.asarray(idx_map)
                labels = self._expand_port_labels(block_name, idx_map_arr.shape)
                flat = idx_map_arr.reshape(-1, order="C")
                if len(labels) != flat.size:
                    raise ValueError(
                        f"Input label count {len(labels)} does not match size {flat.size} for block '{block_name}'"
                    )
                for local_idx, idx in enumerate(flat):
                    inplist_idx.append((sys_idx, int(idx)))
                    input_names.append(labels[local_idx])
                    self.inputs.extend_var(block, global_input_idx, labels[local_idx])
                    global_input_idx += 1

        def add_global_outputs(block_name: str, block: Any, sys_idx: int) -> None:
            nonlocal global_output_idx
            output_ports = output_idx_maps[block_name]
            for idx_map in output_ports:
                idx_map_arr = np.asarray(idx_map)
                labels = self._expand_port_labels(block_name, idx_map_arr.shape)
                flat = idx_map_arr.reshape(-1, order="C")
                if len(labels) != flat.size:
                    raise ValueError(
                        f"Output label count {len(labels)} does not match size {flat.size} for block '{block_name}'"
                    )
                for local_idx, idx in enumerate(flat):
                    outlist_idx.append((sys_idx, int(idx)))
                    output_names.append(labels[local_idx])
                    self.outputs.extend_var(block, global_output_idx, labels[local_idx])
                    global_output_idx += 1

        def add_source_inputs(block: Any, driven_ports: Set[int]) -> None:
            nonlocal global_input_idx
            for port_idx, idx_map in enumerate(output_idx_maps[block.name]):
                if port_idx not in driven_ports:
                    continue
                labels = self._expand_port_labels(block.name, np.asarray(idx_map).shape)
                for local_idx, label in enumerate(labels):
                    global_input_fanout[(block.name, port_idx, local_idx)] = global_input_idx
                    inplist_idx.append([])
                    input_names.append(label)
                    self.inputs.extend_var(block, global_input_idx, label)
                    global_input_idx += 1

        # Overall inputs and outputs, numbered in the order of the block VarList.
        driven_source_ports: Dict[str, Set[int]] = {}
        for signal in model.signals.items:
            if signal.src_port_idx is not None:
                driven_source_ports.setdefault(signal.src_block_name, set()).add(int(signal.src_port_idx))
        for block in model.blocks.items:
            sys_idx = block_index.get(block.name)
            if block.name in global_input_block_names:
                if sys_idx is not None:
                    add_global_inputs(block.name, block, sys_idx)
                else:
                    add_source_inputs(block, driven_source_ports.get(block.name, set()))
            elif block.name in global_output_block_names and sys_idx is not None:
                add_global_outputs(block.name, block, sys_idx)

        for signal in model.signals.items:
            if signal.src_block_name is None or signal.dst_block_name is None:
                raise ValueError(f"Signal '{signal.name}' must define src/dst block names")
            if signal.src_port_idx is None or signal.dst_port_idx is None:
                raise ValueError(f"Signal '{signal.name}' must define src/dst port indices")

            src_name = signal.src_block_name
            dst_name = signal.dst_block_name
            if src_name not in all_blocks:
                raise KeyError(f"Signal '{signal.name}' references unknown src block '{src_name}'")
            if dst_name not in all_blocks:
                raise KeyError(f"Signal '{signal.name}' references unknown dst block '{dst_name}'")

            src_sys_idx = block_index.get(src_name)
            dst_sys_idx = block_index.get(dst_name)

            src_port_idx = int(signal.src_port_idx)
            dst_port_idx = int(signal.dst_port_idx)

            src_ports = output_idx_maps[src_name]
            dst_ports = input_idx_maps[dst_name]
            if src_port_idx < 0 or src_port_idx >= len(src_ports):
                raise IndexError(
                    f"Signal '{signal.name}' src_port_idx {src_port_idx} out of range for block '{src_name}'"
                )
            if dst_port_idx < 0 or dst_port_idx >= len(dst_ports):
                raise IndexError(
                    f"Signal '{signal.name}' dst_port_idx {dst_port_idx} out of range for block '{dst_name}'"
                )

            src_idx_map = np.asarray(src_ports[src_port_idx])
            dst_idx_map = np.asarray(dst_ports[dst_port_idx])
            if src_idx_map.shape != dst_idx_map.shape:
                raise ValueError(
                    f"Signal '{signal.name}' connects mismatched shapes: "
                    f"{src_idx_map.shape} -> {dst_idx_map.shape}"
                )

            src_flat = src_idx_map.reshape(-1, order="C")
            dst_flat = dst_idx_map.reshape(-1, order="C")
            if src_flat.size != dst_flat.size:
                raise ValueError(
                    f"Signal '{signal.name}' connects mismatched sizes: "
                    f"{src_flat.size} -> {dst_flat.size}"
                )

            for local_idx, (src_idx, dst_idx) in enumerate(zip(src_flat, dst_flat)):
                src_idx_int = int(src_idx)
                dst_idx_int = int(dst_idx)

                if src_sys_idx is None and src_name in global_input_block_names:
                    # A source has no IO system: its overall input drives the destination.
                    if dst_sys_idx is None:
                        raise ValueError(
                            f"Signal '{signal.name}' targets '{dst_name}' which has no IO system"
                        )
                    entry = inplist_idx[global_input_fanout[(src_name, src_port_idx, local_idx)]]
                    destination = (dst_sys_idx, dst_idx_int)
                    if destination not in entry:
                        entry.append(destination)
                elif src_sys_idx is not None and dst_sys_idx is not None:
                    connections.append([(dst_sys_idx, dst_idx_int), (src_sys_idx, src_idx_int)])
                else:
                    raise ValueError(
                        f"Signal '{signal.name}' connects '{src_name}' -> '{dst_name}' "
                        "but one of the blocks has no IO system"
                    )

        # A source input with a single destination is given as a plain (system, input) pair.
        for global_idx in global_input_fanout.values():
            entry = inplist_idx[global_idx]
            if len(entry) == 1:
                inplist_idx[global_idx] = entry[0]

        # Populate states VarList from blocks with n_states > 0
        self._states = None  # Reset to trigger fresh ODEVarList creation
        global_state_idx = 0
        for block in model.blocks.items:
            if block.n_states > 0 and block.state_names:
                for state_name in block.state_names:
                    self.states.extend_var(block, global_state_idx, state_name)
                    global_state_idx += 1

        sys_name = model._combine_path_and_name()
        self._interconnection = {
            "connections": connections,
            "inplist_idx": inplist_idx,
            "outlist_idx": outlist_idx,
            "input_names": input_names,
            "output_names": output_names,
            "sys_name": sys_name,
        }
        if not syslist:
            # No IO-capable blocks were found; return an empty IO system.
            empty = control.ss(
                np.zeros((0, 0), dtype=float),
                np.zeros((0, 0), dtype=float),
                np.zeros((0, 0), dtype=float),
                np.zeros((0, 0), dtype=float),
                name=sys_name,
            )
            self._set_io_system_labels(empty)
            self._overall_io_system = empty
            return empty
        overall_io_system = self._interconnect_io_systems(
            syslist,
            connections,
            inplist_idx,
            outlist_idx,
            input_names,
            output_names,
            sys_name,
        )
        self._set_io_system_labels(overall_io_system)
        self._overall_io_system = overall_io_system
        logging.debug("Interconnected CONTROL IO system '%s' with %d states, %d inputs, %d outputs",
                      sys_name, overall_io_system.nstates, overall_io_system.ninputs, overall_io_system.noutputs)
        logging.debug("Input labels: %s", getattr(overall_io_system, "input_labels", []))
        logging.debug("Output labels: %s", getattr(overall_io_system, "output_labels", []))
        logging.debug("State labels: %s", getattr(overall_io_system, "state_labels", []))
        return overall_io_system

    def evaluate_internal_sources(self, t: float) -> Sequence[Any]:
        """Evaluate control source blocks at time t (one value per source, in its outport shape)."""
        return [source.evaluate(t) for source in self.control_model.blocks.sources]

    def evaluate(self, t: float, x: Optional[float] = None, u: Optional[float] = None) -> Sequence[float]:
        """
        Evaluate the interconnected IO system output at time t.

        Args:
            t: Time value for evaluation.
            x: Optional state vector.
            u: Optional input vector.

        Returns:
            System output vector at time t.
        """
        overall_io_system = self.overall_io_system
        nstates = overall_io_system.nstates
        if nstates is not None:
            if x is None:
                x_len = 0
            else:
                size = getattr(x, "size", None)
                x_len = int(size) if size is not None else int(np.size(x))
            if x_len != nstates:
                raise ValueError(f"x length {x_len} does not match system nstates {nstates}")

        ninputs = overall_io_system.ninputs
        if ninputs is not None:
            if u is None:
                u_len = 0
            else:
                size = getattr(u, "size", None)
                u_len = int(size) if size is not None else int(np.size(u))
            if u_len != ninputs:
                raise ValueError(f"u length {u_len} does not match system ninputs {ninputs}")

        return overall_io_system.output(t, x, u)

    def find_steady_state(
        self,
        u0: np.ndarray,
        x0: Optional[np.ndarray] = None,
    ) -> OperatingPoint:
        """
        Find the steady-state operating point for a constant input u0.

        For linear systems (StateSpace), solves 0 = Ax_ss + Bu0 directly
        via x_ss = -A^{-1} B u0.

        For nonlinear systems, delegates to control.find_operating_point()
        using x0 as the initial state guess (defaults to zeros).

        Args:
            u0: Constant input vector of length ninputs.
            x0: Initial state guess of length nstates (nonlinear only).
                Defaults to zeros if not provided.

        Returns:
            OperatingPoint with input/state labels from the overall IO system and
            values corresponding to the steady-state solution.

        Raises:
            ValueError: If u0 has wrong length or system has no states.
            np.linalg.LinAlgError: If A is singular (linear case).
        """
        sys_io = self.overall_io_system
        u0 = np.asarray(u0, dtype=float).ravel()

        if sys_io.ninputs is not None and u0.size != sys_io.ninputs:
            raise ValueError(
                f"u0 length {u0.size} does not match system ninputs {sys_io.ninputs}"
            )

        if sys_io.nstates is None or sys_io.nstates == 0:
            raise ValueError("System has no states; steady-state is trivial")

        # Linear path
        if isinstance(sys_io, control.StateSpace):
            A = np.atleast_2d(sys_io.A)
            B = np.atleast_2d(sys_io.B)
            x_ss = -np.linalg.solve(A, B @ u0)
            u_ss = u0
        else:
            # Nonlinear path
            if x0 is None:
                x0 = np.zeros(sys_io.nstates)
            else:
                x0 = np.asarray(x0, dtype=float).ravel()

            op = control.find_operating_point(sys_io, x0, u0)
            x_ss = np.asarray(op[0], dtype=float).ravel()
            if isinstance(op, (list, tuple)) and len(op) > 1 and op[1] is not None:
                u_ss = np.asarray(op[1], dtype=float).ravel()
            else:
                u_ss = u0

        def _fallback_names(count: int, prefix: str) -> List[str]:
            if count <= 0:
                return []
            if count == 1:
                return [prefix]
            return [f"{prefix}{i}" for i in range(1, count + 1)]

        def _coerce_labels(raw_labels: Optional[Any], count: int, prefix: str) -> List[str]:
            if raw_labels is None:
                return _fallback_names(count, prefix)
            if isinstance(raw_labels, (list, tuple, np.ndarray)):
                labels = [str(label) for label in raw_labels]
            else:
                labels = [str(raw_labels)]
            if len(labels) != count:
                return _fallback_names(count, prefix)
            return labels

        input_count = sys_io.ninputs if sys_io.ninputs is not None else int(np.size(u_ss))
        state_count = sys_io.nstates if sys_io.nstates is not None else int(np.size(x_ss))

        input_labels = _coerce_labels(getattr(sys_io, "input_labels", None), input_count, "u")
        state_labels = _coerce_labels(getattr(sys_io, "state_labels", None), state_count, "x")

        op_point = OperatingPoint(
            input_names=list(input_labels),
            state_names=list(state_labels),
        )
        op_point.input_values = [float(val) for val in np.asarray(u_ss, dtype=float).ravel()]
        op_point.state_values = [float(val) for val in np.asarray(x_ss, dtype=float).ravel()]
        return op_point

    @staticmethod
    def _op_vector(
        names: Sequence[str], values: Sequence[Optional[float]], labels: Sequence[str], kind: str
    ) -> np.ndarray:
        """
        Order operating-point values by the overall system's labels.

        Raises:
            ValueError: If names and values differ in length, a name is
                duplicated or unknown, or a label has no (or a None) value.
        """
        names = [str(name) for name in names]
        if len(names) != len(values):
            raise ValueError(f"Operating point has {len(names)} {kind} name(s) but {len(values)} value(s)")
        if len(set(names)) != len(names):
            raise ValueError(f"Operating point {kind} names must be unique, got {names}")
        labels = [str(label) for label in labels]
        unknown = [name for name in names if name not in labels]
        if unknown:
            raise ValueError(f"Operating point has unknown {kind}(s) {unknown}; system {kind}s are {labels}")
        value_map = dict(zip(names, values))
        missing = [label for label in labels if value_map.get(label) is None]
        if missing:
            raise ValueError(f"Operating point is missing {kind} value(s) for {missing}")
        return np.asarray([float(value_map[label]) for label in labels], dtype=float)

    def _block_inputs_at(self, x_op: np.ndarray, u_op: np.ndarray, t: float = 0.0) -> Dict[str, List[np.ndarray]]:
        """
        Inport values of every block at the operating point (x_op, u_op), by block name.

        Evaluates the block outputs in one pass over the model's block VarList,
        which is in evaluation order (see ControlModel._evaluation_order()): a
        block with direct feedthrough is reached after all blocks that drive
        it, so its inputs are known; a block without direct feedthrough may be
        reached earlier and gets its output from its state alone. The values
        of the global inputs (InPorts, sources) and of the block states are
        taken from u_op and x_op through this ODE's inputs and states
        VarLists. Several signals into one inport are summed, as in the
        interconnected system.

        Args:
            x_op: Overall state vector, ordered like overall_io_system's states.
            u_op: Overall input vector, ordered like overall_io_system's inputs.
            t: Time at which the block outputs are evaluated.

        Returns:
            Block name -> one array per inport, in the inport's shape (for the
            blocks with inports).

        Raises:
            RuntimeError: If a block with direct feedthrough is reached before
                one of its drivers, i.e. the block VarList is not in evaluation
                order (e.g. the model changed after its VarLists were built).
        """
        model = self.control_model
        input_idx = self.inputs.name_to_idx_map
        state_idx = self.states.name_to_idx_map
        incoming: Dict[str, List[Any]] = {block.name: [] for block in model.blocks}
        for signal in model.signals:
            incoming[signal.dst_block_name].append(signal)
        outputs: Dict[Tuple[str, int], np.ndarray] = {}

        def inputs_of(block: ControlBlock) -> Optional[List[np.ndarray]]:
            """Inport values of block from the outputs evaluated so far; None if a driver is missing."""
            values = [np.zeros(shape) for shape in block.sim_info.inport_shapes]
            for signal in incoming[block.name]:
                key = (signal.src_block_name, int(signal.src_port_idx))
                if key not in outputs:
                    return None
                values[signal.dst_port_idx] = values[signal.dst_port_idx] + outputs[key]
            return values

        for block in model.blocks:
            sim_info = block.sim_info
            if block.name in input_idx:  # InPort or source: a global input
                idx = np.atleast_1d(input_idx[block.name])
                outputs[(block.name, 0)] = u_op[idx].reshape(sim_info.outport_shapes[0])
                continue
            if sim_info.io_system is None or block.n_outports == 0:
                continue  # unconnected source or sink: no output that drives a block
            u_block = inputs_of(block)
            if u_block is None:
                if block.direct_feedthrough:
                    raise RuntimeError(
                        f"Block '{block.name}' is reached before its drivers; the block VarList of "
                        f"ControlModel '{model.name}' is not in evaluation order"
                    )
                u_block = [np.zeros(shape) for shape in sim_info.inport_shapes]  # output ignores the inputs
            x_block = x_op[np.atleast_1d(state_idx[block.name])] if block.name in state_idx else np.zeros(0)
            u_flat = np.concatenate([np.ravel(value) for value in u_block]) if u_block else np.zeros(0)
            y_flat = np.ravel(sim_info.io_system.output(t, x_block, u_flat))
            for port, idx in enumerate(sim_info.outport_idx_map):
                outputs[(block.name, port)] = y_flat[idx]

        return {block.name: inputs_of(block) for block in model.blocks if block.n_inports > 0}

    def linearize(self, op: OperatingPoint) -> control.StateSpace:
        """
        Small-signal model of the control model around the operating point op.

        Returns the linear system
            der(delta_x) = A delta_x + B delta_u
            delta_y      = C delta_x + D delta_u
        with delta_x = x - x_op, delta_u = u - u_op, delta_y = y - y_op.

        It is built block by block, in the order of the model's block
        VarList: linear blocks and ports keep their StateSpace systems; each
        nonlinear static block is replaced by its linearization
        delta_y = D delta_u, D = block.linearize(u_op_block), where u_op_block
        are the block's inputs at op (see _block_inputs_at()). The blocks are
        then interconnected exactly like the nonlinear overall system, so
        inputs, outputs and states keep the labels and ordering of
        overall_io_system.

        Sources are inputs of the overall system, so their operating-point
        values are part of op's inputs.

        Args:
            op: OperatingPoint whose input_names/state_names are the overall
                system's input/state labels (e.g. from find_steady_state()),
                with a value for each of them.

        Returns:
            control.StateSpace of the small-signal model.

        Raises:
            ValueError: If op does not match the system's inputs/states, a
                block has no IO system (the model was re-initialized after the
                overall system was built), or a block's D has the wrong shape.
            NotImplementedError: If a nonlinear block does not implement
                linearize().
        """
        overall = self.overall_io_system
        u_op = self._op_vector(op.input_names, op.input_values, overall.input_labels, "input")
        x_op = self._op_vector(op.state_names, op.state_values, overall.state_labels, "state")

        blocks = self.control_model.blocks
        if any(isinstance(block, NonLinearStaticBlock) for block in blocks):
            block_inputs = self._block_inputs_at(x_op, u_op)
        else:
            block_inputs = {}  # all blocks are linear: no operating-point dependence

        lin_syslist: List[control.StateSpace] = []
        for block in blocks:
            sim_info = block.sim_info
            block_sys = None if sim_info is None else sim_info.io_system
            if block_sys is None:
                if isinstance(block, ControlSource):
                    continue  # sources are inputs of the overall system
                raise ValueError(
                    f"Block '{block.name}' has no IO system; rebuild the overall system "
                    "(interconnect_overall_io_system()) after initializing the control model"
                )
            if isinstance(block, NonLinearStaticBlock):
                n_in, n_out = block_sys.ninputs, block_sys.noutputs
                D = np.atleast_2d(np.asarray(block.linearize(block_inputs[block.name]), dtype=float))
                if D.shape != (n_out, n_in):
                    raise ValueError(
                        f"{block.__class__.__name__} '{block.name}'.linearize() returned D of shape {D.shape}; "
                        f"expected {(n_out, n_in)}"
                    )
                lin_sys = control.ss(np.zeros((0, 0)), np.zeros((0, n_in)), np.zeros((n_out, 0)), D, name=block.name)
                self._set_block_labels(lin_sys, block, sim_info.inport_shapes, sim_info.outport_shapes)
            elif isinstance(block_sys, control.StateSpace):
                lin_sys = block_sys
            else:
                raise NotImplementedError(
                    f"ControlODE.linearize() cannot linearize {block.__class__.__name__} '{block.name}'"
                )
            lin_syslist.append(lin_sys)

        if not lin_syslist:
            return overall  # empty StateSpace (no IO-capable blocks)

        spec = self._interconnection
        lin_system = self._interconnect_io_systems(
            lin_syslist,
            spec["connections"],
            spec["inplist_idx"],
            spec["outlist_idx"],
            spec["input_names"],
            spec["output_names"],
            spec["sys_name"],
        )
        lin_system = control.ss(lin_system.A, lin_system.B, lin_system.C, lin_system.D, name=spec["sys_name"])
        lin_system.set_inputs(list(overall.input_labels))
        lin_system.set_outputs(list(overall.output_labels))
        lin_system.set_states(list(overall.state_labels))
        return lin_system
