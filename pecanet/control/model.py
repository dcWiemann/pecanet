import logging
from typing import Optional, List, Callable, Union, Tuple, Sequence, Dict, Set

import numpy as np
import networkx as nx
from sympy import Symbol
from pecanet.control.blocks import ControlBlock, ControlPort, ControlSource, InPort, OutPort
from pecanet.control.signal import ControlSignal
from pecanet.control.io_primitives import IORef, _active_model
from pecanet.base.model import Model
from pecanet.control.shapes import normalize_shape_list
from pecanet.control.sim_info import ControlSimInfo
from pecanet.control.var_list import ControlVarList
from pecanet.base.var_list import VarList


class ControlModel(Model):
    """
    Control model managing control blocks/signals as a NetworkX MultiDiGraph.

    Similar to ElectricalModel, this class provides a high-level API for building
    and managing the control layer of a simulation.
    """

    def __init__(
        self,
        name: str,
        graph: Optional[nx.MultiDiGraph] = None,
        submodels: Optional[List[Model]] = None,
        auto_add_blocks: bool = True,
    ):
        """
        Initialize the ControlModel.

        Args:
            name: Human-readable identifier for the control model.
            graph: NetworkX MultiDiGraph containing ControlBlocks/ControlSignals.
            submodels: Optional list of child models.
            auto_add_blocks: If True, blocks created inside a ``with model:`` context
                are automatically added to this model.
        """
        super().__init__(name=name, submodels=submodels)
        self.graph = graph if graph is not None else nx.MultiDiGraph()
        self.state_vars: List[Symbol] = []
        self.auto_add_blocks = auto_add_blocks

        # VarLists (populated lazily or in initialize())
        self._blocks: Optional[ControlVarList] = None
        self._signals: Optional[ControlVarList] = None

        # Compilation state
        self._input_function: Optional[Callable[[float], np.ndarray]] = None
        self._port_order: List[str] = []
        self._compiled = False
        self.initialized = False

        # ContextVar tokens for `with model:` support (stack to allow nesting)
        self._ctx_tokens: List = []

    def initialize(self) -> None:
        """
        Initialize the control model: validate the name, populate the VarLists and propagate signal shapes.

        The VarLists hold the blocks and signals in evaluation order (see
        _evaluation_order()).

        Raises:
            ValueError: If the blocks form an algebraic loop, a name is
                duplicated, a shape cannot be resolved or an inport is unconnected.
        """
        self._validate_name()
        # Ensure every block and signal carries ControlSimInfo scoped to this model
        self._attach_ctrl_sim_info()
        self._build_varlist()
        self.propagate_signal_shapes()
        self._treat_unconnected_inports()
        self.initialized = True

    def reset(self) -> None:
        """Undo initialization by clearing sim info, cached VarLists, and compile state."""
        self._remove_sim_info()
        self._reset_varlists()
        self._input_function = None
        self._port_order = []
        self._compiled = False
        self.initialized = False

    def _remove_sim_info(self) -> None:
        """Remove ControlSimInfo from blocks and signals, clearing any graph-level sim_info entries."""
        for _, node_data in self.graph.nodes(data=True):
            block = node_data.get("block")
            if isinstance(block, ControlBlock):
                block.sim_info = None
            node_data.pop("sim_info", None)

        for _, _, _, edge_data in self.graph.edges(keys=True, data=True):
            signal = edge_data.get("signal")
            if isinstance(signal, ControlSignal):
                signal.sim_info = None
            edge_data.pop("sim_info", None)

    def _reset_varlists(self) -> None:
        """Clear cached VarLists so they rebuild on next access."""
        self._blocks = None
        self._signals = None

    def _combine_path_and_name(self) -> str:
        """Combine the model path tuple and name into a single '__'-delimited string."""
        path = getattr(self, "path", ()) or ()
        path_prefix = "__".join(str(part) for part in path)
        return f"{path_prefix}__{self.name}" if path_prefix else self.name

    def _existing_block_names(self) -> Set[str]:
        """Return set of ControlBlock names already present in the graph."""
        names: Set[str] = set()
        for _, data in self.graph.nodes(data=True):
            block = data.get("block")
            if isinstance(block, ControlBlock):
                names.add(block.name)
        return names

    def _existing_signal_names(self) -> Set[str]:
        """Return set of ControlSignal names already present in the graph."""
        names: Set[str] = set()
        for _, _, _, data in self.graph.edges(keys=True, data=True):
            signal = data.get("signal")
            if isinstance(signal, ControlSignal):
                names.add(signal.name)
        return names

    def _raise_if_block_name_exists(self, name: str) -> None:
        """Ensure the ControlBlock name is unique within the model graph."""
        if name in self._existing_block_names():
            raise ValueError(f"Control block '{name}' already exists in ControlModel '{self.name}'")

    def _raise_if_signal_name_exists(self, name: str) -> None:
        """Ensure the ControlSignal name is unique within the model graph."""
        if name in self._existing_signal_names():
            raise ValueError(f"Control signal '{name}' already exists in ControlModel '{self.name}'")

    def _validate_unique_names(self) -> None:
        """Verify there are no duplicate block or signal names in the graph."""
        block_names: Set[str] = set()
        for _, data in self.graph.nodes(data=True):
            block = data.get("block")
            if not isinstance(block, ControlBlock):
                continue
            if block.name in block_names:
                raise ValueError(f"Duplicate control block name '{block.name}' found in ControlModel '{self.name}'")
            block_names.add(block.name)

        signal_names: Set[str] = set()
        for _, _, _, data in self.graph.edges(keys=True, data=True):
            signal = data.get("signal")
            if not isinstance(signal, ControlSignal):
                continue
            if signal.name in signal_names:
                raise ValueError(f"Duplicate control signal name '{signal.name}' found in ControlModel '{self.name}'")
            signal_names.add(signal.name)

    def _attach_ctrl_sim_info(self) -> None:
        """Attach ControlSimInfo to control blocks and signals with path rooted at the model name."""
        self._validate_unique_names()

        for node_name, node_data in self.graph.nodes(data=True):
            block = node_data.get("block")
            if isinstance(block, ControlBlock):
                block.set_sim_info(ControlSimInfo(
                    name=block.name,
                    path=(self.name,),
                    control_value=None,
                    signal_var=None,
                    inport_shapes=block.inport_shapes,
                    outport_shapes=block.outport_shapes,
                    io_system=None,
                ))
            node_data.pop("sim_info", None)

        for _, _, _, edge_data in self.graph.edges(keys=True, data=True):
            signal = edge_data.get("signal")
            if isinstance(signal, ControlSignal):
                signal.set_sim_info(ControlSimInfo(
                    name=signal.name,
                    path=(self.name,),
                    control_value=None,
                    signal_var=None,
                    inport_shapes=-1,
                    outport_shapes=-1,
                ))
            edge_data.pop("sim_info", None)

    def __enter__(self) -> "ControlModel":
        """Set this model as active for IORef >> connections and auto-add."""
        token = _active_model.set(self)
        self._ctx_tokens.append(token)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._ctx_tokens:
            token = self._ctx_tokens.pop()
            _active_model.reset(token)

    def _ensure_varlists(self) -> None:
        """Build VarLists if they have not been initialized yet."""
        blocks_missing = getattr(self, "_blocks", None) is None
        signals_missing = getattr(self, "_signals", None) is None
        if blocks_missing or signals_missing:
            # The VarLists are missing before the first initialize() (System.initialize()
            # reads control_model.blocks to set port shapes) and after reset(); attach
            # sim_info first when any block or signal lacks one.
            blocks = [node_data.get("block") for _, node_data in self.graph.nodes(data=True)]
            signals = [edge_data.get("signal") for _, _, _, edge_data in self.graph.edges(keys=True, data=True)]
            needs_sim_info = any(
                item is not None and getattr(item, "sim_info", None) is None for item in blocks + signals
            )
            if needs_sim_info:
                self._attach_ctrl_sim_info()
            self._build_varlist()

    def _build_varlist(self) -> None:
        """
        Construct the VarLists of control blocks and signals in evaluation order.

        The VarLists fix the order of the model's blocks and signals for all
        other classes (see _evaluation_order()).

        Raises:
            ValueError: If the blocks form an algebraic loop.
        """
        temp_blocks, temp_signals = self._evaluation_order()
        self._blocks = ControlVarList(items=temp_blocks)
        self._signals = ControlVarList(items=temp_signals)
        logging.debug("Built VarLists: %d blocks, %d signals", len(temp_blocks), len(temp_signals))
        logging.debug("Blocks: %s", [block.name for block in temp_blocks])
        logging.debug("Signals: %s", [signal.name for signal in temp_signals])

    def _evaluation_order(self) -> Tuple[List[ControlBlock], List[ControlSignal]]:
        """
        Return the model's blocks and signals in evaluation order.

        Blocks: every block comes after all blocks that drive it through
        direct feedthrough (see ControlBlock.direct_feedthrough), so the block
        outputs can be evaluated in this order, each from the outputs of
        earlier blocks. Blocks without direct feedthrough (InPorts, sources,
        state-space blocks with D = 0) depend on no earlier block: their
        outputs follow from the inputs of the overall system and the states.
        Ties are broken by the order in which the blocks were added, so a
        model that was added in evaluation order keeps its order.

        Signals: ordered by the position of their source block, then source
        port, destination block position and destination port, so a signal's
        value is known once its source block has been evaluated.

        Raises:
            ValueError: If the blocks form an algebraic loop, i.e. a cycle of
                direct-feedthrough dependencies, for which no evaluation order
                exists.
        """
        nodes = [
            (node, data["block"])
            for node, data in self.graph.nodes(data=True)
            if isinstance(data.get("block"), ControlBlock)
        ]
        added_position = {node: position for position, (node, _) in enumerate(nodes)}
        block_of = dict(nodes)
        edges = [
            (src, dst, data["signal"])
            for src, dst, _, data in self.graph.edges(keys=True, data=True)
            if isinstance(data.get("signal"), ControlSignal)
        ]

        dependencies = nx.DiGraph()
        dependencies.add_nodes_from(added_position)
        for src, dst, _ in edges:
            if src in block_of and dst in block_of and block_of[dst].direct_feedthrough:
                dependencies.add_edge(src, dst)

        try:
            order = list(nx.lexicographical_topological_sort(dependencies, key=added_position.__getitem__))
        except nx.NetworkXUnfeasible:
            loops = [
                sorted(component, key=added_position.__getitem__)
                for component in nx.strongly_connected_components(dependencies)
                if len(component) > 1 or any(dependencies.has_edge(node, node) for node in component)
            ]
            detail = "; ".join("[" + ", ".join(str(node) for node in loop) + "]" for loop in loops)
            raise ValueError(
                f"Algebraic loop in ControlModel '{self.name}': the blocks {detail} form a loop in which "
                "every block's output depends directly on its input. Break the loop with a block "
                "without direct feedthrough (e.g. an Integrator or a StateSpaceModel with D = 0)."
            ) from None

        position = {node: index for index, node in enumerate(order)}
        unplaced = len(position)

        def port_key(port_idx: Optional[int]) -> int:
            return -1 if port_idx is None else int(port_idx)

        def signal_key(edge: Tuple[str, str, ControlSignal]) -> Tuple[int, int, int, int]:
            src, dst, signal = edge
            return (
                position.get(src, unplaced),
                port_key(signal.src_port_idx),
                position.get(dst, unplaced),
                port_key(signal.dst_port_idx),
            )

        blocks = [block_of[node] for node in order]
        signals = [signal for _, _, signal in sorted(edges, key=signal_key)]
        return blocks, signals

    def _treat_unconnected_inports(self) -> None:
        """Raise if any blocks have unconnected inports."""
        unconnected = self.unconnected_inports()
        if unconnected is None:
            return
        missing_idx = getattr(unconnected, "idx", None)
        if missing_idx:
            parts = [
                f"{block.name} (missing inports {missing})"
                for block, missing in zip(unconnected.items, missing_idx)
            ]
            detail = "; ".join(parts)
        else:
            detail = ", ".join(unconnected.names)
        raise ValueError(
            f"Unconnected inports detected in ControlModel '{self.name}': {detail}"
        )

    @property
    def blocks(self) -> ControlVarList:
        """VarList of control blocks in the control model, in evaluation order (see _evaluation_order())."""
        self._ensure_varlists()
        assert self._blocks is not None
        return self._blocks

    @property
    def signals(self) -> ControlVarList:
        """VarList of control signals in the control model, ordered by source block (see _evaluation_order())."""
        self._ensure_varlists()
        assert self._signals is not None
        return self._signals
    
    @property
    def sources(self) -> ControlVarList:
        """VarList of control blocks with no incoming signal edges (control inputs)."""
        self._ensure_varlists()
        source_blocks: List[ControlBlock] = []
        for block in self.blocks.items:
            if isinstance(block, ControlSource):
                source_blocks.append(block)
                continue
        return VarList(items=source_blocks)
    
    @property
    def inports(self) -> ControlVarList:
        """VarList of control input ports (InPort) in the control model."""
        self._ensure_varlists()
        return ControlVarList(items=[port for port in self.blocks.inports])
    
    @property
    def outports(self) -> ControlVarList:
        """VarList of control output ports (OutPort) in the control model."""
        self._ensure_varlists()
        return ControlVarList(items=[port for port in self.blocks.outports])
    
    @property
    def states(self) -> ControlVarList:
        """VarList of control blocks with state (e.g., integrators) in the control model."""
        self._ensure_varlists()
        return ControlVarList(items=[block for block in self.blocks.state_items])

    @property
    def x_init(self) -> List[float]:
        """
        Initial values of the model's states, one per state, in the order of the block VarList.

        The blocks of :attr:`states` (the blocks with states, in evaluation
        order) each contribute their ``n_states`` initial values: the block's
        ``x_init``, flattened, or zeros for a block without an ``x_init``.
        ControlODE takes its initial states from this list; its states follow
        the same order.

        Raises:
            ValueError: If the ``x_init`` of a block does not hold one value
                per state of the block.
        """
        values: List[float] = []
        for block in self.states:
            block_init = getattr(block, "x_init", None)
            if block_init is None:
                values.extend([0.0] * block.n_states)
                continue
            flat = np.asarray(block_init, dtype=float).reshape(-1)
            if flat.size != block.n_states:
                raise ValueError(
                    f"Block '{block.name}' has {block.n_states} state(s) but its x_init holds "
                    f"{flat.size} value(s)"
                )
            values.extend(float(value) for value in flat)
        return values

    def unconnected_inports(self) -> ControlVarList:
        """Return blocks with unconnected inports and missing inport indices per block."""
        items: List[ControlBlock] = []
        idx: List[List[int]] = []

        for node_name, node_data in self.graph.nodes(data=True):
            block = node_data.get("block")
            if not isinstance(block, ControlBlock):
                continue
            if isinstance(block, (InPort, OutPort)):
                continue
            if block.n_inports <= 0:
                continue

            connected_inports: Set[int] = set()
            for _, _, _, edge_data in self.graph.in_edges(node_name, keys=True, data=True):
                signal = edge_data.get("signal")
                if not isinstance(signal, ControlSignal):
                    continue
                if signal.dst_port_idx is None:
                    raise ValueError(f"Control signal '{signal.name}' is missing dst_port_idx")
                if signal.dst_port_idx < 0 or signal.dst_port_idx >= block.n_inports:
                    raise IndexError(
                        f"Control signal '{signal.name}' has invalid dst_port_idx for block '{block.name}'"
                    )
                connected_inports.add(int(signal.dst_port_idx))

            if len(connected_inports) >= block.n_inports:
                continue

            missing = [port_idx for port_idx in range(block.n_inports) if port_idx not in connected_inports]
            if missing:
                items.append(block)
                idx.append(missing)

        if len(items)==0:
            return None
        else:
            var_list = ControlVarList(items=items)
            var_list.idx = idx
            return var_list

    # New graph-building API
    def add_block(self, blocks: Union[ControlBlock, Sequence[ControlBlock]]) -> None:
        """Add one or more ControlBlocks to the graph.

        If a node with the same name exists without a ControlBlock, attach the
        provided block. Re-adding the same instance is a no-op.
        """
        if isinstance(blocks, ControlBlock):
            blocks = [blocks]

        for block in blocks:
            if self.graph.has_node(block.name):
                existing = self.graph.nodes[block.name].get("block")
                if existing is block:
                    continue
                if existing is None:
                    self._raise_if_block_name_exists(block.name)
                    self.graph.nodes[block.name]["block"] = block
                    continue
                if isinstance(existing, ControlBlock):
                    raise ValueError(
                        f"Control block '{block.name}' already exists in ControlModel '{self.name}'"
                    )
                raise ValueError(
                    f"Control graph node '{block.name}' already exists and does not contain a ControlBlock"
                )
            self._raise_if_block_name_exists(block.name)
            self.graph.add_node(block.name, block=block)

    def add(self, *blocks: Union[ControlBlock, Sequence[ControlBlock]]) -> None:
        """
        Variadic convenience wrapper around add_block().

        Accepts positional ControlBlock instances or sequences of ControlBlocks.
        """
        flattened: List[ControlBlock] = []
        for item in blocks:
            if isinstance(item, ControlBlock):
                flattened.append(item)
            elif isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray)):
                for block in item:
                    if not isinstance(block, ControlBlock):
                        raise TypeError(f"add() expected ControlBlock instances, got {type(block).__name__}")
                    flattened.append(block)
            else:
                raise TypeError(f"add() expected ControlBlock instances, got {type(item).__name__}")

        if flattened:
            self.add_block(flattened)

    def get_block(self, name: str) -> ControlBlock:
        """Get a block by node name."""
        if not self.graph.has_node(name):
            raise KeyError(f"Control block node '{name}' not found")
        block = self.graph.nodes[name].get("block")
        if not isinstance(block, ControlBlock):
            raise TypeError(f"Control graph node '{name}' does not contain a ControlBlock")
        return block

    def port_blocks(self, *, port_type: Optional[str] = None) -> Dict[str, ControlBlock]:
        """
        Return a mapping of node_name -> block for nodes that are control ports.

        Ports are represented by instances of ControlPort (including InPort/OutPort).
        These are the physical control interfaces on the model graph, not the
        logical inports/outports of an arbitrary ControlBlock.
        If `port_type` is provided, it filters by port class:
          - "input"  -> InPort
          - "output" -> OutPort
        """
        result: Dict[str, ControlBlock] = {}
        for node_name, node_data in self.graph.nodes(data=True):
            block = node_data.get("block")
            if not isinstance(block, ControlBlock):
                continue
            if not isinstance(block, ControlPort):
                continue
            if port_type is not None:
                if port_type == "input" and not isinstance(block, InPort):
                    continue
                if port_type == "output" and not isinstance(block, OutPort):
                    continue
                if port_type not in {"input", "output"}:
                    raise ValueError(f"Unsupported port_type '{port_type}' (supported: 'input', 'output')")
            result[str(node_name)] = block
        return result

    def set_inport_shape(self, port_name: str, shape: Union[int, Sequence[int], Sequence[Tuple[int, ...]]]) -> None:
        """Set the inherited shape for a named InPort.

        Updates the port's configured shape so initialize() preserves it. For
        input ports (0 inports, 1 outport), this sets outport_shapes.
        """
        for port in self.blocks.inports:
            if port.name == port_name:
                normalized_shape = normalize_shape_list(shape)
                if port.n_inports > 0:
                    port.set_inherited_shapes(inport_shapes=shape)
                    port.inport_shapes = normalized_shape
                    if port.n_outports > 0:
                        port.outport_shapes = normalized_shape
                    return
                port.outport_shapes = normalized_shape
                port.set_inherited_shapes(inport_shapes=None)
                return
        raise KeyError(f"InPort '{port_name}' not found in ControlModel '{self.name}'")

    def set_outport_shape(self, port_name: str, shape: Union[int, Sequence[int], Sequence[Tuple[int, ...]]]) -> None:
        """Set the inherited shape for a named OutPort.

        Updates the port's configured shape so initialize() preserves it. For
        output ports (1 inport, 0 outports), this sets inport_shapes.
        """
        for port in self.blocks.outports:
            if port.name == port_name:
                port.set_inherited_shapes(inport_shapes=shape)
                normalized_shape = normalize_shape_list(shape)
                port.inport_shapes = normalized_shape
                if port.n_outports > 0:
                    port.outport_shapes = normalized_shape
                return
        raise KeyError(f"OutPort '{port_name}' not found in ControlModel '{self.name}'")
    
    def set_port_shape(self, port_name: str, shape: Union[int, Sequence[int], Sequence[Tuple[int, ...]]]) -> None:
        """Convenience method to set inherited shapes for a port by name."""
        try:
            self.set_inport_shape(port_name, shape)
            return
        except KeyError:
            pass
        try:
            self.set_outport_shape(port_name, shape)
            return
        except KeyError:
            pass
        raise KeyError(f"Port '{port_name}' not found in ControlModel '{self.name}'")

    @staticmethod
    def _io_name_and_index(block: ControlBlock, endpoint: Union[str, int], *, direction: str) -> Tuple[str, int]:
        """
        Resolve an inport/outport reference on a ControlBlock to (name, index).
        Uses the block's logical inports/outports, not ControlPort graph nodes.
        """
        if direction not in {"in", "out"}:
            raise ValueError(f"direction must be 'in' or 'out', got '{direction}'")
        names = block.outport_names if direction == "out" else block.inport_names
        if isinstance(endpoint, int):
            if endpoint < 0 or endpoint >= len(names):
                raise IndexError(f"{direction}port index {endpoint} out of range for block '{block.name}'")
            return names[endpoint], endpoint
        if endpoint in names:
            return endpoint, names.index(endpoint)
        raise ValueError(f"{direction}port '{endpoint}' not found on block '{block.name}'")

    def connect(self, from_block: Union[ControlBlock, IORef],
                from_outport: Optional[Union[str, int, IORef]] = None,
                to_block: Optional[Union[ControlBlock, IORef]] = None,
                to_inport: Optional[Union[str, int]] = None,
                signal: Optional[ControlSignal] = None) -> ControlSignal:
        """
        Connect two control endpoints via a ControlSignal edge.

        Two calling styles are supported:
          1) Block-based (legacy): connect(src_block, src_outport, dst_block, dst_inport, signal=None)
          2) IORef-based:         connect(src_ref, dst_ref, signal=None)

        IORef objects come from block.inports[...] / block.outports[...] or the
        shorthand call syntax block.outports(...).

        If either block is not yet present in the graph, it is added automatically.
        """
        # IORef-based call signature: connect(src_ref, dst_ref, signal=...)
        if isinstance(from_block, IORef):
            if not isinstance(from_outport, IORef):
                raise TypeError("When using IORef endpoints, call connect(src_ref, dst_ref, signal=...).")
            if to_block is not None or to_inport is not None:
                raise TypeError("Unexpected extra positional arguments for IORef-based connect().")
            return self._connect_iorefs(from_block, from_outport, signal=signal)

        # Legacy block-based signature
        if from_outport is None or to_block is None or to_inport is None:
            raise TypeError("connect() requires from_block, from_outport, to_block, to_inport when not using IORefs.")
        if not isinstance(from_block, ControlBlock) or not isinstance(to_block, ControlBlock):
            raise TypeError("from_block and to_block must be ControlBlock instances when not using IORefs.")

        return self._connect_blocks(from_block, from_outport, to_block, to_inport, signal=signal)

    def _connect_iorefs(self, src: IORef, dst: IORef, signal: Optional[ControlSignal] = None) -> ControlSignal:
        """Internal helper to connect two IORef endpoints (source -> destination)."""
        if src.direction != "out" or dst.direction != "in":
            raise TypeError("Use: source.outports[...] >> dest.inports[...]")
        if not isinstance(src.block, ControlBlock) or not isinstance(dst.block, ControlBlock):
            raise TypeError("IORef endpoints must originate from ControlBlock instances.")

        src_endpoint: Union[str, int] = src.name if src.name is not None else src.index
        dst_endpoint: Union[str, int] = dst.name if dst.name is not None else dst.index
        return self._connect_blocks(src.block, src_endpoint, dst.block, dst_endpoint, signal=signal)

    def _connect_blocks(self, from_block: ControlBlock, from_outport: Union[str, int],
                        to_block: ControlBlock, to_inport: Union[str, int],
                        signal: Optional[ControlSignal] = None) -> ControlSignal:
        """
        Internal implementation for connecting two control blocks via a ControlSignal edge.

        If either block node is missing from the control graph, it is added before wiring.
        """
        if not self.graph.has_node(from_block.name):
            self.add_block(from_block)
        if not self.graph.has_node(to_block.name):
            self.add_block(to_block)

        src_outport_name, src_outport_idx = self._io_name_and_index(from_block, from_outport, direction="out")
        dst_inport_name, dst_inport_idx = self._io_name_and_index(to_block, to_inport, direction="in")

        signal_name = (
            signal.name
            if signal
            else f"{from_block.name}__{src_outport_name}__{to_block.name}__{dst_inport_name}"
        )
        self._raise_if_signal_name_exists(signal_name)
        if signal is None:
            signal = ControlSignal(
                signal_name,
                src_block_name=from_block.name,
                dst_block_name=to_block.name,
                src_port_name=src_outport_name,
                dst_port_name=dst_inport_name,
                src_port_idx=src_outport_idx,
                dst_port_idx=dst_inport_idx,
                dtype=getattr(from_block, "output_dtype", None),
            )
        else:
            # Fill in structural metadata if missing
            signal.name = signal_name
            signal.src_block_name = signal.src_block_name or from_block.name
            signal.dst_block_name = signal.dst_block_name or to_block.name
            signal.src_port_name = signal.src_port_name or src_outport_name
            signal.dst_port_name = signal.dst_port_name or dst_inport_name
            signal.src_port_idx = signal.src_port_idx if signal.src_port_idx is not None else src_outport_idx
            signal.dst_port_idx = signal.dst_port_idx if signal.dst_port_idx is not None else dst_inport_idx
            signal.dtype = signal.dtype if signal.dtype is not None else getattr(from_block, "output_dtype", None)

        self.graph.add_edge(from_block.name, to_block.name, key=signal.name, signal=signal)
        return signal

    # Compilation API
    def compile_input_function(self, port_order: List[str]) -> Callable[[float], np.ndarray]:
        """
        Build optimized u(t) function based on incoming ControlSignal edges.

        Args:
            port_order: Ordered list of ControlPort node names (physical control
                        ports that expose the model boundary)

        Returns:
            Callable that takes time t and returns input vector u(t)
        """
        self._port_order = list(port_order)

        # Pre-resolve the driving signal for each port for fast runtime evaluation.
        drivers: List[Optional[ControlSignal]] = []
        for port_name in self._port_order:
            if not self.graph.has_node(port_name):
                raise ValueError(f"Port node '{port_name}' not found in control graph")

            in_edges = [
                (u, v, k, d)
                for u, v, k, d in self.graph.in_edges(port_name, keys=True, data=True)
                if isinstance(d.get("signal"), ControlSignal)
            ]

            if len(in_edges) == 0:
                drivers.append(None)
                continue

            if len(in_edges) > 1:
                raise ValueError(f"Port node '{port_name}' has multiple driving signals; expected exactly 1")

            _, _, _, data = in_edges[0]
            drivers.append(data["signal"])

        def input_function(t: float) -> np.ndarray:
            u = np.zeros(len(self._port_order), dtype=float)
            for i, signal in enumerate(drivers):
                if signal is None:
                    continue
                u[i] = signal.evaluate(t)
            return u

        self._input_function = input_function
        self._compiled = True
        return self._input_function

    def get_input_vector(self, t: float) -> np.ndarray:
        """Fast runtime call - must call compile_input_function first"""
        if not self._compiled:
            raise RuntimeError("Must call compile_input_function() first")
        assert self._input_function is not None
        return self._input_function(t)

    def get_port_order(self) -> List[str]:
        """Get the current port order used for input vector"""
        return self._port_order.copy()

    def topological(self, graph: Optional[nx.MultiDiGraph] = None) -> nx.DiGraph:
        """
        Collapse strongly connected components into supernodes and return a DAG.

        The returned condensation graph uses tuples of member node names as
        supernodes. A topological ordering of these supernodes is stored on the
        graph attribute ``topological_order``; the mapping from original nodes
        to their supernode is stored on ``mapping``.

        Args:
            graph: Control graph to analyze. Defaults to this model's graph.

        Returns:
            Directed acyclic condensation graph with cycles collapsed to tuples.
        """
        target_graph = graph if graph is not None else self.graph
        if target_graph is None:
            raise ValueError("No control graph available for topological()")
        if not isinstance(target_graph, (nx.DiGraph, nx.MultiDiGraph)):
            raise TypeError("topological() expects a directed NetworkX graph")
        if not target_graph.is_directed():
            raise ValueError("topological() expects a directed graph")

        sccs = list(nx.strongly_connected_components(target_graph))
        condensation = nx.condensation(target_graph, sccs)

        label_map = {
            node: tuple(sorted(condensation.nodes[node]["members"], key=lambda n: str(n)))
            for node in condensation.nodes
        }
        node_mapping = {
            original: label_map[component]
            for original, component in condensation.graph.get("mapping", {}).items()
        }

        condensation = nx.relabel_nodes(condensation, label_map, copy=True)
        topo_order = list(nx.topological_sort(condensation))
        condensation.graph["topological_order"] = topo_order
        condensation.graph["mapping"] = node_mapping

        return condensation

    def propagate_signal_shapes(self) -> None:
        """Propagate signal shapes through the control graph in SCC topological order.

        Strongly connected components (feedback loops) are iterated to a fixed
        point so that shapes resolve around a loop when possible. The loops
        pass through blocks without direct feedthrough: algebraic loops are
        rejected when the VarLists are built.
        """
        self._ensure_varlists()
        condensation = self.topological()
        topo_order = condensation.graph.get("topological_order", [])

        for scc in topo_order:
            members = condensation.nodes[scc].get("members")
            node_names = list(members) if members is not None else list(scc)
            self._propagate_scc_shapes(node_names, is_start=condensation.in_degree(scc) == 0)

    def _propagate_scc_shapes(self, node_names: Sequence[str], *, is_start: bool) -> None:
        """Propagate shapes for all blocks in a strongly connected component (SCC).

        Iterates until all block inport shapes are resolved or no new shape
        information can be inferred.
        """
        pending = {name for name in node_names if self.graph.has_node(name)}
        while pending:
            progress = False
            for node_name in list(pending):
                resolved, changed = self._propagate_block_shapes(node_name, is_start=is_start)
                if resolved:
                    pending.remove(node_name)
                    progress = True
                if changed:
                    progress = True
            if not progress:
                unresolved = ", ".join(sorted(str(name) for name in pending))
                raise ValueError(f"Could not resolve signal shapes for blocks: {unresolved}")

    def _propagate_block_shapes(self, node_name: str, *, is_start: bool) -> Tuple[bool, bool]:
        """Attempt to propagate shapes for a single block.

        Returns:
            tuple: (resolved, changed) where resolved indicates all inport
                shapes are known and changed indicates any shape updates were
                made during this call.
        """
        block = self.graph.nodes[node_name].get("block")
        if not isinstance(block, ControlBlock):
            return True, False
        if block.sim_info is None:
            raise ValueError(f"sim_info must be set for block '{block.name}' before propagating shapes")

        if (
            is_start
            and block.n_inports == 0
            and block.n_outports > 0
            and (block.outport_shapes is None or block.outport_shapes == -1)
        ):
            raise ValueError(f"Starting block of type {block.__class__.__name__} must define outport_shapes")

        changed = False
        inport_shapes = self._collect_inport_shapes(block)

        if inport_shapes is not None:
            before_inports = block.sim_info.inport_shapes
            before_outports = block.sim_info.outport_shapes
            block.set_inherited_shapes(inport_shapes=inport_shapes)
            if block.sim_info.inport_shapes != before_inports or block.sim_info.outport_shapes != before_outports:
                changed = True
            resolved = True
        else:
            resolved = False
            if block.sim_info.outport_shapes in (None, -1):
                inferred_outports = block.get_inherited_outport_shapes()
                if inferred_outports not in (None, -1):
                    before_outports = block.sim_info.outport_shapes
                    block.sim_info.outport_shapes = inferred_outports
                    if block.sim_info.outport_shapes != before_outports:
                        changed = True

        outport_shapes = block.sim_info.outport_shapes
        if block.n_outports > 0:
            if outport_shapes is None:
                if resolved:
                    raise ValueError(f"Could not determine outport_shapes for block '{block.name}'")
                return resolved, changed
            normalized_outports = normalize_shape_list(outport_shapes)
            if normalized_outports == -1 or len(normalized_outports) < block.n_outports:
                if resolved:
                    raise ValueError(f"Could not determine outport_shapes for block '{block.name}'")
                return resolved, changed
            if self._propagate_signal_shapes_from_block(block, normalized_outports):
                changed = True

        return resolved, changed

    def _collect_inport_shapes(self, block: ControlBlock) -> Optional[List[Tuple[int, ...]]]:
        """Collect inport shapes from incoming signals; return None if any are unknown."""
        if block.n_inports == 0:
            return []

        inport_shapes: List[Optional[Tuple[int, ...]]] = [None for _ in range(block.n_inports)]
        incoming_signals: List[ControlSignal] = []
        for _, _, _, data in self.graph.in_edges(block.name, keys=True, data=True):
            signal = data.get("signal")
            if isinstance(signal, ControlSignal):
                incoming_signals.append(signal)

        if not incoming_signals:
            expected_shapes = normalize_shape_list(block.inport_shapes)
            if expected_shapes != -1:
                return expected_shapes

        for signal in incoming_signals:
            if signal.dst_port_idx is None:
                raise ValueError(f"Control signal '{signal.name}' is missing dst_port_idx")
            if signal.dst_port_idx < 0 or signal.dst_port_idx >= block.n_inports:
                raise IndexError(f"Control signal '{signal.name}' has invalid dst_port_idx for block '{block.name}'")

            shape = self._extract_signal_shape(signal)
            if shape is None:
                return None

            existing_shape = inport_shapes[signal.dst_port_idx]
            if existing_shape is not None and existing_shape != shape:
                raise ValueError(
                    f"Conflicting shapes for inport {signal.dst_port_idx} of block '{block.name}': "
                    f"{existing_shape} vs {shape}"
                )
            inport_shapes[signal.dst_port_idx] = shape

        if any(shape is None for shape in inport_shapes):
            return None

        normalized_from_signals = normalize_shape_list(inport_shapes)
        expected_shapes = normalize_shape_list(block.inport_shapes)

        if expected_shapes != -1:
            if len(expected_shapes) != len(normalized_from_signals):
                raise ValueError(
                    f"Inport shape count mismatch for block '{block.name}': "
                    f"expected {len(expected_shapes)}, got {len(normalized_from_signals)}"
                )
            for idx, (expected, actual) in enumerate(zip(expected_shapes, normalized_from_signals)):
                if expected != actual:
                    raise AssertionError(
                        f"Inport shape mismatch for block '{block.name}' at index {idx}: "
                        f"expected {expected}, got {actual}"
                    )
            return expected_shapes

        return normalized_from_signals

    def _extract_signal_shape(self, signal: ControlSignal) -> Optional[Tuple[int, ...]]:
        """Return a normalized tuple shape for a signal, or None if not yet set."""
        if signal.sim_info is None:
            raise ValueError(f"sim_info must be set for signal '{signal.name}' before propagating shapes")
        signal_shape = signal.sim_info.signal_shape
        if signal_shape is None or signal_shape == -1:
            return None
        if not signal_shape:
            raise ValueError(f"Signal '{signal.name}' has empty signal_shape")
        if len(signal_shape) != 1:
            raise ValueError(f"Signal '{signal.name}' has ambiguous signal_shape: {signal_shape}")
        return tuple(signal_shape[0])

    def _propagate_signal_shapes_from_block(
        self,
        block: ControlBlock,
        outport_shapes: List[Tuple[int, ...]],
    ) -> bool:
        """Propagate a block's outport shapes to outgoing control signals.

        Returns True if any signal shape was updated.
        """
        changed = False
        for _, _, _, data in self.graph.out_edges(block.name, keys=True, data=True):
            signal = data.get("signal")
            if not isinstance(signal, ControlSignal):
                continue
            if signal.src_port_idx is None:
                raise ValueError(f"Control signal '{signal.name}' is missing src_port_idx")
            if signal.src_port_idx < 0 or signal.src_port_idx >= len(outport_shapes):
                raise IndexError(
                    f"Control signal '{signal.name}' has invalid src_port_idx for block '{block.name}'"
                )
            shape = outport_shapes[signal.src_port_idx]
            before_shape = None
            if signal.sim_info is not None:
                before_shape = signal.sim_info.signal_shape
            signal.set_inherited_shape(shape)
            if signal.sim_info is not None and signal.sim_info.signal_shape != before_shape:
                changed = True
        return changed

    def __repr__(self):
        status = "compiled" if self._compiled else "not compiled"
        return f"ControlModel(name='{self.name}', {status}, ports={len(self._port_order)})"
