"""Variable list of a control model's blocks and signals."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from pecanet.control.blocks import ControlBlock, ControlSource, InPort, LinearControlBlock, OutPort
from pecanet.base.var_list import VarItem, VarList


@dataclass
class ControlVarList(VarList):
    """
    Variable list specialized for control blocks.

    Extends VarList with index ranges for different control block categories.

    Can be initialized with a list of items:
        ControlVarList(items=[block1, block2, ...])
    """
    linear_blocks_idx: List[int] = field(default_factory=list)
    sources_idx: List[int] = field(default_factory=list)
    inports_idx: List[int] = field(default_factory=list)
    outports_idx: List[int] = field(default_factory=list)

    @property
    def linear_blocks(self) -> List[ControlBlock]:
        return [self.items[i] for i in self.linear_blocks_idx]

    @property
    def sources(self) -> List[ControlBlock]:
        return [self.items[i] for i in self.sources_idx]

    @property
    def inports(self) -> List[ControlBlock]:
        """Return control InPort blocks in this list."""
        return [self.items[i] for i in self.inports_idx]

    @property
    def outports(self) -> List[ControlBlock]:
        """Return control OutPort blocks in this list."""
        return [self.items[i] for i in self.outports_idx]

    @property
    def system_inputs(self) -> List[ControlBlock]:
        return self.sources + self.inports

    @property
    def system_outputs(self) -> List[ControlBlock]:
        return self.outports

    @property
    def state_items(self) -> List[ControlBlock]:
        return [item for item in self.items if item.n_states > 0]

    def _update_idx(self) -> None:
        """Rebuild index lists for control block categories."""
        self.linear_blocks_idx = []
        self.sources_idx = []
        self.inports_idx = []
        self.outports_idx = []

        for i, item in enumerate(self.items):
            if isinstance(item, LinearControlBlock):
                self.linear_blocks_idx.append(i)
            if isinstance(item, ControlSource):
                self.sources_idx.append(i)
            if isinstance(item, InPort):
                self.inports_idx.append(i)
            if isinstance(item, OutPort):
                self.outports_idx.append(i)

    def add_var(self, item: VarItem) -> None:
        """Append a new variable entry while maintaining list alignment."""
        super().add_var(item)
        self._update_idx()
