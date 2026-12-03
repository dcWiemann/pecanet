"""Ordered variable lists: the base VarList and the ODE variable list ODEVarList.

The domain variable lists (ElectricalVarList in pecanet.electrical.var_list, ControlVarList in
pecanet.control.var_list) subclass VarList.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Protocol


class VarItem(Protocol):
    """An object that can be stored in a VarList: anything with a name.

    Electrical components and junctions, control blocks and control signals are
    VarItems. VarList only reads the name, so this module needs no domain imports.
    """

    name: str


@dataclass
class VarList:
    """
    Ordered container mapping physical items by id.

    The ordering of ids/items is kept consistent to align physical
    objects with their simulation variables across mathematical operations.
    """
    ids: List[str] = field(default_factory=list)
    items: List[VarItem] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Populate ids from items and update indices after initialization."""
        # Allow positional init with items passed as the first argument.
        if not self.items and self.ids and not all(isinstance(entry, str) for entry in self.ids):
            self.items = list(self.ids)
            self.ids = []
        # If items were provided but ids weren't, build ids from item names
        if self.items and not self.ids:
            self.ids = [str(item.name) for item in self.items]
        self._update_idx()

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self):
        return iter(self.items)

    def _update_idx(self) -> None:
        """Rebuild index lists for component categories. Subclasses should override."""
        pass

    def add_var(self, item: VarItem) -> None:
        """Append a new variable entry while maintaining list alignment."""
        var_id = str(item.name)
        if var_id in self.ids:
            raise ValueError(f"Variable id '{var_id}' already exists in VarList")

        self.ids.append(var_id)
        self.items.append(item)

    def rm_var(self, var_id: str) -> None:
        """Remove a variable by id, keeping all lists in sync."""
        try:
            idx = self.ids.index(var_id)
        except ValueError as exc:
            raise KeyError(f"Variable id '{var_id}' not found in VarList") from exc

        self.ids.pop(idx)
        self.items.pop(idx)

    @property
    def names(self) -> List[str]:
        """Return the list of item names."""
        return [str(item.name) for item in self.items]
    
    @property
    def name_to_item_map(self) -> dict:
        """Return a mapping of item names to their corresponding items."""
        return {str(item.name): item for item in self.items}


@dataclass
class ODEVarList(VarList):
    """Variable list for ODE inputs, outputs, and states.

    A lightweight container for tracking ODE variable metadata aligned with
    items in VarList. Variable names are derived from item names via the
    inherited names property.

    Attributes:
        items: List of associated items (components, blocks, etc.).
        idx: List of lists specifying the indices for each item in
            the ODE system. Each element corresponds to an item in items.
        labels: List of lists specifying the labels for each item in
            the ODE system. Each element corresponds to an item in items.
    """

    idx: List = field(default_factory=list)
    labels: List = field(default_factory=list)

    @property
    def name_to_idx_map(self) -> dict:
        """Return a mapping of item names to their corresponding indices."""
        return {str(item.name): idx for item, idx in zip(self.items, self.idx)}
    
    @property
    def name_to_label_map(self) -> dict:
        """Return a mapping of item names to their corresponding labels."""
        return {str(item.name): label for item, label in zip(self.items, self.labels)}

    def add_var(self, item: VarItem, idx, label) -> None:
        """Add a variable entry keyed by the item's name."""
        super().add_var(item)
        self.idx.append(idx)
        self.labels.append(label)

    def extend_var(self, item: VarItem, idx, label) -> None:
        """Extend an entry keyed by the item's name or add a new one."""
        var_name = str(item.name)
        names = self.names
        if var_name not in names:
            self.add_var(item, idx, label)
            return
        local_index = names.index(var_name)
        if not isinstance(self.idx[local_index], list):
            self.idx[local_index] = [self.idx[local_index]]
        if not isinstance(self.labels[local_index], list):
            self.labels[local_index] = [self.labels[local_index]]
        self.idx[local_index].append(idx)
        self.labels[local_index].append(label)
