"""Variable list of an electrical model's components and junctions."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Union

from pecanet.electrical.components import Component, Diode, PowerSwitch
from pecanet.base.var_list import VarItem, VarList


@dataclass
class ElectricalVarList(VarList):
    """
    Variable list specialized for electrical components.

    Extends VarList with index ranges for different component types
    and sorting by type.

    Can be initialized with a list of items:
        ElectricalVarList(items=[comp1, comp2, ...])
    """
    # index ranges for different variable types
    switches_idx: List[int] = field(default_factory=list)  # [start_idx, end_idx]
    diodes_idx: List[int] = field(default_factory=list)  # [start_idx, end_idx]
    states_idx: List[int] = field(default_factory=list)
    inputs_idx: List[int] = field(default_factory=list)
    outputs_idx: List[int] = field(default_factory=list)
    _voltage_vars: Optional[List[str]] = None
    _current_vars: Optional[List[str]] = None
    _state_vars: Optional[List[str]] = None
    _input_vars: Optional[List[str]] = None
    _output_vars: Optional[List[str]] = None
    _switches: Optional[List[Component]] = None
    _diodes: Optional[List[Component]] = None

    def _flatten_phase_items(self, items: List[Union[list, object]]) -> List[object]:
        """Flatten per-phase lists into a single list ordered by item then phase."""
        flattened: List[object] = []
        for item in items:
            if isinstance(item, list):
                flattened.extend(item)
            else:
                flattened.append(item)
        return flattened

    @property
    def switches(self) -> List[Component]:
        # use cached value if available
        if self._switches is None:
            self._switches = [self.items[i] for i in self.switches_idx]
        return self._switches

    @property
    def diodes(self) -> List[Component]:
        # use cached value if available
        if self._diodes is None:
            self._diodes = [self.items[i] for i in self.diodes_idx]
        return self._diodes

    @property
    def voltage_vars(self):
        if self._voltage_vars is None:
            self._voltage_vars = self.get_voltage_vars_for()
        return self._voltage_vars

    @property
    def current_vars(self):
        if self._current_vars is None:
            self._current_vars = self.get_current_vars_for()
        return self._current_vars
    
    @property
    def state_vars(self):
        if self._state_vars is None:
            state_vars = [state_item.state_var for state_item in self.state_items]
            self._state_vars = self._flatten_phase_items(state_vars)
        return self._state_vars

    @property
    def input_vars(self):
        if self._input_vars is None:
            input_vars = [input_item.input_var for input_item in self.input_items]
            self._input_vars = self._flatten_phase_items(input_vars)
        return self._input_vars
    
    @property
    def output_vars(self):
        if self._output_vars is None:
            output_vars = [output_item.output_var for output_item in self.output_items]
            self._output_vars = self._flatten_phase_items(output_vars)
        return self._output_vars

    @property
    def state_items(self):
        return [self.items[i] for i in self.states_idx]

    @property
    def input_items(self):
        return [self.items[i] for i in self.inputs_idx]
    
    @property
    def output_items(self):
        return [self.items[i] for i in self.outputs_idx]

    def get_voltage_vars_for(self, idx_range: Optional[List[int]] = None):
        """Return voltage variable names for selected items.

        Args:
            idx_range: Optional list of indices to select; defaults to all items.

        Returns:
            List of voltage variable identifiers in item/phase order.
        """
        if idx_range is None:
            voltage_vars = [item.voltage_var for i, item in enumerate(self.items)]
            return self._flatten_phase_items(voltage_vars)
        voltage_vars = [self.items[i].voltage_var for i in idx_range]
        return self._flatten_phase_items(voltage_vars)

    def get_current_vars_for(self, idx_range: Optional[List[int]] = None):
        if idx_range is None:
            current_vars = [item.current_var for i, item in enumerate(self.items)]
            return self._flatten_phase_items(current_vars)
        current_vars = [self.items[i].current_var for i in idx_range]
        return self._flatten_phase_items(current_vars)

    def _update_idx(self) -> None:
        """Rebuild index lists for component categories.

        Resets the stored index lists and repopulates them from current items.
        """
        self.switches_idx = []
        self.diodes_idx = []
        self.states_idx = []
        self.inputs_idx = []
        self.outputs_idx = []

        for i, item in enumerate(self.items):
            if isinstance(item, PowerSwitch):
                self.switches_idx.append(i)
            elif isinstance(item, Diode):
                self.diodes_idx.append(i)
            elif getattr(item, "n_states", 0) > 0:
                self.states_idx.append(i)
            elif getattr(item, "n_inputs", 0) > 0:
                self.inputs_idx.append(i)
            elif getattr(item, "n_outputs", 0) > 0:
                self.outputs_idx.append(i)

    def add_var(self, item: VarItem) -> None:
        """Append a new variable entry while maintaining list alignment."""
        super().add_var(item)
        self._update_idx()
