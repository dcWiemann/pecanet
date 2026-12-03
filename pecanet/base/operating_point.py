from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class OperatingPoint:
    """Snapshot of a system's operating point: inputs and states.

    Inputs and states are represented by ordered name lists. The list ordering
    determines the ordering of values stored in input_values/state_values.
    """

    input_names: List[str] = field(default_factory=list)
    state_names: List[str] = field(default_factory=list)
    input_values: List[Optional[float]] = field(init=False)
    state_values: List[Optional[float]] = field(init=False)

    def __post_init__(self) -> None:
        if self.input_names is None:
            self.input_names = []
        if self.state_names is None:
            self.state_names = []
        self.input_values = [None] * len(self.input_names)
        self.state_values = [None] * len(self.state_names)

    def set_inputs(self, values: Dict[str, float]) -> None:
        """Set input values by input name."""
        for name, value in values.items():
            idx = self.input_names.index(name)
            self.input_values[idx] = value

    def set_states(self, values: Dict[str, float]) -> None:
        """Set state values by state name."""
        for name, value in values.items():
            idx = self.state_names.index(name)
            self.state_values[idx] = value

    def get_inputs(self) -> Dict[str, Optional[float]]:
        """Return input names mapped to their current values."""
        return dict(zip(self.input_names, self.input_values))

    def get_states(self) -> Dict[str, Optional[float]]:
        """Return state names mapped to their current values."""
        return dict(zip(self.state_names, self.state_values))

    def __str__(self) -> str:
        """Return a readable, multi-line representation for logs."""
        lines = ["inputs:", ""]
        for name, value in self.get_inputs().items():
            value_str = "None" if value is None else f"{value:.4f}"
            lines.append(f"'{name}' : {value_str}")
        lines.extend(["", "states:", ""])
        for name, value in self.get_states().items():
            value_str = "None" if value is None else f"{value:.4f}"
            lines.append(f"{name} : {value_str}")
        return "\n".join(lines)
