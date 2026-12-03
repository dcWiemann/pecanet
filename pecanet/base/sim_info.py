"""Simulation metadata attached to model items: the base SimInfo.

The domain classes (ElectricalSimInfo in pecanet.electrical.sim_info, ControlSimInfo in
pecanet.control.sim_info) subclass SimInfo.
"""
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

import numpy as np

ControlValue = Union[int, float, bool, np.ndarray]


@dataclass
class SimInfo:
    """
    Container for runtime simulation metadata.

    Attributes:
        name: Identifier of the node/edge the info belongs to.
        path: Hierarchical path for the node/edge (e.g., ("component", "SW1")).
        control_value: Runtime control value stored for simulation: the positions of a
            switch or the conduction modes of a diode (a boolean vector with one
            entry per phase; a scalar stands for all phases).
    """
    name: str
    path: Tuple[str, ...]
    control_value: Optional[ControlValue] = None

    def __post_init__(self) -> None:
        """Normalize the path field to a tuple for consistent naming."""
        # Ensure path is always a tuple for consistency
        if isinstance(self.path, str):
            self.path = (self.path,)
        elif isinstance(self.path, Sequence):
            self.path = tuple(self.path)
        else:
            self.path = (str(self.path),)

    def get_var(self, suffix: str) -> str:
        """
        Build a variable identifier using the path, name, and provided suffix.

        Follows the pattern: path + "__" + name + "__" + suffix. For example,
        path=("em1", "em2"), name="line1", suffix="i" -> "em1__em2__line1__i".
        """
        path_prefix = "__".join(str(part) for part in self.path)
        segments = [path_prefix] if path_prefix else []
        segments.extend([self.name, str(suffix)])
        return "__".join(segments)
