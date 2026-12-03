"""Simulation metadata of control blocks and signals."""
from dataclasses import dataclass
from typing import List, Optional, Union

import numpy as np

from pecanet.control.shapes import ShapeList
from pecanet.base.sim_info import SimInfo

try:
    from control import InputOutputSystem
except Exception:  # pragma: no cover - fallback for optional control import
    InputOutputSystem = object  # type: ignore[misc,assignment]


@dataclass
class ControlSimInfo(SimInfo):
    """
    Simulation info for control signals and blocks.

    Attributes extend SimInfo with control-domain metadata.
    """
    signal_var: Optional[str] = None
    signal_shape: Optional[ShapeList] = None
    inport_shapes: Optional[Union[int, ShapeList]] = None
    outport_shapes: Optional[Union[int, ShapeList]] = None
    inport_idx_map: Optional[List[np.ndarray]] = None
    outport_idx_map: Optional[List[np.ndarray]] = None
    io_system: Optional[InputOutputSystem] = None
