"""Simulation metadata of electrical junctions and components."""
from dataclasses import dataclass
from typing import List, Optional

from pecanet.base.sim_info import SimInfo


@dataclass
class ElectricalSimInfo(SimInfo):
    """
    Simulation info for electrical junctions and components.

    Attributes extend SimInfo with electrical-domain metadata. When attached by
    ElectricalModel, `path` is normalized to a single-element tuple containing
    the model name. The `n_phases` and `phase_names` attributes are sourced
    from the parent ElectricalModel.
    """
    n_phases: int = 1
    phase_names: Optional[List[str]] = None
    w: Optional[float] = None
    ref_frame: str = "natural"

    def __post_init__(self) -> None:
        """Normalize the path and validate electrical metadata."""
        super().__post_init__()
        try:
            n_phases_int = int(self.n_phases)
        except (TypeError, ValueError):
            raise TypeError("n_phases must be an integer") from None
        if n_phases_int < 1:
            raise ValueError("n_phases must be >= 1")
        self.n_phases = n_phases_int
