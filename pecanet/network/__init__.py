"""Network domain: NetworkModel (buses and lines), generator/load types and units, solutions.

The pypowsybl adapter (``pecanet.network.powsybl_adapter``) is an optional extra and must
never be imported here or from ``pecanet/__init__.py``: NetworkModel imports it lazily.
"""
from pecanet.network.model import (
    BranchSolution,
    Bus,
    BusSolution,
    Generator,
    GeneratorUnit,
    InjectionSolution,
    Line,
    Load,
    LoadUnit,
    NetworkModel,
)

__all__ = [
    "BranchSolution",
    "Bus",
    "BusSolution",
    "Generator",
    "GeneratorUnit",
    "InjectionSolution",
    "Line",
    "Load",
    "LoadUnit",
    "NetworkModel",
]
