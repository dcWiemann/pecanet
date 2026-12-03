"""PECANET circuit simulation package (``import pecanet as pcn``).

Subpackages:

- ``pcn.base``: base classes shared by all domains (Model, ODE, VarList, SimInfo, OperatingPoint)
- ``pcn.electrical``: ElectricalModel, its components and junctions, ElectricalODE
- ``pcn.control``: ControlModel, its blocks and signals, ControlODE
- ``pcn.network``: NetworkModel (buses, lines, generators, loads)
- ``pcn.system``: System, SystemODE, SmallSignalModel
- ``pcn.engine``: Engine, EngineSettings
- ``pcn.io``: parsers for circuit files

The main classes are also available here: ``pcn.ElectricalModel``, ``pcn.Engine``, ...
"""
# The subpackages are attributes of pecanet (pcn.electrical.Resistor, ...) but not part of
# __all__: `from pecanet import *` would otherwise shadow the standard library's `io` and the
# python-control package `control`.
from pecanet import base, control, electrical, engine, io, network, system  # noqa: F401
from pecanet.base import OperatingPoint
from pecanet.control import ControlModel
from pecanet.electrical import ElectricalModel
from pecanet.engine import Engine, EngineSettings
from pecanet.io import CircuitParser, ParserJson
from pecanet.network import NetworkModel
from pecanet.run_simulation import run_simulation
from pecanet.system import SmallSignalModel, System

__version__ = "0.1.0"

__all__ = [
    "CircuitParser",
    "ControlModel",
    "ElectricalModel",
    "Engine",
    "EngineSettings",
    "NetworkModel",
    "OperatingPoint",
    "ParserJson",
    "SmallSignalModel",
    "System",
    "run_simulation",
]
