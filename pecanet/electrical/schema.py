"""
Pydantic schema models for the ElectricalModel wire format.

These models mirror the JSON produced by ElectricalModel.model_dump() and consumed
by ElectricalModel.from_dict(). They are used to generate a formal JSON Schema and
can optionally be used to validate incoming data before deserialization.
"""
from __future__ import annotations

import json
from typing import Annotated, List, Literal, Optional, Union

from pydantic import BaseModel, Field


class JunctionSchema(BaseModel):
    """Electrical junction node."""
    name: int = Field(..., description="Unique integer node ID")
    is_ground: bool = Field(False, description="True for the ground reference node; omitted when False")


class ResistorSchema(BaseModel):
    type: Literal["Resistor"] = "Resistor"
    name: str
    resistance: float = Field(..., description="Resistance in ohms")
    terminals: List[int] = Field(..., min_length=2, max_length=2, description="[from_node, to_node]")


class CapacitorSchema(BaseModel):
    type: Literal["Capacitor"] = "Capacitor"
    name: str
    capacitance: float = Field(..., ge=0, description="Capacitance in farads")
    v_init: Optional[float] = Field(None, description="Initial voltage in volts")
    terminals: List[int] = Field(..., min_length=2, max_length=2)


class DQCapacitorSchema(BaseModel):
    type: Literal["DQCapacitor"] = "DQCapacitor"
    name: str
    capacitance: float = Field(..., ge=0, description="Capacitance in farads")
    v_init: Optional[float] = Field(None, description="Initial voltage in volts")
    terminals: List[int] = Field(..., min_length=2, max_length=2)


class InductorSchema(BaseModel):
    type: Literal["Inductor"] = "Inductor"
    name: str
    inductance: float = Field(..., ge=0, description="Inductance in henries")
    i_init: Optional[float] = Field(None, description="Initial current in amperes")
    terminals: List[int] = Field(..., min_length=2, max_length=2)


class DQInductorSchema(BaseModel):
    type: Literal["DQInductor"] = "DQInductor"
    name: str
    inductance: float = Field(..., ge=0, description="Inductance in henries")
    i_init: Optional[float] = Field(None, description="Initial current in amperes")
    terminals: List[int] = Field(..., min_length=2, max_length=2)


class PowerSwitchSchema(BaseModel):
    type: Literal["PowerSwitch"] = "PowerSwitch"
    name: str
    switch_time: Optional[float] = Field(
        None, description="Time in seconds when a time-driven switch closes (0: at t = 0); omit for a gate-driven switch"
    )
    control_port_name: Optional[str] = Field(
        None,
        description=(
            "Control OutPort that drives the gate of a gate-driven switch (one signal per phase, "
            "closed above 0.5); omit for a time-driven switch"
        ),
    )
    terminals: List[int] = Field(..., min_length=2, max_length=2)


class DiodeSchema(BaseModel):
    type: Literal["Diode"] = "Diode"
    name: str
    terminals: List[int] = Field(..., min_length=2, max_length=2)


class VoltageSourceSchema(BaseModel):
    type: Literal["VoltageSource"] = "VoltageSource"
    name: str
    voltage: Optional[float] = Field(None, description="Fixed voltage in volts; omit for controlled source")
    control_port_name: Optional[str] = Field(None, description="Control port name; omit for fixed source")
    frequency: Optional[float] = Field(None, description="Frequency in Hz (fixed sources only); omitted when zero")
    phase: Optional[float] = Field(None, description="Phase angle in degrees (fixed sources only); omitted when zero")
    terminals: List[int] = Field(..., min_length=2, max_length=2)


class CurrentSourceSchema(BaseModel):
    type: Literal["CurrentSource"] = "CurrentSource"
    name: str
    current: Optional[float] = Field(None, description="Fixed current in amperes; omit for controlled source")
    control_port_name: Optional[str] = Field(None, description="Control port name; omit for fixed source")
    frequency: Optional[float] = Field(None, description="Frequency in Hz (fixed sources only); omitted when zero")
    phase: Optional[float] = Field(None, description="Phase angle in degrees (fixed sources only); omitted when zero")
    terminals: List[int] = Field(..., min_length=2, max_length=2)


class AmmeterSchema(BaseModel):
    type: Literal["Ammeter"] = "Ammeter"
    name: str
    control_port_name: Optional[str] = Field(None, description="Output port name for measurement signal")
    terminals: List[int] = Field(..., min_length=2, max_length=2)


class VoltmeterSchema(BaseModel):
    type: Literal["Voltmeter"] = "Voltmeter"
    name: str
    control_port_name: Optional[str] = Field(None, description="Output port name for measurement signal")
    terminals: List[int] = Field(..., min_length=2, max_length=2)


AnyComponentSchema = Annotated[
    Union[
        ResistorSchema,
        CapacitorSchema,
        DQCapacitorSchema,
        InductorSchema,
        DQInductorSchema,
        PowerSwitchSchema,
        DiodeSchema,
        VoltageSourceSchema,
        CurrentSourceSchema,
        AmmeterSchema,
        VoltmeterSchema,
    ],
    Field(discriminator="type"),
]


class ElectricalModelSchema(BaseModel):
    """Wire-format schema for an ElectricalModel (as produced by model_dump())."""

    name: str = Field(
        ...,
        pattern=r"^[A-Za-z][A-Za-z0-9_]*$",
        description="Model identifier — letters, digits, underscores; must start with a letter",
    )
    n_phases: int = Field(1, ge=1, description="Number of phases")
    ref_frame: Literal["natural", "synchronous"] = Field(
        "natural",
        description="Reference frame; use 'synchronous' for d-q models (requires w_n)",
    )
    phase_names: List[str] = Field(
        default_factory=list,
        description="Per-phase labels (e.g. ['a','b','c']); auto-derived when empty",
    )
    w_n: Optional[float] = Field(
        None,
        description="Nominal angular frequency in rad/s; required for synchronous reference frame",
    )
    junctions: List[JunctionSchema] = Field(default_factory=list)
    components: List[AnyComponentSchema] = Field(default_factory=list)


def generate_schema() -> dict:
    """Return the JSON Schema for the ElectricalModel wire format."""
    return ElectricalModelSchema.model_json_schema()


def write_schema(path: str) -> None:
    """Write the JSON Schema to *path*."""
    schema = generate_schema()
    with open(path, "w") as f:
        json.dump(schema, f, indent=2)
        f.write("\n")
