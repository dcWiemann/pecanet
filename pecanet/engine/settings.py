from pydantic import BaseModel, Field, field_validator
from typing import Literal, Optional

class EngineSettings(BaseModel):
    """
    Settings for the simulation engine.

    This class contains all the configuration parameters needed to run a simulation.

    Tolerance hierarchy
    -------------------
    ``abs_tol`` is the single absolute scale of the engine; every other absolute
    tolerance is derived from it, so rescaling a problem (kA instead of A) only
    requires changing ``abs_tol``. ``rel_tol``/``abs_tol`` default to the values
    scipy uses for ``solve_ivp``. The diode modes have no tolerance setting: the
    LCP and the mode checks treat a value as zero only within its floating-point
    rounding allowance (``pecanet.electrical.lcp.rounding_bound``), so every
    decided mode is consistent with its own slack up to rounding, at any scale.

    - ``abs_tol``: resolution of the integrated states (A for inductor currents,
      V for capacitor voltages).
    - ``event_tol`` (default ``abs_tol``): an event function (a diode slack: its
      current in A while conducting, its reverse voltage in V while blocking)
      must fall below ``-event_tol`` to count as a zero crossing. Like scipy's
      ``atol`` the threshold applies to both units. Smaller excursions are within
      the integration noise of the states and chasing them would only chase that
      noise. The located crossing time is unaffected by this threshold because it
      is the root of the slack itself. After a located crossing the new modes are
      decided where every fired slack is ``0.1 * event_tol`` past zero.

    Attributes:
        solver (Literal['RK45', 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA']):
            The numerical solver to use for the simulation.
        max_step_size (float): Maximum step size for the solver in seconds. A
            model without states is not integrated by a solver; its outputs are
            recorded at the fixed times ``t0 + k * max_step_size``.
        init_step_size (Optional[float]): Initial step size for the solver in
            seconds; ``None`` lets scipy choose.
        rel_tol (float): Relative tolerance for the solver.
        abs_tol (float): Absolute tolerance for the solver.
        event_detection (bool): Locate zero crossings of the ODE event functions
            (diode commutations) inside a step and restart the solver at the
            located instant. With ``False`` a topology change is only noticed at
            the end of the step that crossed it (the solver is still restarted).
        event_tol (Optional[float]): Crossing threshold (V or A); ``None`` derives
            it from ``abs_tol`` (see above).
    """
    solver: Literal['RK45', 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA'] = Field(
        default='RK45',
        description="The numerical solver to use for the simulation"
    )
    max_step_size: float = Field(
        default=1e-3,
        description=(
            "Maximum step size for the solver in seconds "
            "(for a model without states: the interval at which the outputs are recorded)"
        )
    )
    init_step_size: Optional[float] = Field(
        default=None,
        description="Initial step size for the solver in seconds (None lets scipy choose)"
    )
    rel_tol: float = Field(
        default=1e-3,
        description="Relative tolerance for the solver"
    )
    abs_tol: float = Field(
        default=1e-6,
        description="Absolute tolerance for the solver"
    )
    event_detection: bool = Field(
        default=True,
        description="Locate zero crossings of the ODE event functions inside a step and restart the solver there"
    )
    event_tol: Optional[float] = Field(
        default=None,
        description="Threshold (V or A) below which an event function counts as crossed (None: abs_tol)"
    )

    @property
    def effective_event_tol(self) -> float:
        """Crossing threshold actually used: ``event_tol`` or, when unset, ``abs_tol``."""
        return self.abs_tol if self.event_tol is None else self.event_tol

    @field_validator('max_step_size')
    def validate_max_step_size(cls, v):
        """Validate that max_step_size is positive."""
        if v <= 0:
            raise ValueError("max_step_size must be positive")
        return v

    @field_validator('init_step_size')
    def validate_init_step_size(cls, v):
        """Validate that init_step_size is non-negative when given."""
        if v is not None and v < 0:
            raise ValueError("init_step_size must be non-negative")
        return v

    @field_validator('rel_tol', 'abs_tol')
    def validate_tolerances(cls, v):
        """Validate that tolerances are positive."""
        if v <= 0:
            raise ValueError("tolerances must be positive")
        return v

    @field_validator('event_tol')
    def validate_optional_tolerances(cls, v):
        """Validate that the event tolerance is non-negative when given."""
        if v is not None and v < 0:
            raise ValueError("event_tol must be non-negative")
        return v
