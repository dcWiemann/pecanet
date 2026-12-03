from typing import Any, List
import re
from pydantic import BaseModel, ConfigDict, Field, field_validator


class Model(BaseModel):
    """Base class for simulation models with optional submodels."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")

    name: str
    submodels: List[Any] = Field(default_factory=list)

    @field_validator("submodels", mode="before")
    @classmethod
    def _coerce_submodels(cls, v: Any) -> List[Any]:
        """Store the child models as a list (None gives an empty list)."""
        return [] if v is None else list(v)

    def _validate_name(self) -> None:
        """Validate the model name for IO-system compatibility.

        Names must start with a letter, contain only letters, numbers, and
        underscores, and must not include double underscores.
        """
        name = str(self.name or "")
        model_label = self.__class__.__name__
        if not name:
            raise ValueError(f"{model_label} name must be a non-empty string")
        if "__" in name:
            raise ValueError(f"{model_label} name must not contain double underscores")
        if re.match(r"^[A-Za-z][A-Za-z0-9_]*$", name) is None:
            raise ValueError(
                f"{model_label} name must start with a letter and contain only letters, numbers, and '_'"
            )
