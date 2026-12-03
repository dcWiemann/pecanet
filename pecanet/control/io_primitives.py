from __future__ import annotations

import contextvars
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Union

IOKey = Union[int, str]

# Active model for the current context (safe for nested contexts / async tasks).
_active_model = contextvars.ContextVar("active_control_model", default=None)


@dataclass(frozen=True)
class IORef:
    """Reference to one inport/outport endpoint of a block."""

    block: object
    direction: Literal["out", "in"]
    index: int
    name: Optional[str] = None

    def __rshift__(self, other: "IORef"):
        """
        Implements: src.outports[...] >> dst.inports[...]
        """
        if self.direction != "out" or other.direction != "in":
            raise TypeError("Use: source.outports[...] >> dest.inports[...]")

        model = _active_model.get()
        if model is None:
            raise RuntimeError("No active model. Use `with model:` or call model.connect(...).")

        # The model owns validation + storage. IO primitives don't import the model.
        return model.connect(self, other)  # must exist on the active model


class IOBank:
    """
    Accessor for a block's inports or outports.

    Supports both indexing and calling:
      block.outports[0], block.outports["name"], block.outports(0)
    """

    def __init__(self, block: object, direction: Literal["out", "in"], names: Optional[List[str]] = None):
        self._block = block
        self._direction = direction
        self._names = list(names) if names else []
        self._name_to_idx: Dict[str, int] = {n: i for i, n in enumerate(self._names)}

    def __getitem__(self, key: IOKey) -> IORef:
        direction_label = "inport" if self._direction == "in" else "outport"
        if isinstance(key, int):
            return IORef(block=self._block, direction=self._direction, index=key, name=None)
        if key not in self._name_to_idx:
            raise KeyError(f"Unknown {direction_label} name '{key}'. Known: {list(self._name_to_idx)}")
        return IORef(block=self._block, direction=self._direction, index=self._name_to_idx[key], name=key)

    def __call__(self, key: IOKey) -> IORef:
        return self[key]
