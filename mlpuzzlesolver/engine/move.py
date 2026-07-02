"""Shared move representation for all puzzle categories."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Move:
    action: str
    row: int = -1
    col: int = -1
    value: Any = None
    reason: str = "deduction"
    notation: str | None = None

    def as_dict(self) -> dict[str, Any]:
        data = {
            "action": self.action,
            "row": self.row,
            "col": self.col,
            "value": self.value,
            "reason": self.reason,
        }
        if self.notation is not None:
            data["notation"] = self.notation
        return data


def move_from_raw(raw: dict[str, Any], primary_action: str) -> Move | None:
    action = raw.get("action", primary_action)
    if action in ("turn", "rotate") or raw.get("notation"):
        notation = str(raw.get("notation", raw.get("value", action)))
        if notation in ("turn", "rotate"):
            notation = str(raw.get("value", ""))
        if notation and notation[0].upper() in "UDLRFB":
            return Move(action="turn", notation=notation.upper().replace("I", "'"))
    row = raw.get("row", raw.get("r"))
    col = raw.get("col", raw.get("c"))
    value = raw.get("value", raw.get("v"))
    if row is not None and col is not None and value is None:
        act = action if action not in ("turn", "rotate") else primary_action
        return Move(action=act, row=int(row), col=int(col))
    if row is None or col is None or value is None:
        if isinstance(raw.get("action"), str) and raw["action"][0].upper() in "UDLRFB":
            return Move(action="turn", notation=raw["action"].upper().replace("I", "'"))
        return None
    return Move(action=action, row=int(row), col=int(col), value=value)
