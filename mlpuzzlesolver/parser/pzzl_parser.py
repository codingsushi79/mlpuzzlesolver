"""Parse .pzzl puzzle instance files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mlpuzzlesolver.engine.cube import FACE_LABELS
from mlpuzzlesolver.engine.puzzle import PuzzleDefinition, PuzzleState


@dataclass
class PuzzleInstance:
    name: str
    prule_ref: str | None
    grid: list[list[Any]]
    faces: dict[str, list[list[Any]]] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    solution_moves: list[dict[str, Any]] = field(default_factory=list)
    source: str = ""


def load_pzzl(path: str | Path) -> PuzzleInstance:
    text = Path(path).read_text(encoding="utf-8")
    return parse_pzzl(text, source=str(path))


def parse_pzzl(text: str, source: str = "<pzzl>") -> PuzzleInstance:
    lines = text.splitlines()
    name = "unnamed"
    prule_ref: str | None = None
    metadata: dict[str, Any] = {}
    grid: list[list[Any]] = []
    faces: dict[str, list[list[Any]]] | None = None
    solution_moves: list[dict[str, Any]] = []
    mode = "header"
    current_face: str | None = None

    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue

        if mode == "header":
            if line.startswith("@puzzle "):
                name = line.split(None, 1)[1].strip()
                continue
            if line.startswith("@ref "):
                prule_ref = line.split(None, 1)[1].strip()
                continue
            if line.startswith("@meta "):
                key, _, val = line[6:].partition(" ")
                metadata[key.strip()] = val.strip()
                continue
            if line.lower() in ("grid:", "board:", "state:"):
                mode = "grid"
                continue
            if line.lower() in ("faces:", "sides:", "sidemap:", "sidemaps:"):
                mode = "faces"
                faces = {}
                continue
            if line.lower() == "solution:":
                mode = "solution"
                continue

        if mode == "faces":
            if line.lower() in ("solution:", "moves:"):
                mode = "solution"
                current_face = None
                continue
            if line.startswith("@"):
                mode = "header"
                current_face = None
                continue
            if line.endswith(":"):
                label = line[:-1].strip().upper()
                current_face = label
                if faces is not None:
                    faces[current_face] = []
                continue
            if current_face and faces is not None:
                faces[current_face].append(_parse_grid_row(line))
            continue

        if mode == "grid":
            if line.lower() in ("solution:", "moves:"):
                mode = "solution"
                continue
            if line.lower() in ("faces:", "sides:", "sidemap:", "sidemaps:"):
                mode = "faces"
                faces = {}
                current_face = None
                continue
            if line.startswith("@"):
                mode = "header"
                continue
            if _is_grid_separator(line):
                continue
            grid.append(_parse_grid_row(line))
            continue

        if mode == "solution":
            if line.startswith("@"):
                mode = "header"
                continue
            move = _parse_solution_move(line)
            if move:
                solution_moves.append(move)

    return PuzzleInstance(
        name=name,
        prule_ref=prule_ref,
        grid=grid,
        faces=faces,
        metadata=metadata,
        solution_moves=solution_moves,
        source=source,
    )


def _is_grid_separator(line: str) -> bool:
    stripped = line.replace(" ", "")
    return "+" in line and set(stripped) <= {"+", "-"}


def _parse_grid_row(line: str) -> list[Any]:
    if "|" in line:
        parts = [p.strip() for segment in line.split("|") for p in segment.split()]
    else:
        parts = line.split()
    row: list[Any] = []
    for token in parts:
        if token in (".", "_", "-", "0", "empty", "blank"):
            row.append(None)
        elif token.isdigit():
            row.append(int(token))
        else:
            row.append(token)
    return row


def _parse_solution_move(line: str) -> dict[str, Any] | None:
    line = line.strip()
    if not line:
        return None
    if line.startswith("- "):
        line = line[2:]
    if "(" in line and line.endswith(")"):
        action, rest = line.split("(", 1)
        action = action.strip()
        inner = rest[:-1]
        params: dict[str, Any] = {}
        for part in inner.split(","):
            part = part.strip()
            if "=" in part:
                k, v = part.split("=", 1)
                params[k.strip()] = _coerce(v.strip())
            else:
                params[f"arg{len(params)}"] = _coerce(part)
        return {"action": action, **params}
    parts = line.split()
    if len(parts) == 1 and parts[0][0].upper() in FACE_LABELS:
        return {"action": "turn", "notation": parts[0]}
    if len(parts) >= 3:
        return {
            "action": parts[0],
            "row": int(parts[1]),
            "col": int(parts[2]),
            "value": _coerce(parts[3]) if len(parts) > 3 else None,
        }
    return {"action": line}


def _coerce(value: str) -> Any:
    if value in (".", "_", "-", "empty", "blank", "null"):
        return None
    if value.isdigit():
        return int(value)
    if value.startswith('"') and value.endswith('"'):
        return value[1:-1]
    return value


def instance_to_state(
    instance: PuzzleInstance,
    definition_rows: int,
    definition_cols: int,
    definition: PuzzleDefinition | None = None,
) -> PuzzleState:
    if instance.faces is not None:
        labels = definition.face_labels if definition else FACE_LABELS
        size = definition_rows
        for label in labels:
            if label not in instance.faces:
                raise ValueError(f"Missing face map for {label}")
            face = instance.faces[label]
            if len(face) != size or any(len(row) != size for row in face):
                raise ValueError(f"Face {label} must be {size}x{size}")
        return PuzzleState(grid=[], faces={k: [row[:] for row in v] for k, v in instance.faces.items()})

    grid = [row[:] for row in instance.grid]
    if len(grid) != definition_rows:
        raise ValueError(
            f"Grid row count {len(grid)} does not match definition rows {definition_rows}"
        )
    for row in grid:
        if len(row) != definition_cols:
            raise ValueError(
                f"Grid column count {len(row)} does not match definition cols {definition_cols}"
            )
    return PuzzleState(grid=grid)
