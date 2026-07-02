"""Core puzzle data structures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ConstraintDef:
    name: str
    kind: str
    params: list[str] = field(default_factory=list)


@dataclass
class ActionDef:
    name: str
    params: list[str]
    requirements: list[str] = field(default_factory=list)


@dataclass
class SolutionGuide:
    checks: list[str] = field(default_factory=list)


@dataclass
class WalkthroughGuide:
    templates: dict[str, str] = field(default_factory=dict)
    reasons: dict[str, str] = field(default_factory=dict)


@dataclass
class PuzzleDefinition:
    name: str
    version: str
    source: str
    rows: int
    cols: int
    cell_types: list[str]
    cell_values: dict[str, list[Any]]
    constraints: list[ConstraintDef]
    actions: list[ActionDef]
    solution: SolutionGuide
    walkthrough: WalkthroughGuide
    metadata: dict[str, Any] = field(default_factory=dict)
    state_kind: str = "grid"  # "grid" or "cube"
    category: str = ""  # fill, toggle, slide, permutation (auto-inferred if empty)
    face_labels: tuple[str, ...] = ("U", "R", "F", "D", "L", "B")
    cube_size: int = 0

    @property
    def is_cube(self) -> bool:
        return self.state_kind == "cube"

    @property
    def resolved_category(self) -> str:
        from mlpuzzlesolver.categories.registry import infer_category

        return infer_category(self)

    @property
    def action_space_size(self) -> int:
        from mlpuzzlesolver.categories.registry import get_category_handler

        return get_category_handler(self).action_space_size

    def _value_count(self) -> int:
        total = 0
        for values in self.cell_values.values():
            total += len(values)
        return max(total, 9)

    def all_values(self) -> list[Any]:
        seen: list[Any] = []
        for values in self.cell_values.values():
            for v in values:
                if v not in seen:
                    seen.append(v)
        return seen


@dataclass
class PuzzleState:
    grid: list[list[Any]]
    faces: dict[str, list[list[Any]]] | None = None

    @property
    def is_cube(self) -> bool:
        return self.faces is not None

    @property
    def rows(self) -> int:
        if self.faces:
            first = next(iter(self.faces.values()))
            return len(first)
        return len(self.grid)

    @property
    def cols(self) -> int:
        if self.faces:
            first = next(iter(self.faces.values()))
            return len(first[0]) if first else 0
        return len(self.grid[0]) if self.grid else 0

    def copy(self) -> PuzzleState:
        if self.faces:
            return PuzzleState(
                grid=[],
                faces={label: [row[:] for row in face] for label, face in self.faces.items()},
            )
        return PuzzleState(grid=[row[:] for row in self.grid])

    def get(self, row: int, col: int) -> Any:
        return self.grid[row][col]

    def set(self, row: int, col: int, value: Any) -> None:
        self.grid[row][col] = value

    def get_face(self, label: str) -> list[list[Any]]:
        if not self.faces:
            raise ValueError("Not a cube state")
        return self.faces[label]

    def is_empty(self, row: int, col: int) -> bool:
        return self.grid[row][col] is None

    def filled_count(self) -> int:
        if self.faces:
            return sum(1 for face in self.faces.values() for row in face for cell in row if cell is not None)
        return sum(1 for row in self.grid for cell in row if cell is not None)

    def empty_cells(self) -> list[tuple[int, int]]:
        return [(r, c) for r in range(self.rows) for c in range(self.cols) if self.is_empty(r, c)]

    def flatten(self) -> list[Any]:
        if self.faces:
            flat: list[Any] = []
            for label in sorted(self.faces.keys()):
                for row in self.faces[label]:
                    flat.extend(row)
            return flat
        return [cell for row in self.grid for cell in row]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PuzzleState):
            return False
        if self.faces is not None and other.faces is not None:
            return self.faces == other.faces
        return self.grid == other.grid

    def __hash__(self) -> int:
        if self.faces is not None:
            return hash(tuple((k, tuple(tuple(r) for r in v)) for k, v in sorted(self.faces.items())))
        return hash(tuple(tuple(row) for row in self.grid))
