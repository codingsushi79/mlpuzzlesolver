"""Fill-in grid puzzles: Sudoku, crosswords, etc."""

from __future__ import annotations

from typing import Any

import numpy as np

from mlpuzzlesolver.categories.base import CategoryHandler
from mlpuzzlesolver.engine.puzzle import PuzzleDefinition, PuzzleState
from mlpuzzlesolver.engine.move import Move
from mlpuzzlesolver.engine.validator import normalize_constraint_kind


def format_grid(grid: list[list[Any]]) -> str:
    width = max(len(str(c)) if c is not None else 1 for row in grid for c in row)
    width = max(width, 1)
    lines = []
    for row in grid:
        cells = ["." if c is None else str(c).rjust(width) for c in row]
        lines.append("  " + " ".join(cells))
    return "\n".join(lines)


class FillCategory(CategoryHandler):
    name = "fill"

    @property
    def action_space_size(self) -> int:
        return self.definition.rows * self.definition.cols * max(len(self.values), 1)

    def apply(self, state: PuzzleState, move: Move) -> PuzzleState | None:
        if not self.is_legal(state, move):
            return None
        new_state = state.copy()
        new_state.set(move.row, move.col, move.value)
        return new_state

    def is_legal(self, state: PuzzleState, move: Move) -> bool:
        if state.is_cube or state.faces:
            return False
        if not (0 <= move.row < state.rows and 0 <= move.col < state.cols):
            return False
        if not state.is_empty(move.row, move.col):
            return False
        if self.values and move.value not in self.values:
            return False
        trial = state.copy()
        trial.set(move.row, move.col, move.value)
        for constraint in self.definition.constraints:
            if not _partial_ok(constraint, trial, move.row, move.col):
                return False
        return _requirements_met(self.definition, state, move)

    def legal_moves(self, state: PuzzleState) -> list[Move]:
        moves: list[Move] = []
        for r, c in state.empty_cells():
            for value in self.values:
                move = Move(self.primary_action, r, c, value)
                if self.is_legal(state, move):
                    moves.append(move)
        return moves

    def deduce_moves(self, state: PuzzleState) -> list[Move]:
        singles: list[Move] = []
        for r, c in state.empty_cells():
            candidates = [
                v
                for v in self.values
                if self.is_legal(state, Move(self.primary_action, r, c, v))
            ]
            if len(candidates) == 1:
                singles.append(Move(self.primary_action, r, c, candidates[0], reason="naked_single"))
        if singles:
            return singles

        for value in self.values:
            for unit_name, cells in _all_units(state):
                places = [
                    (r, c)
                    for r, c in cells
                    if state.is_empty(r, c)
                    and self.is_legal(state, Move(self.primary_action, r, c, value))
                ]
                if len(places) == 1:
                    r, c = places[0]
                    singles.append(
                        Move(self.primary_action, r, c, value, reason=f"hidden_single:{unit_name}")
                    )
        return singles

    def encode(self, state: PuzzleState) -> np.ndarray:
        tensor = np.zeros((self.num_channels, state.rows, state.cols), dtype=np.float32)
        for r in range(state.rows):
            for c in range(state.cols):
                cell = state.get(r, c)
                if cell is None:
                    tensor[0, r, c] = 1.0
                else:
                    idx = self.value_to_idx.get(cell, 0)
                    if idx > 0:
                        tensor[idx, r, c] = 1.0
        return tensor.flatten()

    def encode_move(self, move: Move) -> int:
        cell_idx = move.row * self.definition.cols + move.col
        value_idx = self.values.index(move.value) if move.value in self.values else 0
        return cell_idx * len(self.values) + value_idx

    def decode_action(self, action_idx: int) -> Move:
        value_count = len(self.values)
        cell_idx = action_idx // value_count
        value_idx = action_idx % value_count
        row = cell_idx // self.definition.cols
        col = cell_idx % self.definition.cols
        return Move(self.primary_action, row, col, self.values[value_idx])

    def format_state(self, state: PuzzleState) -> str:
        return format_grid(state.grid)


def _partial_ok(constraint, state: PuzzleState, row: int, col: int) -> bool:
    kind = normalize_constraint_kind(constraint)
    if kind not in ("row_unique", "col_unique", "box_unique", "no_duplicates_in_units"):
        return True
    if kind in ("row_unique", "no_duplicates_in_units"):
        row_vals = [v for v in state.grid[row] if v is not None]
        if len(row_vals) != len(set(row_vals)):
            return False
    if kind in ("col_unique", "no_duplicates_in_units"):
        col_vals = [state.get(r, col) for r in range(state.rows) if state.get(r, col) is not None]
        if len(col_vals) != len(set(col_vals)):
            return False
    if kind == "box_unique":
        br = int(constraint.params[0]) if constraint.params else 3
        bc = int(constraint.params[1]) if len(constraint.params) > 1 else br
        box_r = (row // br) * br
        box_c = (col // bc) * bc
        vals: list[Any] = []
        for r in range(box_r, min(box_r + br, state.rows)):
            for c in range(box_c, min(box_c + bc, state.cols)):
                v = state.get(r, c)
                if v is not None:
                    vals.append(v)
        if len(vals) != len(set(vals)):
            return False
    return True


def _requirements_met(definition: PuzzleDefinition, state: PuzzleState, move: Move) -> bool:
    for action_def in definition.actions:
        if action_def.name != move.action:
            continue
        for req in action_def.requirements:
            req = req.strip()
            if "cell empty" in req or "is empty" in req:
                if not state.is_empty(move.row, move.col):
                    return False
            if "in " in req and ".." in req:
                parts = req.split("in", 1)[1].strip()
                lo, hi = parts.split("..", 1)
                lo_v, hi_v = int(lo.strip()), int(hi.strip())
                if not (isinstance(move.value, int) and lo_v <= move.value <= hi_v):
                    return False
    return True


def _all_units(state: PuzzleState) -> list[tuple[str, list[tuple[int, int]]]]:
    units: list[tuple[str, list[tuple[int, int]]]] = []
    for r in range(state.rows):
        units.append((f"row {r + 1}", [(r, c) for c in range(state.cols)]))
    for c in range(state.cols):
        units.append((f"column {c + 1}", [(r, c) for r in range(state.rows)]))
    return units
