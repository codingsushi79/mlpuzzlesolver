"""Toggle/flip grid puzzles: Lights Out, binary flip games."""

from __future__ import annotations

import numpy as np

from mlpuzzlesolver.categories.base import CategoryHandler
from mlpuzzlesolver.categories.fill import format_grid
from mlpuzzlesolver.engine.puzzle import PuzzleState
from mlpuzzlesolver.engine.move import Move


class ToggleCategory(CategoryHandler):
    name = "toggle"

    def __init__(self, definition):
        super().__init__(definition)
        self.neighbors = definition.metadata.get("toggle_neighbors", "true").lower() != "false"
        self.off_value = _parse_int(definition.metadata.get("off_value", "0"), 0)
        self.on_values = self.values or [0, 1]

    @property
    def action_space_size(self) -> int:
        return self.definition.rows * self.definition.cols

    def apply(self, state: PuzzleState, move: Move) -> PuzzleState | None:
        if not self.is_legal(state, move):
            return None
        new_state = state.copy()
        self._flip(new_state, move.row, move.col)
        return new_state

    def is_legal(self, state: PuzzleState, move: Move) -> bool:
        if state.faces:
            return False
        return 0 <= move.row < state.rows and 0 <= move.col < state.cols

    def legal_moves(self, state: PuzzleState) -> list[Move]:
        return [
            Move(self.primary_action, r, c)
            for r in range(state.rows)
            for c in range(state.cols)
        ]

    def encode(self, state: PuzzleState) -> np.ndarray:
        tensor = np.zeros((self.num_channels, state.rows, state.cols), dtype=np.float32)
        for r in range(state.rows):
            for c in range(state.cols):
                cell = state.get(r, c)
                idx = self.value_to_idx.get(cell, 0)
                if idx > 0:
                    tensor[idx, r, c] = 1.0
                else:
                    tensor[0, r, c] = 1.0
        return tensor.flatten()

    def encode_move(self, move: Move) -> int:
        return move.row * self.definition.cols + move.col

    def decode_action(self, action_idx: int) -> Move:
        row = action_idx // self.definition.cols
        col = action_idx % self.definition.cols
        return Move(self.primary_action, row, col)

    def format_state(self, state: PuzzleState) -> str:
        return format_grid(state.grid)

    def heuristic_move(self, state: PuzzleState, legal: list[Move]) -> Move | None:
        if not legal:
            return None
        best = legal[0]
        best_lit = state.rows * state.cols
        for move in legal:
            trial = self.apply(state, move)
            if not trial:
                continue
            lit = sum(1 for row in trial.grid for cell in row if cell != self.off_value)
            if lit < best_lit:
                best = move
                best_lit = lit
        return best

    def _flip(self, state: PuzzleState, row: int, col: int) -> None:
        coords = [(row, col)]
        if self.neighbors:
            for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                nr, nc = row + dr, col + dc
                if 0 <= nr < state.rows and 0 <= nc < state.cols:
                    coords.append((nr, nc))
        for r, c in coords:
            current = state.get(r, c)
            state.set(r, c, _toggle_value(current, self.on_values))


def _toggle_value(current, on_values: list) -> int | Any:
    if len(on_values) >= 2:
        a, b = on_values[0], on_values[1]
        return b if current == a else a
    return 1 - int(current or 0)


def _parse_int(text: str, default: int) -> int:
    try:
        return int(text)
    except ValueError:
        return default
