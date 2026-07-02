"""Slide puzzles: 15-puzzle, sliding blocks with one empty cell."""

from __future__ import annotations

import numpy as np

from mlpuzzlesolver.categories.base import CategoryHandler
from mlpuzzlesolver.categories.fill import format_grid
from mlpuzzlesolver.engine.puzzle import PuzzleState
from mlpuzzlesolver.engine.move import Move


class SlideCategory(CategoryHandler):
    name = "slide"

    def __init__(self, definition):
        super().__init__(definition)
        self.blank = definition.metadata.get("blank", "empty")
        if self.blank.isdigit():
            self.blank_value: int | None = int(self.blank)
        elif self.blank in ("empty", "null", "."):
            self.blank_value = None
        else:
            self.blank_value = self.blank

    @property
    def action_space_size(self) -> int:
        return self.definition.rows * self.definition.cols

    def apply(self, state: PuzzleState, move: Move) -> PuzzleState | None:
        if not self.is_legal(state, move):
            return None
        blank = self._find_blank(state)
        if blank is None:
            return None
        br, bc = blank
        new_state = state.copy()
        new_state.set(br, bc, new_state.get(move.row, move.col))
        new_state.set(move.row, move.col, self.blank_value)
        return new_state

    def is_legal(self, state: PuzzleState, move: Move) -> bool:
        blank = self._find_blank(state)
        if blank is None:
            return False
        br, bc = blank
        return abs(move.row - br) + abs(move.col - bc) == 1

    def legal_moves(self, state: PuzzleState) -> list[Move]:
        blank = self._find_blank(state)
        if blank is None:
            return []
        br, bc = blank
        moves: list[Move] = []
        for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            nr, nc = br + dr, bc + dc
            if 0 <= nr < state.rows and 0 <= nc < state.cols:
                moves.append(Move(self.primary_action, nr, nc))
        return moves

    def encode(self, state: PuzzleState) -> np.ndarray:
        tensor = np.zeros((self.num_channels, state.rows, state.cols), dtype=np.float32)
        for r in range(state.rows):
            for c in range(state.cols):
                cell = state.get(r, c)
                if cell is None or cell == self.blank_value:
                    tensor[0, r, c] = 1.0
                else:
                    idx = self.value_to_idx.get(cell, 0)
                    if idx > 0:
                        tensor[idx, r, c] = 1.0
        return tensor.flatten()

    def encode_move(self, move: Move) -> int:
        return move.row * self.definition.cols + move.col

    def decode_action(self, action_idx: int) -> Move:
        row = action_idx // self.definition.cols
        col = action_idx % self.definition.cols
        return Move(self.primary_action, row, col)

    def format_state(self, state: PuzzleState) -> str:
        return format_grid(state.grid)

    def _find_blank(self, state: PuzzleState) -> tuple[int, int] | None:
        for r in range(state.rows):
            for c in range(state.cols):
                v = state.get(r, c)
                if v is None or v == self.blank_value:
                    return r, c
        return None
