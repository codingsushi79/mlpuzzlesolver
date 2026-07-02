"""Encode puzzle states for neural network input."""

from __future__ import annotations

from typing import Any

import numpy as np

from mlpuzzlesolver.categories.registry import get_category_handler
from mlpuzzlesolver.engine.puzzle import PuzzleDefinition, PuzzleState
from mlpuzzlesolver.engine.move import Move


class StateEncoder:
    """Maps puzzle states to fixed-size float vectors via category handlers."""

    def __init__(self, definition: PuzzleDefinition):
        self.definition = definition
        self.handler = get_category_handler(definition)
        self.values = self.handler.values
        self.num_channels = self.handler.num_channels
        self.input_size = self.handler.input_size

    def encode(self, state: PuzzleState) -> np.ndarray:
        return self.handler.encode(state)

    def decode_action(self, action_idx: int) -> tuple[int, int, Any]:
        move = self.handler.decode_action(action_idx)
        return move.row, move.col, move.notation or move.value

    def encode_action(self, row: int, col: int, value: Any, notation: str | None = None) -> int:
        if notation:
            return self.handler.encode_move(Move(action="turn", notation=notation))
        return self.handler.encode_move(
            Move(self.handler.primary_action, row, col, value)
        )

    def encode_move(self, move: Move) -> int:
        return self.handler.encode_move(move)

    def action_mask(self, state: PuzzleState, legal_moves: list) -> np.ndarray:
        return self.handler.action_mask(state, legal_moves)

    def move_from_decoded(self, row: int, col: int, value: Any) -> Move:
        if self.handler.name == "permutation":
            return Move(action="turn", notation=str(value))
        if self.handler.name in ("toggle", "slide"):
            return Move(self.handler.primary_action, row, col)
        return Move(self.handler.primary_action, row, col, value)
