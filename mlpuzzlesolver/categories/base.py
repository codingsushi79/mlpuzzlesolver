"""Puzzle category plugin system."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from mlpuzzlesolver.engine.move import Move
    from mlpuzzlesolver.engine.puzzle import PuzzleDefinition, PuzzleState


class CategoryHandler(ABC):
    """Strategy for a general puzzle category (fill, toggle, slide, permutation)."""

    name: str = "base"

    def __init__(self, definition: PuzzleDefinition):
        self.definition = definition
        self.primary_action = definition.actions[0].name if definition.actions else "set"
        self.values = definition.all_values()
        if not self.values:
            self.values = list(range(1, 10))
        self.value_to_idx = {v: i + 1 for i, v in enumerate(self.values)}
        self.num_channels = len(self.values) + 1

    @property
    @abstractmethod
    def action_space_size(self) -> int:
        ...

    @property
    def input_size(self) -> int:
        return self.definition.rows * self.definition.cols * self.num_channels

    @abstractmethod
    def apply(self, state: PuzzleState, move: Move) -> PuzzleState | None:
        ...

    @abstractmethod
    def is_legal(self, state: PuzzleState, move: Move) -> bool:
        ...

    @abstractmethod
    def legal_moves(self, state: PuzzleState) -> list[Move]:
        ...

    def deduce_moves(self, state: PuzzleState) -> list[Move]:
        return []

    @abstractmethod
    def encode(self, state: PuzzleState) -> np.ndarray:
        ...

    @abstractmethod
    def encode_move(self, move: Move) -> int:
        ...

    @abstractmethod
    def decode_action(self, action_idx: int) -> Move:
        ...

    def action_mask(self, state: PuzzleState, legal_moves: list[Move]) -> np.ndarray:
        mask = np.zeros(self.action_space_size, dtype=np.float32)
        for move in legal_moves:
            idx = self.encode_move(move)
            if 0 <= idx < len(mask):
                mask[idx] = 1.0
        return mask

    def format_state(self, state: PuzzleState) -> str:
        from mlpuzzlesolver.categories.fill import format_grid

        return format_grid(state.grid)

    def heuristic_move(self, state: PuzzleState, legal: list[Move]) -> Move | None:
        return legal[0] if legal else None

    def explain_context(self, move: Move) -> dict[str, Any]:
        notation = move.notation or str(move.value or "")
        return {
            "action": move.action,
            "row": move.row + 1 if move.row >= 0 else "",
            "col": move.col + 1 if move.col >= 0 else "",
            "value": move.value,
            "notation": notation,
            "face": notation[:1] if notation else "",
        }
