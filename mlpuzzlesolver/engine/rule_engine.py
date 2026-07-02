"""Apply puzzle actions via universal category handlers."""

from __future__ import annotations

from mlpuzzlesolver.categories.registry import get_category_handler
from mlpuzzlesolver.engine.move import Move, move_from_raw
from mlpuzzlesolver.engine.puzzle import PuzzleDefinition, PuzzleState

__all__ = ["Move", "RuleEngine", "move_from_raw"]


class RuleEngine:
    """Dispatches move logic to the puzzle's category handler."""

    def __init__(self, definition: PuzzleDefinition):
        self.definition = definition
        self.handler = get_category_handler(definition)
        self.primary_action = definition.actions[0].name if definition.actions else "set"

    def apply(self, state: PuzzleState, move: Move) -> PuzzleState | None:
        return self.handler.apply(state, move)

    def is_legal(self, state: PuzzleState, move: Move) -> bool:
        return self.handler.is_legal(state, move)

    def legal_moves(self, state: PuzzleState) -> list[Move]:
        return self.handler.legal_moves(state)

    def deduce_moves(self, state: PuzzleState) -> list[Move]:
        return self.handler.deduce_moves(state)
