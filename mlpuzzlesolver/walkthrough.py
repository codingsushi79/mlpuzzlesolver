"""Generate human-readable solution walkthroughs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mlpuzzlesolver.categories.registry import get_category_handler
from mlpuzzlesolver.engine.puzzle import PuzzleDefinition, PuzzleState
from mlpuzzlesolver.engine.move import Move
from mlpuzzlesolver.engine.rule_engine import RuleEngine


@dataclass
class WalkthroughStep:
    step: int
    move: Move
    description: str
    board: list[list] | None = None
    faces: dict[str, list[list[Any]]] | None = None
    display: str = ""


class WalkthroughGenerator:
    def __init__(self, definition: PuzzleDefinition):
        self.definition = definition
        self.engine = RuleEngine(definition)
        self.handler = get_category_handler(definition)
        self.guide = definition.walkthrough

    def explain_move(self, move: Move, step_num: int, state_before: PuzzleState) -> str:
        action_key = move.action
        if move.notation:
            action_key = "turn"
        template = self.guide.templates.get(action_key, self.guide.templates.get("default", ""))
        if not template:
            if move.notation:
                template = "Turn {notation} ({face_name})."
            elif move.action in ("toggle", "flip"):
                template = "Toggle row {row}, column {col}."
            elif move.action in ("slide", "move"):
                template = "Slide tile at row {row}, column {col} into the blank."
            else:
                template = "Step {step}: {action} value {value} at ({row}, {col})"

        reason_text = ""
        reason_key = move.reason
        if ":" in reason_key:
            base, detail = reason_key.split(":", 1)
            reason_key = base
            unit = detail
        else:
            unit = ""

        if reason_key in self.guide.reasons:
            reason_text = self.guide.reasons[reason_key]
            reason_text = reason_text.replace("{unit}", unit).replace("{value}", str(move.value))

        context = {"step": step_num, "reason": reason_text, "unit": unit}
        context.update(self.handler.explain_context(move))
        text = template.format(**context)
        if reason_text and reason_text not in text:
            text = f"{text} {reason_text}"
        return text.strip()

    def from_moves(self, initial: PuzzleState, moves: list[Move]) -> list[WalkthroughStep]:
        steps: list[WalkthroughStep] = []
        state = initial.copy()
        for i, move in enumerate(moves, start=1):
            desc = self.explain_move(move, i, state)
            applied = self.engine.apply(state, move)
            if applied is None:
                desc += " [INVALID MOVE]"
            else:
                state = applied
            steps.append(
                WalkthroughStep(
                    step=i,
                    move=move,
                    description=desc,
                    board=[row[:] for row in state.grid] if state.grid and not state.faces else None,
                    faces={k: [row[:] for row in v] for k, v in state.faces.items()} if state.faces else None,
                    display=self.handler.format_state(state),
                )
            )
        return steps

    def format_steps(self, steps: list[WalkthroughStep]) -> str:
        lines: list[str] = []
        for s in steps:
            lines.append(f"{s.step}. {s.description}")
            if s.display:
                lines.append(s.display)
            elif s.faces:
                from mlpuzzlesolver.engine.cube import format_side_maps

                lines.append(format_side_maps(s.faces, self.definition.face_labels))
            elif s.board:
                lines.append(self._format_board(s.board))
            lines.append("")
        return "\n".join(lines).rstrip()

    def _format_board(self, grid: list[list]) -> str:
        from mlpuzzlesolver.categories.fill import format_grid

        return format_grid(grid)

    def annotate_moves(self, state: PuzzleState, moves: list[Move]) -> list[Move]:
        annotated: list[Move] = []
        current = state.copy()
        for move in moves:
            deduced = self.engine.deduce_moves(current)
            reason = move.reason
            for d in deduced:
                if d.row == move.row and d.col == move.col and d.value == move.value:
                    reason = d.reason
                    break
            annotated.append(
                Move(
                    move.action,
                    move.row,
                    move.col,
                    move.value,
                    reason=reason,
                    notation=move.notation,
                )
            )
            applied = self.engine.apply(current, move)
            if applied:
                current = applied
        return annotated
