"""Permutation puzzles: Rubik's cube and other side-map rearrangements."""

from __future__ import annotations

from typing import Any

import numpy as np

from mlpuzzlesolver.categories.base import CategoryHandler
from mlpuzzlesolver.engine.cube import BASIC_CUBE_NOTATIONS, apply_turn, format_side_maps, is_cube_solved, parse_notation
from mlpuzzlesolver.engine.puzzle import PuzzleState
from mlpuzzlesolver.engine.move import Move


class PermutationCategory(CategoryHandler):
    name = "permutation"

    def __init__(self, definition):
        super().__init__(definition)
        self.notations = list(BASIC_CUBE_NOTATIONS)

    @property
    def action_space_size(self) -> int:
        return len(self.notations)

    @property
    def input_size(self) -> int:
        face_count = len(self.definition.face_labels)
        face_cells = self.definition.cube_size * self.definition.cube_size
        return face_count * face_cells * self.num_channels

    def apply(self, state: PuzzleState, move: Move) -> PuzzleState | None:
        if not self.is_legal(state, move):
            return None
        notation = move.notation or str(move.value or "")
        new_faces = apply_turn(state.faces or {}, notation)
        return PuzzleState(grid=[], faces=new_faces)

    def is_legal(self, state: PuzzleState, move: Move) -> bool:
        notation = move.notation or str(move.value or "")
        try:
            parse_notation(notation)
        except ValueError:
            return False
        return notation in self.notations

    def legal_moves(self, state: PuzzleState) -> list[Move]:
        return [Move(action="turn", notation=n) for n in self.notations]

    def encode(self, state: PuzzleState) -> np.ndarray:
        size = self.definition.cube_size
        face_count = len(self.definition.face_labels)
        tensor = np.zeros((self.num_channels, face_count, size, size), dtype=np.float32)
        for fi, label in enumerate(self.definition.face_labels):
            face = (state.faces or {}).get(label, [])
            for r in range(size):
                for c in range(size):
                    idx = self.value_to_idx.get(face[r][c], 0)
                    if idx > 0:
                        tensor[idx, fi, r, c] = 1.0
        return tensor.flatten()

    def encode_move(self, move: Move) -> int:
        note = move.notation or str(move.value)
        return self.notations.index(note)

    def decode_action(self, action_idx: int) -> Move:
        return Move(action="turn", notation=self.notations[action_idx])

    def format_state(self, state: PuzzleState) -> str:
        if state.faces:
            return format_side_maps(state.faces, self.definition.face_labels)
        return ""

    def heuristic_move(self, state: PuzzleState, legal: list[Move]) -> Move | None:
        if not legal or not state.faces:
            return legal[0] if legal else None
        if is_cube_solved(state.faces, self.definition.face_labels):
            return legal[0]

        def score(faces: dict) -> int:
            total = 0
            for face in faces.values():
                counts: dict[Any, int] = {}
                for row in face:
                    for cell in row:
                        counts[cell] = counts.get(cell, 0) + 1
                total += max(counts.values()) if counts else 0
            return total

        best = legal[0]
        best_score = -1
        current = score(state.faces)
        for move in legal:
            trial = self.apply(state, move)
            if not trial or not trial.faces:
                continue
            new_score = score(trial.faces)
            if new_score > best_score:
                best = move
                best_score = new_score
        return best

    def explain_context(self, move: Move) -> dict[str, Any]:
        ctx = super().explain_context(move)
        names = {"U": "Up", "D": "Down", "L": "Left", "R": "Right", "F": "Front", "B": "Back"}
        notation = move.notation or ""
        ctx["face_name"] = names.get(notation[:1].upper(), notation[:1] if notation else "face")
        return ctx
