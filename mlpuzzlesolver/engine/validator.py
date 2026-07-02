"""Evaluate puzzle constraints and solution checks."""

from __future__ import annotations

from typing import Any

from mlpuzzlesolver.engine.puzzle import ConstraintDef, PuzzleDefinition, PuzzleState


def normalize_constraint_kind(constraint: ConstraintDef) -> str:
    kind = constraint.kind
    params = constraint.params
    if kind in ("row_unique", "col_unique", "box_unique", "all_filled", "exactly_one_empty",
                "no_duplicates_in_units", "adjacent_sum", "all_off", "cube_solved", "faces_uniform"):
        return kind
    if kind == "row" and "unique" in params:
        return "row_unique"
    if kind == "col" and "unique" in params:
        return "col_unique"
    if kind == "box" and "unique" in params:
        return "box_unique"
    if constraint.name in ("row_unique", "col_unique", "box_unique", "cube_solved", "faces_uniform", "all_off"):
        return constraint.name
    return kind

def check_constraint(constraint: ConstraintDef, state: PuzzleState, definition: PuzzleDefinition) -> bool:
    kind = normalize_constraint_kind(constraint)
    params = constraint.params

    if kind in ("cube_solved", "faces_uniform"):
        if not state.faces:
            return False
        from mlpuzzlesolver.engine.cube import is_cube_solved

        return is_cube_solved(state.faces, definition.face_labels)
    if kind == "row_unique":
        return _all_units_unique(state, axis="row")
    if kind == "col_unique":
        return _all_units_unique(state, axis="col")
    if kind == "box_unique":
        box_rows = int(params[0]) if params else 3
        box_cols = int(params[1]) if len(params) > 1 else box_rows
        return _all_boxes_unique(state, box_rows, box_cols)
    if kind == "all_filled":
        return state.filled_count() == state.rows * state.cols
    if kind == "no_duplicates_in_units":
        return _all_units_unique(state, "row") and _all_units_unique(state, "col")
    if kind == "adjacent_sum":
        target = int(params[0]) if params else 0
        return _adjacent_sum_valid(state, target)
    if kind == "exactly_one_empty":
        return state.filled_count() == state.rows * state.cols - 1
    if kind == "all_off":
        target = 0
        for p in params:
            if p.isdigit():
                target = int(p)
        return _all_cells_equal(state, target)
    return True


def _all_cells_equal(state: PuzzleState, target: Any) -> bool:
    if state.faces:
        return False
    for row in state.grid:
        for cell in row:
            if cell != target:
                return False
    return True


def evaluate_solution(definition: PuzzleDefinition, state: PuzzleState) -> tuple[bool, list[str]]:
    failures: list[str] = []
    for check in definition.solution.checks:
        ok, msg = _evaluate_check(check, definition, state)
        if not ok:
            failures.append(msg or check)

    for constraint in definition.constraints:
        if not check_constraint(constraint, state, definition):
            failures.append(f"Constraint failed: {constraint.name}")

    if not definition.solution.checks and not failures:
        if definition.is_cube and state.faces:
            from mlpuzzlesolver.engine.cube import is_cube_solved

            if not is_cube_solved(state.faces, definition.face_labels):
                failures.append("Cube is not solved")
        elif state.filled_count() == state.rows * state.cols:
            for c in definition.constraints:
                if not check_constraint(c, state, definition):
                    failures.append(f"Constraint failed: {c.name}")

    return len(failures) == 0, failures


def _evaluate_check(check: str, definition: PuzzleDefinition, state: PuzzleState) -> tuple[bool, str]:
    check = check.strip()
    lowered = check.lower()

    if lowered in ("all_off", "all_zero", "lights_out"):
        ok = _all_cells_equal(state, 0)
        return ok, "" if ok else "Not all cells are off"

    if lowered in ("cube_solved", "faces_uniform", "solved"):
        if not state.faces:
            return False, "Not a cube state"
        from mlpuzzlesolver.engine.cube import is_cube_solved

        ok = is_cube_solved(state.faces, definition.face_labels)
        return ok, "" if ok else "Cube is not solved"

    if lowered in ("all_filled", "board_full", "grid_full"):
        ok = state.filled_count() == state.rows * state.cols
        return ok, "" if ok else "Board is not fully filled"

    if lowered.startswith("all_constraints") or lowered == "constraints":
        for c in definition.constraints:
            if not check_constraint(c, state, definition):
                return False, f"Constraint failed: {c.name}"
        return True, ""

    if lowered.startswith("row_unique"):
        ok = _all_units_unique(state, "row")
        return ok, "" if ok else "Row uniqueness violated"

    if lowered.startswith("col_unique"):
        ok = _all_units_unique(state, "col")
        return ok, "" if ok else "Column uniqueness violated"

    if lowered.startswith("box_unique"):
        parts = check.split()
        br = int(parts[1]) if len(parts) > 1 else 3
        bc = int(parts[2]) if len(parts) > 2 else br
        ok = _all_boxes_unique(state, br, bc)
        return ok, "" if ok else "Box uniqueness violated"

    if lowered.startswith("value_at"):
        # value_at row col expected
        parts = check.split()
        if len(parts) >= 4:
            r, c, expected = int(parts[1]), int(parts[2]), _parse_value(parts[3])
            actual = state.get(r, c)
            ok = actual == expected
            return ok, "" if ok else f"Cell ({r},{c}) is {actual}, expected {expected}"

    for constraint in definition.constraints:
        if constraint.name == check or constraint.kind == check:
            ok = check_constraint(constraint, state, definition)
            return ok, "" if ok else f"Constraint failed: {constraint.name}"

    return True, ""


def _parse_value(token: str) -> Any:
    if token.isdigit():
        return int(token)
    if token in (".", "empty", "null"):
        return None
    return token


def _all_units_unique(state: PuzzleState, axis: str) -> bool:
    if axis == "row":
        units = state.grid
    else:
        units = [[state.get(r, c) for r in range(state.rows)] for c in range(state.cols)]

    for unit in units:
        values = [v for v in unit if v is not None]
        if len(values) != len(set(values)):
            return False
    return True


def _all_boxes_unique(state: PuzzleState, box_rows: int, box_cols: int) -> bool:
    for br in range(0, state.rows, box_rows):
        for bc in range(0, state.cols, box_cols):
            values: list[Any] = []
            for r in range(br, min(br + box_rows, state.rows)):
                for c in range(bc, min(bc + box_cols, state.cols)):
                    v = state.get(r, c)
                    if v is not None:
                        values.append(v)
            if len(values) != len(set(values)):
                return False
    return True


def _adjacent_sum_valid(state: PuzzleState, target: int) -> bool:
    for r in range(state.rows):
        for c in range(state.cols):
            v = state.get(r, c)
            if v is None:
                continue
            for dr, dc in ((0, 1), (1, 0)):
                nr, nc = r + dr, c + dc
                if nr < state.rows and nc < state.cols:
                    nv = state.get(nr, nc)
                    if nv is not None and v + nv != target:
                        return False
    return True
