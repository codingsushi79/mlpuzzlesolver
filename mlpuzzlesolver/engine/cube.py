"""Rubik's cube state and face-turn mechanics using side maps."""

from __future__ import annotations

from typing import Any

FACE_LABELS = ("U", "R", "F", "D", "L", "B")
DEFAULT_FACE_COLORS = {
    "U": "W",
    "R": "R",
    "F": "G",
    "D": "Y",
    "L": "O",
    "B": "B",
}

# Basic quarter-turn notations (clockwise / counter-clockwise).
BASIC_CUBE_NOTATIONS = [
    "U", "U'",
    "D", "D'",
    "L", "L'",
    "R", "R'",
    "F", "F'",
    "B", "B'",
]


def solved_cube(size: int, face_colors: dict[str, str] | None = None) -> dict[str, list[list[str]]]:
    colors = face_colors or DEFAULT_FACE_COLORS
    faces: dict[str, list[list[str]]] = {}
    for label in FACE_LABELS:
        sticker = colors.get(label, label)
        faces[label] = [[sticker for _ in range(size)] for _ in range(size)]
    return faces


def copy_faces(faces: dict[str, list[list[Any]]]) -> dict[str, list[list[Any]]]:
    return {label: [row[:] for row in grid] for label, grid in faces.items()}


def parse_notation(notation: str) -> tuple[str, int]:
    """Return face label and quarter-turn count (+1 cw, -1 ccw, +2 double)."""
    notation = notation.strip().upper().replace("I", "'").replace("−", "'")
    if not notation:
        raise ValueError("Empty cube notation")
    face = notation[0]
    if face not in FACE_LABELS:
        raise ValueError(f"Unknown face in notation: {notation}")
    suffix = notation[1:]
    if suffix in ("", "1"):
        return face, 1
    if suffix in ("'", "3"):
        return face, -1
    if suffix == "2":
        return face, 2
    raise ValueError(f"Invalid cube notation: {notation}")


def format_notation(face: str, quarter_turns: int) -> str:
    if quarter_turns % 4 == 0:
        raise ValueError("No-op turn")
    qt = quarter_turns % 4
    if qt == 1:
        return face
    if qt == 3:
        return f"{face}'"
    return f"{face}2"


def apply_turn(faces: dict[str, list[list[Any]]], notation: str) -> dict[str, list[list[Any]]]:
    """Apply a single cube move and return new face maps."""
    face, quarter_turns = parse_notation(notation)
    result = copy_faces(faces)
    if quarter_turns == 2:
        _turn_face(result, face, clockwise=True)
        _turn_face(result, face, clockwise=True)
    elif quarter_turns == 1:
        _turn_face(result, face, clockwise=True)
    elif quarter_turns == -1:
        _turn_face(result, face, clockwise=False)
    return result


def is_cube_solved(faces: dict[str, list[list[Any]]], labels: tuple[str, ...] = FACE_LABELS) -> bool:
    for label in labels:
        grid = faces[label]
        if not grid:
            return False
        target = grid[0][0]
        for row in grid:
            for cell in row:
                if cell != target:
                    return False
    return True


def _rotate_matrix(matrix: list[list[Any]], clockwise: bool = True) -> list[list[Any]]:
    n = len(matrix)
    if clockwise:
        return [[matrix[n - 1 - c][r] for c in range(n)] for r in range(n)]
    return [[matrix[c][n - 1 - r] for c in range(n)] for r in range(n)]


def _turn_face(faces: dict[str, list[list[Any]]], face: str, clockwise: bool) -> None:
    size = len(faces[face])
    faces[face] = _rotate_matrix(faces[face], clockwise)
    if face == "U":
        _cycle_rows(faces, ["F", "L", "B", "R"], 0, clockwise)
    elif face == "D":
        _cycle_rows(faces, ["F", "R", "B", "L"], size - 1, clockwise)
    elif face == "F":
        _turn_F(faces, size, clockwise)
    elif face == "B":
        _turn_B(faces, size, clockwise)
    elif face == "R":
        _turn_R(faces, size, clockwise)
    elif face == "L":
        _turn_L(faces, size, clockwise)


def _cycle_rows(
    faces: dict[str, list[list[Any]]],
    order: list[str],
    row_idx: int,
    clockwise: bool,
) -> None:
    seq = order if clockwise else list(reversed(order))
    tmp = faces[seq[0]][row_idx][:]
    for i in range(len(seq) - 1):
        faces[seq[i]][row_idx] = faces[seq[i + 1]][row_idx][:]
    faces[seq[-1]][row_idx] = tmp


def _turn_F(faces: dict[str, list[list[Any]]], size: int, clockwise: bool) -> None:
    if clockwise:
        tmp = [faces["U"][size - 1][c] for c in range(size)]
        for c in range(size):
            faces["U"][size - 1][c] = faces["L"][size - 1 - c][size - 1]
            faces["L"][size - 1 - c][size - 1] = faces["D"][0][c]
            faces["D"][0][c] = faces["R"][c][0]
            faces["R"][c][0] = tmp[c]
    else:
        tmp = [faces["U"][size - 1][c] for c in range(size)]
        for c in range(size):
            faces["U"][size - 1][c] = faces["R"][c][0]
            faces["R"][c][0] = faces["D"][0][c]
            faces["D"][0][c] = faces["L"][size - 1 - c][size - 1]
            faces["L"][size - 1 - c][size - 1] = tmp[c]


def _turn_B(faces: dict[str, list[list[Any]]], size: int, clockwise: bool) -> None:
    if clockwise:
        tmp = [faces["U"][0][c] for c in range(size)]
        for c in range(size):
            faces["U"][0][c] = faces["R"][size - 1 - c][size - 1]
            faces["R"][size - 1 - c][size - 1] = faces["D"][size - 1][size - 1 - c]
            faces["D"][size - 1][size - 1 - c] = faces["L"][c][0]
            faces["L"][c][0] = tmp[c]
    else:
        tmp = [faces["U"][0][c] for c in range(size)]
        for c in range(size):
            faces["U"][0][c] = faces["L"][c][0]
            faces["L"][c][0] = faces["D"][size - 1][size - 1 - c]
            faces["D"][size - 1][size - 1 - c] = faces["R"][size - 1 - c][size - 1]
            faces["R"][size - 1 - c][size - 1] = tmp[c]


def _turn_R(faces: dict[str, list[list[Any]]], size: int, clockwise: bool) -> None:
    if clockwise:
        tmp = [faces["U"][r][size - 1] for r in range(size)]
        for r in range(size):
            faces["U"][r][size - 1] = faces["F"][r][size - 1]
            faces["F"][r][size - 1] = faces["D"][r][size - 1]
            faces["D"][r][size - 1] = faces["B"][size - 1 - r][0]
            faces["B"][size - 1 - r][0] = tmp[r]
    else:
        tmp = [faces["U"][r][size - 1] for r in range(size)]
        for r in range(size):
            faces["U"][r][size - 1] = faces["B"][size - 1 - r][0]
            faces["B"][size - 1 - r][0] = faces["D"][r][size - 1]
            faces["D"][r][size - 1] = faces["F"][r][size - 1]
            faces["F"][r][size - 1] = tmp[r]


def _turn_L(faces: dict[str, list[list[Any]]], size: int, clockwise: bool) -> None:
    if clockwise:
        tmp = [faces["U"][r][0] for r in range(size)]
        for r in range(size):
            faces["U"][r][0] = faces["B"][size - 1 - r][size - 1]
            faces["B"][size - 1 - r][size - 1] = faces["D"][r][0]
            faces["D"][r][0] = faces["F"][r][0]
            faces["F"][r][0] = tmp[r]
    else:
        tmp = [faces["U"][r][0] for r in range(size)]
        for r in range(size):
            faces["U"][r][0] = faces["F"][r][0]
            faces["F"][r][0] = faces["D"][r][0]
            faces["D"][r][0] = faces["B"][size - 1 - r][size - 1]
            faces["B"][size - 1 - r][size - 1] = tmp[r]


def format_side_maps(faces: dict[str, list[list[Any]]], labels: tuple[str, ...] = FACE_LABELS) -> str:
    """Render cube side maps in a standard unfolded cross net."""
    if "U" not in faces:
        return "\n".join(f"{label}:\n{_format_face(faces[label])}" for label in labels if label in faces)

    size = len(faces["U"])
    return _format_cross_net(faces, size)


def net_face(label: str, grid: list[list[Any]]) -> list[list[Any]]:
    """Orient a stored face for display in a standard L-F-R-B / U-F / D-F net."""
    if label == "B":
        # Back face is viewed from behind; mirror for the net to the right of R.
        return [row[::-1] for row in grid]
    if label == "D":
        # Bottom face is viewed from underneath the cube.
        return [row[::-1] for row in grid[::-1]]
    return grid


def _face_row(grid: list[list[Any]], row: int) -> str:
    return " ".join(str(c) for c in grid[row])


def _face_width(size: int) -> int:
    return size * 2 - 1


def _format_cross_net(faces: dict[str, list[list[Any]]], size: int) -> str:
    gap = " "
    fw = _face_width(size)
    # Center U and D above/below the Front face column.
    u_offset = fw + len(gap)
    pad = " " * u_offset

    lines: list[str] = []

    lines.append(f"{pad}{'U':^{fw}}")
    u = net_face("U", faces["U"])
    for r in range(size):
        lines.append(f"{pad}{_face_row(u, r)}")

    mid_labels = gap.join(f"{name:^{fw}}" for name in ("L", "F", "R", "B"))
    lines.append(mid_labels)
    for r in range(size):
        row_parts = [_face_row(net_face(name, faces[name]), r) for name in ("L", "F", "R", "B")]
        lines.append(gap.join(row_parts))

    lines.append(f"{pad}{'D':^{fw}}")
    d = net_face("D", faces["D"])
    for r in range(size):
        lines.append(f"{pad}{_face_row(d, r)}")

    return "\n".join(lines)


def _format_face(grid: list[list[Any]]) -> str:
    return "\n".join("  " + " ".join(str(c) for c in row) for row in grid)
