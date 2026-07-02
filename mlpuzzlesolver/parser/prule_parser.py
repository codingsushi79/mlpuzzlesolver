"""Parse .prule puzzle rule files."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mlpuzzlesolver.engine.puzzle import (
    ActionDef,
    ConstraintDef,
    PuzzleDefinition,
    SolutionGuide,
    WalkthroughGuide,
)


@dataclass
class ParseError(Exception):
    message: str
    line: int | None = None

    def __str__(self) -> str:
        if self.line is not None:
            return f"Line {self.line}: {self.message}"
        return self.message


def _strip_comment(line: str) -> str:
    if "#" in line:
        return line[: line.index("#")].rstrip()
    return line.rstrip()


def _parse_range(spec: str) -> list[str | int]:
    """Parse '1-9' or 'A-Z' or comma-separated tokens."""
    spec = spec.strip()
    if "-" in spec and "," not in spec:
        left, right = spec.split("-", 1)
        left, right = left.strip(), right.strip()
        if left.isdigit() and right.isdigit():
            return list(range(int(left), int(right) + 1))
        if len(left) == 1 and len(right) == 1:
            return [chr(c) for c in range(ord(left), ord(right) + 1)]
    if "," in spec:
        return [p.strip() for p in spec.split(",")]
    return [spec]


def load_prule(path: str | Path) -> PuzzleDefinition:
    """Load a puzzle definition from a .prule file."""
    text = Path(path).read_text(encoding="utf-8")
    return parse_prule(text, source=str(path))


def parse_prule(text: str, source: str = "<prule>") -> PuzzleDefinition:
    lines = text.splitlines()
    name = "unnamed"
    version = "1"
    rows, cols = 0, 0
    state_kind = "grid"
    cube_size = 0
    category = ""
    face_labels: tuple[str, ...] = ("U", "R", "F", "D", "L", "B")
    cell_types: list[str] = []
    cell_values: dict[str, list[Any]] = {}
    constraints: list[ConstraintDef] = []
    actions: list[ActionDef] = []
    solution_steps: list[str] = []
    walkthrough_templates: dict[str, str] = {}
    walkthrough_reasons: dict[str, str] = {}
    metadata: dict[str, Any] = {}

    i = 0
    while i < len(lines):
        raw = lines[i]
        line_num = i + 1
        line = _strip_comment(raw).strip()
        i += 1
        if not line:
            continue

        if line.startswith("@puzzle "):
            name = line.split(None, 1)[1].strip()
            continue
        if line.startswith("@version "):
            version = line.split(None, 1)[1].strip()
            continue
        if line.startswith("@meta "):
            key, _, val = line[6:].partition(" ")
            metadata[key.strip()] = val.strip()
            continue

        if line.startswith("@category "):
            category = line[10:].strip().lower()
            continue

        if line.startswith("@state grid "):
            parts = line.split()
            if len(parts) < 4:
                raise ParseError("Expected '@state grid <rows> <cols>'", line_num)
            state_kind = "grid"
            rows, cols = int(parts[2]), int(parts[3])
            continue

        if line.startswith("@state cube "):
            parts = line.split()
            if len(parts) < 3:
                raise ParseError("Expected '@state cube <size>'", line_num)
            state_kind = "cube"
            cube_size = int(parts[2])
            rows = cols = cube_size
            continue

        if line.startswith("@faces "):
            labels = [p.strip() for p in line[7:].split() if p.strip()]
            if labels:
                face_labels = tuple(labels)
            continue

        if line.startswith("@cell "):
            spec = line[6:].strip()
            if spec.startswith("empty"):
                cell_types.append("empty")
                rest = spec[5:].strip()
                if rest.startswith("|"):
                    rest = rest[1:].strip()
                else:
                    rest = ""
            else:
                rest = spec
            if rest:
                if ":" in rest:
                    type_name, values = rest.split(":", 1)
                    cell_types.append(type_name.strip())
                    cell_values[type_name.strip()] = _parse_range(values.strip())
                else:
                    cell_types.append(rest)
            continue

        if line.startswith("@constraint "):
            body = line[12:].strip()
            parts = body.split()
            cname = parts[0]
            kind = parts[1] if len(parts) > 1 else "custom"
            params = parts[2:]
            constraints.append(ConstraintDef(name=cname, kind=kind, params=params))
            continue

        if line.startswith("@action "):
            sig = line[8:].strip()
            m = re.match(r"(\w+)\s*\(([^)]*)\)", sig)
            if not m:
                raise ParseError(f"Invalid action signature: {sig}", line_num)
            action_name = m.group(1)
            param_names = [p.strip() for p in m.group(2).split(",") if p.strip()]
            requirements: list[str] = []
            while i < len(lines):
                nxt = _strip_comment(lines[i]).strip()
                if not nxt:
                    i += 1
                    continue
                if nxt.startswith("@require "):
                    requirements.append(nxt[9:].strip())
                    i += 1
                    continue
                break
            actions.append(
                ActionDef(name=action_name, params=param_names, requirements=requirements)
            )
            continue

        if line.startswith("@solution"):
            while i < len(lines):
                nxt = _strip_comment(lines[i]).strip()
                if not nxt:
                    i += 1
                    continue
                if nxt.startswith("@"):
                    break
                if nxt.startswith("check:"):
                    solution_steps.append(nxt[6:].strip())
                elif nxt.startswith("- "):
                    solution_steps.append(nxt[2:].strip())
                else:
                    solution_steps.append(nxt)
                i += 1
            continue

        if line.startswith("@walkthru "):
            action_key = line[10:].strip()
            template_lines: list[str] = []
            while i < len(lines):
                nxt_raw = lines[i]
                nxt = _strip_comment(nxt_raw).strip()
                if not nxt:
                    i += 1
                    continue
                if nxt.startswith("@walkthru ") or nxt.startswith("@puzzle") or nxt.startswith("@solution"):
                    break
                if nxt.startswith("@when "):
                    reason_key, _, reason_text = nxt[6:].partition(":")
                    walkthrough_reasons[reason_key.strip()] = reason_text.strip().strip('"')
                    i += 1
                    continue
                if nxt.startswith('"') and nxt.endswith('"'):
                    template_lines.append(nxt[1:-1])
                else:
                    template_lines.append(nxt)
                i += 1
            walkthrough_templates[action_key] = " ".join(template_lines)
            continue

        raise ParseError(f"Unknown directive: {line}", line_num)

    if rows <= 0 or cols <= 0:
        raise ParseError("State dimensions must be defined with @state grid or @state cube")

    return PuzzleDefinition(
        name=name,
        version=version,
        source=source,
        rows=rows,
        cols=cols,
        cell_types=cell_types or ["empty"],
        cell_values=cell_values,
        constraints=constraints,
        actions=actions,
        solution=SolutionGuide(checks=solution_steps),
        walkthrough=WalkthroughGuide(
            templates=walkthrough_templates,
            reasons=walkthrough_reasons,
        ),
        metadata=metadata,
        state_kind=state_kind,
        category=category,
        face_labels=face_labels,
        cube_size=cube_size or rows,
    )
