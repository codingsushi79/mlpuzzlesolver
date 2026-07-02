"""Category registry and auto-detection."""

from __future__ import annotations

from mlpuzzlesolver.categories.base import CategoryHandler
from mlpuzzlesolver.categories.fill import FillCategory
from mlpuzzlesolver.categories.permutation import PermutationCategory
from mlpuzzlesolver.categories.slide import SlideCategory
from mlpuzzlesolver.categories.toggle import ToggleCategory
from mlpuzzlesolver.engine.puzzle import PuzzleDefinition

CATEGORIES: dict[str, type[CategoryHandler]] = {
    "fill": FillCategory,
    "toggle": ToggleCategory,
    "slide": SlideCategory,
    "permutation": PermutationCategory,
}

# Aliases map to canonical category names
ALIASES = {
    "grid": "fill",
    "set": "fill",
    "sudoku": "fill",
    "cube": "permutation",
    "rubik": "permutation",
    "rubiks": "permutation",
    "turn": "permutation",
    "flip": "toggle",
    "lights_out": "toggle",
    "lightsout": "toggle",
    "sliding": "slide",
    "15puzzle": "slide",
}


def infer_category(definition: PuzzleDefinition) -> str:
    if definition.category:
        cat = definition.category.lower()
        return ALIASES.get(cat, cat)
    if definition.state_kind == "cube":
        return "permutation"
    if definition.actions:
        action = definition.actions[0].name.lower()
        if action in ("toggle", "flip"):
            return "toggle"
        if action in ("slide", "move"):
            return "slide"
        if action in ("turn", "rotate"):
            return "permutation"
    return "fill"


def get_category_handler(definition: PuzzleDefinition) -> CategoryHandler:
    name = infer_category(definition)
    cls = CATEGORIES.get(name)
    if cls is None:
        raise ValueError(
            f"Unknown puzzle category '{name}'. "
            f"Supported: {', '.join(CATEGORIES)}"
        )
    return cls(definition)


def list_categories() -> list[str]:
    return list(CATEGORIES)
