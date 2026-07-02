"""ML Puzzle Solver — train and solve puzzles defined in .prule / .pzzl files."""

__version__ = "0.1.0"

from mlpuzzlesolver.engine.puzzle import PuzzleDefinition, PuzzleState
from mlpuzzlesolver.parser.prule_parser import load_prule
from mlpuzzlesolver.parser.pzzl_parser import load_pzzl
from mlpuzzlesolver.solver import PuzzleSolver

__all__ = [
    "PuzzleDefinition",
    "PuzzleState",
    "PuzzleSolver",
    "load_prule",
    "load_pzzl",
]
