# ML Puzzle Solver

Train a neural policy to solve custom puzzles defined in declarative rule files. Define puzzle logic once in a `.prule` file, provide starting positions in `.pzzl` files, train the solver, and get step-by-step walkthroughs.

## Quick start

```bash
pip install -e .
```

```bash
# Validate example files
python -m mlpuzzlesolver.cli validate examples/mini_sudoku.prule --pzzl examples/mini_sudoku_easy.pzzl

# Train on example puzzles
python -m mlpuzzlesolver.cli train examples/mini_sudoku.prule \
  examples/mini_sudoku_easy.pzzl examples/mini_sudoku_medium.pzzl \
  -o model.pt --episodes 300

# Solve with a human-readable walkthrough
python -m mlpuzzlesolver.cli solve examples/mini_sudoku.prule \
  examples/mini_sudoku_easy.pzzl -m model.pt --walkthrough
```

## Concepts

| File | Purpose |
|------|---------|
| `.prule` | Puzzle rules, constraints, solution autocheck, walkthrough templates |
| `.pzzl` | Starting board setup (+ optional reference solution for training) |
| `model.pt` | Trained neural policy checkpoint |

## Creating your own puzzle

1. Write a `.prule` file describing grid size, cell values, constraints, actions, solution checks, and walkthrough templates. See [docs/FORMAT.md](docs/FORMAT.md).
2. Write one or more `.pzzl` files with starting grids. Add a `solution:` section if you have known solve sequences — this speeds up training via imitation learning.
3. Train: `mlpuzzlesolver train mypuzzle.prule puzzle1.pzzl puzzle2.pzzl -o mypuzzle.pt`
4. Solve: `mlpuzzlesolver solve mypuzzle.prule puzzle1.pzzl -m mypuzzle.pt --walkthrough`

## Architecture

The solver is **category-driven**: each puzzle type plugs into a shared ML pipeline via a category handler (moves, encoding, validation, display).

```
.prule (@category) ──► CategoryHandler ──► RuleEngine / Encoder / Walkthrough
.pzzl               ──► PuzzleState
                              │
                              ▼
                       PuzzlePolicyNet (PyTorch)
```

Supported categories: `fill`, `toggle`, `slide`, `permutation`. Run `mlpuzzlesolver categories` for the list.

## Python API

```python
from mlpuzzlesolver import PuzzleSolver
from mlpuzzlesolver.ml.trainer import TrainingConfig

solver = PuzzleSolver("examples/mini_sudoku.prule")
solver.train(
    ["examples/mini_sudoku_easy.pzzl", "examples/mini_sudoku_medium.pzzl"],
    TrainingConfig(episodes=300),
)
solver.save_model("model.pt")

steps = solver.walkthrough("examples/mini_sudoku_easy.pzzl")
for step in steps:
    print(step.description)
```

## Examples included

- `examples/mini_sudoku.prule` — 4×4 Sudoku with full solution/walkthrough guides
- `examples/mini_sudoku_easy.pzzl` / `mini_sudoku_medium.pzzl` — training instances
- `examples/lights_out.prule` — toggle puzzle
- `examples/rubiks_cube.prule` — 3×3 Rubik's cube with **side-map** `.pzzl` format
- `examples/rubiks_single_u.pzzl` / `rubiks_ur_scramble.pzzl` — cube training instances

See [docs/FORMAT.md](docs/FORMAT.md) for the complete syntax reference.
