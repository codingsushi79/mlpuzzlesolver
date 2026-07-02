# File Format Reference

This document defines the syntax for `.prule` (puzzle rules) and `.pzzl` (puzzle instances) files.

## `.prule` — Puzzle Rules

A `.prule` file fully describes a puzzle type: board shape, cell values, constraints, valid moves, how to verify a solution, and how to narrate a walkthrough.

### Header directives

```
@puzzle <name>           # Puzzle identifier
@version <version>       # Schema version
@category <name>         # Puzzle category (see below)
@meta <key> <value>      # Optional metadata
```

### Puzzle categories

The solver uses a **category plugin system**. Any puzzle that fits a general category can be trained and solved with the same pipeline.

| Category | Examples | Primary action | State format |
|----------|----------|----------------|--------------|
| `fill` | Sudoku, crosswords, kenken | `set(row, col, value)` | `grid:` |
| `toggle` | Lights Out, flip grids | `toggle(row, col)` | `grid:` |
| `slide` | 15-puzzle, sliding blocks | `slide(row, col)` | `grid:` with blank |
| `permutation` | Rubik's cube | `turn(notation)` | `faces:` side maps |

Declare explicitly with `@category fill`, or let the solver **auto-detect** from `@state` and `@action`:

- `@state cube` → `permutation`
- `@action toggle` → `toggle`
- `@action slide` → `slide`
- default → `fill`

List categories: `mlpuzzlesolver categories`

Category-specific `@meta` options:

- **toggle**: `toggle_neighbors true|false`, `off_value 0`
- **slide**: `blank empty` (or a tile value)


### State definition

Grid puzzles:

```
@state grid <rows> <cols>
@cell empty | digit:1-9  # Cell types and allowed values
@cell letter:A-Z         # Multiple cell types supported
```

Rubik's cube (side maps):

```
@state cube 3              # 3x3 cube — six 3x3 face maps
@faces U R F D L B         # Face labels (default order)
@cell sticker:W,R,G,Y,O,B # Sticker colors on each face
```

Value ranges support numeric (`1-9`) and character (`A-Z`) forms.

### Constraints

```
@constraint <name> <kind> [params...]
```

Built-in constraint kinds:

| Kind | Params | Description |
|------|--------|-------------|
| `row_unique` | — | Each row has unique non-empty values |
| `col_unique` | — | Each column has unique non-empty values |
| `box_unique` | `rows cols` | Each box has unique non-empty values |
| `all_filled` | — | No empty cells remain |
| `exactly_one_empty` | — | Exactly one empty cell (fill-in puzzles) |
| `cube_solved` | — | Each cube face is a uniform sticker color |
| `faces_uniform` | — | Alias for `cube_solved` |
| `all_off` | — | All cells equal 0 (toggle puzzles) |

### Actions

```
@action set(row, col, value)
  @require cell empty
  @require value in 1..9
  @require valid_move
```

Actions define what the solver/ML agent can do. Requirements are checked before a move is applied.

Cube turn action:

```
@action turn(notation)
  @require notation in U D L R F B
```

Supported notations: `U`, `U'`, `R`, `R'`, etc. (quarter-turns).

### Solution guide

Used by the trainer to auto-check whether a state is solved:

```
@solution
  check: all_filled
  check: row_unique
  check: box_unique 3 3
```

Available checks: `all_filled`, `row_unique`, `col_unique`, `box_unique`, `cube_solved`, `all_constraints`, and named constraints.

### Walkthrough guide

Templates produce human-readable explanations. Use `{row}`, `{col}`, `{value}`, `{notation}`, `{face_name}`, `{step}`, `{reason}`, `{unit}` placeholders.

```
@walkthru set
  "Place {value} in row {row}, column {col}."
  @when naked_single: "Only valid option for this cell."
  @when hidden_single: "Only place for {value} in the {unit}."
```

Cube walkthrough:

```
@walkthru turn
  "Turn {notation} — rotate the {face_name} face."
  @when inverse: "This undoes the previous scramble turn."
```

---

## `.pzzl` — Puzzle Instance

A `.pzzl` file is a starting board (and optionally a reference solution for supervised training).

Grid example:

```
@puzzle <name>
@ref <rules.prule>       # Optional reference to rule file
@meta <key> <value>

grid:
1 . 3 .
. 2 . 4

solution:                # Optional — used for supervised training
  set(row=0, col=1, value=4)
  set(row=1, col=0, value=1)
```

Rubik's cube side maps:

```
@puzzle rubiks_single_u
@ref rubiks_cube.prule

faces:
  U:
    W W W
    W W W
    W W W
  R:
    G G G
    R R R
    R R R
  F:
    O O O
    G G G
    G G G
  D:
    Y Y Y
    Y Y Y
    Y Y Y
  L:
    B B B
    O O O
    O O O
  B:
    R R R
    B B B
    B B B

solution:
  U'
```

Each face label (`U`, `R`, `F`, `D`, `L`, `B`) is followed by a `size x size` sticker grid. This is the **side map** representation — six 2D maps folded into a 3D cube state.

Grid tokens:

- `.`, `_`, `-`, `empty` → blank cell
- Digits and letters → cell values
- `|` → optional visual column separator (ignored)

Solution move syntax:

```
set(row=0, col=1, value=4)
set 0 1 4                  # grid shorthand
U'                         # cube quarter-turn
turn(notation="R'")
```

---

## Workflow

```bash
# Validate rule and puzzle files
mlpuzzlesolver validate examples/mini_sudoku.prule --pzzl examples/mini_sudoku_easy.pzzl

# Train on puzzle instances (uses solution guide for reward, optional solution: blocks for supervision)
mlpuzzlesolver train examples/mini_sudoku.prule examples/mini_sudoku_easy.pzzl examples/mini_sudoku_medium.pzzl -o model.pt

# Solve with walkthrough
mlpuzzlesolver solve examples/mini_sudoku.prule examples/mini_sudoku_easy.pzzl -m model.pt --walkthrough

# Check if a board is a complete valid solution
mlpuzzlesolver check examples/mini_sudoku.prule solved_board.pzzl

# Rubik's cube with side maps
mlpuzzlesolver validate examples/rubiks_cube.prule --pzzl examples/rubiks_single_u.pzzl
mlpuzzlesolver train examples/rubiks_cube.prule examples/rubiks_single_u.pzzl examples/rubiks_ur_scramble.pzzl -o rubiks.pt
mlpuzzlesolver solve examples/rubiks_cube.prule examples/rubiks_single_u.pzzl -m rubiks.pt --walkthrough
```

---

## How ML training works

1. Load `.prule` to get rules and the **solution guide**.
2. Load `.pzzl` files for starting positions (and optional labeled `solution:` moves).
3. The policy network explores legal moves; the **solution guide** validates completed boards and provides reward signal.
4. Labeled `solution:` sections provide supervised imitation learning alongside reinforcement learning.
5. After training, `solve --walkthrough` applies the learned policy and formats steps using the **walkthrough guide** from `.prule`.
