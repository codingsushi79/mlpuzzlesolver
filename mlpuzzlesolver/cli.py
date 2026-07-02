#!/usr/bin/env python3
"""Command-line interface for mlpuzzlesolver."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mlpuzzlesolver.categories.registry import list_categories
from mlpuzzlesolver.ml.trainer import TrainingConfig
from mlpuzzlesolver.parser.prule_parser import load_prule
from mlpuzzlesolver.parser.pzzl_parser import load_pzzl, instance_to_state
from mlpuzzlesolver.solver import PuzzleSolver
from mlpuzzlesolver.walkthrough import WalkthroughGenerator


def cmd_validate(args: argparse.Namespace) -> int:
    definition = load_prule(args.prule)
    print(f"Loaded puzzle rules: {definition.name} v{definition.version}")
    if definition.is_cube:
        print(f"  Cube: {definition.cube_size}x{definition.cube_size} side maps ({', '.join(definition.face_labels)})")
    else:
        print(f"  Grid: {definition.rows}x{definition.cols}")
    print(f"  Category: {definition.resolved_category}")
    print(f"  Constraints: {len(definition.constraints)}")
    print(f"  Actions: {[a.name for a in definition.actions]}")
    print(f"  Solution checks: {definition.solution.checks}")

    if args.pzzl:
        instance = load_pzzl(args.pzzl)
        state = instance_to_state(instance, definition.rows, definition.cols, definition)
        solver = PuzzleSolver(args.prule)
        ok, failures = solver.verify_solution(state)
        if ok:
            print(f"\n{args.pzzl}: SOLVED (valid complete state)")
        else:
            print(f"\n{args.pzzl}: incomplete or invalid")
            for f in failures:
                print(f"  - {f}")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    solver = PuzzleSolver(args.prule)
    pzzl_files = args.pzzl if isinstance(args.pzzl, list) else [args.pzzl]
    config = TrainingConfig(
        episodes=args.episodes,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        checkpoint_dir=args.checkpoint_dir,
    )

    def progress(ep, stats):
        rate = stats.solve_rates[-1] * 100 if stats.solve_rates else 0
        loss = stats.losses[-1] if stats.losses else 0
        print(f"Episode {ep}: solve rate {rate:.1f}%, loss {loss:.4f}")

    print(f"Training {definition_name(args.prule)} on {len(pzzl_files)} puzzle(s)...")
    stats = solver.train(pzzl_files, config, progress_callback=progress)
    solver.save_model(args.output)
    print(f"\nTraining complete: {stats.solves}/{stats.episodes} total solves")
    print(f"Model saved to {args.output}")
    return 0


def cmd_solve(args: argparse.Namespace) -> int:
    solver = PuzzleSolver(args.prule)
    if args.model:
        solver.load_model(args.model)

    if args.walkthrough:
        steps = solver.walkthrough(args.pzzl, max_steps=args.max_steps)
        wt = WalkthroughGenerator(solver.definition)
        print(wt.format_steps(steps))
        if not steps:
            print("No solution found.")
            return 1
        return 0

    result = solver.solve(args.pzzl, max_steps=args.max_steps)
    if result.final_state:
        print(format_grid(result.final_state.grid))
    if result.solved:
        print(f"\nSolved in {len(result.moves)} moves.")
        return 0
    print("\nCould not solve puzzle.")
    for f in result.failures:
        print(f"  - {f}")
    return 1


def cmd_check(args: argparse.Namespace) -> int:
    solver = PuzzleSolver(args.prule)
    instance = load_pzzl(args.pzzl)
    state = instance_to_state(instance, solver.definition.rows, solver.definition.cols)
    ok, failures = solver.verify_solution(state)
    if ok:
        print("Valid solution.")
        return 0
    print("Invalid:")
    for f in failures:
        print(f"  - {f}")
    return 1


def format_grid(grid: list[list]) -> str:
    lines = []
    for row in grid:
        cells = ["." if c is None else str(c) for c in row]
        lines.append(" ".join(cells))
    return "\n".join(lines)


def definition_name(prule_path: str) -> str:
    return load_prule(prule_path).name


def cmd_categories(_args: argparse.Namespace) -> int:
    print("Supported puzzle categories:")
    for name in list_categories():
        print(f"  - {name}")
    print("\nDeclare in .prule with @category <name>, or auto-detect from @state / @action.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mlpuzzlesolver",
        description="ML puzzle solver using .prule and .pzzl files",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Validate .prule and optionally .pzzl syntax")
    p_val.add_argument("prule", help="Path to .prule file")
    p_val.add_argument("--pzzl", help="Optional .pzzl file to inspect")
    p_val.set_defaults(func=cmd_validate)

    p_train = sub.add_parser("train", help="Train solver on .pzzl instances")
    p_train.add_argument("prule", help="Path to .prule file")
    p_train.add_argument("pzzl", nargs="+", help="One or more .pzzl training files")
    p_train.add_argument("-o", "--output", default="model.pt", help="Output model path")
    p_train.add_argument("--episodes", type=int, default=500)
    p_train.add_argument("--max-steps", type=int, default=100)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--checkpoint-dir", default=".checkpoints")
    p_train.set_defaults(func=cmd_train)

    p_solve = sub.add_parser("solve", help="Solve a .pzzl puzzle")
    p_solve.add_argument("prule", help="Path to .prule file")
    p_solve.add_argument("pzzl", help="Path to .pzzl file")
    p_solve.add_argument("-m", "--model", help="Trained model path")
    p_solve.add_argument("-w", "--walkthrough", action="store_true", help="Print walkthrough")
    p_solve.add_argument("--max-steps", type=int, default=100)
    p_solve.set_defaults(func=cmd_solve)

    p_check = sub.add_parser("check", help="Check if a .pzzl state is a valid solution")
    p_check.add_argument("prule", help="Path to .prule file")
    p_check.add_argument("pzzl", help="Path to .pzzl file")
    p_check.set_defaults(func=cmd_check)

    p_cat = sub.add_parser("categories", help="List supported puzzle categories")
    p_cat.set_defaults(func=cmd_categories)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
