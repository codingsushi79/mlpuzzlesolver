"""High-level puzzle solver API."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch

from mlpuzzlesolver.engine.puzzle import PuzzleDefinition, PuzzleState
from mlpuzzlesolver.engine.rule_engine import Move, RuleEngine
from mlpuzzlesolver.engine.validator import evaluate_solution
from mlpuzzlesolver.ml.encoder import StateEncoder
from mlpuzzlesolver.ml.model import PuzzlePolicyNet
from mlpuzzlesolver.ml.trainer import PuzzleTrainer, TrainingConfig, TrainingStats
from mlpuzzlesolver.parser.prule_parser import load_prule
from mlpuzzlesolver.parser.pzzl_parser import PuzzleInstance, instance_to_state, load_pzzl
from mlpuzzlesolver.walkthrough import WalkthroughGenerator, WalkthroughStep


@dataclass
class SolveResult:
    solved: bool
    moves: list[Move] = field(default_factory=list)
    final_state: PuzzleState | None = None
    failures: list[str] = field(default_factory=list)


class PuzzleSolver:
    def __init__(self, prule_path: str | Path):
        self.definition = load_prule(prule_path)
        self.engine = RuleEngine(self.definition)
        self.encoder = StateEncoder(self.definition)
        self.walkthrough_gen = WalkthroughGenerator(self.definition)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = PuzzlePolicyNet(
            self.encoder.input_size,
            self.definition.action_space_size,
        ).to(self.device)
        self._trained = False

    def train(
        self,
        pzzl_paths: list[str | Path],
        config: TrainingConfig | None = None,
        progress_callback=None,
    ) -> TrainingStats:
        instances = [load_pzzl(p) for p in pzzl_paths]
        trainer = PuzzleTrainer(self.definition, instances, config)
        trainer.model = self.model
        trainer.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=(config or TrainingConfig()).learning_rate,
        )
        stats = trainer.train(progress_callback)
        self._trained = True
        return stats

    def save_model(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.model.state_dict(),
                "definition_name": self.definition.name,
                "encoder_values": self.encoder.values,
            },
            path,
        )

    def load_model(self, path: str | Path) -> None:
        data = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(data["model"])
        self._trained = True

    def solve(self, pzzl_path: str | Path, max_steps: int = 100) -> SolveResult:
        instance = load_pzzl(pzzl_path)
        state = instance_to_state(instance, self.definition.rows, self.definition.cols, self.definition)
        return self.solve_state(state, max_steps=max_steps)

    def solve_state(self, state: PuzzleState, max_steps: int = 100) -> SolveResult:
        current = state.copy()
        moves: list[Move] = []

        ok, failures = evaluate_solution(self.definition, current)
        if ok:
            return SolveResult(solved=True, moves=[], final_state=current)

        for _ in range(max_steps):
            legal = self.engine.legal_moves(current)
            if not legal:
                break

            if self._trained:
                move = self._policy_move(current, legal)
            else:
                move = self._heuristic_move(current, legal)

            if move is None:
                break

            new_state = self.engine.apply(current, move)
            if new_state is None:
                continue
            moves.append(move)
            current = new_state

            ok, failures = evaluate_solution(self.definition, current)
            if ok:
                return SolveResult(solved=True, moves=moves, final_state=current)

        search_moves = self._search_solve(state.copy())
        if search_moves is not None:
            return SolveResult(solved=True, moves=search_moves, final_state=self._apply_moves(state, search_moves))

        ok, failures = evaluate_solution(self.definition, current)
        return SolveResult(solved=ok, moves=moves, final_state=current, failures=failures)

    def _apply_moves(self, state: PuzzleState, moves: list[Move]) -> PuzzleState:
        current = state.copy()
        for move in moves:
            applied = self.engine.apply(current, move)
            if applied:
                current = applied
        return current

    def _search_solve(self, state: PuzzleState, max_depth: int = 100) -> list[Move] | None:
        """Backtracking fallback when greedy / policy search fails."""
        ok, _ = evaluate_solution(self.definition, state)
        if ok:
            return []
        if max_depth <= 0:
            return None

        deduced = self.engine.deduce_moves(state)
        candidates = deduced if deduced else self.engine.legal_moves(state)
        for move in candidates:
            next_state = self.engine.apply(state, move)
            if next_state is None:
                continue
            tail = self._search_solve(next_state, max_depth - 1)
            if tail is not None:
                return [move, *tail]
        return None

    def walkthrough(self, pzzl_path: str | Path, max_steps: int = 100) -> list[WalkthroughStep]:
        result = self.solve(pzzl_path, max_steps=max_steps)
        instance = load_pzzl(pzzl_path)
        initial = instance_to_state(instance, self.definition.rows, self.definition.cols, self.definition)
        annotated = self.walkthrough_gen.annotate_moves(initial, result.moves)
        return self.walkthrough_gen.from_moves(initial, annotated)

    def _policy_move(self, state: PuzzleState, legal: list[Move]) -> Move | None:
        deduced = self.engine.deduce_moves(state)
        if deduced:
            return deduced[0]

        obs = torch.tensor(self.encoder.encode(state), device=self.device).unsqueeze(0)
        mask = torch.tensor(self.encoder.action_mask(state, legal), device=self.device).unsqueeze(0)
        action_idx, _ = self.model.act(obs, mask, temperature=0.0)
        row, col, value = self.encoder.decode_action(action_idx)
        move = self.encoder.move_from_decoded(row, col, value)
        if self.engine.is_legal(state, move):
            return move
        return legal[0] if legal else None

    def _heuristic_move(self, state: PuzzleState, legal: list[Move]) -> Move | None:
        deduced = self.engine.deduce_moves(state)
        if deduced:
            return deduced[0]
        return self.engine.handler.heuristic_move(state, legal)

    def verify_solution(self, state: PuzzleState) -> tuple[bool, list[str]]:
        return evaluate_solution(self.definition, state)
