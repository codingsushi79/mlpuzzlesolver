"""Reinforcement learning trainer for puzzle policies."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from mlpuzzlesolver.engine.puzzle import PuzzleDefinition, PuzzleState
from mlpuzzlesolver.engine.move import Move, move_from_raw
from mlpuzzlesolver.engine.rule_engine import RuleEngine
from mlpuzzlesolver.engine.validator import evaluate_solution
from mlpuzzlesolver.ml.encoder import StateEncoder
from mlpuzzlesolver.ml.model import PuzzlePolicyNet
from mlpuzzlesolver.parser.pzzl_parser import PuzzleInstance, instance_to_state


@dataclass
class TrainingConfig:
    episodes: int = 500
    max_steps: int = 100
    learning_rate: float = 1e-3
    gamma: float = 0.99
    entropy_coef: float = 0.01
    solve_reward: float = 10.0
    step_penalty: float = -0.05
    invalid_penalty: float = -1.0
    hidden_size: int = 256
    checkpoint_dir: str = ".checkpoints"
    seed: int = 42


@dataclass
class TrainingStats:
    episodes: int = 0
    solves: int = 0
    losses: list[float] = field(default_factory=list)
    solve_rates: list[float] = field(default_factory=list)


class PuzzleTrainer:
    def __init__(
        self,
        definition: PuzzleDefinition,
        instances: list[PuzzleInstance] | None = None,
        config: TrainingConfig | None = None,
    ):
        self.definition = definition
        self.instances = instances or []
        self.config = config or TrainingConfig()
        self.engine = RuleEngine(definition)
        self.encoder = StateEncoder(definition)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = PuzzlePolicyNet(
            self.encoder.input_size,
            definition.action_space_size,
            hidden=self.config.hidden_size,
        ).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        self.stats = TrainingStats()
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)

    def _initial_states(self) -> list[PuzzleState]:
        states: list[PuzzleState] = []
        for inst in self.instances:
            states.append(
                instance_to_state(inst, self.definition.rows, self.definition.cols, self.definition)
            )
        if not states:
            raise ValueError("At least one .pzzl training instance is required")
        return states

    def train(self, progress_callback: Callable[[int, TrainingStats], None] | None = None) -> TrainingStats:
        cfg = self.config
        start_states = self._initial_states()
        window_solves = 0

        for episode in range(cfg.episodes):
            state = random.choice(start_states).copy()
            log_probs: list[torch.Tensor] = []
            rewards: list[float] = []
            solved = False

            for _step in range(cfg.max_steps):
                legal = self.engine.legal_moves(state)
                if not legal:
                    rewards.append(cfg.invalid_penalty)
                    break

                obs = torch.tensor(self.encoder.encode(state), device=self.device).unsqueeze(0)
                mask = torch.tensor(
                    self.encoder.action_mask(state, legal),
                    device=self.device,
                ).unsqueeze(0)
                action_idx, log_prob = self.model.act(obs, mask, temperature=1.0)
                log_probs.append(log_prob)

                row, col, value = self.encoder.decode_action(action_idx)
                move = self.encoder.move_from_decoded(row, col, value)
                new_state = self.engine.apply(state, move)

                if new_state is None:
                    rewards.append(cfg.invalid_penalty)
                    break

                state = new_state
                ok, _ = evaluate_solution(self.definition, state)
                if ok:
                    rewards.append(cfg.solve_reward)
                    solved = True
                    break
                rewards.append(cfg.step_penalty)

            if solved:
                window_solves += 1
                self.stats.solves += 1

            if log_probs and rewards:
                loss = self._compute_loss(log_probs, rewards)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.stats.losses.append(float(loss.item()))

            # Imitation learning from provided solution moves
            for inst in self.instances:
                if inst.solution_moves:
                    self._train_supervised(inst)

            self.stats.episodes = episode + 1
            if (episode + 1) % 50 == 0:
                rate = window_solves / 50
                self.stats.solve_rates.append(rate)
                window_solves = 0
                if progress_callback:
                    progress_callback(episode + 1, self.stats)

        return self.stats

    def _compute_loss(self, log_probs: list[torch.Tensor], rewards: list[float]) -> torch.Tensor:
        returns: list[float] = []
        g = 0.0
        for r in reversed(rewards):
            g = r + self.config.gamma * g
            returns.insert(0, g)
        returns_t = torch.tensor(returns, device=self.device, dtype=torch.float32)
        if len(returns_t) > 1:
            returns_t = (returns_t - returns_t.mean()) / (returns_t.std() + 1e-8)
        policy_loss = sum(-lp * R for lp, R in zip(log_probs, returns_t))
        entropy = -sum(lp for lp in log_probs) / len(log_probs)
        return policy_loss - self.config.entropy_coef * entropy

    def _train_supervised(self, instance: PuzzleInstance) -> None:
        state = instance_to_state(instance, self.definition.rows, self.definition.cols, self.definition)
        for raw in instance.solution_moves:
            move = move_from_raw(raw, self.engine.primary_action)
            if move is None or not self.engine.is_legal(state, move):
                continue
            action_idx = self.encoder.encode_move(move)
            obs = torch.tensor(self.encoder.encode(state), device=self.device).unsqueeze(0)
            logits, _ = self.model(obs)
            target = torch.tensor([action_idx], device=self.device)
            loss = F.cross_entropy(logits, target)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            applied = self.engine.apply(state, move)
            if applied:
                state = applied

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.model.state_dict(),
                "definition_name": self.definition.name,
                "encoder_values": self.encoder.values,
                "rows": self.definition.rows,
                "cols": self.definition.cols,
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        data = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(data["model"])
