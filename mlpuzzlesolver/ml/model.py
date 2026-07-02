"""Policy network for puzzle solving."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PuzzlePolicyNet(nn.Module):
    def __init__(self, input_size: int, action_size: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden // 2, action_size)
        self.value_head = nn.Linear(hidden // 2, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.net(x)
        logits = self.policy_head(features)
        value = self.value_head(features)
        return logits, value.squeeze(-1)

    def act(
        self,
        state_tensor: torch.Tensor,
        action_mask: torch.Tensor,
        temperature: float = 1.0,
    ) -> tuple[int, torch.Tensor]:
        logits, value = self.forward(state_tensor)
        logits = logits.masked_fill(action_mask <= 0, -1e9)
        if temperature <= 0:
            action = logits.argmax(dim=-1)
        else:
            probs = F.softmax(logits / temperature, dim=-1)
            action = torch.multinomial(probs, 1).squeeze(-1)
        log_prob = F.log_softmax(logits, dim=-1)
        selected_log_prob = log_prob.gather(-1, action.unsqueeze(-1)).squeeze(-1)
        return int(action.item()), selected_log_prob
