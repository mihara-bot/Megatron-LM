"""Scalar history-state injection between complete passes of a shared decoder."""

import torch
from torch import nn


class ScalarHistory(nn.Module):
    """One coefficient per relative lag, shared across all passes and token positions."""

    def __init__(self, window: int):
        super().__init__()
        self.beta = nn.Parameter(torch.zeros(window))

    def forward(self, state: torch.Tensor, history: list) -> torch.Tensor:
        """Mix h_l with h_{l-1}, ..., h_1, then enqueue the *unmixed* h_l.

        Called only for l >= 1, so h_0 never enters the caller's per-forward buffer.
        Keep every autograd edge, including those through the history differences.
        """
        result = state
        if history:
            weights = self.beta.to(dtype=state.dtype)
            update = torch.zeros_like(state)
            for j, past in enumerate(reversed(history)):
                update = update + weights[j] * (past - state)
            result = state + update
        history.append(state)
        if len(history) > self.beta.numel():
            history.pop(0)
        return result
