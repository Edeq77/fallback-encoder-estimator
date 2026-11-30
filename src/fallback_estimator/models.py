"""PyTorch neural estimator architectures (MLP, WindowMLP, RecurrentGRU)."""

from __future__ import annotations

import torch
from torch import nn


class SingleStepMLP(nn.Module):
    """Feed-forward MLP estimating RR wheel speed from a single telemetry step."""

    is_sequence_model: bool = False

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        if input_dim < 1:
            raise ValueError("input_dim must be >= 1")
        self.input_dim = input_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class WindowMLP(nn.Module):
    """Feed-forward MLP operating on a flattened sliding window of K steps."""

    is_sequence_model: bool = True

    def __init__(self, input_dim: int, window_size: int = 16) -> None:
        super().__init__()
        if input_dim < 1 or window_size < 1:
            raise ValueError("input_dim and window_size must be >= 1")
        self.input_dim = input_dim
        self.window_size = window_size
        self.net = nn.Sequential(
            nn.Linear(window_size * input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(x.shape[0], -1)
        return self.net(flat)


class RecurrentGRU(nn.Module):
    """Lightweight GRU sequence estimator capturing drive inertia and axle delay."""

    is_sequence_model: bool = True

    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 32,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        if input_dim < 1 or hidden_size < 1 or num_layers < 1:
            raise ValueError("input_dim, hidden_size, and num_layers must be >= 1")
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


def build_model(model_name: str, input_dim: int, window_size: int = 16) -> nn.Module:
    """Instantiate a supported neural estimator by name."""
    if model_name == "SingleStepMLP":
        return SingleStepMLP(input_dim=input_dim)
    if model_name == "WindowMLP":
        return WindowMLP(input_dim=input_dim, window_size=window_size)
    if model_name == "RecurrentGRU":
        return RecurrentGRU(input_dim=input_dim)
    raise ValueError(f"Unknown model_name: {model_name!r}")


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters of a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
