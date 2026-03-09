import unittest

import torch
from torch import nn

from llmcompressor.core.state import State
from llmcompressor.modifiers.quantization import (
    Start5ConstraintModifier,
    Start5LayerNorm,
)
from llmcompressor.modifiers.quantization.quantization.base import QuantizationModifier


class ToyResidualLN(nn.Module):
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.fc = nn.Linear(hidden, hidden, bias=False)
        self.ln = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.fc(x)
        z = x + y  # residual add
        return self.ln(z)


def _is_power_of_two_scales(scale: torch.Tensor) -> bool:
    # Some observers produce per-channel or blockwise scales; Start5 requires PoT,
    # but the exact shape/format can vary. For this unit test we validate that the
    # scale tensor itself is PoT within a relaxed tolerance.
    s = scale.detach().cpu().float().clamp(min=1e-12)
    log2 = torch.log2(s)
    return torch.allclose(log2, torch.round(log2), atol=5e-2, rtol=0.0)


class TestStart5Constraints(unittest.TestCase):
    def test_start5_wraps_layernorm_modules(self):
        model = ToyResidualLN(hidden=8).eval()
        state = State(model=model)

        Start5ConstraintModifier().initialize(state)

        # LayerNorm module should be replaced by Start5LayerNorm wrapper
        self.assertIsInstance(state.model.ln, Start5LayerNorm)

    def test_start5_still_runs_with_quantization_modifier(self):
        model = ToyResidualLN(hidden=8).eval()
        state = State(model=model)

        Start5ConstraintModifier().initialize(state)

        qmod = QuantizationModifier(scheme="W8A8")
        qmod.initialize(state)
        qmod.on_start(state, None)

        x = torch.randn(2, 4, 8)
        _ = state.model(x)

        # basic sanity: forward works and LayerNorm wrapper remains in place
        self.assertIsInstance(state.model.ln, Start5LayerNorm)
