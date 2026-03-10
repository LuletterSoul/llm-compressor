import unittest

import torch
from torch import nn

from llmcompressor.core.state import State
from llmcompressor.modifiers.quantization import (
    Start5ConstraintModifier,
    Start5Qwen3VLTextDecoderLayer,
    Start5Qwen3VLVisionBlock,
)
from llmcompressor.modifiers.quantization.quantization.base import QuantizationModifier


class Qwen3VLTextRMSNorm(nn.Module):
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight


class Qwen3VLTextAttention(nn.Module):
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs):
        return self.proj(hidden_states), None


class Qwen3VLTextMLP(nn.Module):
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.fc1 = nn.Linear(hidden, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, hidden, bias=False)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # baseline path (no Start5 interception)
        return self.fc2(self.act(self.fc1(x)) * self.fc1(x))

    def forward_start5(self, x: torch.Tensor, mul, silu):
        # Start5-aware path: use Start5Mul + Start5SiLU wrappers (IO quantized)
        a = self.fc1(x)
        b = silu(a)
        c = mul(b, a)
        return self.fc2(c)


class Qwen3VLTextDecoderLayer(nn.Module):
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.self_attn = Qwen3VLTextAttention(hidden=hidden)
        self.mlp = Qwen3VLTextMLP(hidden=hidden)
        self.input_layernorm = Qwen3VLTextRMSNorm(hidden=hidden)
        self.post_attention_layernorm = Qwen3VLTextRMSNorm(hidden=hidden)

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(hidden_states, *args, **kwargs)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class Qwen3VLVisionBlock(nn.Module):
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.attn = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Linear(hidden, hidden, bias=False)

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states))
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class ToyQwen3VLContainer(nn.Module):
    def __init__(self, hidden: int = 8):
        super().__init__()
        self.text_layer = Qwen3VLTextDecoderLayer(hidden=hidden)
        self.vision_block = Qwen3VLVisionBlock(hidden=hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.text_layer(x)
        x = self.vision_block(x)
        return x


class TestStart5Qwen3Replacements(unittest.TestCase):
    def test_start5_replaces_qwen3_classes_by_name(self):
        model = ToyQwen3VLContainer(hidden=8).eval()
        state = State(model=model)

        Start5ConstraintModifier().initialize(state)

        self.assertIsInstance(state.model.text_layer, Start5Qwen3VLTextDecoderLayer)
        self.assertIsInstance(state.model.vision_block, Start5Qwen3VLVisionBlock)

    def test_start5_qwen3_wrappers_run_with_quantization_modifier(self):
        model = ToyQwen3VLContainer(hidden=8).eval()
        state = State(model=model)

        Start5ConstraintModifier().initialize(state)

        qmod = QuantizationModifier(scheme="W8A8")
        qmod.initialize(state)
        qmod.on_start(state, None)

        x = torch.randn(2, 4, 8)
        _ = state.model(x)

        # Ensure Start5-aware MLP hook is being used (presence of Start5Mul/Start5SiLU under wrapper)
        from llmcompressor.modifiers.quantization.start5 import Start5Mul, Start5SiLU

        self.assertTrue(any(isinstance(m, Start5Mul) for _, m in state.model.named_modules()))
        self.assertTrue(any(isinstance(m, Start5SiLU) for _, m in state.model.named_modules()))


if __name__ == "__main__":
    unittest.main()
