"""
Start5 hardware backend quantization constraints (module-replacement based).

User requirements for Start5 (VLM):
- Baseline is A8W8 quantization (handled by existing QuantizationModifier config).
- Residual adds: inputs and outputs of residual Add ops must use int8 symmetric + PoT.
- LayerNorm: inputs and outputs must be quantized.

Implementation note (per user feedback):
- Do NOT rely on torch.fx graph rewrites for VLM. Instead, use module replacement /
  wrapping (e.g., DecoderLayer -> QuantDecoderLayer style), and local forward
  overrides to insert quantization points.

Current implementation:
- Provides a lightweight `Start5ActivationQuantizer` module (activation QDQ wrapper).
- Provides `Start5ResidualAdd` (wraps an add with input/output quantizers).
- Provides `Start5LayerNorm` (wraps nn.LayerNorm with input/output quantizers).
- `Start5ConstraintModifier` walks the module tree and replaces:
    * nn.LayerNorm -> Start5LayerNorm
  Residual add enforcement is applied only when we can identify a residual-add
  module boundary. Since residual adds are commonly implemented as raw `x + y`
  inside decoder layer forward (not as an nn.Module), we expose a helper
  `Start5ResidualAdd` to be used in QuantDecoderLayer-style wrappers for specific
  model families (e.g., Qwen/Llama decoder layer wrappers).

This file intentionally avoids torch.fx usage.
"""

from __future__ import annotations

from typing import Any

import torch
from loguru import logger
from torch import nn

from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from compressed_tensors.quantization.lifecycle import initialize_module_for_quantization
from compressed_tensors.quantization.quant_args import QuantizationType
from compressed_tensors.utils import match_named_modules, replace_module

from llmcompressor.core import State
from llmcompressor.modifiers import Modifier

__all__ = [
    "Start5ConstraintModifier",
    "Start5ActivationQuantizer",
    "Start5ResidualAdd",
    "Start5LayerNorm",
]


def _pow2_round_scales(scale: torch.Tensor, eps: float = 1.0e-12) -> torch.Tensor:
    scale = torch.clamp(scale, min=eps)
    log2 = torch.log2(scale)
    rounded = torch.round(log2)
    return torch.pow(torch.tensor(2.0, device=scale.device, dtype=scale.dtype), rounded)


class Start5ActivationQuantizer(nn.Module):
    """
    Pass-through module with compressed_tensors activation quantization hooks.

    Note: PoT enforcement is not natively supported by compressed_tensors quant args,
    so Start5-specific PoT behavior should be implemented either by:
      - a custom observer wrapper (if/when this repo exposes observer plumbing), or
      - a runtime-side constraint.
    """

    def __init__(self, args: QuantizationArgs):
        super().__init__()
        # Dummy weight so compressed_tensors can infer scale tensor dtype/shape.
        self.weight = nn.Parameter(torch.empty(1, 1), requires_grad=False)

        scheme = QuantizationScheme(
            targets=[],
            weights=None,
            input_activations=args,
            output_activations=args,
        )
        initialize_module_for_quantization(self, scheme=scheme, force_zero_point=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        return x


class Start5ResidualAdd(nn.Module):
    """
    Residual add wrapper that enforces quantization on both inputs and output.

    This is intended to be used inside a QuantDecoderLayer wrapper where residual
    adds are explicitly expressed as modules (instead of raw `x + y`).
    """

    def __init__(self, qargs: QuantizationArgs):
        super().__init__()
        self.q_in0 = Start5ActivationQuantizer(qargs)
        self.q_in1 = Start5ActivationQuantizer(qargs)
        self.q_out = Start5ActivationQuantizer(qargs)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        xq = self.q_in0(x)
        yq = self.q_in1(y)
        z = xq + yq
        return self.q_out(z)


class Start5LayerNorm(nn.Module):
    """
    Wrap a LayerNorm module so its input and output are quantized.
    """

    def __init__(self, ln: nn.LayerNorm, qargs: QuantizationArgs):
        super().__init__()
        self.q_in = Start5ActivationQuantizer(qargs)
        self.ln = ln
        self.q_out = Start5ActivationQuantizer(qargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q_out(self.ln(self.q_in(x)))


class Start5ConstraintModifier(Modifier):
    """
    Enforce Start5 constraints by module replacement.

    What this modifier currently guarantees without model-family-specific code:
    - All nn.LayerNorm in the model get wrapped with Start5LayerNorm to ensure
      LayerNorm IO quantization points exist.

    For residual adds, you should additionally replace the model's decoder layer
    class with a QuantDecoderLayer-style wrapper that uses Start5ResidualAdd
    at residual connection points (common in Qwen/Llama blocks).

    This modifier is designed to run before QuantizationModifier.
    """

    enabled: bool = True
    enforce_layernorm_io: bool = True

    # these are Start5-required args for add IO (PoT is a runtime constraint; qargs are int8 sym)
    add_io_args: QuantizationArgs = QuantizationArgs(
        num_bits=8,
        type=QuantizationType.INT,
        symmetric=True,
        strategy=None,
        dynamic=False,
        observer="minmax",
    )

    ln_io_args: QuantizationArgs = QuantizationArgs(
        num_bits=8,
        type=QuantizationType.INT,
        symmetric=True,
        strategy=None,
        dynamic=False,
        observer="minmax",
    )

    def on_initialize(self, state: State, **kwargs) -> bool:
        if not self.enabled:
            logger.info("Start5ConstraintModifier disabled; skipping")
            return True

        model = state.model
        if model is None:
            raise ValueError("State.model is None")

        if self.enforce_layernorm_io:
            self._wrap_all_layernorms(model)

        return True

    def _wrap_all_layernorms(self, model: nn.Module):
        # Replace every LayerNorm module with Start5LayerNorm wrapper
        for name, mod in match_named_modules(model, ["LayerNorm"]):
            if isinstance(mod, Start5LayerNorm):
                continue
            if not isinstance(mod, nn.LayerNorm):
                continue
            replace_module(model, name, Start5LayerNorm(mod, self.ln_io_args))
