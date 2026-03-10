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
    "Start5MatMul",
    "Start5Mul",
    "Start5SiLU",
    "Start5View",
    "Start5Permute",
    "Start5Transpose",
    "Start5RMSNorm",
    "Start5Qwen3VLTextAttention",
    "Start5Qwen3VLTextDecoderLayer",
    "Start5Qwen3VLVisionBlock",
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


class Start5MatMul(nn.Module):
    """
    Module wrapper for matmul with IO quantization.
    """

    def __init__(self, qargs: QuantizationArgs):
        super().__init__()
        self.q_a = Start5ActivationQuantizer(qargs)
        self.q_b = Start5ActivationQuantizer(qargs)
        self.q_out = Start5ActivationQuantizer(qargs)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.q_out(torch.matmul(self.q_a(a), self.q_b(b)))


class Start5Mul(nn.Module):
    """
    Module wrapper for elementwise multiplication with IO quantization.
    """

    def __init__(self, qargs: QuantizationArgs):
        super().__init__()
        self.q_a = Start5ActivationQuantizer(qargs)
        self.q_b = Start5ActivationQuantizer(qargs)
        self.q_out = Start5ActivationQuantizer(qargs)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.q_out(self.q_a(a) * self.q_b(b))


class Start5SiLU(nn.Module):
    """
    Module wrapper for SiLU/Swish with IO quantization.
    """

    def __init__(self, qargs: QuantizationArgs):
        super().__init__()
        self.q_in = Start5ActivationQuantizer(qargs)
        self.act = nn.SiLU()
        self.q_out = Start5ActivationQuantizer(qargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q_out(self.act(self.q_in(x)))


class Start5View(nn.Module):
    """
    Wrapper for view/reshape-like ops: quantize before and after.
    """

    def __init__(self, qargs: QuantizationArgs, *shape: int):
        super().__init__()
        self.shape = tuple(shape)
        self.q_in = Start5ActivationQuantizer(qargs)
        self.q_out = Start5ActivationQuantizer(qargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q_out(self.q_in(x).view(*self.shape))


class Start5Permute(nn.Module):
    """
    Wrapper for permute: quantize before and after.
    """

    def __init__(self, qargs: QuantizationArgs, *dims: int):
        super().__init__()
        self.dims = tuple(dims)
        self.q_in = Start5ActivationQuantizer(qargs)
        self.q_out = Start5ActivationQuantizer(qargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q_out(self.q_in(x).permute(*self.dims))


class Start5Transpose(nn.Module):
    """
    Wrapper for transpose: quantize before and after.
    """

    def __init__(self, qargs: QuantizationArgs, dim0: int, dim1: int):
        super().__init__()
        self.dim0 = dim0
        self.dim1 = dim1
        self.q_in = Start5ActivationQuantizer(qargs)
        self.q_out = Start5ActivationQuantizer(qargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q_out(self.q_in(x).transpose(self.dim0, self.dim1))


class Start5RMSNorm(nn.Module):
    """
    Generic wrapper for RMSNorm-like modules (e.g., Qwen3VLTextRMSNorm) with IO quantization.
    """

    def __init__(self, norm: nn.Module, qargs: QuantizationArgs):
        super().__init__()
        self.q_in = Start5ActivationQuantizer(qargs)
        self.norm = norm
        self.q_out = Start5ActivationQuantizer(qargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q_out(self.norm(self.q_in(x)))


class Start5Qwen3VLVisionBlock(nn.Module):
    """
    Wrapper for `Qwen3VLVisionBlock` that replaces residual adds with `Start5ResidualAdd`
    and wraps LayerNorms with `Start5LayerNorm`.
    """

    def __init__(self, block: nn.Module, qargs_add: QuantizationArgs, qargs_ln: QuantizationArgs):
        super().__init__()
        self.block = block

        # vision block has norm1/norm2 as LayerNorm; wrap them
        if hasattr(self.block, "norm1") and isinstance(self.block.norm1, nn.LayerNorm):
            self.block.norm1 = Start5LayerNorm(self.block.norm1, qargs_ln)
        if hasattr(self.block, "norm2") and isinstance(self.block.norm2, nn.LayerNorm):
            self.block.norm2 = Start5LayerNorm(self.block.norm2, qargs_ln)

        self.add1 = Start5ResidualAdd(qargs_add)
        self.add2 = Start5ResidualAdd(qargs_add)

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        # Mirrors HF Qwen3VLVisionBlock forward:
        # hidden_states = hidden_states + attn(norm1(hidden_states))
        # hidden_states = hidden_states + mlp(norm2(hidden_states))
        residual = hidden_states
        attn_out = self.block.attn(self.block.norm1(hidden_states), *args, **kwargs)
        hidden_states = self.add1(residual, attn_out)

        residual = hidden_states
        mlp_out = self.block.mlp(self.block.norm2(hidden_states))
        hidden_states = self.add2(residual, mlp_out)
        return hidden_states


class Start5Qwen3VLTextAttention(nn.Module):
    """
    Start5-aware wrapper for `Qwen3VLTextAttention`.

    Enforces Start5 attention constraints by making both attention matmuls explicit:
      1) Q @ K^T
      2) AttnWeights @ V

    This mirrors `models/modeling_qwen3_vl.py::Qwen3VLTextAttention.forward` and uses the
    same `eager_attention_forward` logic, but swaps both `torch.matmul` calls with
    `Start5MatMul` modules to ensure IO quantizers exist around them (no torch.fx).
    """

    def __init__(self, attn: nn.Module, qargs: QuantizationArgs):
        super().__init__()
        self.attn = attn
        self.matmul_qk = Start5MatMul(qargs)
        self.matmul_av = Start5MatMul(qargs)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Any | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.attn.head_dim)

        query_states = self.attn.q_norm(self.attn.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.attn.k_norm(self.attn.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            # Qwen3VL uses `self.attn.layer_idx` in kv cache update
            key_states, value_states = past_key_values.update(key_states, value_states, self.attn.layer_idx)

        # Eager attention path from transformers uses repeat_kv inside eager_attention_forward,
        # so we mirror it here to be able to intercept both matmuls.
        key_states = repeat_kv(key_states, self.attn.num_key_value_groups)
        value_states = repeat_kv(value_states, self.attn.num_key_value_groups)

        attn_weights = self.matmul_qk(query_states, key_states.transpose(2, 3)) * self.attn.scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        attn_weights = torch.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = torch.nn.functional.dropout(
            attn_weights,
            p=0.0 if not self.attn.training else getattr(self.attn, "attention_dropout", 0.0),
            training=self.attn.training,
        )

        attn_output = self.matmul_av(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.attn.o_proj(attn_output)
        return attn_output, None


class Start5Qwen3VLTextDecoderLayer(nn.Module):
    """
    Wrapper for `Qwen3VLTextDecoderLayer` that replaces residual adds with `Start5ResidualAdd`
    and wraps RMSNorms with Start5 activation quantizers on IO.

    Extra Start5 constraints:
    - Also supports inserting quantization points for Matmul/Mul/SiLU and view/transpose/permute
      when they are explicitly expressed as operations inside wrapped submodules.
      For Qwen3-VL text block, the common additional op is elementwise `*` inside MLP (SwiGLU-ish).
    """

    def __init__(self, layer: nn.Module, qargs_add: QuantizationArgs, qargs_ln: QuantizationArgs):
        super().__init__()
        self.layer = layer

        # Replace RMSNorm modules with Start5RMSNorm wrappers (IO quantized)
        if hasattr(self.layer, "input_layernorm"):
            self.layer.input_layernorm = Start5RMSNorm(self.layer.input_layernorm, qargs_ln)
        if hasattr(self.layer, "post_attention_layernorm"):
            self.layer.post_attention_layernorm = Start5RMSNorm(self.layer.post_attention_layernorm, qargs_ln)

        # Replace attention with Start5 wrapper so both matmuls are explicit and quantized.
        if hasattr(self.layer, "self_attn") and not isinstance(self.layer.self_attn, Start5Qwen3VLTextAttention):
            self.layer.self_attn = Start5Qwen3VLTextAttention(self.layer.self_attn, qargs_add)

        # Provide wrappers for residual adds
        self.add1 = Start5ResidualAdd(qargs_add)
        self.add2 = Start5ResidualAdd(qargs_add)

        # Provide wrappers that can be used by Start5-aware submodules if they call back into us
        self.mul = Start5Mul(qargs_add)
        self.silu = Start5SiLU(qargs_add)
        self.matmul = Start5MatMul(qargs_add)

    def _maybe_wrap_mlp_mul(self, x: torch.Tensor) -> torch.Tensor:
        # If the underlying MLP uses elementwise mul internally, we cannot intercept it unless
        # the MLP itself is Start5-aware. For our unit tests / stubs, we support a convention:
        # if MLP exposes `forward_start5(x, mul, silu)` we call it.
        mlp = getattr(self.layer, "mlp", None)
        if mlp is None:
            return x
        if hasattr(mlp, "forward_start5"):
            return mlp.forward_start5(x, mul=self.mul, silu=self.silu)
        return mlp(x)

    def forward(self, hidden_states: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        # Mirrors HF Qwen3VLTextDecoderLayer forward:
        residual = hidden_states
        hs = self.layer.input_layernorm(hidden_states)
        hs, _ = self.layer.self_attn(hs, *args, **kwargs)
        hidden_states = self.add1(residual, hs)

        residual = hidden_states
        hs = self.layer.post_attention_layernorm(hidden_states)
        hs = self._maybe_wrap_mlp_mul(hs)
        hidden_states = self.add2(residual, hs)
        return hidden_states


class Start5ConstraintModifier(Modifier):
    """
    Enforce Start5 constraints by module replacement.

    Behaviors:
    - Generic: wraps all `nn.LayerNorm` with `Start5LayerNorm` (IO quantization).
    - Qwen3-VL special-case: replaces
        * `Qwen3VLTextDecoderLayer` -> `Start5Qwen3VLTextDecoderLayer`
        * `Qwen3VLVisionBlock` -> `Start5Qwen3VLVisionBlock`
      so residual adds become explicit `Start5ResidualAdd` modules and can be
      quantized/calibrated like other activation-quantized modules.

    This modifier is designed to run before QuantizationModifier.
    """

    enabled: bool = True
    enforce_layernorm_io: bool = True
    enforce_qwen3_vl: bool = True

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

        if self.enforce_qwen3_vl:
            self._replace_qwen3_vl_layers(model)

        return True

    def _wrap_all_layernorms(self, model: nn.Module):
        # Replace every LayerNorm module with Start5LayerNorm wrapper
        for name, mod in match_named_modules(model, ["LayerNorm"]):
            if isinstance(mod, Start5LayerNorm):
                continue
            if not isinstance(mod, nn.LayerNorm):
                continue
            replace_module(model, name, Start5LayerNorm(mod, self.ln_io_args))

    def _replace_qwen3_vl_layers(self, model: nn.Module):
        # Text decoder layers
        for name, mod in match_named_modules(model, ["Qwen3VLTextDecoderLayer"]):
            # already wrapped
            if isinstance(mod, Start5Qwen3VLTextDecoderLayer):
                continue
            replace_module(model, name, Start5Qwen3VLTextDecoderLayer(mod, self.add_io_args, self.ln_io_args))

        # Some model trees may also expose Qwen3VLTextAttention directly; replace them too.
        for name, mod in match_named_modules(model, ["Qwen3VLTextAttention"]):
            if isinstance(mod, Start5Qwen3VLTextAttention):
                continue
            replace_module(model, name, Start5Qwen3VLTextAttention(mod, self.add_io_args))

        # Vision blocks
        for name, mod in match_named_modules(model, ["Qwen3VLVisionBlock"]):
            if isinstance(mod, Start5Qwen3VLVisionBlock):
                continue
            replace_module(model, name, Start5Qwen3VLVisionBlock(mod, self.add_io_args, self.ln_io_args))
