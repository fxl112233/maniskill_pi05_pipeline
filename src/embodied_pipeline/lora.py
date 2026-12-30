"""Lightweight, dependency-free LoRA adapter injection and merge for OpenPI Pi0/Pi0.5.

Why this module exists:
RLinf's built-in gemma.py raises NotImplementedError for attention LoRA
(`lora_configs["attn"]`) and rejects `is_lora=True` (PEFT) on `model_type='openpi'`.
This helper injects mathematically exact rank-r adapters (`y = Wx + (alpha/r) B(Ax)`)
into matched nn.Linear projections (Q/K/V/O + MLP) and supports zero-overhead merge
back into plain nn.Linear weights so saved checkpoints remain 100% compatible with
RLinf Pi0Eval and Pi0RL.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Drop-in replacement for nn.Linear with a low-rank trainable branch."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 16,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be >= 1")
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)

        self.weight = base.weight
        self.weight.requires_grad = False
        self.bias = base.bias
        if self.bias is not None:
            self.bias.requires_grad = False

        dtype = self.weight.dtype
        device = self.weight.device
        self.lora_a = nn.Parameter(torch.empty((self.rank, self.in_features), dtype=dtype, device=device))
        self.lora_b = nn.Parameter(torch.zeros((self.out_features, self.rank), dtype=dtype, device=device))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = F.linear(x, self.weight, self.bias)
        a = self.lora_a.to(x.dtype)
        b = self.lora_b.to(x.dtype)
        lora_out = F.linear(F.linear(self.dropout(x), a), b) * self.scaling
        return base_out + lora_out

    def merge_to_linear(self) -> nn.Linear:
        """Fold LoRA delta into the base weight and return a plain nn.Linear."""
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.bias is not None,
            device=self.weight.device,
            dtype=self.weight.dtype,
        )
        with torch.no_grad():
            delta = (self.lora_b.float() @ self.lora_a.float()) * self.scaling
            merged.weight.copy_((self.weight.float() + delta).to(self.weight.dtype))
            if self.bias is not None and merged.bias is not None:
                merged.bias.copy_(self.bias)
        return merged


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        if p.isdigit():
            parent = parent[int(p)]  # type: ignore[index]
        else:
            parent = getattr(parent, p)
    leaf = parts[-1]
    if leaf.isdigit():
        parent[int(leaf)] = new_module  # type: ignore[index]
    else:
        setattr(parent, leaf, new_module)


def inject_lora(
    model: nn.Module,
    target_suffixes: Iterable[str] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ),
    rank: int = 16,
    alpha: float = 16.0,
    dropout: float = 0.0,
    name_filter: str | None = None,
    freeze_base: bool = True,
) -> list[str]:
    """Replace matched nn.Linear submodules with LoRALinear wrappers."""
    if freeze_base:
        for p in model.parameters():
            p.requires_grad = False

    suffixes = tuple(target_suffixes)
    to_replace: list[tuple[str, nn.Linear]] = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if name_filter is not None and name_filter not in name:
            continue
        if name.endswith(suffixes) or any(f".{s}." in f".{name}." for s in suffixes):
            # Avoid replacing inside an already wrapped LoRALinear
            to_replace.append((name, module))

    replaced: list[str] = []
    for name, module in to_replace:
        _set_submodule(model, name, LoRALinear(module, rank=rank, alpha=alpha, dropout=dropout))
        replaced.append(name)
    return replaced


def merge_and_unload_lora(model: nn.Module) -> int:
    """Merge all LoRALinear wrappers back into standard nn.Linear layers."""
    wrappers = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
    ]
    for name, wrapper in wrappers:
        _set_submodule(model, name, wrapper.merge_to_linear())
    return len(wrappers)


def count_parameters(model: nn.Module) -> dict[str, int | float]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": int(total),
        "trainable": int(trainable),
        "trainable_pct": (100.0 * trainable / total) if total else 0.0,
    }
