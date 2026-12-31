"""Projection configurations used in the verification benchmarks only."""

import mlx.core as mx
from mlx_lm.models.gemma4_text import MLP, Attention, geglu
from verify_ops import PairedMLP, PairedAttention, prepare


def select(model, variant, width=None):
    for layer in model.language_model.model.layers:
        layer.mlp.__class__ = PairedMLP if variant in ("mlp", "both") else MLP
        if variant == "compile":
            layer.mlp.__class__ = CompiledMLP
        if variant == "hybrid":
            layer.mlp.__class__ = PairedMLP
            layer.self_attn.__class__ = PairedAttention if width <= 2 else Attention
            continue
        layer.self_attn.__class__ = PairedAttention if variant in ("attn", "both") else Attention


class CompiledMLP(MLP):
    def __call__(self, x):
        return self.compiled_forward(x)


def compile_layers(model):
    for layer in model.language_model.model.layers:
        m = layer.mlp

        def build(gate, up, down):
            def run(x):
                return down(geglu(gate(x), up(x)))

            return mx.compile(run, shapeless=True)

        m.compiled_forward = build(m.gate_proj, m.up_proj, m.down_proj)
