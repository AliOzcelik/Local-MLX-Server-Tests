"""Inference-only NVFP4 projection packing for the local Gemma 4 12B checkpoint.

No weights are requantized. Original layers are views of the same buffers so
the normal attention implementation remains available for wider passes.
"""

import copy
import mlx.core as mx
from mlx_lm.models.gemma4_text import MLP, Attention, geglu, scaled_dot_product_attention
from nvfp4_scale import ScaledLinear


def compatible(*parts):
    """All participants need identical quantization and no bias."""
    first = parts[0]
    for p in parts:
        if not (
            type(p) is ScaledLinear
            and "bias" not in p
            and p.mode == first.mode == "nvfp4"
            and p.bits == first.bits
            and p.group_size == first.group_size
            and p.weight.shape[1:] == first.weight.shape[1:]
            and p.global_scale.item() == first.global_scale.item()
        ):
            return False
    return True


def join(*parts):
    """Stack packed rows and their corresponding per-group scales."""
    if not compatible(*parts):
        raise ValueError("Incompatible projections")
    first = parts[0]
    joint = copy.copy(first)
    for key in ("weight", "scales"):
        packed = mx.concatenate([p[key] for p in parts], axis=0)
        mx.eval(packed)
        joint[key] = packed
        start = 0
        for p in parts:
            stop = start + p[key].shape[0]
            p[key] = packed[start:stop]
            mx.eval(p[key])
            start = stop
    return joint


class PairedMLP(MLP):
    """The original GEGLU and down projection follow one gate/up multiplication."""

    def __call__(self, x):
        gate, up = mx.split(self.pair(x), 2, axis=-1)
        return self.down_proj(geglu(gate, up))


class PairedAttention(Attention):
    """Combine Q/K/V for widths 1-2 only. Larger widths change score rounding."""

    narrow = True

    def __call__(self, x, mask=None, cache=None, shared_kv=None, offset=None):
        if shared_kv is not None or not self.has_kv or (self.narrow and x.shape[1] > 2):
            return super().__call__(x, mask, cache, shared_kv, offset)
        b, n, _ = x.shape
        qkv = mx.split(self.pair(x), self.cuts, axis=-1)
        q = self.q_norm(qkv[0].reshape(b, n, self.n_heads, self.head_dim))
        k = qkv[1].reshape(b, n, self.n_kv_heads, self.head_dim)
        v = k if self.use_k_eq_v else qkv[2].reshape(k.shape)
        offset = mx.array(cache.offset) if cache is not None else 0
        k = self.rope(self.k_norm(k).transpose(0, 2, 1, 3), offset=offset)
        v = self.v_norm(v).transpose(0, 2, 1, 3)
        q = self.rope(q.transpose(0, 2, 1, 3), offset=offset)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        y = scaled_dot_product_attention(q, k, v, cache=cache, scale=self.scale, mask=mask)
        return self.o_proj(y.transpose(0, 2, 1, 3).reshape(b, n, -1)), (k, v), offset


def prepare(model, mlp=True, attn=True):
    # Register the original views only. Counting the joined matrix as a second
    # parameter would double-count the same memory in MLX-LM's wired_limit.
    for layer in model.language_model.model.layers:
        _pack_layer(layer, mlp, attn)


def _pack_layer(layer, mlp, attn):
    m, a = layer.mlp, layer.self_attn
    if mlp:
        object.__setattr__(m, "pair", join(m.gate_proj, m.up_proj))
    if attn:
        parts = [a.q_proj, a.k_proj]
        if not a.use_k_eq_v:
            parts.append(a.v_proj)
        a.cuts = [sum(p.weight.shape[0] for p in parts[:i]) for i in range(1, len(parts))]
        object.__setattr__(a, "pair", join(*parts))


def install_when_idle(model, *, metal=False):
    """Pack at most one layer per idle tick. Switch only when all are ready.

    Until then, normal projections use the original rows through views.
    """
    layers = model.language_model.model.layers
    for layer in layers:
        m, a = layer.mlp, layer.self_attn
        if type(m) is not MLP or type(a) is not Attention or not a.has_kv:
            return False
        if not compatible(m.gate_proj, m.up_proj) or m.gate_proj.weight.shape != m.up_proj.weight.shape:
            return False
        if not compatible(a.q_proj, a.k_proj, *(() if a.use_k_eq_v else (a.v_proj,))):
            return False
    for layer in layers:
        _pack_layer(layer, True, True)
        yield
    for layer in layers:
        layer.mlp.__class__ = PairedMLP
        layer.self_attn.__class__ = PairedAttention
    if metal:
        import logging
        try:
            from nvfp4_metal import check_and_enable

            enabled = yield from check_and_enable(model)
            logging.info("NVFP4 Metal verified and enabled for %d projections", enabled)
        except (ImportError, OSError, ValueError, TypeError, RuntimeError, MemoryError):
            logging.exception("Using MLX projections after NVFP4 kernel check failed")
    return True
