"""Two things model packages ask for and mlx-lm does not do yet.

The per-tensor NVFP4 global scale, and suppress_tokens from generation_config.json.
"""

import json

import mlx.core as mx
import mlx.nn as nn

FILE = "global_scales.safetensors"
# Packages store max / (448 * 6). MLX expects the tensor maximum itself (FP8 max 448, FP4 max 6).
MLX_UNIT = 448 * 6


def quant(m, x):
    return dict(
        scales=m["scales"] if x is None else m["scales"][x],
        group_size=m.group_size,
        bits=m.bits,
        mode=m.mode,
        global_scale=m["global_scale"],
    )


class ScaledLinear(nn.QuantizedLinear):
    def __call__(self, x):
        x = mx.quantized_matmul(x, self["weight"], transpose=True, **quant(self, None))
        return x + self["bias"] if "bias" in self else x


class ScaledEmbedding(nn.QuantizedEmbedding):
    def __call__(self, x):
        return mx.dequantize(self["weight"][x], **quant(self, x))

    def as_linear(self, x):
        return mx.quantized_matmul(x, self["weight"], transpose=True, **quant(self, None))


def forbid(model, path):
    """Never let the model pick its suppressed tokens. Gemma 12B otherwise writes <image|> into text."""
    file = path / "generation_config.json"
    banned = json.loads(file.read_text()).get("suppress_tokens") if file.exists() else None
    if not banned:
        return
    plain, index = type(model), mx.array(banned)

    class Forbidding(plain):
        def __call__(self, *args, **kwargs):
            logits = plain.__call__(self, *args, **kwargs)
            logits[..., index] = -float("inf")
            return logits

    model.__class__ = Forbidding


def attach(model, path):
    """Every scale must land on an NVFP4 layer, and no NVFP4 layer may be left without one."""
    forbid(model, path)
    if not (path / FILE).exists():
        return 0
    swap = {nn.QuantizedLinear: ScaledLinear, nn.QuantizedEmbedding: ScaledEmbedding}
    layers = {k: m for k, m in model.named_modules() if type(m) in swap}
    scales = mx.load(str(path / FILE))
    if scales.keys() != layers.keys() or any(m.mode != "nvfp4" for m in layers.values()):
        raise ValueError("NVFP4 ölçekleri katmanlarla eşleşmiyor")
    for k, m in layers.items():
        m.__class__ = swap[type(m)]
        m.global_scale = scales[k] * MLX_UNIT
        m.freeze()
    return len(scales)
