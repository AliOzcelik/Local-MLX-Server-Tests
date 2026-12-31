"""Eight-row NVFP4 projection for the M2 Pro."""

from pathlib import Path
import mlx.core as mx
from nvfp4_scale import ScaledLinear, ScaledEmbedding

kernel = mx.fast.metal_kernel(
    name="bilig_nvfp4_8",
    input_names=["x", "w", "sc", "gs"],
    output_names=["y"],
    source=Path(__file__).with_name("nvfp4_8.metal").read_text(),
    compile_options={"math_mode": "safe"},
)


def project(x, w, sc, gs):
    k = x.shape[-1]
    n = w.shape[0]
    return kernel(
        inputs=[x, w, sc, gs],
        template=[("K", k), ("N", n)],
        grid=(n * 16, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[x.shape[:-1] + (n,)],
        output_dtypes=[mx.bfloat16],
    )[0]


class MetalLinear(ScaledLinear):
    def __call__(self, x):
        if (
            x.shape[-2:] == (8, self.weight.shape[1] * 8)
            and x.ndim == 3
            and x.shape[0] == 1
            and x.dtype == mx.bfloat16
        ):
            return project(x, self.weight, self.scales, self.global_scale)
        return super().__call__(x)


class MetalEmbedding(ScaledEmbedding):
    def as_linear(self, x):
        if x.shape == (1, 8, 3840) and x.dtype == mx.bfloat16:
            return project(x, self.weight, self.scales, self.global_scale)
        return super().as_linear(x)


def projections(model):
    text = model.language_model.model
    for layer in text.layers:
        yield "mlp", layer.mlp.pair
        yield "mlp", layer.mlp.down_proj
        a = layer.self_attn
        for p in (a.q_proj, a.k_proj, a.o_proj, getattr(a, "v_proj", None)):
            if p is not None and p.weight.shape[0] != 512:
                yield "attn", p
    yield "head", text.embed_tokens


def switch(model, groups):
    for group, p in projections(model):
        if group == "head":
            p.__class__ = MetalEmbedding if group in groups else ScaledEmbedding
        else:
            p.__class__ = MetalLinear if group in groups else ScaledLinear


# (input channels, output channels) with exact results in metal_shapes.
# The 512-channel key projection uses a different MLX reduction.
SHAPES = {
    (3840, 30720),
    (15360, 3840),
    (3840, 262144),
    (3840, 4096),
    (3840, 8192),
    (3840, 2048),
    (4096, 3840),
    (8192, 3840),
}


def eligible(p):
    if type(p) not in (ScaledLinear, ScaledEmbedding):
        return False
    n, words = p.weight.shape
    k = words * 8
    return (
        (k, n) in SHAPES
        and p.bits == 4
        and p.group_size == 16
        and p.mode == "nvfp4"
        and "bias" not in p
        and p.weight.dtype == mx.uint32
        and p.scales.dtype == mx.uint8
        and p.scales.shape == (n, k // 16)
        and p.global_scale.shape == ()
        and p.global_scale.dtype == mx.float32
    )


def check_and_enable(model):
    """Warm up and check every candidate before switching the live model."""
    from importlib.metadata import version

    if mx.device_info().get("device_name") != "Apple M2 Pro" or version("mlx") != "0.33.0":
        return 0
    pending = list(projections(model))
    if not pending or not all(eligible(p) for _, p in pending):
        return 0
    inputs = {}
    for start in range(0, len(pending), 16):
        checks = []
        for group, p in pending[start : start + 16]:
            k = p.weight.shape[1] * 8
            if k not in inputs:
                # Do not consume any of the sampler's random sequence.
                inputs[k] = mx.sin(mx.arange(8 * k, dtype=mx.float32) * 0.017).reshape(1, 8, k).astype(mx.bfloat16)
            x = inputs[k]
            ref = p.as_linear(x) if group == "head" else p(x)
            out = project(x, p.weight, p.scales, p.global_scale)
            checks.extend((mx.max(p.scales) <= 126, mx.array_equal(ref, out)))
        if not mx.all(mx.stack(checks)).item():
            return 0
        yield
    switch(model, ("mlp", "attn", "head"))
    return len(pending)
