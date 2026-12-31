"""MLX GPU streaming bandwidth and effective weight bandwidth. All rates in decimal GB/s."""

import json, time, statistics, sys
import mlx.core as mx
from pathlib import Path
from nvfp4_scale import MLX_UNIT

ROOT = Path(__file__).resolve().parents[2] / "models/gemma-4-12B-NVFP4"


def weights():
    w = mx.load(str(ROOT / "model.safetensors"))
    s = mx.load(str(ROOT / "global_scales.safetensors"))
    return w, s


def packed(w, s, layer, kind):
    key = f"language_model.layers.{layer}.mlp.{kind}_proj"
    return (
        w["model." + key + ".weight"],
        w["model." + key + ".scales"],
        s[key.replace("language_model.", "language_model.model.")] * MLX_UNIT,
    )


def ml(x, w, s, g):
    return mx.quantized_matmul(x, w, scales=s, group_size=16, bits=4, mode="nvfp4", global_scale=g)


def timeit(fn, repeat=9):
    ms = []
    for i in range(repeat + 2):
        mx.synchronize()
        t = time.perf_counter()
        mx.eval(fn())
        mx.synchronize()
        if i >= 2:
            ms.append((time.perf_counter() - t) * 1000)
    return ms


def report(name, volume, ms, **kwargs):
    dt = statistics.median(ms)
    print(
        json.dumps(
            dict(op=name, bytes=volume, ms=ms, median=round(dt, 4), GBs=round(volume / dt / 1e6, 2), **kwargs)
        ),
        flush=True,
    )


def main():
    print(json.dumps(dict(device=mx.device_info())), flush=True)
    mx.set_cache_limit(768 * 1024**2)
    for size in [128, 512]:
        n = size * 2**20 // 16
        x = mx.arange(n * 4, dtype=mx.uint32)
        mx.eval(x)
        for name in ("read", "copy"):
            code = """uint i=thread_position_in_grid.x;
            uint4 a=((device const uint4*)data)[i];"""
            if name == "read":
                code += """uint total=simd_sum((a.x+a.y)+(a.z+a.w));
                if ((i&31)==0) out[i/32]=total;"""
            else:
                code += "((device uint4*)out)[i]=a;"
            kernel = mx.fast.metal_kernel(
                name="stream_" + name, input_names=["data"], output_names=["out"], source=code
            )

            def run():
                return kernel(
                    inputs=[x],
                    output_shapes=[(n // 32 if name == "read" else n * 4,)],
                    output_dtypes=[mx.uint32],
                    grid=(n, 1, 1),
                    threadgroup=(256, 1, 1),
                )

            y = run()[0]
            assert y[0].item() == (8128 if name == "read" else 0)
            assert y[-1].item() == ((sum(range(n * 4 - 128, n * 4)) % 2**32) if name == "read" else n * 4 - 1)
            del y
            report(name, x.nbytes * (1 if name == "read" else 2), timeit(run), MiB=size)
        del x
    w, s = weights()
    print(
        json.dumps(
            dict(
                weight_bytes=sum(
                    v.nbytes
                    for k, v in w.items()
                    if k.endswith((".weight", ".scales")) and v.dtype in (mx.uint32, mx.uint8)
                )
            )
        ),
        flush=True,
    )
    for kind in ("gate", "down"):
        parts = [packed(w, s, i, kind) for i in range(12)]
        mx.eval(parts)
        volume = sum(a.nbytes + b.nbytes for a, b, _ in parts)
        k = parts[0][0].shape[1] * 8
        for m in (1, 2, 8, 32):
            x = mx.random.normal((m, k)).astype(mx.bfloat16)
            mx.eval(x)
            fn = lambda: [ml(x, *p) for p in parts]
            if "--warm" in sys.argv:
                timeit(fn, 30)
            report(kind, volume, timeit(fn, 21 if "--warm" in sys.argv else 9), width=m)


if __name__ == "__main__":
    main()
