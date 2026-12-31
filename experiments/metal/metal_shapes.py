from .metal_bandwidth import mx, ml, weights, MLX_UNIT
from nvfp4_metal import project
import time, statistics, json


def main():
    mx.random.seed(37)
    mx.set_cache_limit(256 * 1024**2)
    w, gs = weights()
    groups = {}
    for name, weight in w.items():
        if weight.dtype != mx.uint32:
            continue
        key = name[:-7]
        scale = w[key + ".scales"]
        g = gs[key.replace("model.language_model.", "language_model.model.")] * MLX_UNIT
        groups.setdefault((key.split(".")[-1], weight.shape[1] * 8, weight.shape[0]), []).append(
            (weight, scale, g)
        )
    for (name, k, n), params in groups.items():
        if name == "up_proj":
            continue
        if name == "gate_proj":
            up = groups[("up_proj", k, n)]
            params = [
                (mx.concatenate([a[0], b[0]]), mx.concatenate([a[1], b[1]]), a[2]) for a, b in zip(params, up)
            ]
            n *= 2
        # Check every layer in batches and time a subset to bound memory.
        errors = 0
        count = 0
        maxscale = 0
        for p in params:
            x = mx.random.normal((1, 8, k)).astype(mx.bfloat16)
            mx.eval(x, p)
            maxscale = max(maxscale, mx.max(p[1]).item())
            a, b = ml(x, *p), project(x, *p)
            errors += mx.sum(a != b).item()
            count += a.size
        parts = params[:8]
        dt = [[], []]
        for i in range(14):
            for j in (0, 1) if i % 2 else (1, 0):
                fn = [ml, project][j]
                t = time.perf_counter()
                mx.eval([fn(x, *p) for p in parts])
                if i > 1:
                    dt[j].append((time.perf_counter() - t) * 1000)
        old, new = map(statistics.median, dt)
        print(
            json.dumps(
                dict(
                    name=name,
                    k=k,
                    n=n,
                    scale=maxscale,
                    errors=errors,
                    count=count,
                    mlx=old,
                    custom=new,
                    gain=100 * (old / new - 1),
                )
            ),
            flush=True,
        )
        params.clear()
        mx.clear_cache()


if __name__ == "__main__":
    main()
