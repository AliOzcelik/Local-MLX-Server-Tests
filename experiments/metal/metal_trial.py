"""Compare the exact output of each GPU kernel with the installed MLX on real weights."""

import sys, statistics, time, json
from .metal_bandwidth import weights, packed, ml, mx
from .nvmetal import single


def trial(label, variants, width=1, kind="gate", runs=8, transform=None):
    mx.random.seed(17)
    mx.set_cache_limit(512 * 1024**2)
    w, s = weights()
    parts = [packed(w, s, i, kind) for i in range(12)]
    k = parts[0][0].shape[1] * 8
    xs = [mx.random.normal((width, k)).astype(mx.bfloat16) for _ in parts]
    mx.eval(xs, parts)
    volume = sum(a.nbytes + b.nbytes for a, b, _ in parts)

    def run(fn):
        mx.synchronize()
        start = time.perf_counter()
        out = [fn(x, *p) for x, p in zip(xs, parts)]
        mx.eval(out)
        mx.synchronize()
        return out, (time.perf_counter() - start) * 1000

    funcs = dict(mlx=ml, **variants)
    ref, _ = run(ml)
    original = parts
    alternate = transform(parts) if transform else parts
    mx.eval(alternate)
    times = {v: [] for v in funcs}
    diffs = {}
    for name, fn in funcs.items():
        parts = alternate if name != "mlx" else original
        actual, _ = run(fn)
        diffs[name] = sum(int(mx.sum(a != b).item()) for a, b in zip(ref, actual))
        run(fn)
    for r in range(runs):
        seq = list(funcs)
        i = (r // 2) % len(seq)
        for name in (seq[i:] + seq[:i])[:: (-1) ** r]:
            parts = alternate if name != "mlx" else original
            times[name].append(run(funcs[name])[1])
    base = statistics.median(times["mlx"])
    for name, samples in times.items():
        dt = statistics.median(samples)
        print(
            json.dumps(
                dict(
                    test=label,
                    kind=kind,
                    width=width,
                    k=k,
                    variant=name,
                    diff=diffs[name],
                    elements=sum(y.size for y in ref),
                    ms=round(dt, 4),
                    GBs=round(volume / dt / 1e6, 2),
                    speed=round(100 * (base / dt - 1), 2),
                    samples=samples,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    trial("single", dict(safe=single, fast=lambda *a: single(*a, fast=True)))
