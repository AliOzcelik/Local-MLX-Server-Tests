"""Interleaved whole-model verification with the current packed server as reference."""

import copy, time, json, statistics
from native_mlx import Native, ROOT, mx, make_prompt_cache, wired_limit
from tahmin import rewindable
from verify_ops import install_when_idle
from nvfp4_metal import switch


def main():
    mx.set_cache_limit(256 * 1024**2)
    e = Native(ROOT / "gemma-4-12B-NVFP4", step=512)
    m = e.model
    for _ in install_when_idle(m):
        pass
    mx.random.seed(57)
    groups = [(), ("mlp",), ("mlp", "head"), ("mlp", "attn", "head")]
    with wired_limit(m):
        for length in [64, 512]:
            switch(m, ())
            c = rewindable(make_prompt_cache(m))
            mx.eval(m(mx.arange(length)[None], cache=c))
            for width in [8, 1, 2, 32]:
                x = mx.random.randint(1, 240000, (1, width))

                def run(g):
                    switch(m, g)
                    cache = copy.deepcopy(c)
                    mx.synchronize()
                    t = time.perf_counter()
                    y = m(x, cache=cache)
                    lp = y - mx.logsumexp(y, axis=-1, keepdims=True)
                    mx.eval(y, lp, mx.argmax(lp, axis=-1))
                    return y, (time.perf_counter() - t) * 1000, cache

                names = groups if width == 8 else groups[::3]
                ref, _, base = run(())
                times = {g: [] for g in names}
                checks = {}
                for g in names:
                    out, _, cache = run(g)
                    diff = [
                        mx.any(
                            getattr(a, k)[:, :, length : length + width]
                            != getattr(b, k)[:, :, length : length + width]
                        )
                        for a, b in zip(base, cache)
                        for k in ("keys", "values")
                    ]
                    checks[g] = dict(diff=mx.sum(out != ref).item(), kv=mx.sum(mx.stack(diff)).item())
                for i in range(8 if width == 8 else 4):
                    j = (i // 2) % len(names)
                    for g in (names[j:] + names[:j])[:: (-1) ** i]:
                        times[g].append(run(g)[1])
                baseline = statistics.median(times[()])
                for g in names:
                    ms = statistics.median(times[g])
                    print(
                        json.dumps(
                            dict(
                                width=width,
                                length=length,
                                groups=g,
                                ms=ms,
                                gain=100 * (baseline / ms - 1),
                                **checks[g],
                                samples=times[g]
                            )
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
