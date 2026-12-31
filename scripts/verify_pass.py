"""Interleaved full passes with synchronized GPU timings and exact logit checks."""

import sys, copy, json, time
from native_mlx import Native, ROOT, mx, wired_limit, make_prompt_cache
from tahmin import rewindable
from verify_experiments import prepare, select, compile_layers


def main():
    mx.set_cache_limit(256 * 1024**2)
    e = Native(ROOT / "gemma-4-12B-NVFP4", step=512)
    m = e.model
    start = time.perf_counter()
    prepare(m)
    compile_layers(m)
    for layer in m.language_model.model.layers:
        layer.self_attn.narrow = False
    print(json.dumps(dict(setup=time.perf_counter() - start, peak_gib=mx.get_peak_memory() / 2**30)), flush=True)
    with wired_limit(m):
        c = rewindable(make_prompt_cache(m))
        mx.eval(m(mx.arange(128)[None], cache=c))
        for width in (8, 1, 2, 32):
            x = mx.arange(width)[None]

            def run(v):
                select(m, v, width)
                cache = copy.deepcopy(c)
                mx.synchronize()
                t = time.perf_counter()
                y = m(x, cache=cache)
                lp = y - mx.logsumexp(y, axis=-1, keepdims=True)
                picks = mx.argmax(lp, axis=-1)
                mx.eval(picks, lp, y)
                return y, (time.perf_counter() - t) * 1000

            ref, _ = run("base")
            names = ["base"] + (sys.argv[1:] or ["mlp", "attn", "both"])
            times = {v: [] for v in names}
            diffs = {}
            for v in names:
                out, _ = run(v)
                diffs[v] = mx.sum(ref != out).item()
            for j in range(2 * len(names)):
                i = j % len(names)
                order = names[i:] + names[:i]
                for v in order[:: -1 if j >= len(names) else 1]:
                    times[v].append(run(v)[1])
            print(json.dumps(dict(width=width, diff=diffs, times=times)), flush=True)


if __name__ == "__main__":
    main()
