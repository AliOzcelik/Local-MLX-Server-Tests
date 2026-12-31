"""Check real score rows, next-token choices and KV content after removing padding."""

import copy, json, time
from native_mlx import Native, ROOT, mx, wired_limit, make_prompt_cache
from tahmin import rewindable
from verify_experiments import prepare, select


def main():
    mx.set_cache_limit(256 * 1024**2)
    e = Native(ROOT / "gemma-4-12B-NVFP4", step=512)
    m = e.model
    with wired_limit(m):
        for length in (48, 256):
            c = rewindable(make_prompt_cache(m))
            mx.eval(m(mx.arange(length)[None], cache=c))
            for n in range(3, 8):
                checks = {}

                def run(w):
                    x = mx.concatenate([mx.arange(n) + length, mx.zeros(w - n, mx.int32)])
                    state = copy.deepcopy(c)
                    t = time.perf_counter()
                    y = m(x[None], cache=state)[:, :n]
                    lp = y - mx.logsumexp(y, axis=-1, keepdims=True)
                    picks = mx.argmax(lp, axis=-1)
                    mx.eval(picks, lp, y)
                    elapsed = (time.perf_counter() - t) * 1000
                    return y, state, elapsed

                ref, base, _ = run(8)
                for w in sorted(set([n, max(n, 6), 8])):
                    out, cache, _ = run(w)
                    mismatch = [
                        mx.any(
                            getattr(a, k)[:, :, length : length + n] != getattr(b, k)[:, :, length : length + n]
                        )
                        for a, b in zip(cache, base)
                        for k in ("keys", "values")
                    ]
                    checks[w] = dict(diff=mx.sum(out != ref).item(), kv=mx.sum(mx.stack(mismatch)).item(), ms=[])
                for i in range(4):
                    for w in list(checks)[:: (-1) ** i]:
                        checks[w]["ms"].append(round(run(w)[2], 3))
                print(json.dumps(dict(length=length, n=n, checks=checks)), flush=True)
        ref = {}
        for width in (1, 2, 3, 6, 7, 8, 16, 32, 64, 128, 256):
            y = m(mx.arange(width)[None], cache=copy.deepcopy(c))
            mx.eval(y)
            ref[width] = y
    prepare(m, attn=False)
    select(m, "mlp")
    for width, y in ref.items():
        out = m(mx.arange(width)[None], cache=copy.deepcopy(c))
        print(json.dumps(dict(mlp=width, diff=mx.sum(y != out).item())), flush=True)


if __name__ == "__main__":
    main()
