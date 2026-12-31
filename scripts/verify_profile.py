"""Standalone synchronized microbenchmarks. Component times are estimates, not additive."""

import copy, json, statistics, time
from native_mlx import Native, ROOT, mx, wired_limit, make_prompt_cache
from tahmin import rewindable


def measure(f):
    samples = []
    for _ in range(6):
        mx.synchronize()
        start = time.perf_counter()
        mx.eval(f())
        mx.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    return round(statistics.median(samples[1:]), 3)


def main():
    mx.set_cache_limit(256 * 1024**2)
    e = Native(ROOT / "gemma-4-12B-NVFP4", step=512)
    m = e.model
    layers = m.language_model.model.layers
    emb = m.language_model.model.embed_tokens
    with wired_limit(m):
        c = rewindable(make_prompt_cache(m))
        mx.eval(m(mx.arange(128)[None], cache=c))
        for width in (1, 2, 3, 4, 5, 6, 7, 8, 16, 32):
            x = mx.arange(width)[None]
            h = mx.random.normal((1, width, 3840)).astype(
                emb.scales.dtype if emb.scales.dtype == mx.float16 else mx.bfloat16
            )
            logits = m(x, cache=copy.deepcopy(c))
            mx.eval(h, logits)

            def verify():
                y = m(x, cache=copy.deepcopy(c))
                lp = y - mx.logsumexp(y, axis=-1, keepdims=True)
                return mx.argmax(lp, axis=-1), lp

            row = dict(width=width, full=measure(verify), dtype=str(logits.dtype))
            if width in (1, 2, 8, 32):
                h = h.astype(logits.dtype)
                mx.eval(h)

                def mlp():
                    y = h
                    for layer in layers:
                        y = layer.mlp(y)
                    return y

                def projections():
                    q = []
                    for layer in layers:
                        a = layer.self_attn
                        q.extend([a.q_proj(h), a.k_proj(h)])
                        if hasattr(a, "v_proj") and a.v_proj is not None:
                            q.append(a.v_proj(h))
                    return q

                def norm():
                    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                    return lp, mx.argmax(lp, axis=-1)

                row.update(
                    mlp=measure(mlp),
                    qkv=measure(projections),
                    head=measure(lambda: emb.as_linear(h)),
                    normalize=measure(norm),
                    argmax=measure(lambda: mx.argmax(logits, axis=-1)),
                )
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
