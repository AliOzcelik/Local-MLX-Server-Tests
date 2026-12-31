"""Paired verification trials with identical inputs, initial caches and random seeds."""

import argparse, copy, json, time
from free_bench import (
    TASKS,
    Native,
    ROOT,
    mx,
    wired_limit,
    make_prompt_cache,
    Drafter,
    generate,
    rewindable,
    make_sampler,
)
from verify_experiments import prepare, select


def main():
    p = argparse.ArgumentParser()
    p.add_argument("variants", nargs="+", choices="base mlp six hybrid raw combined optimized metal".split())
    p.add_argument("--tasks", nargs="+", choices=list(TASKS), default=["story", "anlat", "scene", "ingilizce"])
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--cap", type=int, default=64)
    p.add_argument("--temp", type=float, default=0)
    a = p.parse_args()
    if a.temp and "raw" in a.variants:
        p.error("raw requires greedy generation")
    mx.set_cache_limit(256 * 1024**2)
    e = Native(ROOT / "gemma-4-12B-NVFP4", step=512)
    m = e.model
    d = Drafter(m, ROOT / "gemma-4-12B-it-assistant", 4)
    eos = set(e.tok.eos_token_ids)
    sampler = make_sampler(temp=a.temp) if a.temp else None

    def configure(v):
        if "metal" in a.variants:
            from nvfp4_metal import switch

            switch(m, ("mlp", "attn", "head") if v == "metal" else ())
        select(m, {"hybrid": "both", "metal": "both", "combined": "mlp", "optimized": "both"}.get(v, v))

    def run(v, limit):
        configure(v)
        cache = rewindable(copy.deepcopy(base))
        if a.temp:
            mx.random.seed(268 + i)
        stats, out, lp = {}, [], []
        mx.synchronize()
        start = time.perf_counter()
        for token, y in generate(
            m,
            ids[-1:],
            cache,
            limit,
            context=ids,
            stats=stats,
            drafter=d,
            sampler=sampler,
            wide_copy=not a.temp,
            pad_to=6 if v in ("six", "combined", "optimized") else 8,
            raw_greedy=v == "raw",
        ):
            out.append(token)
            if v != "raw":
                lp.append(y[token].item())
            if token in eos:
                break
        mx.synchronize()
        dt = time.perf_counter() - start
        return dict(
            variant=v,
            task=name,
            seconds=dt,
            tps=round(len(out) / dt, 3),
            tokens=out,
            logp=lp,
            temp=a.temp,
            **stats
        )

    with wired_limit(m):
        prepare(m, attn=any(v in ("optimized", "hybrid", "metal") for v in a.variants))
        for layer in m.language_model.model.layers:
            layer.self_attn.narrow = True
        for i, name in enumerate(a.tasks):
            configure("hybrid" if "metal" in a.variants else "base")
            ids = e.encode([dict(role="user", content=TASKS[name])])
            base = make_prompt_cache(m)
            for j in range(0, len(ids) - 1, 512):
                m(mx.array(ids[j : min(j + 512, len(ids) - 1)])[None], cache=base)
                mx.eval([c.state for c in base])
                mx.clear_cache()
            if i == 0:
                for v in a.variants:
                    run(v, 10)
            for r in range(a.rounds):
                batch = [run(v, a.cap) for v in a.variants[:: -1 if (i + r) % 2 else 1]]
                ref = next(b for b in batch if b["variant"] == a.variants[0])
                for b in batch:
                    print(
                        json.dumps(
                            dict(b, trial=r, same=b["tokens"] == ref["tokens"], same_lp=b["logp"] == ref["logp"])
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
