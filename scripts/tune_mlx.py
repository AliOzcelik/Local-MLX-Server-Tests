"""A/B tests for native MLX-LM. Keep the original tasks and vary one setting at a time."""

import gc
import mlx.core as mx
from mlx_lm.models.cache import can_trim_prompt_cache, make_prompt_cache
from bench import run_task, append, mem
from cases import suite
from scoring import score


def tune(engine, folder, label, mode="settings"):
    file = folder / "tuning.jsonl"
    eligible = can_trim_prompt_cache(make_prompt_cache(engine.model))
    ctx = 4096 if "Qwen 2B" in label else 8192
    tasks = [t for t in suite() if t["group"] == "long" and t["ctx"] == ctx]
    settings = [(2048, None, False), (2048, None, True), (512, None, True), (1024, None, True)]
    if "Gemma" in label:
        settings = [(512, None, True), (2048, None, True)]
    if label.startswith("Native Qwen"):
        settings.extend([(2048, 8, True), (2048, 4, True)])
    settings = [(*s, True) for s in settings]
    if mode == "wired":
        settings = [(2048, None, True, False), (2048, None, True, True), (512, None, True, True)]
    # Reverse the second pass to limit order effects.
    for i in range(2):
        for step, kv, prefix, wired in settings if not i else reversed(settings):
            engine.step, engine.kv, engine.cache = step, kv, prefix
            engine.wired = wired
            engine.prefix = None
            gc.collect()
            mx.clear_cache()
            mx.reset_peak_memory()
            if mem()["pressure"] >= 4:
                raise RuntimeError("Kritik bellek baskısı")
            results = []
            for t in tasks:
                steps = run_task(None, t, engine.chat)
                s = steps[0]
                results.append(
                    dict(
                        id=t["id"],
                        ms=s["ms"],
                        first=s["first"],
                        text=s["text"],
                        kv_bytes=s["kv_bytes"],
                        cached=s["prompt_eval_cached_count"],
                        tokens=s["prompt_eval_count"],
                        score=score(dict(id=t["id"], steps=steps), {})["score"],
                    )
                )
            row = dict(
                model=label,
                ctx=ctx,
                step=step,
                kv=kv,
                prefix=prefix,
                wired=wired,
                iteration=i,
                can_trim=eligible,
                results=results,
                peak_bytes=mx.get_peak_memory(),
            )
            append(file, row)
            print(
                step,
                kv,
                prefix,
                wired,
                i,
                sum(r["score"] for r in results),
                round(sum(r["ms"] for r in results)),
                results[0]["kv_bytes"],
                flush=True,
            )
