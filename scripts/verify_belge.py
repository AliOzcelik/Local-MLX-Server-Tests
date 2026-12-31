"""Run a 20-question document set through the same code path as ./bilig belge."""

import argparse, json, re, sys, time
from pathlib import Path
from types import SimpleNamespace
from cases import belge as eski, belge2 as yeni
from belge import MODELS, answer, task


def passed(text, patterns):
    # An answer that corrects itself first showed the user a wrong number.
    return all(re.search(p, text, re.I) for p in patterns) and not re.search("düzeltme", text, re.I)


def main(model, name, folder):
    from bench import mem
    from native_mlx import Native, ROOT, wired_limit, mx

    cases = dict(eski=eski, yeni=yeni)[name]
    args = SimpleNamespace(baglam=8192, yanit=512)
    if mem()["pressure"] >= 4:
        sys.exit("Kritik bellek baskısı")
    engine = Native(ROOT / model, step=512, cache=True)
    t = task(cases.DOCUMENT, "", args)
    ids = engine.encode([dict(role="user", content=t["prompt"])])
    start = time.perf_counter()
    with wired_limit(engine.model):
        engine.cached(t, ids)
    out = dict(model=model, set=name, tokens=len(ids), prepare_ms=round(1000 * (time.perf_counter() - start)), answers=[])
    for i, (kind, q, patterns, reference) in enumerate(cases.QUESTIONS):
        r = answer(engine, cases.DOCUMENT, q, args)
        ok = passed(r["text"], patterns) and not r["cut"]
        out["answers"].append(dict(id=i + 1, kind=kind, question=q, reference=reference, ok=ok, **r))
        print(i + 1, "✓" if ok else "✗", kind, "|", reference, "|", r["text"].replace("\n", " ")[:230], "|", r["calcs"], f"{r['ms']:.0f} ms", flush=True)
    out.update(peak_bytes=mx.get_peak_memory(), mem=mem())
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"hesap-{name}-{model}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(out["model"], name, sum(a["ok"] for a in out["answers"]), "/", len(cases.QUESTIONS), out["tokens"], "token, hazırlık", out["prepare_ms"], "ms", out["mem"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--hizli", action="store_true")
    p.add_argument("--set", choices=["eski", "yeni"], default="yeni")
    p.add_argument("--model", help="models/ altındaki klasör adı. Verilmezse ./bilig belge ile aynı model.")
    p.add_argument("--cikti", type=Path, default=Path(__file__).resolve().parent / "results/belge", help="Kayıt klasörü")
    a = p.parse_args()
    main(a.model or MODELS[a.hizli], a.set, a.cikti)
