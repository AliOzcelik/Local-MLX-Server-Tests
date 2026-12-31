"""The standard test for one local MLX model. Same steps, tasks and settings for every model.

    ./bilig standart MODEL [--adim kontrol motor ...] [--ek 2]    run the steps, then write OZET.md
    ./bilig standart MODEL --ozet                                 only rebuild OZET.md, e.g. after ratings.json
    ./bilig standart --tablo                                      compare every tested model in TABLO.md

A step that was stopped can be run again: finished engine tasks are kept. --ek starts a fresh record.
"""

import argparse, json, subprocess, sys, time
from pathlib import Path
from statistics import median
from scoring import read, score
from sunucu import DEFAULT, DRAFTS, LOG, running

BASE = Path(__file__).resolve().parent
OUT = BASE / "results/standart"
MERGEN = Path.home() / "Desktop/mergen/venv/bin/python"
STEPS = ["kontrol", "motor", "tahmin", "belge", "sunucu", "mergen"]
GROUPS = [("fast", "Kısa görev"), ("quality", "Mantık"), ("agent", "Araç"), ("coding", "Kod"), ("json", "Serbest JSON"),
          ("schema", "Şemalı JSON"), ("long-4096", "Uzun metin 4K"), ("long-8192", "Uzun metin 8K")]  # fmt: skip


def commands(model, folder):
    """Every command of a step, in order. {file name of the log: command}"""
    py, run = [sys.executable, "-B"], f"standart/{folder.name}"
    draft = DRAFTS.get(model, "-")
    drafting = ["--draft", draft, "--bits", "4", "--depth", "7"] if (BASE / "models" / draft / "SOURCE").exists() else []
    mergen = [str(MERGEN), "-B", "mergen_olc.py", "mlx", "--model", model, "--cikti", str(folder)]
    return dict(
        kontrol={"kontrol": [*py, "native_mlx.py", model, "--smoke", "--step", "512", "--cache", "--run", run + "-kontrol"]},
        motor={"motor": [*py, "native_mlx.py", model, "--step", "512", "--cache", "--run", run]},
        tahmin={"tahmin": [*py, "tahmin_olc.py", "--model", model, *drafting, "--cikti", str(folder)]},
        belge={"belge": [*py, "verify_belge.py", "--model", model, "--cikti", str(folder)]},
        sunucu={"sunucu": [*py, "sunucu_olc.py", "sunucu", "--cikti", str(folder)]},
        mergen={
            "mergen-1": [*mergen, "--n", "118", "--ek=-1"],
            "mergen-2": [*mergen, "--n", "118", "--ek=-2"],
            "mergen-hafiza": [*mergen, "--hafiza"],
        },
    )


def execute(model, folder, steps):
    state = folder / "adimlar.json"
    done = json.loads(state.read_text()) if state.exists() else {}
    plan, server = commands(model, folder), False
    try:
        for step in steps:
            if step == "mergen" and not MERGEN.exists():
                print("mergen: ~/Desktop/mergen yok, atlandı", flush=True)
                done[step] = "atlandı"
                continue
            if step in ("sunucu", "mergen") and not server:
                subprocess.run([sys.executable, "sunucu.py", "baslat", "--model", model], cwd=BASE, check=True)
                server = True
                if model == DEFAULT:  # Its projections are packed while idle. Measure the finished state.
                    for _ in range(60):
                        if "Packed Gemma" in LOG.read_text():
                            break
                        time.sleep(0.5)
            done[step] = "tamam"
            for name, command in plan[step].items():
                start = time.perf_counter()
                with (folder / f"{name}.log").open("w") as log:
                    code = subprocess.run(command, cwd=BASE, stdout=log, stderr=subprocess.STDOUT).returncode
                result = {0: "tamam", 3: "desteklenmiyor"}.get(code, f"hata, {name}.log dosyasına bak")
                print(f"{name}: {result} · {time.perf_counter() - start:.0f} sn", flush=True)
                if code:
                    done[step] = result
            state.write_text(json.dumps(done, ensure_ascii=False, indent=1))
            if step == "kontrol":
                # A model can load and still write nonsense, as Gemma 12B did without its NVFP4 scales.
                rows = [r for r in read(folder.with_name(folder.name + "-kontrol") / "raw.jsonl") if r["group"] != "cold"]
                right = sum(score(r, {})["score"] for r in rows)
                print(f"kontrol: {right:.0f}/{len(rows)} doğru", flush=True)
                if done[step] != "tamam" or not right:
                    sys.exit("Model temel kontrolden geçmedi. Diğer adımlara geçilmedi.")
    finally:
        if server:
            subprocess.run([sys.executable, "sunucu.py", "durdur"], cwd=BASE)
        state.write_text(json.dumps(done, ensure_ascii=False, indent=1))


def load(path):
    return json.loads(path.read_text()) if path.exists() else None


def summarize(model, folder):
    """{label: value} in table order. A missing value means the step was not run or not supported."""
    out = {"Model": model}
    # Keys include the answer text, so an answer rated in the first MLX round keeps its mark.
    ratings = {**(load(BASE / "results/native/ratings.json") or {}), **(load(folder / "ratings.json") or {})}
    rows = [r for r in read(folder / "raw.jsonl") if "steps" in r]
    if rows:
        cold = next(r for r in rows if r["group"] == "cold")
        memory = read(folder / "memory.jsonl")
        out["Ağırlık, GiB"] = round(cold["loaded"][0]["size"] / 2**30, 2)
        out["Tepe MLX belleği, GiB"] = round(max(m["mlx_peak"] for m in memory) / 2**30, 2) if memory else None
        speed = [r["steps"][0] for r in rows if r["group"] == "repeat"]
        out["Motor üretimi, token/sn"] = round(median(s["eval_count"] / s["eval_duration"] * 1e9 for s in speed), 1) if speed else None
        for key, label in GROUPS:
            marks = [score(r, ratings)["score"] for r in rows if r["id"].startswith(key + "-")]
            out[label] = f"{sum(marks):.0f}/{len(marks)}" if marks else None
        marks = [score(r, ratings)["score"] for r in rows if r["group"] == "turkish"]
        out["Türkçe, elle"] = None if not marks else "puanlanmadı" if None in marks else f"{2 * sum(marks):.0f}/{2 * len(marks)}"
        long = [r["steps"][0]["ms"] / 1000 for r in rows if r["id"].startswith("long-8192-")]
        if len(long) == 5:
            out["8K metin ilk / sonraki, sn"] = f"{long[0]:.1f} / {median(long[1:]):.2f}"
    for path in sorted(folder.glob(model + "-*.json")):
        x = load(path)
        out["Tahminli hızlanma, medyan"] = f"{median(r['fast'] / r['plain'] for r in x):.2f} kat ({x[0]['method']})"
        out["Tahminli çıktı aynı"] = f"{sum(r['same'] for r in x)}/{len(x)}"
    if x := load(folder / f"hesap-yeni-{model}.json"):
        out["Belge soruları"] = f"{sum(a['ok'] for a in x['answers'])}/{len(x['answers'])}"
        out["Belge yanıtı medyanı, sn"] = round(median(a["ms"] for a in x["answers"]) / 1000, 1)
    rows = read(folder / "sunucu.jsonl")
    for group, label in [("fast", "kısa"), ("agent", "araç"), ("coding", "kod"), ("long", "uzun metin"), ("talk", "sohbet")]:
        part = [r for r in rows if r["group"] == group]
        if part:
            ms = median([sum(s["ms"] for s in r["steps"]) for r in part][1:])
            out[f"Sunucu {label}, sonraki ms · doğru"] = f"{ms:.0f} · {sum(r['ok'] for r in part)}/{len(part)}"
    for r in rows:
        if r["group"] == "write":
            s = r["steps"][0]
            out[f"Sunucu {r['id']}, token/sn"] = round(s["eval_count"] / (s["ms"] - (s["first"] or 0)) * 1000, 1)
    runs = [x for i in (1, 2) if (x := load(folder / f"mlx-{i}.json"))]
    if runs:
        n = len(runs[0])
        out[f"Mergen doğru araç / {n}"] = " · ".join(str(sum(r["tool_ok"] for r in x)) for x in runs)
        out[f"Mergen tam doğru / {n}"] = " · ".join(str(sum(r["args_ok"] for r in x)) for x in runs)
        out[f"Mergen 10 sn içinde doğru / {n}"] = " · ".join(str(sum(r["args_ok"] and r["s"] <= 10 for r in x)) for x in runs)
        out["Mergen medyan, sn"] = " · ".join(f"{median(r['s'] for r in x):.2f}" for x in runs)
    if x := load(folder / "dogruluk.json"):  # answers judged by hand: is what the user was told right, and was the job done?
        def right(*kinds):
            parts = [[a for a in run if a["tur"] in kinds] for run in x["turlar"]]
            return " · ".join(f"{sum(a['dogru'] for a in p)}/{len(p)}" for p in parts)
        out["Mergen yanıtı gerçekten doğru"] = right("aracli", "aracsiz", "bilgi")
        out["Araç çağırınca doğru yanıt"] = right("aracli")
        out["Araç gerekirken çağırmayınca doğru yanıt"] = right("aracsiz")
        out["Araç gerektirmeyen bilgi sorusu"] = right("bilgi")
    if x := load(folder / "mlx-hafiza.json"):
        first = [median(r["ttft"] for r in x if r["changed"] == c) for c in (True, False)]
        out["Mergen ilk token, hafıza değişti / aynı, sn"] = f"{first[0]:.2f} / {first[1]:.2f}"
    return out


def table(columns):
    labels = list(dict.fromkeys(k for c in columns for k in c if k != "Model"))
    lines = ["| Ölçüm | " + " | ".join(c["Model"] for c in columns) + " |", "|:--|" + "--:|" * len(columns)]
    return "\n".join(lines + [f"| {k} | " + " | ".join("—" if c.get(k) is None else str(c[k]) for c in columns) + " |" for k in labels]) + "\n"


def main():
    p = argparse.ArgumentParser(prog="bilig standart")
    p.add_argument("model", nargs="?", choices=sorted(f.parent.name for f in (BASE / "models").glob("*/REVISION")))
    p.add_argument("--adim", nargs="+", choices=STEPS, default=STEPS)
    p.add_argument("--ek", default="", help="Aynı modelin yeni bir kaydı için ad eki")
    p.add_argument("--ozet", action="store_true")
    p.add_argument("--tablo", action="store_true")
    a = p.parse_args()
    if a.tablo:
        folders = [f.parent for f in sorted(OUT.glob("*/ozet.json"))]
        columns = [dict(load(f / "ozet.json"), Model=f.name) for f in folders]
        if not columns:
            sys.exit("Henüz tamamlanmış standart test yok.")
        (OUT / "TABLO.md").write_text("# Standart test karşılaştırması\n\n" + table(columns))
        return print(table(columns))
    if not a.model:
        p.error("model gerekli")
    folder = OUT / (a.model + (f"-{a.ek}" if a.ek else ""))
    folder.mkdir(parents=True, exist_ok=True)
    if not a.ozet:
        if running():
            sys.exit("Sunucu açık. İki model belleğe sığmaz. Önce: ./bilig sunucu durdur")
        execute(a.model, folder, [s for s in STEPS if s in a.adim])
    result = summarize(a.model, folder)
    (folder / "ozet.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    steps = load(folder / "adimlar.json") or {}
    notes = "\n".join(f"- {k}: {v}" for k, v in steps.items())
    (folder / "OZET.md").write_text(f"# {folder.name}\n\nSürüm: `{(BASE / 'models' / a.model / 'REVISION').read_text().strip()}`\n\n{notes}\n\n{table([result])}")
    print(table([result]))


if __name__ == "__main__":
    main()
