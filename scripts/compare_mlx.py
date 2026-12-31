"""Rebuild a combined comparison without writing into the original run."""

from pathlib import Path
import json
from collections import defaultdict
from statistics import median
from report import report, rate, name, fmt
from scoring import read

ROOT = Path(__file__).resolve().parent / "results"
OLD, NEW, OUTPUT = ROOT / "ilk", ROOT / "native", ROOT / "karsilastirma"


def rebuild():
    OUTPUT.mkdir(exist_ok=True)
    for f in ("raw.jsonl", "memory.jsonl", "sessions.jsonl"):
        records = read(OLD / f) + read(NEW / f)
        (OUTPUT / f).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    ratings = {}
    for d in [OLD, NEW]:
        if (d / "ratings.json").exists():
            ratings.update(json.loads((d / "ratings.json").read_text()))
    (OUTPUT / "ratings.json").write_text(json.dumps(ratings, indent=2))
    report(OUTPUT)
    scores = json.loads((OUTPUT / "scores.json").read_text())
    records = read(OUTPUT / "raw.jsonl")
    old_digest = {r["digest"]: r["model"] for r in read(OLD / "raw.jsonl")}
    models = {r["model"]: r["digest"] for r in read(NEW / "raw.jsonl")}
    throughput = defaultdict(list)
    for r in records:
        if r["group"] == "repeat":
            throughput[r["model"]].append(rate(r["steps"][0]))
    text = [
        "# MLX-LM ile önceki turun karşılaştırması",
        "",
        "Süreler milisaniye, üretim hızları token/sn. Okun solu önceki Ollama, sağı doğrudan MLX-LM. Aynı ağırlıklar Ollama manifest özetiyle eşleştirildi. Şablon, örnekleme uygulaması, önbellek ve çalışma anındaki sistem yükü farklı olabilir. Ölçümler uygulama düzeyindedir.",
        "",
        "## Aynı ağırlıklar",
        "",
        "| Model | Üretim | Kısa görev | Uzun tablo ilk | Uzun tablo devam | Uzun doğru / 5 | Araç / 5 | Şemalı JSON / 5 |",
        "|:--|--:|--:|--:|--:|--:|--:|--:|",
    ]

    def count(m, p):
        v = [x["score"] for k, x in scores[m].items() if k.startswith(p + "-")]
        return sum(v) if len(v) == 5 and None not in v else None

    def get(m, p):
        return [s for k, s in sorted(scores[m].items()) if k.startswith(p + "-")]

    def metrics(m):
        ls = get(m, "long-8192")
        fs = get(m, "fast")
        return [
            fmt(median(throughput[m]), 1) if throughput[m] else "—",
            fmt(median(x["ms"] for x in fs)) if len(fs) == 5 else "—",
            fmt(ls[0]["ms"]) if ls else "—",
            fmt(median(x["ms"] for x in ls[1:])) if len(ls) == 5 else "—",
            fmt(count(m, "long-8192")),
            fmt(count(m, "agent")),
            fmt(count(m, "schema")),
        ]

    for m, digest in models.items():
        old = old_digest.get(digest)
        if old:
            pairs = [x + " → " + y for x, y in zip(metrics(old), metrics(m))]
            text.append("| " + name(m) + " | " + " | ".join(pairs) + " |")
    text += [
        "",
        "## Native yapılandırmalar",
        "",
        "Ağırlıklar ve MLX tepe tahsisi GiB cinsindendir. Tepe değeri Python ve macOS'un tüm belleğini kapsamaz. Şema için token dizini bir kez oluşturulur. Bu hazırlık süresi JSON gecikmesine dahil edilmedi.",
        "",
        "| Model | Ağırlık GiB | MLX tepe GiB | Üretim | Kalite / 5 | Türkçe / 10 | Araç / 5 | Şema / 5 | Kod / 5 | Uzun / 5 | Şema hazırlığı ms |",
        "|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    memory = {r["model"]: r for r in read(NEW / "memory.jsonl") if r.get("schema_setup_ms")}
    for m in models:
        if m not in memory:
            continue
        v = memory[m]
        loaded = next(r["loaded"][0]["size"] for r in records if r["model"] == m and r.get("loaded"))
        values = [m, fmt(loaded / 2**30, 2), fmt(v["mlx_peak"] / 2**30, 2), metrics(m)[0]]
        for p in ["quality", "turkish", "agent", "schema", "coding", "long-8192"]:
            n = count(m, p)
            values.append(fmt(n * (2 if p == "turkish" else 1) if n is not None else None))
        text.append("| " + " | ".join(values + [fmt(v["schema_setup_ms"])]) + " |")
    text += [
        "",
        "## Önbellek ve girdi işleme",
        "",
        "Qwen 2B için 205, diğer modeller için 430 satırlık tabloda beş soru en az iki tur çalıştırıldı. İlk isteğe ortak metnin işlenmesi dahildir. Her turun ilk istek süresi ayrı verilir. Sabitleme, ortak metin işlenirken ağırlıkların bellekte tutulmasıdır. Devam sütunu tüm turlardaki sonraki sorguların medyanıdır. Ayarlar her taramanın ikinci turunda ters sırada çalışır. KV sütunu ilk yanıt sonrasında modeldeki önbellek nesnelerinin toplamını verir. Qwen'in tekrarlayan katmanları da bu sayıya dahildir. Turlar aynı soruları kullandığı için doğruluk bağımsız soru sayısı anlamına gelmez.",
        "",
        "| Model | Adım | KV | Ortak metin | Sabitleme | İlk ms (her tur) | Devam ms | Beş soru ms | KV MiB | Doğru |",
        "|:--|--:|--:|:--|:--|--:|--:|--:|--:|--:|",
    ]
    groups = defaultdict(list)
    for row in read(NEW / "tuning.jsonl"):
        groups[(row["model"], row["step"], row["kv"], row["prefix"], row.get("wired", False))].append(row["results"])
    for (m, step, kv, prefix, wired), runs in groups.items():
        vals = [
            m,
            str(step),
            str(kv or "Varsayılan"),
            "Önbellekte" if prefix else "Yeniden işle",
            "Açık" if wired else "Kapalı",
            " / ".join(fmt(r[0]["ms"]) for r in runs),
            fmt(median(s["ms"] for r in runs for s in r[1:])),
            fmt(median(sum(s["ms"] for s in r) for r in runs)),
            fmt(median(r[0]["kv_bytes"] for r in runs) / 2**20, 1),
            f"{sum(s['score'] for r in runs for s in r):g}/{sum(map(len,runs))}",
        ]
        text.append("| " + " | ".join(vals) + " |")
    text += [
        "",
        "[Tüm kategoriler](RAPOR.md) · [Etkileşimli sonuçlar](index.html) · [Ayar denemeleri](../native/tuning.jsonl)",
    ]
    (OUTPUT / "MLX.md").write_text("\n".join(text) + "\n")


if __name__ == "__main__":
    rebuild()
