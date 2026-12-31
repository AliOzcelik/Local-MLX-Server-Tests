"""Generate a Turkish comparison report, plus machine-readable per-case results."""

from pathlib import Path
from statistics import median
from scoring import TASKS, read, score
import json, sys, math


def med(xs):
    v = [x for x in xs if x is not None]
    return median(v) if v else None


def fmt(x, n=0):
    return "—" if x is None else f"{x:.{n}f}".replace(".", ",")


def rate(s):
    if s.get("eval_duration"):
        return 1e9 * s["eval_count"] / s["eval_duration"]


def name(m):
    return (
        m.replace("qwen3.5:", "Qwen ")
        .replace("gemma4:", "Gemma ")
        .replace("ornith-1.5:", "Ornith ")
        .replace("b-it-qat", "B QAT")
        .replace("b-mlx", "B MLX")
        .replace("e4B", "E4B")
        .replace("9b", "9B")
    )


def report(path):
    ratings = json.loads((path / "ratings.json").read_text()) if (path / "ratings.json").exists() else {}
    mem = {}
    for x in read(path / "memory.jsonl"):
        if x["model"] not in mem:
            mem[x["model"]] = x
            x["delta"] = 0
        y = mem[x["model"]]
        y["delta"] += x["end"]["swap"] - x["start"]["swap"]
        y["peak_pressure"] = max(y["peak_pressure"], x["peak_pressure"])
    raw = read(path / "raw.jsonl")
    models = list(dict.fromkeys(r["model"] for r in raw))
    last = {(r["model"], r["id"]): r for r in raw}
    # For a resumed run retain the original cold-start measurement.
    for r in reversed(raw):
        if r["group"] == "cold" and "steps" in r:
            last[r["model"], r["id"]] = r
    data = {m: [r for (k, _), r in last.items() if k == m] for m in models}
    scores = {m: {r["id"]: score(r, ratings) for r in data[m] if r["id"] in TASKS} for m in models}
    (path / "scores.json").write_text(json.dumps(scores, ensure_ascii=False, indent=2) + "\n")
    out = ["# Bilig · Yerel model karşılaştırması", ""]

    def note(x):
        out.extend([x, ""])

    def table(headers, rows):
        out.append("| " + " | ".join(headers.split("/")) + " |")
        out.append("|:---|" + "---:|" * headers.count("/"))
        for row in rows:
            out.append("| " + " | ".join(map(str, row)) + " |")
        out.append("")

    def group(m, k):
        return [s for i, s in scores[m].items() if i.startswith(k + "-")]

    def count(g):
        return sum(s["score"] or 0 for s in g)

    def complete(g, n=5):
        return len(g) == n and all(s["score"] is not None for s in g)

    def total(g, n=5, factor=1):
        return (
            f"{count(g)*factor:g}/{n*factor}"
            if complete(g, n)
            else f"— ({sum(s['score'] is not None for s in g)}/{n})"
        )

    def timing(g, k="ms", success=False):
        return med(s.get(k) for s in g if not success or s["score"] == 1)

    def general(m):
        return group(m, "fast") + group(m, "quality")

    def agg(m):
        if "qat" in m or "ornith" in m:
            return 0
        return (
            max([x["size"] for r in data[m] for x in r.get("loaded", []) if x.get("size")] or [0])
            / 2**30
        )

    def priority(m, k):
        g = general(m) if k == "balance" else group(m, k)
        if not complete(g, 10 if k == "balance" else 5):
            return (1, 0, 0)
        return (0, -count(g), timing(g, "first" if k == "turkish" else "ms", k == "fast") or 1e9)

    def order(k):
        return sorted(models, key=lambda m: priority(m, k))

    def extra(g):
        return sum(bool(s.get("extra")) for s in g)

    def errors(m):
        return sum("error" in r for r in data[m])

    def cut(m):
        return sum(bool(s.get("cut")) for s in scores[m].values())

    sessions = read(path / "sessions.jsonl")
    note(
        f"{len(models)} model veya motor seçeneği · {sum(len(v) for v in scores.values())} puanlanan görev kaydı · {sum(errors(m) for m in models)} istek hatası. Her aday için 45 farklı görev koşulu, bir soğuk istek ve beş tekrar planlandı. Araçlar simülasyondur."
    )
    note(
        "Bu bir ön elemedir. Beş örnekte bir hata sonucu 20 yüzde puanı değiştirir. Süreler milisaniye cinsinden medyandır. İlk yanıt ilk görünür metindir. Eksik bir grup kazanamaz. Süre sınırına veya token sınırına takılan görevler başarısız sayılır."
    )
    winners = {}
    for k, label in [
        ("fast", "Hız"),
        ("quality", "Kalite"),
        ("balance", "Dengeli"),
        ("turkish", "Türkçe"),
        ("agent", "Mergen"),
        ("json", "Serbest JSON"),
        ("schema", "Şemalı JSON"),
        ("coding", "Kod"),
        ("long-4096", "Kısa tablo"),
        ("long-8192", "Uzun tablo"),
    ]:
        opts = []
        for m in order(k):
            g = general(m) if k == "balance" else group(m, k)
            if not complete(g, 10 if k == "balance" else 5) or count(g) == 0:
                continue
            if k == "fast" or k.startswith("long"):
                if count(g) < 4.75:
                    continue
            if k in ("json", "schema") and not all(s.get("schema") for s in g):
                continue
            if k == "turkish" and count(g) < 4.5:
                continue
            if k == "agent" and extra(g):
                continue
            if (
                k == "balance"
                and count(g) < max(count(general(x)) for x in models if complete(general(x), 10)) - 0.3
            ):
                continue
            opts.append(m)
        if k == "turkish":
            opts.sort(key=lambda m: timing(group(m, k), "first") or 1e9)
        if k == "balance" and opts and all(agg(m) for m in opts):
            best = min(timing(general(m)) or 1e9 for m in opts)
            opts.sort(
                key=lambda m: (
                    (0, agg(m) or 1e9)
                    if (timing(general(m)) or 1e9) <= best * 1.05
                    else (1, timing(general(m)) or 1e9)
                )
            )
        winners[label] = opts[0] if opts else None
    (path / "leaders.json").write_text(json.dumps(winners, ensure_ascii=False, indent=2) + "\n")
    note("## Ön eleme liderleri")
    table("Profil/Aday", [(k, name(v) if v else "Eşiği geçen yok") for k, v in winners.items()])
    note(
        "Uzun tablo lideri yalnızca ölçülen girdilerdeki doğruluğu ve süreyi gösterir. Kalıcı swap artışı ve daha uzun girdiler ayrıca doğrulanmadan maksimum bağlam sonucu çıkarılamaz."
    )
    critical = [name(m) for m in models if mem.get(m, {}).get("peak_pressure", 0) >= 4]
    if critical:
        note(
            "Kritik sistem bellek baskısı görülen oturumlar — "
            + ", ".join(critical)
            + ". Bu oturumların hız sonuçları günlük kullanım için tek başına yeterli değildir."
        )
    for k, title, desc in [
        (
            "fast",
            "1 · Hız",
            "Beş kısa görevde %95 eşiği için 5/5 gerekir. Başarılı süre yalnızca doğru yanıtların medyanıdır.",
        ),
        (
            "quality",
            "2 · Kalite",
            "Sayısal işlem, sıralama, mantık, talimat takibi ve zaman hesabında kısa cevap anahtarı kullanıldı. Büyük harf, baştaki ve sondaki basit noktalama dışında tam eşleşme aranır. Anlamca doğru ama farklı biçimdeki yanıtlar puan kaybedebilir.",
        ),
        (
            "balance",
            "3 · Dengeli",
            "Hız ve kalite görevleri birlikte değerlendirilir. En iyi doğruluğun 3 yüzde puanı içindekilerden en hızlısı seçilir. %5 içinde kalan sürelerde karşılaştırılabilir bellek ölçümü varsa daha küçük model belleği tercih edilir.",
        ),
        (
            "turkish",
            "4 · Türkçe sohbet",
            "Türkçe yanıtlar model adı göstermeyen listede asistan tarafından 0–2 puanlandı. Bu puanlar özneldir. Yanlış bilgi veya anlam kaybı 0, kısmen doğru 1, doğru, doğal ve talimata uygun 2. En az 9/10 alanlar arasında ilk görünür metin süresi belirleyicidir.",
        ),
        (
            "agent",
            "5 · Mergen",
            "İki tekil okuma, eksik cihazı sorma, araçsız selam ve koşullu iki okuma. Yanlış veya zamansız çağrı adayı eler. Araç süresi ilk çağrının alınmasına kadardır.",
        ),
    ]:
        note("## " + title)
        note(desc)
        if critical and k in ("fast", "balance", "quality"):
            note("Sistem en az bir kez kritik bellek baskısı bildirdi — " + ", ".join(critical) + ".")
        rows = []
        for m in order(k):
            g = general(m) if k == "balance" else group(m, k)
            row = [
                name(m),
                total(g, 10 if k == "balance" else 5, 2 if k == "turkish" else 1),
                fmt(timing(g, "first")),
                fmt(timing(g)),
            ]
            if k == "fast":
                row.append(fmt(timing(g, success=True)))
            if k == "balance":
                row.append(fmt(agg(m) or None, 2))
            if k == "agent":
                row.extend([fmt(timing(g, "tool")), extra(g)])
            rows.append(row)
        table(
            "Model/Puan/İlk metin/Görev"
            + dict(
                fast="/Doğru görev", balance="/Model GiB", agent="/İlk araç/Hatalı çağrı içeren görev"
            ).get(k, ""),
            rows,
        )
    note("## 6 · JSON")
    note(
        "Aynı beş girdi iki modda denendi. Şema tüm görevlerde geçerli olmalı. Tam doğru sayılmak için tüm alanlar ve değerler beklenen nesne ile eşleşmeli. Markdown kod çitini kaldırınca alınan sonuç ayrı bir tanı ölçüsüdür ve puana katılmaz."
    )
    for k, title in [("json", "Serbest üretim"), ("schema", "API şeması açık")]:
        note("### " + title)
        rows = []
        for m in order(k):
            g = group(m, k)
            rows.append(
                [
                    name(m),
                    sum(bool(s.get("valid")) for s in g),
                    sum(bool(s.get("schema")) for s in g),
                    total(g),
                    sum(bool(s.get("unfenced")) for s in g),
                    fmt(timing(g)),
                ]
            )
        table("Model/Geçerli/Şemaya uygun/Tam doğru/Çit kaldırılırsa/Görev", rows)
    note("## 7 · Kod")
    note(
        "Üç Python ve iki TypeScript görevinde yalnızca tek bir dönüş ifadesi istendi. Doğru biçim ve tüm örnek testlerden ilk seferde geçme birlikte aranır. TypeScript için JavaScript ile ortak sayısal ifade alt kümesi kullanılır. Başta return varsa kaldırıldıktan sonraki toplam ayrıca verilir ve puana katılmaz. Bu ölçüm proje düzeyinde kod yazma yeteneğini göstermez."
    )
    rows = []
    for m in order("coding"):
        g = group(m, "coding")
        rows.append(
            [
                name(m),
                total(g),
                total([s for i, s in scores[m].items() if i in ["coding-0", "coding-1", "coding-4"]], 3),
                total([s for i, s in scores[m].items() if i in ["coding-2", "coding-3"]], 2),
                sum(bool(s.get("without_return")) for s in g),
                fmt(timing(g)),
            ]
        )
    table("Model/Toplam/Python/TypeScript/return kaldırılırsa/Görev", rows)
    note("## 8 · Uzun bağlam")
    note(
        "Baştan, ortadan, sondan, iki noktadan ve eksik kayıttan sorgu. Aynı tabloyu paylaşan son dört istekte önbellek kullanılabilir. İlk sorgu ve sonraki dört sorgu ayrıdır. Başlıktaki değer Ollama için istenen bağlam kapasitesidir. MLX bazı uzun isteklerde 4096 kapasite bildirirken 4300 üzeri girdi tokenı ölçtü. Kesilme olasılığı dışlanmadı. Ölçülen girdi tokenı modelden modele değişir."
    )
    for ctx in (4096, 8192):
        k = f"long-{ctx}"
        note("### " + str(ctx))
        rows = []
        for m in order(k):
            g = group(m, k)
            toks = [s["tokens"] for s in g if s.get("tokens")]
            rows.append(
                [
                    name(m),
                    total(g),
                    f"{min(toks)}–{max(toks)}" if toks else "—",
                    fmt(g[0]["ms"] if g else None),
                    fmt(timing(g[1:])),
                    fmt(timing(g[1:], "cached")),
                ]
            )
        table("Model/Başarı/Girdi tokenı/İlk sorgu/Devam/Önbellekten token", rows)
    note("## Çalışma koşulları")
    note(
        "Model GiB sütunu Ollama için örneklenen en yüksek model tahsisini, Native için yükleme sonrası MLX aktif belleğini gösterir. Bu iki sayı farklı yöntemlerle ölçülür. Toplam RAM tüketimi değildir. GGUF paketlerinde Ollama, ağırlık boyutunun çok altında değerler bildirebildiğinden bu alan boş bırakıldı. Swap farkı model yüklenmeden önceki ve model bırakıldıktan sonraki sistem değerlerinin farkıdır. Diğer uygulamalar da bu sayıyı etkiler. Baskı sütunu bir saniyelik örneklerde görülen en yüksek düzeydir."
    )
    rows = []
    for m in models:
        v = mem.get(m)
        cold = next((r["steps"][0] for r in data[m] if r["group"] == "cold" and "steps" in r), {})
        rep = [r["steps"][0] for r in data[m] if r["group"] == "repeat" and "steps" in r]
        rows.append(
            [
                name(m),
                fmt(cold.get("ms")),
                fmt(med(rate(s) for s in rep), 1),
                fmt(agg(m) or None, 2),
                fmt(v["delta"] / 1024 if v else None, 2),
                {1: "normal", 2: "uyarı", 4: "kritik"}.get(v["peak_pressure"] if v else None, "—"),
                cut(m),
                errors(m),
            ]
        )
    table("Model/Soğuk ms/Üretim tok·s⁻¹/Model GiB/Δ swap GiB/Baskı/Kesik/Hata", rows)
    note(
        "Üretim hızı aynı sayma isteğinin beş tekrarındaki API üretim hızının medyanıdır. Yanıtın doğruluğunu ölçmez. Düşünme kapalı, sıcaklık 0, tohum 42, tek istek, çıktı sınırı kodda 1024, diğerlerinde 128 token. Eksik grup ayrı bir oturumda tamamlandıysa swap farkları toplanır."
    )
    note("### Girdi işleme ve gecikme")
    note(
        "İlk tablo sorgularında önbellekten gelmeyen girdi tokenları üzerinden yaklaşık hız. Farklı uzunluktaki görevlerin tümü için p95, isteklerin %95’inin tamamlandığı süreyi gösterir. Yükleme ve sayma tekrarları hariçtir."
    )
    rows = []
    for m in models:
        ts = sorted(v["ms"] for v in scores[m].values() if v.get("ms") is not None)
        rates = []
        for k in ["long-4096-0", "long-8192-0"]:
            s = last.get((m, k), {}).get("steps", [{}])[0]
            duration = s.get("prompt_eval_duration")
            rates.append(
                fmt(
                    (
                        (s["prompt_eval_count"] - (s.get("prompt_eval_cached_count") or 0))
                        * 1e9
                        / duration
                        if duration
                        else None
                    ),
                    1,
                )
            )
        rows.append(
            [name(m), *rates, len(ts), fmt(ts[math.ceil(0.95 * len(ts)) - 1] if len(ts) >= 20 else None)]
        )
    table("Model/Kısa tablo tok·s⁻¹/Uzun tablo tok·s⁻¹/Görev sayısı/p95 ms", rows)
    if any(m.startswith("Native ") for m in models):
        note(
            "Native satırları doğrudan Python ve MLX-LM ile ölçüldü. +prefix ortak tabloyu bir kez işleyip sonraki sorular için durumunu kopyalar. +wired bu işlem sırasında da ağırlıkları bellekte sabit tutar. P512 girdiyi 512 tokenlık parçalarla işler. İlk görünür metin ve görev süresi duvar saatinden ölçülür. Native girdi hızı ilk tokena kadar geçen süreyi, üretim hızı MLX-LM sayacını kullanır. Şema dizini hazırlığı bir kez yapılıp ayrıca kaydedilir. Aynı istemler farklı sohbet şablonları ve tokenizasyonlarla işlendi."
        )
    if any("llama.cpp" in m for m in models):
        note(
            "llama.cpp için bağlam sabit 8192, Flash Attention açık, batch 1024, ubatch 512 ve tek yuva kullanıldı. Soğuk süre sunucunun başlamasını içerir. Sohbet şablonları ve önbellek davranışı farklı olabildiği için karşılaştırma uygulama düzeyindedir."
        )
    for s in sessions:
        note(
            f'Oturum {s["start"][:19]} · {s["version"].get("version") if isinstance(s["version"],dict) else s["version"]} · {s["power"].splitlines()[0]}'
        )
    note(
        "[İstek kayıtları](raw.jsonl) · [Görev puanları](scores.json) · [Bellek](memory.jsonl) · [Oturumlar](sessions.jsonl)"
    )
    (path / "RAPOR.md").write_text("\n".join(out) + "\n")
    from dashboard import generate

    generate(path, models, scores, last, "\n".join(out), name)
    print(winners)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
