"""Plain decoding against prompt lookup on the same prompts, same cache state, alternating order."""

import argparse, copy, json, time
from pathlib import Path
from native_mlx import Native, BASE, ROOT
import mlx.core as mx
from mlx_lm.generate import generate_step, wired_limit
from mlx_lm.models.cache import KVCache, RotatingKVCache, make_prompt_cache
from bench import mem
from tahmin import generate, rewindable

CODE = '''def ortalama(sayilar):
    toplam = 0
    for s in sayilar:
        toplam = toplam + s
    return toplam / len(sayilar)

def en_buyuk(sayilar):
    sonuc = sayilar[0]
    for s in sayilar:
        if s > sonuc:
            sonuc = s
    return sonuc
'''
NOTE = (
    "Toplantı 14 Mart Cuma günü saat 10.30'da Ankara ofisinde yapıldı. Ayşe Demir bütçenin 240 bin lira olduğunu, "
    "Mehmet Kaya ise teslim tarihinin 2 Mayıs'a ertelendiğini söyledi. Yeni sunucu 18 Mart'ta kurulacak. "
    "Test ekibi her salı günü rapor gönderecek. Bir sonraki toplantı 28 Mart'ta İzmir'de olacak."
)
ROWS = "\n".join(f"Kayıt {i}: sensör T-{100 + i * 7}, sıcaklık {15 + i * 5 % 17} derece, durum {'normal' if i % 4 else 'uyarı'}, konum Kat {i % 6 + 1}" for i in range(1, 91))
TASKS = {
    "sohbet": "Bir kedinin neden mırladığını birkaç cümleyle açıkla.",
    "anlat": "Gökyüzünün neden mavi göründüğünü bir paragrafta anlat.",
    "mektup": "Komşuma gürültü için kısa ve nazik bir not yaz.",
    "tarif": "Mercimek çorbasının yapılışını kısaca anlat.",
    "ingilizce": "Explain in a short paragraph why ships float.",
    "ozet": NOTE + "\n\nBu notu üç maddede özetle.",
    "duzenleme": CODE + "\nen_buyuk fonksiyonunun adını maksimum yap ve kodun tamamını yaz. Yalnızca kodu ver.",
    "json": NOTE + '\n\nKişileri ve tarihleri {"kisiler": [{"ad": "", "soz": ""}], "tarihler": [{"tarih": "", "olay": ""}]} biçiminde JSON olarak yaz.',
    "alinti": ROWS + "\n\nDurumu uyarı olan ilk 6 kaydı satırın tamamıyla aynen yaz.",
}


def run(engine, ids, base, method, cap, block, drafter=None, depth=5):
    cache, stats = copy.deepcopy(base), {}
    eos, out, first = set(engine.tok.eos_token_ids), [], None
    start = time.perf_counter()
    if method != "plain":
        source = generate(engine.model, ids[-1:], rewindable(cache), cap, context=ids, stats=stats, block=block, drafter=drafter if method == "draft" else None, depth=depth)
    else:
        source = generate_step(mx.array(ids[-1:]), engine.model, max_tokens=cap, prompt_cache=cache)
    lps = []
    for t, lp in source:
        t = int(t)
        first = first or time.perf_counter()
        if t in eos:
            break
        out.append(t)
        lps.append(lp)
    return dict(lps=lps, tokens=out, tps=len(out) / (time.perf_counter() - start), **stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gemma-4-12B-NVFP4")
    p.add_argument("--cap", type=int, default=120)
    p.add_argument("--block", type=int, default=8)
    p.add_argument("--draft", help="models/ altındaki taslak model")
    p.add_argument("--bits", type=int, help="Taslağı bu kadar bite sıkıştır")
    p.add_argument("--depth", type=int, default=5)
    p.add_argument("--tasks", nargs="+", default=list(TASKS))
    p.add_argument("--cikti", type=Path, default=BASE / "results/tahmin", help="Kayıt klasörü")
    a = p.parse_args()
    print(mem(), flush=True)
    engine = Native(ROOT / a.model, step=512)
    if any(type(c) not in (KVCache, RotatingKVCache) for c in make_prompt_cache(engine.model)):
        # The server also turns speculation off for these, see sunucu.py.
        print("Bu modelin önbelleği geri sarılamıyor, tahminli üretim kullanılamaz.")
        raise SystemExit(3)
    drafter = None
    if a.draft:
        from taslak import Drafter

        drafter = Drafter(engine.model, ROOT / a.draft, a.bits)
    fast_way = "draft" if drafter else "lookup"
    rows = []
    with wired_limit(engine.model):
        for i, name in enumerate(a.tasks):
            ids = engine.encode([dict(role="user", content=TASKS[name])])
            base = make_prompt_cache(engine.model)
            for j in range(0, len(ids) - 1, 512):
                engine.model(mx.array(ids[j : min(len(ids) - 1, j + 512)])[None], cache=base)
                mx.eval([c.state for c in base])
            mx.clear_cache()
            order = ["plain", fast_way][:: -1 if i % 2 else 1]
            r = {m: run(engine, ids, base, m, a.cap, a.block, drafter, a.depth) for m in order}
            plain, fast = r["plain"], r[fast_way]
            same = plain["tokens"] == fast["tokens"]
            split = next((k for k, (x, y) in enumerate(zip(plain["tokens"], fast["tokens"])) if x != y), None)
            rows.append(dict(task=name, prompt=len(ids), n=len(plain["tokens"]), plain=round(plain["tps"], 1), method=fast_way, fast=round(fast["tps"], 1), drafted=fast["drafted"], draft_kept=fast["draft_kept"],
                             guessed=fast["guessed"], kept=fast["kept"], passes=fast["passes"], same=same, split=split))
            print(rows[-1], f"{fast['tps'] / plain['tps']:.2f}x", flush=True)
            if not same:
                lp = plain["lps"][split]
                print("   olasılık farkı (logit):", round((lp[plain["tokens"][split]] - lp[fast["tokens"][split]]).item(), 3))
                for m in r:
                    print("  ", m, repr(engine.tok.decode(r[m]["tokens"][max(0, (split or 0) - 8) :][:24])))
    print("tepe GiB", round(mx.get_peak_memory() / 2**30, 2), mem())
    out = a.cikti
    out.mkdir(parents=True, exist_ok=True)
    kind = f"taslak-{a.bits or 16}bit" if drafter else f"b{a.block}"
    (out / f"{a.model}-{kind}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
