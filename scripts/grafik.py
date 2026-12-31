"""PROJECT.html'deki model karşılaştırmasını (kartlar, grafikler, tablo) results/standart/TABLO.md'den üretir.

Kullanım: ./bilig standart --tablo && python3 grafik.py
Yalnızca <!-- karsilastirma:bas --> ile <!-- karsilastirma:son --> arasını değiştirir.
"""
import html
import json
import re
from pathlib import Path

KOK = Path(__file__).resolve().parent
# klasör adı: (aile, kısa ad, alt yazı, düşünen mi)
MODELLER = {
    "gemma-4-12B-NVFP4": ("Gemma", "12B NVFP4", "4 bit", False),
    "gemma-4-12B-NVFP4-dusunme": ("Gemma", "12B NVFP4", "düşünen", True),
    "gemma-4-12B-it-OptiQ-4bit": ("Gemma", "12B OptiQ", "4 bit", False),
    "gemma-4-12B-it-5bit": ("Gemma", "12B", "5 bit", False),
    "gemma-4-12B-it-6bit": ("Gemma", "12B", "6 bit", False),
    "Qwen3.5-4B-BF16": ("Qwen", "4B BF16", "16 bit", False),
    "Qwen3.5-4B-BF16-dusunme": ("Qwen", "4B BF16", "düşünen", True),
    "Qwen3.5-9B-NVFP4": ("Qwen", "9B NVFP4", "4 bit", False),
    "Qwen3.5-9B-NVFP4-dusunme": ("Qwen", "9B NVFP4", "düşünen", True),
    "Qwen3.5-2B-4bit": ("Qwen", "2B", "4 bit", False),
    "MiMo-V2.6-Distill-Qwen-9B-OptiQ-4bit": ("MiMo", "9B OptiQ", "4 bit", False),
    "MiMo-V2.6-Distill-Qwen-9B-OptiQ-4bit-dusunme": ("MiMo", "9B OptiQ", "düşünen", True),
    "Ornith-1.5-9B-OptiQ-4bit": ("Ornith", "9B OptiQ", "4 bit", False),
    "Ornith-1.5-9B-OptiQ-4bit-dusunme": ("Ornith", "9B OptiQ", "düşünen", True),
    "Neutrino-2": ("Neutrino", "26B", "2 bit altı", False),
    "Neutrino-2-dusunme": ("Neutrino", "26B", "düşünen", True),
    "Spark-X2.6-4B-BF16": ("Spark", "4B BF16", "16 bit", False),
    "Spark-X2.6-4B-BF16-dusunme": ("Spark", "4B BF16", "düşünen", True),
    "Spark-X2.6-4B-MLX-8bit": ("Spark", "4B", "8 bit", False),
    "Spark-X2.6-4B-OptiQ-4bit": ("Spark", "4B OptiQ", "4 bit", False),
}
AILE = {"Gemma": ("s1", "Gemma 4"), "Qwen": ("s2", "Qwen 3.5"), "MiMo": ("s4", "MiMo V2.6"), "Ornith": ("s5", "Ornith 1.5"), "Neutrino": ("s6", "Neutrino-2"), "Spark": ("s3", "Spark X2.6")}
REF = "gemma-4-12B-NVFP4"
ONE = [REF, REF + "-dusunme", "Qwen3.5-4B-BF16", "Qwen3.5-4B-BF16-dusunme",
       "MiMo-V2.6-Distill-Qwen-9B-OptiQ-4bit", "MiMo-V2.6-Distill-Qwen-9B-OptiQ-4bit-dusunme",
       "Ornith-1.5-9B-OptiQ-4bit", "Ornith-1.5-9B-OptiQ-4bit-dusunme", "Neutrino-2", "Neutrino-2-dusunme",
       "Spark-X2.6-4B-BF16", "Spark-X2.6-4B-BF16-dusunme"]
# (TABLO.md satırı, tablodaki ad, açıklama, iyi yön: + yüksek, - düşük, 0 çubuk yok)
GRUPLAR = [
    ("Mergen: 118 soruluk araç testi", [
        ("Mergen yanıtı gerçekten doğru", "Gerçekten doğru yanıt", "denetlenebilen 106 soruda", "+"),
        ("Mergen tam doğru / 118", "Tam doğru araç çağrısı", "118 soruda, otomatik puan", "+"),
        ("Mergen doğru araç / 118", "Doğru aracı seçti", "118 soruda", "+"),
        ("Mergen 10 sn içinde doğru / 118", "10 saniye içinde doğru", "118 soruda", "+"),
        ("Mergen medyan, sn", "Ortanca yanıt süresi", "saniye", "-"),
        ("Araç çağırınca doğru yanıt", "Araç çağırınca doğru", "doğru / çağırdığı soru", "+"),
        ("Araç gerekirken çağırmayınca doğru yanıt", "Aracı atlayınca doğru", "doğru / atladığı soru", "0"),
        ("Araç gerektirmeyen bilgi sorusu", "Bilgi sorusu", "araç gerekmeyen 14 soru", "+"),
        ("Mergen ilk token, hafıza değişti / aynı, sn", "İlk kelimeye kadar", "sn, hafıza değişti / aynı", "-"),
    ]),
    ("Kısa testler", [
        ("Kısa görev", "Kısa görev", "", "+"), ("Mantık", "Mantık", "", "+"), ("Araç", "Araç kullanımı", "", "+"),
        ("Kod", "Kod", "", "+"), ("Serbest JSON", "Serbest JSON", "", "+"), ("Şemalı JSON", "Şemalı JSON", "", "+"),
        ("Türkçe, elle", "Türkçe", "elle puanlandı", "+"),
    ]),
    ("Uzun metin ve belge", [
        ("Uzun metin 4K", "Uzun metin, 4K", "", "+"), ("Uzun metin 8K", "Uzun metin, 8K", "", "+"),
        ("8K metin ilk / sonraki, sn", "8K metinde yanıt", "sn, ilk / sonraki soru", "-"),
        ("Belge soruları", "Belge soruları", "", "+"), ("Belge yanıtı medyanı, sn", "Belge yanıtı", "ortanca, sn", "-"),
    ]),
    ("Boyut ve çıplak hız", [
        ("Ağırlık, GiB", "Ağırlık", "GiB", "-"), ("Tepe MLX belleği, GiB", "En yüksek bellek", "GiB", "-"),
        ("Motor üretimi, token/sn", "Çıplak üretim", "token/sn", "+"),
    ]),
    ("Sunucuda yanıt: ms · doğru", [
        ("Sunucu kısa, sonraki ms · doğru", "Kısa görev", "", "0"), ("Sunucu araç, sonraki ms · doğru", "Araç", "", "0"),
        ("Sunucu kod, sonraki ms · doğru", "Kod", "", "0"), ("Sunucu uzun metin, sonraki ms · doğru", "Uzun metin", "", "0"),
        ("Sunucu sohbet, sonraki ms · doğru", "Sohbet", "", "0"),
    ]),
    ("Sunucuda üretim: token/sn", [
        ("Sunucu kod-duzenle, token/sn", "Kod düzenleme", "", "+"), ("Sunucu metin-duzelt, token/sn", "Metin düzeltme", "", "+"),
        ("Sunucu json-cikar, token/sn", "JSON çıkarma", "", "+"), ("Sunucu anlat, token/sn", "Anlatım", "", "+"),
        ("Sunucu mektup, token/sn", "Mektup", "", "+"),
    ]),
    ("Tahminli üretim", [
        ("Tahminli hızlanma, medyan", "Hızlanma", "ortanca", "0"), ("Tahminli çıktı aynı", "Çıktı birebir aynı", "9 denemede", "0"),
    ]),
]
ISI = [("Kısa görev", "Kısa"), ("Mantık", "Mantık"), ("Araç", "Araç"), ("Kod", "Kod"), ("Serbest JSON", "JSON"),
       ("Şemalı JSON", "Şemalı"), ("Uzun metin 4K", "4K"), ("Uzun metin 8K", "8K"), ("Belge soruları", "Belge"), ("Türkçe, elle", "Türkçe")]

esc = html.escape


def oku():
    satirlar = [[c.strip() for c in s.strip().strip("|").split(" | ")]
                for s in (KOK / "results/standart/TABLO.md").read_text().splitlines() if s.startswith("| ")]
    bas = satirlar[0][1:]
    return {s[0]: dict(zip(bas, s[1:])) for s in satirlar[1:]}, bas


def sayilar(v):
    """'88/91 · 89/91' -> [0.967, 0.978]; '9.15 / 0.47' -> [9.15, 0.47]; '—' -> []"""
    if v == "—":
        return []
    return [int(m[1]) / int(m[2]) if m[1] and int(m[2]) else 0.0 if m[1] else float(m[3])
            for m in re.finditer(r"(\d+)/(\d+)|(\d+(?:\.\d+)?)", v)]


def ort(x):
    return sum(x) / len(x)


def tr(x, n=1):
    return f"{x + 1e-9:.{n}f}".replace(".", ",")


def kisa(x):
    return tr(x).removesuffix(",0")


def ipucu(baslik, satirlar):
    return f'tabindex="0" data-t="{esc(baslik)}" data-r="{esc(json.dumps(satirlar, ensure_ascii=False))}"'


def uret():
    T, klasorler = oku()
    assert set(klasorler) <= set(MODELLER), f"MODELLER listesine ekle: {set(klasorler) - set(MODELLER)}"
    satir_adlari = [s[0] for _, g in GRUPLAR for s in g]
    assert sorted(satir_adlari) == sorted(T), f"GRUPLAR listesini güncelle: {set(satir_adlari) ^ set(T)}"
    M = [m for m in MODELLER if m in klasorler]
    one = [m for m in ONE if m in M]
    aileler = {a: v for a, v in AILE.items() if any(MODELLER[m][0] == a for m in M)}
    renk = {m: AILE[MODELLER[m][0]][0] for m in M}

    def ad(m):
        aile, kisa, alt, dus = MODELLER[m]
        return f"{aile} {kisa}" + (", düşünen" if dus else "" if "NVFP4" in kisa or "BF16" in kisa or "OptiQ" in kisa else f" {alt}")

    ham = lambda satir, m: re.sub(r"(\d)\.(\d)", r"\1,\2", T[satir][m])
    dogru = {m: [round(x * 106) for x in sayilar(T["Mergen yanıtı gerçekten doğru"][m])] for m in M}
    sure = {m: sayilar(T["Mergen medyan, sn"][m]) for m in M}
    mergen = [m for m in M if dogru[m]]
    iki = lambda x, n=1: " · ".join(tr(v, n) for v in x)

    # ---- kartlar
    assert max(mergen, key=lambda m: ort(dogru[m])) == REF + "-dusunme"
    diger = max((m for m in mergen if MODELLER[m][0] != "Gemma"), key=lambda m: ort(dogru[m]))
    bellek = T["Tepe MLX belleği, GiB"]

    def kart(baslik, m, metin):
        b = bellek[m] if bellek[m] != "—" else bellek[m.removesuffix("-dusunme")]
        return (f'<div class="kart"><small>{baslik}</small><h4><i class="{renk[m]}"></i>{esc(ad(m))}</h4>'
                f'<dl><div><dt>doğru / 106</dt><dd>{iki(dogru[m], 0)}</dd></div><div><dt>ortanca süre</dt><dd>{iki(sure[m])} sn</dd></div>'
                f'<div><dt>bellek{" (düşünme kapalı)" if bellek[m] == "—" else ""}</dt><dd>{tr(float(b))} GiB</dd></div></dl><p>{metin}</p></div>')

    kartlar = '<div class="viz kartlar">' + "".join([
        kart("Günlük kullanım için", REF, "Doğruluk, hız ve bellek dengesi en iyi. Referans model bu."),
        kart("En doğru yanıt", REF + "-dusunme", "Birkaç doğru yanıt için iki kattan uzun bekletiyor."),
        kart("Gemma dışında en doğru", diger, "Doğrulukta Gemma'ya yetişiyor, ama sorular ortalama 3,5 kat uzun sürüyor."),
    ]) + "</div>"
    assert 3.25 < ort(sure[diger]) / ort(sure[REF]) < 3.75 and ort(sure[REF + "-dusunme"]) / ort(sure[REF]) > 2

    def anahtar(ek=""):
        return '<div class="key">' + "".join(f'<span><i class="{c}"></i>{a}</span>' for c, a in aileler.values()) + ek + "</div>"

    # ---- 1. doğruluk / süre
    XM, Y0, Y1 = 11, 40, 110
    px = lambda x: f"{x / XM * 100:.2f}%"
    py = lambda y: f"{(Y1 - y) / (Y1 - Y0) * 100:.2f}%"
    cizgi = nokta = etiket = ""
    yer = {  # etiket yönü ve metni; yazılmayan modelin adı ipucunda ve tabloda
        REF + "-dusunme": ("sag", "Gemma 12B NVFP4, düşünen"),
        "gemma-4-12B-it-OptiQ-4bit": ("ust", "Gemma 12B (3 sürüm)"),
        "Qwen3.5-4B-BF16": ("sagalt", "Qwen 4B"), "Qwen3.5-4B-BF16-dusunme": ("alt", "Qwen 4B, düşünen"),
        "Qwen3.5-9B-NVFP4": ("sagalt", "Qwen 9B NVFP4"), "Qwen3.5-9B-NVFP4-dusunme": ("sag", "Qwen 9B, düşünen"),
        "Qwen3.5-2B-4bit": ("sag", "Qwen 2B"),
        "MiMo-V2.6-Distill-Qwen-9B-OptiQ-4bit": ("sol", "MiMo 9B"),
        "MiMo-V2.6-Distill-Qwen-9B-OptiQ-4bit-dusunme": ("ust", "MiMo, düşünen"),
        "Ornith-1.5-9B-OptiQ-4bit-dusunme": ("sag", "Ornith 9B, düşünen"),
        "Neutrino-2-dusunme": ("sag", "Neutrino-2"),
        "Spark-X2.6-4B-BF16": ("sagalt", "Spark BF16"), "Spark-X2.6-4B-BF16-dusunme": ("sagalt", "Spark BF16, düşünen"),
        "Spark-X2.6-4B-MLX-8bit": ("ust", "Spark 8 bit"), "Spark-X2.6-4B-OptiQ-4bit": ("sag", "Spark OptiQ"),
    }
    for m in mergen:
        x, y = ort(sure[m]), ort(dogru[m])
        if MODELLER[m][3]:
            k = m.removesuffix("-dusunme")
            cizgi += (f'<line class="{renk[m]}" x1="{ort(sure[k]) / XM * 100:.2f}" y1="{(Y1 - ort(dogru[k])) / (Y1 - Y0) * 100:.2f}" '
                      f'x2="{x / XM * 100:.2f}" y2="{(Y1 - y) / (Y1 - Y0) * 100:.2f}"/>')
        r = [[renk[m], f"{iki(dogru[m], 0)} / 106", "doğru yanıt"], [renk[m], f"{iki(sure[m], 2)} sn", "ortanca süre"]]
        nokta += (f'<span class="nk{" bos" if MODELLER[m][3] else ""}" style="left:{px(x)};top:{py(y)}" role="img" '
                  f'aria-label="{esc(ad(m))}: {iki(dogru[m], 0)} / 106 doğru, {iki(sure[m], 2)} saniye" {ipucu(ad(m), r)}><i class="{renk[m]}"></i></span>')
        if m in yer:
            etiket += f'<span class="et {yer[m][0]}" style="left:{px(x)};top:{py(y)}">{yer[m][1]}</span>'
    izgara = "".join(f'<u class="yy" style="top:{py(v)}"><b>{v}</b></u>' for v in range(40, 101, 20))
    izgara += "".join(f'<u class="xx" style="left:{px(v)}"><b>{v}{" sn" if v == 10 else ""}</b></u>' for v in range(0, 11, 2))
    assert all(ort(sure[m]) > ort(sure[m.removesuffix("-dusunme")]) and ort(dogru[m]) > ort(dogru[m.removesuffix("-dusunme")]) for m in mergen if MODELLER[m][3])
    sacilim = (
        '<figure class="viz sacilim"><figcaption><strong>Gemma 12B en doğru; düşünme çoğu modeli iyileştiriyor, hepsini yavaşlatıyor</strong>'
        '<span>Dikey: 106 soruda gerçekten doğru yanıt. Yatay: ortanca yanıt süresi, saniye. Sol üst köşe en iyisi. İki turun ortalaması.</span></figcaption>'
        + anahtar('<span><i class="hal dolu"></i>düşünme kapalı</span><span><i class="hal"></i>düşünme açık</span>')
        + f'<div class="alan">{izgara}<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">{cizgi}</svg>{etiket}{nokta}</div>'
        '<p class="note">Çizgi, aynı modelin düşünme kapalı ve açık hâlini bağlar. Qwen 4B noktasının hemen solundaki etiketsiz nokta Ornith 9B. Neutrino-2 için iki noktaya tek etiket kondu. Üç Gemma 12B sürümü: NVFP4, OptiQ ve 5 bit. Gemma 12B 6 bit yok, çünkü bellek yetmediği için Mergen testini bitiremedi.</p></figure>')

    # ---- 2. dört sıralama
    def panel(baslik, alt, deger, yaz, ters, detay):
        sira = sorted(deger, key=lambda m: deger[m], reverse=not ters)
        ust = max(deger.values())
        s = "".join(
            f'<div class="sr{" ref" if m == REF else ""}" {ipucu(ad(m), [[renk[m], detay(m), alt]])}><span class="lab">{esc(ad(m))}</span>'
            f'<div class="bar"><i class="{renk[m]}" style="width:calc({deger[m] / ust:.4f} * (100% - 3.2em))"></i><b>{yaz(deger[m])}</b></div></div>'
            for m in sira)
        return f'<div class="siralama"><h4>{baslik}<em>{alt}</em></h4>{s}</div>'

    tek = lambda satir: {m: sayilar(T[satir][m])[0] for m in M if T[satir][m] != "—"}
    siralama = (
        '<figure class="viz"><figcaption><strong>Dört ölçüde sıralama</strong><span>Her listede en iyi model en üstte. '
        'Kalın yazılan Gemma 12B NVFP4 referanstır.</span></figcaption>' + anahtar() + '<div class="panels">'
        + panel("Doğruluk", "doğru yanıt / 106", {m: ort(dogru[m]) for m in mergen}, kisa, False, lambda m: iki(dogru[m], 0))
        + panel("Yanıt süresi", "sn, kısa olan iyi", {m: ort(sure[m]) for m in mergen}, tr, True, lambda m: iki(sure[m], 2))
        + panel("En yüksek bellek", "GiB, az olan iyi", tek("Tepe MLX belleği, GiB"), tr, True, lambda m: ham("Tepe MLX belleği, GiB", m))
        + panel("Çıplak üretim hızı", "token/sn", tek("Motor üretimi, token/sn"), tr, False, lambda m: ham("Motor üretimi, token/sn", m))
        + '</div><p class="note">Doğruluk ve süre iki Mergen turunun ortalamasıdır. Bellek ve üretim hızı düşünme açıkken ayrıca ölçülmedi.</p></figure>')

    # ---- 3. görev haritası
    isi_m = sorted((m for m in M if T["Kod"][m] != "—"), key=lambda m: -ort([sayilar(T[s][m])[0] for s, _ in ISI]))
    assert all((sayilar(T["Kod"][m])[0] == 1) == (MODELLER[m][0] == "Gemma") for m in isi_m)
    hucre = ""
    for m in isi_m:
        hucre += f'<tr><th scope="row"><i class="{renk[m]}"></i>{esc(ad(m))}</th>'
        for s, k in ISI:
            p = sayilar(T[s][m])[0]
            hucre += (f'<td class="{"hh" if p >= .8 else "hm" if p >= .5 else ""}" style="--p:{p * 100:.0f}%" '
                      f'{ipucu(ad(m), [[renk[m], T[s][m], s.replace(", elle", "")]])}>{T[s][m]}</td>')
        hucre += "</tr>"
    harita = (
        '<figure class="viz harita"><figcaption><strong>Kod sorularında yalnızca Gemma tam puan alıyor</strong>'
        '<span>Doğru yanıt / soru sayısı, düşünme kapalı. Hücre ne kadar maviyse o kadar iyi. Modeller ortalama başarıya göre sıralı.</span></figcaption>'
        '<div class="olcek"><span>hiçbiri doğru</span><i></i><span>hepsi doğru</span></div>'
        '<div class="t"><table><thead><tr><th scope="col">Model</th>' + "".join(f'<th scope="col">{k}</th>' for _, k in ISI)
        + f'</tr></thead><tbody>{hucre}</tbody></table></div>'
        '<p class="note">JSON: şema zorlanmadan istenen JSON. Şemalı: sunucu şemayı zorlarken istenen JSON; Neutrino-2 motoru zorlamaz, şemayı yalnızca istemde verir. 4K ve 8K: o uzunluktaki metinden soru.</p></figure>')

    # ---- 4. hata türleri
    kesir = lambda v: [(int(a), int(b)) for a, b in re.findall(r"(\d+)/(\d+)", v)]
    hata = {}
    for m in mergen:
        a, b = kesir(T["Araç çağırınca doğru yanıt"][m]), kesir(T["Araç gerekirken çağırmayınca doğru yanıt"][m])
        assert all(x[1] + y[1] == 92 for x, y in zip(a, b)), m
        hata[m] = (sum(d - n for n, d in a), sum(d - n for n, d in b))
    assert all(hata[m][1] <= 2 for m in mergen if MODELLER[m][3])
    enb = max(map(sum, hata.values()))
    satirlar = ""
    for m in sorted(mergen, key=lambda m: sum(hata[m])):
        a, b = hata[m]
        parca = "".join(f'<i class="{c}" style="width:calc({v / enb:.4f} * (100% - 3.2em))"></i>' for c, v in (("h1", a), ("h2", b)) if v)
        satirlar += (f'<div class="sr{" ref" if m == REF else ""}" {ipucu(ad(m), [["h1", a, "aracı çağırdı, sonuç yanlış"], ["h2", b, "aracı hiç çağırmadı"]])}>'
                     f'<span class="lab">{esc(ad(m))}</span><div class="bar yigin">{parca}<b>{a + b}</b></div></div>')
    hatalar = (
        '<figure class="viz hatalar"><figcaption><strong>Düşünme, aracı çağırmayı unutma hatasını neredeyse bitiriyor</strong>'
        '<span>Araç gereken 184 yanıttaki yanlış sayısı (92 soru, iki tur). Kısa çubuk daha iyi.</span></figcaption>'
        '<div class="key"><span><i class="h1"></i>aracı çağırdı, sonuç yanlış</span><span><i class="h2"></i>aracı hiç çağırmadı, yanıt yanlış</span></div>'
        f'<div class="siralama">{satirlar}</div></figure>')

    # ---- tablo
    say = {a: sum(MODELLER[m][0] == a for m in M) for a in aileler}
    sinif = lambda m: "kr ref" if m == REF else "kr"
    veri = lambda m: f'data-a="{MODELLER[m][0]}"' + (" data-o" if m in one else "")
    tablo = '<thead><tr class="aile"><td></td>' + "".join(
        f'<th scope="colgroup" colspan="{say[a]}" data-aile="{a}"><i class="{c}"></i>{t}</th>' for a, (c, t) in aileler.items()) + "</tr></thead>"
    for baslik, g in GRUPLAR:
        tablo += f'<tbody><tr class="grup"><th scope="rowgroup">{baslik}</th>' + "".join(
            f'<th scope="col" class="{sinif(m)}" {veri(m)} title="{m}">{MODELLER[m][1]}<small>{MODELLER[m][2]}</small></th>' for m in M) + "</tr>"
        for satir, isim, alt, yon in g:
            d = {}
            for m in M:
                x = sayilar(T[satir][m])
                if x and yon != "0":
                    d[m] = x[0] if " / " in satir and yon == "-" else ort(x)
            en = (max if yon == "+" else min)(d.values()) if d else None
            tablo += f'<tr data-satir="{esc(satir)}"><th scope="row">{isim}' + (f"<small>{alt}</small>" if alt else "") + "</th>"
            for m in M:
                v = ham(satir, m)
                if satir == "Mergen yanıtı gerçekten doğru":
                    v = v.replace("/106", "")
                v = v.replace(" kat (draft)", " kat<small>taslak model</small>").replace(" kat (lookup)", " kat<small>metin tekrarı</small>")
                oran = (d[m] / en if yon == "+" else en / d[m]) if m in d and en else 0
                iyi = m in d and d[m] == en and en
                tablo += (f'<td class="{sinif(m)}{" iyi" if iyi else ""}{" yok" if v == "—" else ""}" {veri(m)}>{v}'
                          + (f'<i style="width:calc({oran:.3f} * (100% - 20px))"></i>' if m in d else "") + "</td>")
            tablo += "</tr>\n"
        tablo += "</tbody>"
    dugme = lambda f, t, n, b=False: f'<button type="button" data-f="{f}" aria-pressed="{"true" if b else "false"}">{t} <span>{n}</span></button>'
    buyuk = (
        '<figure class="viz buyuk"><figcaption><strong>Bütün ölçümler</strong><span>İki sayı "·" ile ayrılmışsa birinci ve ikinci turdur. '
        '"—": bu ayarla ölçülmedi. Sığmayan sütunlar için tabloyu yana kaydır.</span></figcaption>'
        '<div class="suz" role="group" aria-label="Tabloda gösterilecek modeller" hidden>'
        + dugme("one", "Öne çıkanlar", len(one)) + dugme("hepsi", "Hepsi", len(M), True) + "".join(dugme(a, a, say[a]) for a in aileler)
        + '</div><div class="key"><span><i class="mc tam"></i>satırın en iyisi</span><span><i class="mc"></i>çizgi uzadıkça en iyiye yakın</span>'
        '<span><i class="mr"></i>referans model</span></div>'
        f'<div class="t"><table>{tablo}</table></div>'
        f'<p class="note">En iyi değer {len(M)} sütunun tamamına göre seçilir. Çizgisi olmayan satırlarda tek başına "iyi" bir yön yok: '
        'örneğin sunucuda hızlı ama yanlış bir yanıt iyi sayılmaz. Sunucu satırlarında Gemma taslak modelle çalışır; modelleri çıplak hızda '
        'karşılaştırmak için "Çıplak üretim" satırına bak.</p></figure>')
    return "\n".join([kartlar, sacilim, siralama, harita, hatalar, buyuk])


if __name__ == "__main__":
    p = KOK / "PROJECT.html"
    s = p.read_text()
    a, b = "<!-- karsilastirma:bas -->", "<!-- karsilastirma:son -->"
    assert s.count(a) == s.count(b) == 1, "PROJECT.html içinde karşılaştırma işaretleri yok"
    p.write_text(s[:s.index(a) + len(a)] + "\n" + uret() + "\n" + s[s.index(b):])
    print("PROJECT.html yenilendi")
