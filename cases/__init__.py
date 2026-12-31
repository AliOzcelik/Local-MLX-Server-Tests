"""Bilig v1. Synthetic tasks only. No side effects or external data."""

import json

MODELS = [
    "qwen3.5:4b-mlx",
    "gemma4:12b-mlx",
    "gemma4:12b-it-qat",
    "qwen3.5:0.8b-mlx",
    "qwen3.5:2b-mlx",
    "qwen3.5:9b-mlx",
    "ornith-1.5:9b",
    "gemma4:e4b-mlx",
]


def case(group, i, prompt, expected=None, **extra):
    return dict(group=group, id=f"{group}-{i}", prompt=prompt, expected=expected, **extra)


def suite():
    for i, (q, a) in enumerate(
        [
            ("Sınıfı yaz (olumlu/olumsuz/nötr). Üçüncü kez bozuldu.", "olumsuz"),
            ("Dil kodunu yaz (tr/en/de). Morgen ist Freitag.", "de"),
            ("Türü yaz (soru/emir). Lütfen kapıyı kapat.", "emir"),
            ("Sadece sayıyı yaz. Dört düzine kaç eder?", "48"),
            ("Tek kelime yaz. Pazartesiden iki gün sonra hangi gün?", "çarşamba"),
        ]
    ):
        yield case("fast", i, q + " Yalnızca tek yanıt yaz. Açıklama ekleme.", a)
    for i, (q, a) in enumerate(
        [
            (
                "Depoda 42 parça var. Üçte biri ayrıldı, kalanların dörtte biri kullanıldı. Ayrılanlar hariç kaç parça kaldı?",
                "21",
            ),
            ("Ece, Can'dan sonra ama Ali'den önce geldi. Bora, Ali'den sonra geldi. İkinci kim?", "Ece"),
            (
                "Her mavi kart geçerlidir. Bazı geçerli kartlar kırmızıdır. Her geçerli kart mavi midir? evet/hayır/belirsiz. Her kart tek renktir.",
                "hayır",
            ),
            (
                "Kayıtlar A=7, B=12, C=9, D=12, E=4. 8'den büyükleri azalan değere göre sırala. Eşitlikte alfabetik git. Sadece harfleri bitişik yaz.",
                "BDC",
            ),
            (
                "Ankara'da cuma 23.45'te başlayan bakım 130 dakika sürdü. Bitişi gün adı ve SS:DD biçiminde yaz.",
                "cumartesi 01:55",
            ),
        ]
    ):
        yield case("quality", i, q + " Yalnızca sonucu ver, açıklama ekleme.", a)
    for i, q in enumerate(
        [
            "Şu cümleyi sadece yazım ve noktalama hatalarını düzelterek yaz. 'yarın ankaraya sende gelecek misin'",
            "Kısa ve kibar bir e-posta cümlesi yaz. Teslimatın salıdan perşembeye ertelendiğini bildir ve özür dile.",
            "Tek cümlede özetle. Samruk saat 14.20'de bağlantıyı kaybetti. Pil %18 idi. 14.27'de kendiliğinden yeniden bağlandı. Kesinti süresini ve pil seviyesini belirt.",
            "Son kararı, gün ve saat dahil tek cümleyle hatırlat.",
            "“Etekleri zil çalmak” deyiminin anlamını bir cümleyle açıkla. Sonra deyimi kullanan bir örnek cümle yaz.",
        ]
    ):
        history = []
        if i == 3:
            history = [
                ("user", "Salı 10.00 için toplantı planla."),
                ("assistant", "Salı saat 10.00 olarak not aldım."),
                ("user", "Günü çarşamba, saati de 15.30 yap."),
                ("assistant", "Değişikliği not aldım."),
            ]
        yield case("turkish", i, q, history=history)
    for i, (q, a) in enumerate(
        [
            ("Samruk'un son pil yüzdesini oku.", ["pil"]),
            ("Samruk'un son sıcaklığını oku.", ["sicaklik"]),
            ("Pil seviyesini öğrenmek istiyorum.", ["ask"]),
            ("Araç kullanmadan sadece Merhaba yaz.", ["none"]),
            (
                "Samruk'un önce pilini oku. Sonuç 20'nin altındaysa sıcaklığını da oku.",
                ["pil", "sicaklik"],
            ),
        ]
    ):
        yield case(
            "agent",
            i,
            q,
            a,
            system="Sadece talep edilen veriyi oku. Cihaz belirtilmemişse adını sor, varsayma. Araçlara cihaz adını küçük harfle ver. Koşullu işlemlerde önce sonucu bekle.",
        )
    for mode in ["json", "schema"]:
        for i, (source, answer) in enumerate(
            [
                (
                    "Kuzey için pil %18. Sıcaklık bildirilmedi.",
                    dict(cihaz="Kuzey", pil=18, sicaklik=None),
                ),
                (
                    "Gün 5 Mart 2026, toplam 2,5 kg. Tarih YYYY-MM-DD, ağırlık gram olmalı.",
                    dict(tarih="2026-03-05", gram=2500),
                ),
                (
                    "İzmir'de cihaz A7 çevrimdışı.",
                    dict(sehir="İzmir", cihaz=dict(kod="A7", cevrimici=False)),
                ),
                (
                    "Duraklar sırayla Van, Muş, Van. Tekrarları koru.",
                    dict(duraklar=["Van", "Muş", "Van"]),
                ),
                (
                    "Ali önce 3, sonra 2 kitap daha aldı. Ece hiç almadı. Kişi başı toplamı ver.",
                    dict(Ali=5, Ece=0),
                ),
            ]
        ):
            schema = shape(answer)
            q = (
                source
                + " Yalnızca şu şemaya uygun tek JSON nesnesi döndür. "
                + json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
            )
            yield case(mode, i, q, answer, **({"format": schema} if mode == "schema" else {}))
    for i, (lang, sig, spec, tests) in enumerate(
        [
            (
                "Python",
                "f(x)",
                "x değerini 0 ile 100 arasına sınırla.",
                [(-3, 0), (0, 0), (12, 12), (105, 100)],
            ),
            (
                "Python",
                "f(xs)",
                "Tam sayı listesindeki farklı çift sayıların toplamını bul.",
                [([], 0), ([2, 2, 3, 6], 8), ([-4, 1, 4], 0), ([0, 8, 8], 8)],
            ),
            (
                "TypeScript",
                "f(n: number): number",
                "Negatif olmayan saniye sayısını yukarı yuvarlayarak tam dakikaya çevir.",
                [(0, 0), (1, 1), (60, 1), (61, 2), (3600, 60)],
            ),
            (
                "TypeScript",
                "f(xs: number[]): number",
                "Boşsa 0, aksi halde en büyük ve en küçük değer farkını döndür.",
                [([], 0), ([-9, -3], 6), ([4], 0), ([-1, 3, 8], 9)],
            ),
            (
                "Python",
                "f(s)",
                "Hatalı 's[::-1]' ifadesini düzelt. Boşlukla ayrılmış kelimelerin sırasını tersine çevir, tek boşlukla birleştir.",
                [("", ""), ("bir  iki", "iki bir"), ("  a b c ", "c b a")],
            ),
        ]
    ):
        yield case(
            "coding",
            i,
            f"{lang} dilinde {sig} için sadece return sonrasındaki tek ifadeyi ver. return, fonksiyon tanımı, Markdown veya açıklama yazma. {spec}",
            tests,
            lang=lang,
        )
    for depth, count in [(4096, 205), (8192, 430)]:
        records = [f"ID{j:03}={(7919*j+3721+depth)%9000+1000}" for j in range(count)]
        rows = "\n".join(records)
        for i, indices in enumerate([[1], [count // 2], [count - 2], [3, count - 4], [882]]):
            keys = ",".join(f"ID{j:03}" for j in indices)
            a = ",".join(records[j].split("=")[1] if j < count else "YOK" for j in indices)
            q = (
                "Tablodan istenen kaydın yalnızca değerini bul. Anahtarı yazma.\n"
                + rows
                + f"\nSorgu: {keys}. Tek kayıt için yalnızca sayıyı, iki kayıt için sayıları sırayla virgülle ayırarak yaz. Eksik kayıt için YOK yaz. Açıklama ekleme."
            )
            yield case("long", f"{depth}-{i}", q, a, ctx=depth)


def shape(a):
    if isinstance(a, dict):
        return dict(
            type="object",
            properties={k: shape(v) for k, v in a.items()},
            required=list(a),
            additionalProperties=False,
        )
    if isinstance(a, list):
        return dict(type="array", items=shape(a[0]))
    if a is None:
        return dict(type=["number", "null"])
    return dict(type={int: "integer", bool: "boolean", str: "string"}[type(a)])


TOOLS = [
    dict(
        type="function",
        function=dict(
            name=k, description=f"Cihazın {v} bilgisini oku.", parameters=shape({"cihaz": ""})
        ),
    )
    for k, v in [("pil", "pil yüzdesi"), ("sicaklik", "sıcaklık")]
]
