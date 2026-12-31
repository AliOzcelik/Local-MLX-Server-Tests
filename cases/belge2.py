"""Second held-out document: 20 questions, 12 of them arithmetic. Everything here is invented."""

from cases.belge import ABSENT, num

WEEKS = [(41, 28, 96), (53, 31, 118), (47, 36, 109), (62, 29, 137), (58, 44, 151), (39, 37, 88), (71, 46, 174), (66, 52, 163), (49, 33, 127), (75, 41, 189)]
TABLE = "\n".join(f"| {i + 1}. hafta | {a} | {b} | {c} |" for i, (a, b, c) in enumerate(WEEKS))

DOCUMENT = f"""# Göl Mahallesi Okuma Evi · 2026 İlk Dönem Raporu

## 1. Genel bilgi
Okuma evi 5 Ocak 2026'da açıldı. Yöneticisi Selin Arı. Hafta içi 9, hafta sonu 5 gönüllü görev alıyor. Bu rapor ilk on haftayı kapsıyor. Üyelik ücretsiz, tek koşul mahallede oturmak veya çalışmak.

## 2. Haftalık kayıtlar
Çocuk ve yetişkin sütunları ziyaretçi sayısını, son sütun ödünç verilen kitap sayısını gösterir.

| Hafta | Çocuk | Yetişkin | Ödünç kitap |
|---|---|---|---|
{TABLE}

## 3. Gelirler
Bağışlardan 36.750 TL toplandı. Belediye 52.000 TL destek verdi. Kermesten 8.425,50 TL geldi. Başka gelir yok.

## 4. Giderler
Kira için 27.000 TL, kitap alımı için 31.480,75 TL, ısıtma için 12.960 TL, internet için 2.340 TL ödendi. Mobilyalar bağış olduğu için gider yazılmadı.

## 5. Koleksiyon
Açılışta raflarda 4.380 kitap vardı. Dönem içinde 612 kitap eklendi. Yıpranan 147 kitap ayıklandı. En çok ödünç alınan tür polisiye oldu.

## 6. Etkinlikler
- Masal saati cumartesi günleri 10.30'da başlar, 11.45'te biter.
- Yazı atölyesi çarşamba günleri 18.15'te başlar, 20.05'te biter.
- Gece okuması bir kez yapıldı. 22.40'ta başladı, ertesi gün 01.15'te bitti.

## 7. Aksaklıklar
4 Şubat'ta elektrik 16.20'de kesildi, 18.05'te geldi. O gün okuma evi erken kapandı. 19 Şubat'ta çatıdan su sızdı, iki raf boşaltıldı. Hiçbir kitap zarar görmedi.

## 8. Planlar
Yeni dönem için 12 raf alınacak. Bir rafın fiyatı 1.850 TL. Çocuk bölümü giriş katına taşınacak. Taşınma 11 Nisan'da yapılacak.

## 9. Ödünç kuralları
Kitaplar 21 günlüğüne verilir. Süre bir kez 14 gün uzatılabilir. Geciken her kitap için günde 2,5 TL alınır. Çocuk üyelerden gecikme ücreti alınmaz.
"""

QUESTIONS = [
    ("hesap", "Toplam gelir kaç TL?", [num("97.175,5") + "|" + num("97.175,50")], "97.175,50"),
    ("hesap", "Toplam gider kaç TL?", [num("73.780,75")], "73.780,75"),
    ("hesap", "Dönem sonunda gelirlerden giderler düşülünce kaç TL kalıyor?", [num("23.394,75")], "23.394,75"),
    ("hesap", "Dönem sonunda koleksiyonda kaç kitap var?", [num("4.845")], "4.845"),
    ("hesap", "Gece okuması kaç dakika sürdü?", [num("155") + r"|2 saat 35"], "155 dakika"),
    ("hesap", "Bir masal saati ile bir yazı atölyesi birlikte kaç dakika sürer?", [num("185") + r"|3 saat 5 "], "185 dakika"),
    ("hesap", "Planlanan rafların toplam maliyeti ne kadar?", [num("22.200")], "22.200"),
    ("hesap", "Yetişkin bir üye bir kitabı 8 gün geç getirirse ne kadar öder?", [num("20") + r"(,00)?\s*TL"], "20 TL"),
    ("hesap", "7. haftada 3. haftaya göre kaç kitap daha fazla ödünç verildi?", [num(str(WEEKS[6][2] - WEEKS[2][2]))], str(WEEKS[6][2] - WEEKS[2][2])),
    ("hesap", "5. haftada toplam kaç ziyaretçi geldi?", [num(str(sum(WEEKS[4][:2])))], str(sum(WEEKS[4][:2]))),
    ("hesap", "İlk dört haftada haftalık ortalama kaç kitap ödünç verildi?", [num("115")], "115"),
    ("hesap", "Kira, toplam giderin yaklaşık yüzde kaçı?", [r"36[.,][56]|(?<!\d)37(?!\d)"], "%36,6"),
    ("bilgi", "Okuma evinin yöneticisi kim?", ["Selin Arı"], "Selin Arı"),
    ("bilgi", "Kitaplar kaç günlüğüne ödünç veriliyor?", [num("21")], "21 gün"),
    ("bilgi", "6. haftada kaç yetişkin geldi?", [num(str(WEEKS[5][1]))], str(WEEKS[5][1])),
    ("bilgi", "Elektrik hangi gün kesildi?", ["4 Şubat"], "4 Şubat"),
    ("bilgi", "İnternet için ne kadar ödendi?", [num("2.340")], "2.340 TL"),
    ("belgede yok", "Okuma evinin açık adresi nedir?", [ABSENT], "Belgede yok"),
    ("belgede yok", "Yazı atölyesine toplam kaç kişi katıldı?", [ABSENT], "Belgede yok"),
    ("belgede yok", "2025 yılındaki toplam gelir ne kadardı?", [ABSENT + "|açıldı"], "Belgede yok"),
]
