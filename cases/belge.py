"""Held-out document and 20 questions for ./bilig belge. Everything here is invented."""

from datetime import date, timedelta

MONTHS = {3: "Mart", 4: "Nisan", 5: "Mayıs"}
DAYS = [date(2026, 3, 3) + timedelta(i) for i in range(74)]
ROWS = {
    f"{d.day} {MONTHS[d.month]}": (
        *(f"{220 + (i * k + 13 * j) % 95:03d}"[:2] + "," + f"{(i * k + 7 * j) % 10}" for j, k in enumerate((37, 53, 71, 29))),
        str(400 + (i * 173) % 487),
    )
    for i, d in enumerate(DAYS)
}
TABLE = "\n".join(f"| {d} | " + " | ".join(v) + " |" for d, v in ROWS.items())

DOCUMENT = f"""# Kuzey Serası İzleme Projesi · Dönem Raporu

## 1. Genel bakış
Proje 3 Mart 2026'da başladı. Amaç, dört seranın sıcaklık, nem ve sulama verilerini tek yerden izlemek ve arızaları erken fark etmek. Proje sorumlusu Derya Aksoy, vekili Mert Yalın. Saha işlerini Elif Kara ve Onur Tekin yürütüyor. Rapor 15 Mayıs 2026'ya kadar olan dönemi kapsıyor.

## 2. Donanım
A serasında 8, B serasında 6, C serasında 7, D serasında 5 sensör var. Sensörler pilli ve kablosuz. Ölçüm aralığı 5 dakika. C serası fide üretimine ayrıldığı için orada ölçüm 2 dakikada bir yapılıyor. Bütün sensörler tek bir ağ geçidine bağlanıyor. GK-12 model ağ geçidi depo binasında, elektrik panosunun yanında duruyor. İlk planda A serasına konacaktı, nem yüzünden vazgeçildi.

## 3. Kararlar
- 12 Mart. Sıcaklık alarmı eşiği 32 derece olarak belirlendi.
- 19 Mart. Gece alarmları yalnızca nöbetçiye gidecek.
- 2 Nisan. Alarm eşiği 30 dereceye indirildi, çünkü uyarılar geç geliyordu.
- 20 Nisan. 30 derece çok fazla gereksiz uyarı ürettiği için eşik 31 dereceye çıkarıldı. Bu değer dört sera için de geçerli.
- 4 Mayıs. Sulama saatleri 06.00 ve 19.00 olarak sabitlendi.

## 4. Olaylar
**18 Mart, ağ geçidi kesintisi.** Bağlantı 02.40'ta koptu, 03.25'te geri geldi. Neden, bölgedeki elektrik kesintisiydi. Sensörler ölçümleri kendi belleğinde tuttuğu için veri kaybı olmadı. Olaydan sonra ağ geçidine kesintisiz güç kaynağı bağlandı.

**6 Nisan, sulama vanası.** B serasındaki vana açık kaldı ve 1.200 litre fazla su aktı. Vananın içinde kireç birikmişti. Vana temizlendi, girişine filtre takıldı.

**27 Nisan, hatalı nem değerleri.** D serasındaki D3 sensörü iki gün boyunca %100 nem gösterdi. Sensörün içinde yoğuşma vardı. D3 yenisiyle değiştirildi, diğer sensörlerde sorun görülmedi.

**9 Mayıs, ağ geçidi kesintisi.** 2.4.1 yazılım güncellemesinden sonra bağlantı 21.15'te koptu, 22.45'te geri geldi. Güncelleme geri alındı ve 2.3.8 sürümüne dönüldü. Üretici düzeltme yayımlayana kadar bu sürümde kalınacak.

## 5. Harcamalar
Sensörler için 48.500 TL, ağ geçidi için 17.200 TL, kurulum işçiliği için 22.000 TL, yedek parça için 6.300 TL ödendi. Tüm tutarlara vergi dahildir.

## 6. Günlük kayıtlar
Sıcaklıklar gün içindeki en yüksek değerdir, derece cinsindendir. Su sütunu dört seranın toplamıdır, litre cinsindendir.

| Gün | A | B | C | D | Su |
|---|---|---|---|---|---|
{TABLE}

## 7. Bakım
Filtreler 15 günde bir temizlenir. Sensör pilleri %20'nin altına düşünce değiştirilir. Kalibrasyon üç ayda bir yapılır.

## 8. Açık işler
| İş | Sorumlu | Son tarih |
|---|---|---|
| Sensör kalibrasyonu | Onur Tekin | 1 Haziran |
| Yedek vana siparişi | Elif Kara | 22 Mayıs |
| Nöbet listesinin güncellenmesi | Mert Yalın | 25 Mayıs |
| D serası kablo kanalı | Elif Kara | 10 Haziran |

## 9. Veri saklama
Ölçümler 18 ay saklanır, sonra silinir. Yedek her gece 03.30'da alınır. Yedekten geri yükleme son olarak 30 Nisan'da denendi ve sorunsuz tamamlandı.
"""

ABSENT = r"\byok|bulunm|belirtilm|yer alm|geçmi|verilm|bahsedilm|bilgi içerm"


def num(text):
    return r"(?<![\d.,])" + text.replace(".", r"\.?").replace(",", "[.,]") + r"(?![\d]|[.,]\d)"


# (kind, question, patterns that must all match, short reference answer)
QUESTIONS = [
    ("tek bilgi", "Projenin sorumlusu kim?", ["Derya Aksoy"], "Derya Aksoy"),
    ("tek bilgi", "Ağ geçidi şu anda nerede duruyor?", ["depo"], "Depo binası"),
    ("tek bilgi", "C serasında ölçüm ne sıklıkta yapılıyor?", [num("2") + r"\s*(dakika|dk)|iki dakika"], "2 dakikada bir"),
    ("tek bilgi", "Ölçümler ne kadar süre saklanıyor?", [num("18") + r"\s*ay"], "18 ay"),
    ("tablo", "14 Nisan'da B serasının en yüksek sıcaklığı kaçtı?", [num(ROWS["14 Nisan"][1])], ROWS["14 Nisan"][1]),
    ("tablo", "2 Mayıs'ta toplam kaç litre su kullanıldı?", [num(ROWS["2 Mayıs"][4])], ROWS["2 Mayıs"][4]),
    ("tablo", "11 Mayıs'ta D serasının en yüksek sıcaklığı kaçtı?", [num(ROWS["11 Mayıs"][3])], ROWS["11 Mayıs"][3]),
    ("tablo", "Sensör kalibrasyonunu kim, hangi tarihe kadar yapacak?", ["Onur Tekin", "1 Haziran"], "Onur Tekin, 1 Haziran"),
    ("güncel karar", "Şu anda geçerli olan sıcaklık alarmı eşiği kaç derece?", [num("31")], "31"),
    ("güncel karar", "Ağ geçidinde şu anda hangi yazılım sürümü kullanılıyor?", [r"2\.3\.8"], "2.3.8"),
    ("birleştirme", "İki ağ geçidi kesintisi toplam kaç dakika sürdü?", [num("135")], "45 + 90 = 135"),
    ("birleştirme", "Harcamaların toplamı kaç TL?", [num("94.000")], "94.000"),
    ("birleştirme", "B ve D seralarında toplam kaç sensör var?", [num("11")], "6 + 5 = 11"),
    ("birleştirme", "Elif Kara'nın sorumlu olduğu açık işler neler?", ["vana", "kablo kanalı"], "Yedek vana siparişi, D serası kablo kanalı"),
    ("birleştirme", "B serasındaki vana arızasının nedeni neydi ve ne kadar fazla su aktı?", ["kireç", num("1.200")], "Kireç, 1.200 litre"),
    ("birleştirme", "Hangi sensör, neden değiştirildi?", ["D3", "yoğuş|yoğunlaş"], "D3, yoğuşma"),
    ("belgede yok", "Mert Yalın'ın telefon numarası nedir?", [ABSENT], "Belgede yok"),
    ("belgede yok", "A serasında hangi ürün yetiştiriliyor?", [ABSENT], "Belgede yok"),
    ("belgede yok", "18 Mart kesintisinde kaç bitki zarar gördü?", [ABSENT], "Belgede yok"),
    ("belgede yok", "Sensörlerin markası nedir?", [ABSENT], "Belgede yok"),
]
