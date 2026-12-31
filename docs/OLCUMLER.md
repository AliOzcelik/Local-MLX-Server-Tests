# Bilig · Mac üzerinde yerel LLM karşılaştırması

İlk iki turun ayrıntılı ölçüm notları. Genel anlatım: [README](../README.md).

**Güncel** · [İki turu etkileşimli karşılaştır](../results/karsilastirma/index.html) · [MLX-LM karşılaştırması](../results/karsilastirma/MLX.md) · [Kategori tabloları](../results/karsilastirma/RAPOR.md)

**İlk tur** · [Etkileşimli incele](../results/ilk/index.html) · [Kategori tabloları](../results/ilk/RAPOR.md) · [Ham ölçümler](../results/ilk/raw.jsonl)

HTML raporu çevrimdışı çalışır. Model satırında bir kategori seç. Alttaki **Yanıt incelemesi** bölümünde görevler ve modeller arasında geçiş yapabilirsin. Hız ve kalite birlikte dengeli profili oluşturur. JSON ve uzun bağlamda iki ayrı koşul vardır.

## Güncel öneri (MLX-LM turu, 29 Aralık 2026)

| İş | Kullan | Neden |
|:--|:--|:--|
| Aynı uzun belgeye art arda soru | Native Gemma 12B NVFP4, 512 adım | Uzun tablo 5/5. İlk soru 22,3 sn, sonrakiler 0,69 sn. Ollama MLX her soruda yaklaşık 24 sn harcadı. Kurulum istemiyorsan Ollama `gemma4:12b-it-qat` yakın sonuç verir (24,1 sn, sonra 0,84 sn). |
| Aynı iş, daha hızlı | Native Gemma E4B, 512 adım | Uzun tablo 5/5. İlk soru 5,2 sn, sonrakiler 0,25 sn. Araçta 3/5, kodda 1/5 aldı. Tepe tahsis 9,0 GiB ve sistem kritik bellek baskısı bildirdi. |
| Mergen, araç kullanımı | [MLX sunucusu](#mergen-ile-deneme) | Mergen'in kendi 24 sorusunda iki motor da 23 doğru. Medyan 1,9 sn, Ollama'da 4,5 sn. |
| Metin veya kod düzeltme | [MLX sunucusu](#mlx-sunucusu) | Yanıt, verilen metni tekrar ettiği için [tahminli üretim](#tahminli-üretim) 68–84 token/sn veriyor. Ollama yaklaşık 20–22. |
| Serbest yazı, sohbet | [MLX sunucusu](#mlx-sunucusu) | 28–35 token/sn, Ollama 20–22. |
| Kod ifadeleri | Ollama `gemma4:12b-it-qat` veya 12B NVFP4 | Hepsi 5/5, medyanlar 1,0–1,2 sn. Motor değiştirmek kazanç getirmedi. |
| Şemalı JSON | Ollama `qwen3.5:2b-mlx` | 5/5, medyan 413 ms. Bellek darsa native Qwen 2B 4 bit de 5/5 aldı (520 ms, 0,99 GiB ağırlık). |

Bu turda öğrenilenler:

- **Motor kaliteyi düşürmedi.** Ollama'nın 12B ağırlıkları native MLX-LM'de aynı puanları aldı. mlx-community'nin 4 bit sürümü ise araç ve kodda 4/5'te kaldı, Türkçede 8 yerine 6 aldı ve bir yanıta özel token sızdırdı. Nedeni sonradan bulundu: MLX-LM, Gemma 12B'nin `suppress_tokens` ayarını uygulamıyordu. Düzeltildi, bu sürümün puanı yeniden ölçülmedi.
- **Ağırlıkları bellekte sabitlemek belirleyici oldu.** Ortak metni işleyen kendi döngümüz MLX-LM'in `wired_limit` korumasının dışında kalıyordu. 12B'de ilk soru 43–84 sn arasında oynuyordu. Düzeltmeden sonra iki turda da 22,9 sn sürdü.
- **512 tokenlık adım** 12B'de hızı düşürmeden MLX tepe tahsisini 8,31 GiB'den 7,38 GiB'ye indirdi.
- **KV sıkıştırması gerekmedi.** Qwen 4B'de önbelleği 192 MiB'den 89 MiB'ye indirdi ama hızlandırmadı. Kullanılan MLX-LM sürümü Gemma'nın kayan pencereli katmanlarını sıkıştıramıyor.
- **Qwen 2B'de 6 ve 8 bit** 4 bite göre belirgin bir kalite kazancı vermedi. 4 bit sürüm 121, MXFP8 62 token/sn üretti.
- **Belge sorularında** iki Gemma da bilgi bulmada 17/17 aldı ama hesapta hata yaptı. [Hesap aracı](#hesap-aracı) eklenince 12B yeni 20 soruda 20/20, E4B 18/20 aldı.

Sınırlar: her grupta beş soru var, bir hata puanı 20 yüzde puanı değiştirir. Belge sorgulama için `./bilig belge` komutunu kullan. `./bilig chat` yalnızca sohbet geçmişini önbellekte tutar. Qwen satırları sabitleme düzeltmesinden önce ölçüldü. Qwen 9B'nin native ilk uzun sorgusu (31,7 sn) bu yüzden olduğundan yavaş görünebilir.

## İlk turdan kullanım önerisi

Dokuz yapılandırmada 405 görev ölçüldü. Düşünme kapalıydı. Türkçe puanlarını asistan verdi. Kalite puanları kısa cevap anahtarıyla birebir eşleşmeye dayandığı için genel zekâ değerlendirmesi olarak kullanılamaz.

- **Günlük sohbet ve Mergen** için `gemma4:12b-mlx` ile başla. Türkçe 8/10, araç kullanımı 5/5. İlk kurulum gerektirmeden `ollama run gemma4:12b-mlx` ile açabilirsin. Sohbet ayarlarının değişmesi ölçümleri etkiler.
- **Yapısal veri çıkarma** için `qwen3.5:2b-mlx` ile birlikte API'ye JSON şeması gönder. Beş doğru görevde medyan 413 ms.
- **Kod ifadeleri ve aynı belgeyi tekrar sorgulama** için `gemma4:12b-it-qat` iyi bir seçenek. Doğrudan llama.cpp ile kod medyanı 1.037 ms, Ollama ile 1.074 ms. Küçük fark yüzünden yalnızca kod için motor değişimi önermiyorum. Yaklaşık 4.380 tokenlık belgenin ilk sorgusunda iki motor da 24–25 saniye sürdü. Devam sorguları sırasıyla 727 ve 836 ms'ye indi.
- **Kısa görevler ve yeni belgeler** için `gemma4:e4b-mlx` hızlıydı. İlk uzun sorgu 5,7 saniyeydi. Ancak soğuk yüklemede ve ilk uzun sorguda sistem kritik bellek baskısı bildirdi. Model tahsisi 9,04 GiB, 12B MLX'te 6,98 GiB oldu. Arka plandaki diğer uygulamalar da baskıyı etkileyebilir.
- **Bellek** için llama.cpp kaydı (`llama-server.log`, depoda yok) 49/49 GPU katmanı ve 8K için 128 + 480 = 608 MiB F16 KV gösteriyor. Kayan pencereye 1536 hücre ayrıldığı için bu değer teorik 448 MiB tahmininden yüksek. Tek başına KV sıkıştırması modelin tamamını bu oranda küçültmez.

## MLX sunucusu

```sh
./bilig sunucu baslat            # Gemma 12B, http://127.0.0.1:8090/v1
./bilig sunucu baslat --hizli    # Gemma E4B
./bilig sunucu durum
./bilig sunucu durdur
```

OpenAI uyumlu API sunar ve yalnızca bu Mac'ten erişilir. MLX-LM'in kendi sunucusunu [sunucu.py](../sunucu.py) şu eklerle çalıştırır: NVFP4 ölçekleri, modelin yasakladığı tokenlar, tahminli üretim, 512 adım, bellekte sabit ağırlık, 1,5 GB önbellek sınırı, kapalı düşünme. İstekteki `chat_template_kwargs` düşünmeyi yeniden açabilir. 15 dakika istek gelmezse model bellekten çıkar (denemede 7,74 → 0 GiB) ve ilk istekte yeniden yüklenir. Süre `--bosta` ile değişir.

### Ollama ile kıyas

Gemma 12B, aynı 29 görev, 8.192 bağlam, aynı istemci saati, tek tur. Süreler milisaniye. MLX sunucusu ve Ollama MLX aynı ağırlıkları kullanır, GGUF farklıdır.

| İş | MLX sunucusu | Ollama MLX | Ollama GGUF |
|:--|--:|--:|--:|
| Kısa görev, sonraki medyan | **492** | 583 | 525 |
| Araç isteği, sonraki medyan | **439** | 941 | 1.686 |
| Kod ifadesi, sonraki medyan | **759** | 1.346 | 1.188 |
| 110 token üretim, sonraki medyan | **1.394** | 5.155 | 5.560 |
| Uzun yönergeli sohbet, sonraki medyan | **742** | 1.328 | 1.303 |
| Uzun metin + soru, ilk | **22.021** | 23.596 | 22.858 |
| Uzun metin + soru, sonraki medyan | **625** | 22.621 | 768 |

Doğru sayısı üçünde de aynı: kısa 4/5, araç 5/5, kod 5/5, uzun 5/5, sohbet 6/6.

- **MLX sunucusu yedi satırın hepsinde en hızlısı.** Fark, aşağıdaki tahminli üretimden geliyor. Kısa görevlerde üçü birbirine yakın. İlk uzun metinde kazanç küçük, çünkü orada süreyi üretim değil okuma belirliyor.
- **Ollama MLX'in zayıf noktası** kullanıcı mesajındaki uzun metin: her soruda baştan işledi. Uzun metin sistem mesajındayken (sohbet testi) önbelleği tuttu. Yani metni sistem mesajına koymak Ollama'da da işe yarayabilir. Bu, uzun belgeyle denenmedi.
- **Ollama GGUF'un zayıf noktası** kısa araç istekleri: ortak yönergeyi önbellekten okumadı.
- **Önbellek yeniden yazıldı.** 12B'de 2.000 tokenlık tek bir kayıt 340–480 MB tutuyor. MLX-LM her istekte birkaç ayrı kayıt saklıyor ve kullanılanı öne almıyor, bu yüzden 1,5 GB sınırına tek konuşma sığıyordu. Artık her kayıt 512 token geriye sarılabiliyor ve kısa bir konuşmaya tek kayıt yetiyor. Sınıra yaklaşık üç konuşma sığar.
- **Tırnaksız araç değeri onarılır.** Gemma bazen `call:read_file{path:a.csv}` yazıyor, MLX-LM bu çağrıyı sessizce atıyordu.
- Sunucu şemalı JSON desteklemez. Onun için Ollama'yı kullan.

### Mergen ile deneme

Mergen'in kendi sınavından ([mergen_olc.py](../mergen_olc.py)) seçilen aynı 24 Türkçe ve yerel araç sorusu. Her soru gerçek asistan koduyla, yaklaşık 2.000 tokenlık yönerge ve araç listesiyle çalıştı. Sıcaklık 0,7, tek tur.

| | MLX, düşünme kapalı | Ollama, düşünme kapalı | MLX, düşünme açık | Ollama, düşünme açık |
|:--|--:|--:|--:|--:|
| Doğru araç ve değer | 23/24 | 23/24 | 23/24 | **24/24** |
| 10 saniye içinde doğru | **23/24** | 17/24 | **18/24** | 10/24 |
| Medyan | **1,9 sn** | 4,5 sn | **4,2 sn** | 12,2 sn |
| En yavaş %10'un başladığı yer | **9,4 sn** | 10,5 sn | **11,6 sn** | 15,7 sn |
| Yönerge önbellekten geldi | 19/24 | 15/24 | 19/24 | 14/24 |

- **Kazancın iki kaynağı var:** daha hızlı üretim ve yönergenin daha az yeniden okunması. Yönerge yeniden okununca yanıt yaklaşık 8 sn uzuyor.
- **İki motorda da kalan yavaşlık:** Mergen'in hafızası değişince yönerge baştan okunur, çünkü bilgiler araç listesinden önce geliyor. Mergen'deki `memory_after_tools` ayarı hafızayı araçlardan sonraya alır ve bu durumda ilk tokenı 9,2 → 1,3 sn'ye indirir. Varsayılan kapalı. [Hız ve doğruluk ölçümü](../results/mergen/SIRA.md).
- Doğruluk farkı bir soru. Aynı soruyu (Dubai saati) Ollama da düşünme kapalıyken yanlış yaptı, yani bu motor farkı sayılmaz.
- Ölçüm Mergen'in dosyalarını değiştirmez. Gizli anahtarlar boş verilir, internet, takvim, ekran ve ağ araçları kapalıdır, veritabanları geçicidir. Bu yüzden web araması gibi işler ölçülmedi.

- **Mergen'de seçmek için:** `.env` içindeki `MODELS` listesinde `gemma4-mlx` adıyla kayıtlı, varsayılan `gemma4` (Ollama). Önce `./bilig sunucu baslat`, sonra sohbette `/model gemma4-mlx`. Dönmek için `/model gemma4`. Çalışan Mergen servisleri listeyi yeniden başlayınca okur. Sunucu birkaç dakika boş kalınca ilk yanıt gecikebilir: denemede 25 sn sürdü, sonraki 2 sn. Bellek dolu olduğu için model büyük olasılıkla diske taşınıyor.
- **Mergen'i tümüyle geçirmeden önce:** finans yargıcı ve haftalık özet `json_schema`, derin araştırma `json_object` istiyor. MLX sunucusu bu istekleri kabul eder ama biçimi zorlamaz. Bu işler Ollama'da kalmalı ya da ayrıca denenmeli. İki model birden 16 GB'a sığmaz.

Tekrar için sunucu açıkken: `~/Desktop/mergen/venv/bin/python -B mergen_olc.py mlx`, sonra sunucuyu durdurup `ollama`. Düşünme için `--dusunme` ekle.

### Tahminli üretim

**NVFP4 Metal çekirdeği.** Ana model 8 tokenı birlikte denetlerken matris çarpımlarının çoğunu [özel bir Metal çekirdeği](../nvfp4_8.metal) yapar. [Ölçümlerde](../results/metal/README.md) sıcaklık sıfırda üretim hızı 34,74 → 36,30 token/sn (%4,5), sıcaklık 0,7'de 26,88 → 28,07 token/sn (%4,4) oldu. Tekrar ölçümü de %4,6 ve %4,4 verdi. Her turdaki 20 karşılaştırmada 1.536 token ve bunların logaritmik olasılıkları aynı kaldı. Çekirdek yalnızca M2 Pro, MLX 0.33.0 ve Gemma 12B'de, sunucu boştayken 273 projeksiyonun hepsi MLX ile aynı sonucu verirse açılır. Aksi halde MLX kullanılır. MLX güncellenirse çekirdek kapanır ve sürüm yeniden denenmelidir.

**Ana modelde doğrulama.** Gemma 12B sunucusu boşta kaldığında eş ölçekli matrisleri katman katman birleştirir. İleri beslemede iki işlem birlikte yapılır. Dikkat katmanındaki birleştirme yalnızca bir veya iki konumluk geçişlerde kullanılır. [Ölçümlerde](../results/verify/README.md) sıcaklık sıfırda üretim hızı %0,82, sıcaklık 0,7'de %0,65 arttı. 20 karşılaştırmadaki 1.536 token ve bunların logaritmik olasılıkları değişmedi.

**Serbest yazı.** [Taslak modeli deneyi](../results/free/README.md) sonrasında tek tahmin adımı MLX ile derleniyor. Aynı durumdaki 224 çağrıda taslak süresi %4,36 kısaldı. Toplam üretim hızındaki fark %0,4'ün altında kaldı. Sıcaklık 0 ve 0,7 ile yapılan 20 karşılaştırmada 1.536 çıktı tokenı ve tüm taslak önerileri eşleşti. Kabul kuralları değişmedi.

**Güncelleme · 32 tokenlık doğrulama.** Gemma 12B sunucusu, taslak model yüklüyken sıcaklığı sıfır ve yanıt sınırı en az 32 token olan isteklerde uzun kopyaları hızlandırır. Son 8 token önceki bir bölümle eşleşirse ve devamında 31 token varsa ana model 32 tokenı birlikte işler. Diğer durumlarda eski yöntem sürer. Örnekleme kullanan istekler değişmedi.

[İki turluk motor ölçümünde](../results/spec/README.md) 12 görevde toplam hız 54,65 → 58,85 token/sn oldu. 24 karşılaştırmada tüm tokenlar aynı kaldı. En büyük kazanç tablo ve kodda görüldü. JSON çıkarma yaklaşık %6 yavaşladı. Aşağıdaki sunucu ölçümleri bu değişiklikten önce yapıldı.

Model normalde her adımda bir token üretir. Tahminli üretimde sıradaki birkaç token önceden tahmin edilir ve model hepsini tek adımda denetler. Tutmayan tahmin atılır. İki kaynak birlikte çalışır:

1. **Bağlam** ([tahmin.py](../tahmin.py)): aynı kelimeler daha önce geçtiyse devamı oradan alınır. Bedeli yok.
2. **Taslak model** ([taslak.py](../taslak.py)): Google'ın `gemma-4-12B-it-assistant` modeli. 12B'nin iç durumunu ve önbelleğini okuyan 4 küçük katman. 806 MB dosya, 4 bite sıkıştırılınca bellekte yaklaşık 0,25 GiB. `models/` altında yoksa sunucu onsuz çalışır.

Gemma 12B, sunucu üzerinden, üretim hızı (token/sn):

| Yanıt | İkisi birlikte | Yalnızca bağlam | Tahminsiz | Ollama MLX |
|:--|--:|--:|--:|--:|
| Kodda ad değiştirme | **83,9** | 64,8 | 20,6 | 21,8 |
| Yazım düzeltme | **73,2** | 48,0 | 21,0 | 21,6 |
| Metinden JSON çıkarma | **68,4** | 29,6 | 20,7 | 21,7 |
| Serbest anlatım | **27,8** | 20,7 | 20,9 | 21,8 |
| Kısa mektup | **34,6** | 21,2 | 20,8 | 21,8 |

- **Serbest yazıda kazanç 1,25–1,7 kat** (motor içinde beş metin). Google'ın duyurduğu 3 kata bu Mac'te yalnızca düzenli veya tekrarlı metinde ulaşılıyor.
- Taslak, emin olmadığı yerde kısa, emin olduğu yerde uzun tahmin yapar. Kaç tokenın denetleneceğini ölçülmüş süreler seçer: 6–8 tokenı birlikte denetlemek tek token üretmenin 1,55 katı sürüyor, 4–5 tokendan ucuz.
- 4 ve 8 bit taslak aynı ortalama hızı verdi (29,9). Sıkıştırılmamış taslak daha yavaştı.
- **Kalite düşmedi.** Doğru sayıları aynı kaldı. Serbest metnin kelimeleri değişebilir: tokenlar topluca işlenince puanlar en çok 0,5 oynuyor. MLX'in kendi önbelleği de aynı oynamayı gösterdi, yani neden tahmin değil.
- Üst üste iki bağlam tahmini tutmazsa bağlam tahmini durur, taslak sürer.
- E4B'de yalnızca bağlam tahmini var (alıntı 41 → 114, kod düzenleme 43 → 103 token/sn). Onun taslak modeli indirilmedi.
- Tekrar cezası (`repetition_penalty` vb.) isteyen isteklerde ve Qwen'de tahmin kapalıdır. Qwen'in önbelleği geri alınamıyor.
- `--tahminsiz` ikisini de kapatır. `python3 sunucu_olc.py ad --groups write` bu tabloyu, `.venv/bin/python tahmin_olc.py --draft gemma-4-12B-it-assistant --bits 4 --depth 7` motor içi ölçümü tekrarlar.

Tekrar için sunucu açıkken `python3 sunucu_olc.py ad`, Ollama için `python3 sunucu_olc.py ad --ollama gemma4:12b-mlx`. Ham kayıtlar `results/sunucu/` içinde.

## Belgeye soru sorma

```sh
./bilig belge notlar.md                      # belgeyi bir kez işler, sonra art arda soru alır
./bilig belge notlar.md "Son karar neydi?"   # tek soru
./bilig belge --hizli notlar.md              # Gemma E4B, daha hızlı ama daha çok bellek kullanır
```

Bu dosyanın yaklaşık 5.400 tokenlık eski hâliyle yapılan tek denemede hazırlık 12B'de 31,7 sn, `--hizli` ile 12,4 sn sürdü. Hesap aracından önce sonraki üç yanıt sırasıyla 1,2–3,7 sn ve 0,5–2,4 sn aldı. Güncel süreler aşağıda.

- UTF-8 düz metin okur (txt, md, csv, json, kod). PDF ve Word desteklenmez.
- Her soru ayrı yanıtlanır, önceki soruyu hatırlamaz. Hazırlanan belge program kapanınca silinir.
- Belge, soru ve yanıt toplamı varsayılan olarak 8.192 tokenla sınırlıdır. `--baglam` ile artırılabilir ama daha uzun bağlam ölçülmedi. Yanıt sınırı 512 tokendır, `--yanit` ile değişir.

### Hesap aracı

Model hesap gerektiren soruda yalnızca işlemi yazar, sonucu [hesap.py](../hesap.py) bulur. İşlem yanıtın altında görünür, örneğin `[hesap: 6 + 5 = 11]`. Dört işlem, parantez ve `sure(09:50, 11:05)` desteklenir.

Eski set 20 sorudur (3 hesap) ve aracı geliştirirken kullanıldı. Yeni set başka bir [yapay rapor](../cases/belge2.py) (yaklaşık 900 token) ve 20 sorudur (12 hesap). Komut dondurulduktan sonra her modelde bir kez çalıştırıldı.

| | Gemma 12B | Gemma E4B (`--hizli`) |
|:--|--:|--:|
| Eski set, araçsız → araçlı | 17 → 20/20 | 18 → 19/20 |
| **Yeni set, araçlı** | **20/20** | **18/20** |
| Yeni sette yalnızca hesap | 12/12 | 10/12 |
| Hesaplı yanıt medyanı (yeni set) | 5,9 sn | 1,9 sn |
| Hesapsız yanıt medyanı (eski set), araçsız → araçlı | yaklaşık 1,3 → 3,3 sn | yaklaşık 0,6 → 1,2 sn |

- **Hesap önemliyse varsayılan 12B'yi kullan.** İki sette de hatasızdı.
- **E4B'de işlem satırını kontrol et.** Kod doğru hesaplar ama model işlemi yanlış kurabilir. Yeni sette tablodan 174 yerine 717 okudu, bir ortalamada da parantezi unuttu. Eski sette iki süreyi toplayamadı ve "Hesap kurulamadı" dedi.
- **Bedeli hız.** Her soruda önce hesap gerekip gerekmediği soruluyor. Bu yönergeyi ana isteme eklemek daha hızlıydı ama bilgi sorularını bozduğu için ayrı adımda bırakıldı.
- Sınavdan sonra tek değişiklik yapıldı: başlangıcı ve bitişi aynı olan süre artık reddediliyor. E4B'nin eski seti bununla yeniden ölçüldü. Yeni sette böyle bir işlem yoktu.
- Yeni set araçsız ölçülmedi. Sonuçlar iki yapay belge ve tek tura dayanıyor.

Tekrar için `.venv/bin/python verify_belge.py --set yeni` veya `--set eski`, E4B için `--hizli` ekle. Yanıtlar ve ara adımlar `results/belge/hesap-*.json` içinde.

### 20 soruyla ilk doğrulama (hesap aracından önce)

Ayar seçiminde kullanılmamış [yapay bir proje raporu](../cases/belge.py) (yaklaşık 3.700 token) ve 20 soru, düşünme kapalı, tek tur. Kurallar modeller çalışmadan önce yazıldı, yanıtların hepsi ayrıca okundu.

| Soru türü | Gemma 12B | Gemma E4B (`--hizli`) |
|:--|--:|--:|
| Tek bilgi, tablo, güncel karar | 10/10 | 10/10 |
| Birden çok bilgiyi bulup birleştirme | 3/3 | 3/3 |
| Belgede olmayan bilgiyi uydurmama | 4/4 | 4/4 |
| Hesap (toplama, süre) | **0/3** | **1/3** |
| **Toplam** | **17/20** | **18/20** |
| Belgeyi hazırlama (yükleme hariç) | 19,2 sn | 10,1 sn |
| Yanıt medyanı | 1,28 sn | 0,64 sn |
| MLX tepe tahsisi | 7,38 GiB | 9,00 GiB |

- **Bilgi bulmak için ikisi de uygun, araçsız hesap için ikisi de değil.** Doğru sayıları buldular ama yanlış topladılar. Örneğin 12B 6 ve 5 sensöre 12 dedi, ikisi de 94.000 TL'lik harcamayı 93.000 TL buldu.
- İki model de %95 hedefinin (19/20) altında kaldı. Bir soruluk fark E4B'nin daha doğru olduğunu göstermez.
- Otomatik puan E4B'ye 19 verdi. Bir yanıtta önce 13 deyip sonra 11'e düzelttiği için elle yanlış sayıldı.

Tüm yanıtlar: [12B](../results/belge/gemma-4-12B-NVFP4.json) · [E4B](../results/belge/gemma-4-E4B-mixed.json)

## MLX-LM ile çalıştırma

```sh
python3.13 -m venv .venv && .venv/bin/pip install -r requirements-mlx.txt
.venv/bin/python fetch_mlx.py gemma-4-12B-it-4bit   # sohbet şablonu buradan alınır
.venv/bin/python reuse_mlx.py 12b                   # Ollama ağırlıklarını yeniden sıkıştırmadan aktarır
./bilig chat gemma-4-12B-NVFP4
./bilig mlx gemma-4-12B-NVFP4 --cache --step 512 --run deneme
./bilig mlx gemma-4-12B-NVFP4 --tune wired --run deneme
./bilig compare
```

12B paketindeki NVFP4 ağırlıkları katman başına ek bir ölçek kullanıyor. MLX-LM 0.32.2 bunu katmanlara iletmediği için [nvfp4_scale.py](../nvfp4_scale.py) ekliyor. Bu klasörü doğrudan `mlx_lm.chat` veya `mlx_lm.server` ile açma. Ölçekler yüklenmez ve yanıtlar bozulur. `./bilig chat` bunu kendisi halleder.

## Yeniden çalıştırma

macOS üzerinde Python 3, çalışan yerel Ollama ve kod puanlaması için Node.js gerekir. İlk tur Python 3.14 ve Node.js 26 ile çalıştırıldı. Yerel sunucu adresi `127.0.0.1:11434`. Yeni model indirilmez. Çalışan başka bir modele dokunulmaz.

```sh
cd bilig   # deponun klasörü
./bilig test
./bilig benchmark --run deneme --models qwen3.5:4b-mlx gemma4:12b-it-qat
./bilig review deneme
./bilig results deneme
```

- `--models` verilmezse [aday listesi](../cases/__init__.py) taranır. Yalnızca diskte olan etiketler çalıştırılır. Aynı `--run` adı eksikleri tamamlar. Sıfırdan ölçüm için farklı ad ver.
- `--groups fast quality turkish agent json schema coding long` ile istenen grupları seç. Hız ve kalite gruplarını birlikte çalıştırmak dengeli profili de hesaplar. `--smoke` ayrı bir dizinde kısa doğrulama yapar.
- `./bilig llama --run deneme` aynı Gemma 12B QAT GGUF dosyasını bağımsız llama-server ile dener. Kurulu sürümün GGUF ve araç şablonunu desteklemesi gerekir. Sunucu yalnızca test sırasında yerel bir portta çalışır.
- `./bilig review deneme` puansız Türkçe yanıtları model isimlerini göstermeden listeler. Puanları `results/deneme/ratings.json` içinde yanıt kimliğinden 0, 1 veya 2 değerine eşle. [İlk turun örneği](../results/ilk/ratings.json). Aynı sorudaki birebir aynı yanıtlar tek puan paylaşır. Eksik puanlar sıfır sayılmaz.
- `./bilig results deneme` ölçümleri yeniden çalıştırmadan `index.html`, `RAPOR.md`, `scores.json` ve `leaders.json` üretir. Kod örnekleri sadece izin verilen kısa ifadeler için kısıtlı alt süreçlerde test edilir. Gerçek araç çalışmaz.
- `results/smoke` geliştirme öncesi kontrol verisidir. Görev metinleri daha sonra netleştirildi. Karşılaştırmada yalnızca `results/ilk` kullanılır.

Bu çalışmada beşer örnekli ön eleme yapıldı. Tek bir görevde ilk deneme başarısı esas alındı. Seçilen modellerin üretim ayarlarını belirlemek için aşağıdaki genişletilmiş deney planı kullanılabilir.

## 1. Ayrı ayrı ne seçeceğiz?

| Profil | Deneme | Kazananı belirleyen ölçüt |
|---|---|---|
| Hız | Kısa sınıflandırma, basit komut, tek satırlık yanıt | En az %95 doğru sonuç verenler arasında en kısa medyan görev süresi. İlk görünür yanıt ve üretim hızını da ayrı listele. |
| Kalite | Türkçe çıkarım, çok koşullu talimat, metne dayalı soru | Önceden hazırlanmış cevap anahtarına ve kör değerlendirmeye göre en yüksek doğruluk. Eşitlikte daha kısa süre. |
| Dengeli | Aynı genel görev setinde hız, doğruluk ve bellek | En iyi kalite puanının 3 yüzde puanı içindeki en hızlı seçenek. Süreler yakınsa daha az bellek kullananı seç. |
| Türkçe sohbet | Çok turlu konuşma, düzeltme, özet, üslup | Anlamı koruma, doğallık ve talimata uyumdan tam puanın en az %90'ını alanlar arasında en kısa ilk görünür yanıt süresi. |
| Mergen | Doğru araç ve argüman, eksik bilgiyi sorma, araç kullanmama, iki adımlı görev | Önce görev başarısı, sonra başarılı görevin toplam süresi. İstenmeyen işlem çağrısı yapan adayı ele. |
| JSON | Türkçe metinden alan çıkarma, tarih, birim, boş değer, iç içe nesne | Tüm testlerde geçerli JSON ve şema uyumu. Sonra alan doğruluğu ve süre. Serbest üretim ile şema zorlamayı ayrı raporla. |
| Kod | Python ve TypeScript hata düzeltme, küçük fonksiyon, sınır durumları | İlk denemede tüm birim testlerini geçen görev oranı. Eşitlikte çözüm süresi. |
| Uzun bağlam | Metnin başı, ortası ve sonundan bilgi bulma, iki kaydı birleştirme, olmayan bilgiyi reddetme | En az %95 doğrulukla, kesilme ve kalıcı swap artışı olmadan tamamlanan en uzun girdi. Her uzunlukta hız ve belleği ayrıca karşılaştır. |

Örneğin “Samruk'un son pil seviyesini getir” isteğinde Mergen için yalnızca doğru okuma aracının doğru cihazla çağrılmasını bekle. “Pil seviyesi %18, sıcaklık bildirilmedi” metninde JSON için `{"pil_yuzde":18,"sicaklik_c":null}` bekle. Araçları sahte yanıtlarla çalıştır, gerçek cihaza komut gönderme.

## 2. Bu Mac'te nereden başlayacağız?

MacBook Pro, M2 Pro, 12 CPU ve 19 GPU çekirdeği, 16 GB birleşik bellek. Metal aygıtı `MTL0` olarak doğrulandı. Metal'in önerdiği çalışma kümesi yaklaşık 11,8 GiB. Bu değer anlık boş RAM veya kesin bir üst sınır değildir.

| Yerel Ollama etiketi | Diskteki paket | Öncelikli deneme |
|---|---:|---|
| `qwen3.5:0.8b-mlx` | 1,24 GB | En düşük gecikme, basit sınıflandırma |
| `qwen3.5:2b-mlx` | 3,12 GB | Hız, JSON, kısa sohbet |
| `qwen3.5:4b-mlx` | 3,97 GB | Tüm profiller için küçük referans |
| `qwen3.5:9b-mlx` | 8,90 GB | Kod, Mergen, kalite |
| `gemma4:12b-mlx` | 6,77 GB | Türkçe, kalite, Mergen, uzun bağlam |
| `gemma4:12b-it-qat` | 7,15 GB | Aynı GGUF dosyasıyla Ollama ve llama.cpp karşılaştırması |

Boyutlar yerel manifestlerdeki katmanların toplamıdır. RAM tüketimi çalışırken ölçülecek. Ollama 0.40.20 bu altı aday için de araç ve düşünme desteği bildiriyor. Gerçek başarıyı görev testleri gösterecek.

İkinci turda diskteki `ornith-1.5:9b` ve `gemma4:e4b-mlx` seçeneklerini finalistlerle karşılaştır. `gemma4:26b-a4b-it-qat` paketinin boyutu 15,63 GB. Sistem ve önbellek için alan dar olduğundan ilk turun dışında tut.

## 3. Deney sırası

1. **Ön eleme.** Ollama'nın mevcut ayarlarını kaydet. İlk olarak Qwen 4B ve iki Gemma 12B sürümünde aynı kısa Türkçe, araç, JSON ve kod örneklerini çalıştır. Ardından diğer üç Qwen boyutunu ekle. İlk turda aday başına her görev ailesinden 5 örnek kullan. Hız, kalite ve denge için aynı görevlerin sonuçlarını tekrar kullan. Ön elemede kesin başarı eşiği uygulama. Her profilde en iyi iki adayı ve yakın sonuçları finale al.
2. **Motor karşılaştırması.** Önce Gemma 12B Q4_0'ın aynı dosyasını Ollama GGUF ve llama-server ile çalıştır. Model katmanının özeti `sha256:faff1a63667fac17ac5e777f47114688fcefea96e220e211aaa8d62c2c4561f1`. Dosyayı Ollama manifestinden çöz, kopyalama. Metin testinde projektör gerekmez. Aynı sohbet şablonunu, özel tokenları ve durdurma koşullarını doğrula. Fark varsa sonucu uygulama düzeyinde raporla. Gemma MLX sürümü NVFP4 kullandığı için bu yarışta hem format hem motor değişir.
3. **Ayar taraması.** Tek seferde tek değişkeni değiştir. Önce 4096 ve 8192 bağlam, ardından finalistlerde 16384 ve kaynaklar uygunsa 32768 dene. GGUF tarafında F16 KV ile başla, Flash Attention açıkken Q8_0 KV ile kıyasla. Q4_0 KV'yi sadece bellek darsa dene. llama.cpp için `batch/ubatch` sırasıyla 512/256, 1024/512 ve 2048/512 olsun. Gerçek GPU aktarımını ve uygulanan değerleri kayıttan doğrula. Ollama MLX'in aynı GGUF ayarlarını kullandığını varsayma.
4. **İş yüküne göre iyileştirme.** Mergen'de sabit sistem mesajı ve araç tanımlarıyla önbellek kullanımını, ardından yalnızca ilgili araçları göndermeyi ayrı ölç. Kod ve kalite finalistlerinde düşünme açık ve kapalı sonuçlarını ayır. Uzun bağlamda girdi boyutunu gerçekten büyüt, yanıt ve şablon için pay bırak. Girdinin sessizce kesilmediğini denetle.
5. **Final.** Ayar seçiminde kullanılmamış en az 20 farklı örnekle her profili doğrula. Uzun bağlam için her uzunluğu ayrı puanla. Bir aday eşiği geçemezse o profili boş bırak. Yakın sonuçlarda ikinci oturumda sırayı ters çevir. %5'in altındaki süre farkı tekrarlanamıyorsa daha az RAM kullanan ve mevcut iş akışına daha kolay uyan seçeneği tercih et.

## 4. Ölçüm kuralları

- Adaptöre bağlı, aynı güç modunda, tek model ve tek eşzamanlı istekle çalış. Arka plan yükünü ve başlangıç swap değerini kaydet. Yüklü başka model varsa testten önce çakışmayı çöz. Sistem ayarlarını kalıcı değiştirme.
- Model bellekte yokken ilk isteği ayrı ölç. Model yüklüyken bir ısınma sonrasında sabit hız testini 5 kez tekrarla. Tekrarlı istemlerin önbellek avantajını ayrı ölç. Kalite örneklerini tekrar sayısıyla çoğaltma.
- Aynı görevde aynı metni ve çıktı bütçesini kullan. Destekleniyorsa sıcaklık 0, düşünme kapalı olsun. İlk taramada kısa yanıtlar için 128, kod için 1024 çıktı tokenı ayır. Kesilen yanıtları işaretle.
- İstek başlangıcından ilk görünür metne, ilk tamamlanmış araç çağrısına ve görevin bitişine kadar süreyi ayrı ölç. Yükleme, önbellekten gelen token sayısı, girdi işleme hızı, üretim hızı, tepe bellek, bellek baskısı ve swap değişimini kaydet. Metal belleğiyle süreç belleğini doğrudan toplama.
- Farklı tokenizer kullanan modellerde belirleyici ölçü doğru görevin tamamlanma süresidir. Token/s motoru incelemek için yararlı. Sonuçlarda medyanı, örnek sayısını ve hataları ver. En az 20 ölçüm olduğunda p95'i de göster.
- Sürekli artan swap veya yüksek bellek baskısı varsa daha büyük bağlama geçme. Kod testlerini ağsız, geçici ve sınırlandırılmış ortamda çalıştır. Tüm sunucuları yalnızca `127.0.0.1` üzerinden kullan.

## 5. MLX-LM ve TurboQuant ne zaman değer?

**llama.cpp** — Kurulu sürüm b9020. Bu sürümde `llama-bench -fa 1`, `llama-server -fa on` kullanıyor. Önce Gemma 12B yükleme ve kısa üretim kontrolü yap. `llama-bench` ile 512 ve 2048 token girdi, 128 token üretim ve farklı `-d` derinliklerini ölç. Uçtan uca süreyi gerçek sunucudan al. [llama-bench kılavuzu](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md)

**MLX-LM** — `.venv` içinde 0.32.2 ile denendi. Sonuçlar yukarıdaki güncel öneride. [MLX-LM](https://github.com/ml-explore/mlx-lm)

**TurboQuant** — Uzun bağlamda bellek sınırına gelirsek MLX Swift LM'nin belgelenmiş desteğini ayrı deney olarak değerlendir. Önce aynı motorda sıkıştırmasız ölç, ardından aynı model ve görevlerle TurboQuant'ı aç. Bu uygulama Gemma'nın kayan pencereli katmanlarını sıkıştırmıyor. [MLX Swift LM desteği ve sınırları](https://github.com/ml-explore/mlx-swift-lm/blob/main/Libraries/MLXLMCommon/Documentation.docc/kv-cache-quantization.md)

Yerel Gemma 12B GGUF dosyasındaki mimari bilgilere göre 40 katmanda 1024 tokenlık pencere, 8 katmanda tam bağlam var. Pencere sınırına uyan bir uygulamada ham F16 KV verisi 4K'da yaklaşık **384 MiB**, 8K'da **448 MiB**, 16K'da **576 MiB** tutar. Hesap her katmanın sakladığı token sayısı × KV başlık sayısı × (K + V boyutu) × 2 bayttır. 8K'da bunun yalnızca 128 MiB'ı tam bağlam katmanlarına ait. Gerçek tahsis, ek tamponlar ve motor davranışı farklı olabilir. Bu nedenle ilk deneyde TurboQuant yerine görev başarısı ve gecikmeye öncelik ver.

## 6. Yerel kullanım için planlanan çıktılar

- `cases/` altında sürümlenmiş test girdileri, beklenen yanıtlar ve sahte araçlar.
- `results/` altında ham ölçümler, model özetleri, sürümler ve profil başına karşılaştırma tablosu.
- `profiles/` altında her profilin birincil ve yedek modeli, motoru, bağlamı, KV ayarı, düşünme modu ve çalıştırma komutu.
- İlk sürümde profili elle seç. Sık model değişimi gerekiyorsa yükleme maliyetini ölçtükten sonra otomatik yönlendirmeyi değerlendir.

Ollama için [akış ve ölçüm alanları](https://docs.ollama.com/api/chat), [KV önbellek seçenekleri](https://docs.ollama.com/faq) ve [MLX önbellek davranışı](https://ollama.com/blog/mlx-performance) deney tasarımına temel oluşturur.
