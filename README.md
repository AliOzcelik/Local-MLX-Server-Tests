# Local MLX Server Tests - Bilig

16 GB belleği olan bir MacBook Pro'da (M2 Pro) Gemma 4 12B'yi olabildiğince hızlı ve doğru çalıştırmak için kurulmuş yerel bir MLX sunucusu, onu hızlandıran ekler ve aynı testten geçmiş yerel modellerin karşılaştırması.

Her şey bu Mac'te çalışır. Sunucu yalnızca `127.0.0.1` adresinden erişilir.

## Sonuç

Aynı ağırlıklar, aynı görevler, Gemma 4 12B (4 bit):

| | Bilig sunucusu | Ollama MLX | Kazanç |
|:--|--:|--:|--:|
| Araç isteği (medyan) | **439 ms** | 941 ms | 2,1 kat |
| Kod ifadesi (medyan) | **759 ms** | 1.346 ms | 1,8 kat |
| Kodda ad değiştirme | **83,9 token/sn** | 21,8 | 3,8 kat |
| Serbest anlatım | **27,8 token/sn** | 21,8 | 1,3 kat |
| Aynı uzun metne sonraki sorular | **0,6 sn** | 22,6 sn | 36 kat |
| Uzun metnin ilk okunması | **22,0 sn** | 23,6 sn | 1,1 kat |

Doğru yanıt sayısı iki tarafta da aynı kaldı. Ölçümler tek tur ve grup başına az sayıda görevle yapıldı, küçük farkları kesin sayma.

## Nasıl çalışıyor

```mermaid
flowchart TD
    A[İstek<br>OpenAI uyumlu API] --> B{Metnin başı<br>önbellekte var mı?}
    B -- var --> C[Yalnızca yeni kısmı oku]
    B -- yok --> D[512 tokenlık parçalarla oku]
    C --> E{Sıradaki tokenları<br>tahmin et}
    D --> E
    E -- aynı kelimeler<br>daha önce geçti --> F[Metinden kopyala]
    E -- geçmedi --> G[MTP taslak modeli<br>tahmin etsin]
    F --> H[Gemma 12B hepsini<br>tek geçişte denetler]
    G --> H
    H --> I[Tutanları yaz,<br>tutmayanları geri al]
    I --> E
```

## MLX sunucusu nasıl kuruldu

Temel, Apple'ın [MLX-LM](https://github.com/ml-explore/mlx-lm) kütüphanesindeki sunucu. [`sunucu.py`](sunucu.py) onu kopyalamaz; gerekli parçalarını çalışırken değiştirir.

1. **Ağırlıklar Ollama'dan alındı.** [`reuse_mlx.py`](reuse_mlx.py), Ollama'nın indirdiği NVFP4 (4 bit) ağırlıkları yeniden sıkıştırmadan MLX biçimine aktarır. Böylece iki motor birebir aynı ağırlıklarla karşılaştırılabildi.
2. **Bozuk çıktı düzeltildi.** Model önce anlamsız metin üretti. Pakette 329 katmanın her biri için ek bir ölçek vardı, MLX-LM bunları kullanmıyordu. [`nvfp4_scale.py`](nvfp4_scale.py) ölçekleri katmanlara bağlar ve modelin yasakladığı tokenları (`<image|>` gibi) engeller.
3. **Ağırlıklar bellekte sabitlendi.** Uzun metin okunurken sabit değillerdi, bu yüzden aynı metnin ilk okunması 43 ile 84 sn arasında oynuyordu. Düzeltince yaklaşık 23 sn'de sabitlendi.
4. **Metin 512 tokenlık parçalarla okunuyor.** Varsayılan 2.048 yerine 512, tepe belleği 8,31 GiB'den 7,38 GiB'ye indirdi. Hız düşmedi.
5. **Önbellek yeniden yazıldı.** Aşağıda anlatılıyor.
6. **Araç çağrıları onarılıyor.** Gemma bazen metin değerinin tırnağını unutuyor (`{path:a.csv}`) ve MLX-LM çağrıyı sessizce atıyordu. Sunucu yalnızca okunamayan çağrıyı düzeltip bir kez daha dener.
7. **Bellek geri veriliyor.** 15 dakika istek gelmezse model bellekten çıkar, ilk istekte yeniden yüklenir.

İstekler tek tek işlenir ve düşünme varsayılan olarak kapalıdır. İkisi de tek kullanıcı ve 16 GB bellek için seçildi.

## Gemma 4'ü ne hızlandırdı

| Teknik | Dosya | Etkisi |
|:--|:--|:--|
| Tahminli üretim: metinden kopyalama | [`tahmin.py`](tahmin.py) | Tekrarlı metinde 21 → 30–65 token/sn |
| Tahminli üretim: MTP taslak modeli | [`taslak.py`](taslak.py) | Kopyalamanın üzerine: 28–84 token/sn |
| Geri sarılabilen önbellek | [`tahmin.py`](tahmin.py) | Aynı metne sonraki sorular 22 → 0,6 sn |
| Uzun kopyalarda 32 tokenı birlikte denetleme (yalnızca sıcaklık 0) | [`tahmin.py`](tahmin.py) | Toplamda %7,7, tablo ve alıntıda yaklaşık %40 |
| NVFP4 için özel Metal çekirdeği | [`nvfp4_8.metal`](nvfp4_8.metal) | %4,5 |
| Aynı girdili matrisleri birleştirme | [`verify_ops.py`](verify_ops.py) | %0,8 |
| Taslak adımını derleme (`mx.compile`) | [`taslak.py`](taslak.py) | Taslakta %4, toplamda %0,4'ün altında |

Asıl kazanç ilk üç satırdan geliyor. Son dördü ancak bunlardan sonra anlamlı olan ince ayarlar.

### Tahminli üretimin mantığı

Model her token için bütün ağırlıklarını bellekten okur. Bu yüzden tek token üretirken sınırlayan şey işlem gücünden çok bellek hızıdır: ölçümde bant genişliğinin yaklaşık %77'si doluydu. Ağırlıklar bir kez okunmuşken birden çok tokenı birlikte işlemek ise ucuzdur:

| Birlikte işlenen token | Süre |
|--:|--:|
| 1 | 48,9 ms |
| 2 | 58,2 ms |
| 8 | 75,8 ms |

Yani sıradaki tokenlar önceden tahmin edilebilirse, 8 token 1 tokenın yaklaşık 1,55 katı sürede denetlenir. Tahminin tuttuğu yere kadar hepsi kabul edilir, ilk yanlış token yerine Gemma'nın kendi seçtiği yazılır. Tahmin kötüyse yalnızca zaman kaybedilir; her tokenı yine büyük model onaylar.

### MTP nedir, burada nasıl kullanılıyor

MTP (Multi-Token Prediction, çoklu token tahmini) tahmini küçük bir yardımcı modele yaptırır. Google bunu Gemma 4 için ayrı bir taslak model olarak yayımlıyor: [`gemma-4-12B-it-assistant`](https://huggingface.co/google/gemma-4-12B-it-assistant). Dosyası 846 MB; 4 bite sıkıştırılınca bellekte yaklaşık 0,25 GiB tutar.

Bağımsız bir küçük modelden farkı, büyük modelin yaptığı işi yeniden kullanmasıdır:

- Yalnızca 4 küçük katmanı vardır ve kendi önbelleği yoktur.
- Gemma 12B'nin son iç durumunu ve son katmanlarının önbelleğini okur. Bu yüzden metni baştan işlemesi gerekmez.

MLX-LM'in kullanılan sürümünde bu bağlantı yoktu, [`taslak.py`](taslak.py) içinde yazıldı. Her adımda:

1. **Tahmin:** Taslak en çok 7 token tahmin eder ve her biri için ne kadar emin olduğunu verir.
2. **Uzunluğu seçme:** Kaç tahminin denetleneceği sabit değildir. Bu Mac'te ölçülen süreler ve güven değerleriyle "birim zamanda en çok token" veren uzunluk seçilir. Hepsinin doğru olma olasılığı %40'ın altına inince tahmin durur.
3. **Denetleme:** Gemma tahminleri tek geçişte denetler. 3–7 token, 8'e tamamlanır, çünkü 8 token 4 veya 5 tokendan daha ucuza işleniyor.
4. **Geri alma:** Tutmayan tahminler önbellekten silinir.

Kopyalanacak bir yer bulunursa taslak hiç çalışmaz, çünkü metinden kopyalamak bedavadır.

| Yanıt, token/sn | Tahminsiz | Yalnızca kopyalama | Kopyalama + MTP | Ollama MLX |
|:--|--:|--:|--:|--:|
| Kodda ad değiştirme | 20,6 | 64,8 | **83,9** | 21,8 |
| Yazım düzeltme | 21,0 | 48,0 | **73,2** | 21,6 |
| Metinden JSON çıkarma | 20,7 | 29,6 | **68,4** | 21,7 |
| Kısa mektup | 20,8 | 21,2 | **34,6** | 21,8 |
| Serbest anlatım | 20,9 | 20,7 | **27,8** | 21,8 |

Tablo ince ayarlardan önce, tek turda ölçüldü. Sonraki standart testte aynı satırlar 83, 75, 57, 36 ve 30 token/sn çıktı.

- **Kazanç metne bağlı.** Serbest yazıda taslağın tahminlerinin yaklaşık %41'i tuttu. Google'ın duyurduğu 3 kata burada yalnızca tekrarlı veya düzenli metinde ulaşıldı.
- **Metin birebir aynı kalmayabilir.** Tokenlar topluca işlenince yuvarlama değişiyor. Denenen 9 metnin 5'i tahminsiz üretimle aynıydı, diğerleri iki kelimenin neredeyse eşit olası olduğu yerde ayrıldı. Doğru yanıt sayısı değişmedi.

### Önbellek

Bir metin bir kez okununca sonucu saklanır, aynı metinle başlayan sonraki istek yalnızca yeni kısmı okur. Gemma'da iki engel vardı:

- **Kayan pencere geri alınamıyordu.** Gemma'nın 48 katmanından 40'ı yalnızca son 1.024 tokenı tutar. Pencere dolunca MLX-LM'in önbelleği geriye dönemiyor, bu da tahminli üretimi engelliyordu. Yeni önbellek 512 token fazladan saklar ve o kadar geri sarılabilir.
- **Kayıtlar çok yer kaplıyordu.** Tek kayıt birkaç yüz MB olduğu için 1,5 GB'lık sınıra tek konuşma sığıyordu. Artık kısa bir konuşmaya tek kayıt yetiyor ve en uzun süredir kullanılmayan silinir.

### Metal çekirdeği

8 tokenın birlikte denetlenmesi en sık yapılan iş olduğu için ona özel bir GPU programı yazıldı. Yalnızca M2 Pro, MLX 0.33.0 ve bu modelde açılır. Sunucu boştayken 273 matrisin her birinde sonucu MLX ile karşılaştırır; tek bir fark bile çıkarsa MLX'in kendi kodunu kullanır.

### İşe yaramayanlar

- Önbelleği sıkıştırmak bellek kazandırdı ama hızlandırmadı.
- Taslak modeli 8 bitte tutmak 4 bitten hızlı değildi.
- Tek ve iki token için yazılan özel Metal çekirdekleri MLX'ten yavaştı.
- Taslağı daha erken durdurmak kabul oranını yükseltti ama üretimi hızlandırmadı.

Her deneyin kaydı: [tahmin ayarları](results/spec/README.md) · [taslak model](results/free/README.md) · [matris birleştirme](results/verify/README.md) · [Metal](results/metal/README.md)

## Kurulum

Gerekenler: Apple Silicon Mac (16 GB), Python 3.13, [Ollama](https://ollama.com), yaklaşık 15 GB boş disk. Kod sorularını puanlamak için ayrıca Node.js.

```sh
git clone https://github.com/AliOzcelik/bilig.git && cd bilig
python3.13 -m venv .venv
.venv/bin/pip install -r requirements-mlx.txt

# Gemma 12B ağırlıkları (Ollama'dan) ve sohbet şablonu
ollama pull gemma4:12b-mlx
.venv/bin/hf download mlx-community/gemma-4-12B-it-4bit chat_template.jinja \
  --revision 73bcf09092aa277861d5a191b989b666f7f32e8f --local-dir models/gemma-4-12B-it-4bit
.venv/bin/python reuse_mlx.py 12b

# MTP taslak modeli. Bu klasör yoksa sunucu onsuz çalışır.
.venv/bin/hf download google/gemma-4-12B-it-assistant config.json model.safetensors \
  --revision 3b0b0a4a3b31b5556516329227fb55f275c23c9f --local-dir models/gemma-4-12B-it-assistant
echo "google/gemma-4-12B-it-assistant 3b0b0a4a3b31b5556516329227fb55f275c23c9f" > models/gemma-4-12B-it-assistant/SOURCE

./bilig test
```

Model ağırlıkları depoda yoktur. `models/gemma-4-12B-NVFP4` klasörünü doğrudan `mlx_lm` ile açma: katman ölçekleri yüklenmez ve yanıtlar bozulur.

## Kullanım

```sh
./bilig sunucu baslat                 # Gemma 12B, http://127.0.0.1:8090/v1
./bilig sunucu durum
./bilig sunucu durdur
./bilig belge notlar.md               # belgeyi bir kez okur, art arda soru alır
./bilig belge notlar.md "Son karar neydi?"
```

OpenAI API'si bekleyen her istemci bağlanabilir:

```sh
curl http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "gemma-4-12B-NVFP4",
  "messages": [{"role": "user", "content": "Gökyüzü neden mavi?"}]
}'
```

Düşünmeyi açmak için isteğe `"chat_template_kwargs": {"enable_thinking": true}` ekle. `--tahminsiz` tahminli üretimi, `--bosta 0` boşta bellekten çıkmayı kapatır.

**Belge komutu** hesap gerektiren sorularda modele yalnızca işlemi yazdırır, sonucu [`hesap.py`](hesap.py) bulur. Bununla Gemma 12B, geliştirmede kullanılmamış 20 sorunun hepsini doğru yanıtladı. PDF ve Word okumaz.

## Model karşılaştırması

Her model aynı görevlerden geçti: motor testi, belge soruları, sunucu hızı ve özel bir asistan projesi olan Mergen'in 118 araç sorusu (iki tur). "Doğru yanıt", denetlenebilen 106 soruda kullanıcıya söylenenin gerçekten doğru olup olmadığıdır.

| Model, düşünme kapalı | Tepe bellek, GiB | Serbest anlatım, token/sn | Kod | Belge | Türkçe | Doğru yanıt / 106 | Medyan, sn |
|:--|--:|--:|--:|--:|--:|--:|--:|
| **Gemma 4 12B, 4 bit (NVFP4)** | 7,38 | 30,1 | 5/5 | 20/20 | 8/10 | **103 · 103** | 1,94 · 1,91 |
| Gemma 4 12B, 5 bit | 8,77 | 27,3 | 5/5 | 20/20 | 7/10 | 105 · 102 | 2,21 · 2,21 |
| Gemma 4 12B, OptiQ 4 bit | 9,38 | 28,6 | 5/5 | 20/20 | 6/10 | 102 · 103 | 2,19 · 2,19 |
| Gemma 4 12B, 6 bit | 10,16 | 25,3 | 5/5 | 20/20 | 7/10 | bellek yetmedi | — |
| Neutrino-2, 2 bitin altı* | 5,58 | 33,2 | 2/5 | 20/20 | 6/10 | 98 · 96 | 4,73 · 4,82 |
| Ornith 1.5 9B, OptiQ 4 bit | 7,59 | 27,0 | 0/5 | 19/20 | 7/10 | 93 · 93 | 3,41 · 3,27 |
| Qwen 3.5 4B, BF16 | 8,59 | 19,2 | 0/5 | 20/20 | 7/10 | 92 · 92 | 3,51 · 3,52 |
| MiMo V2.6 Distill 9B, OptiQ 4 bit | 7,59 | 27,2 | 0/5 | 20/20 | 7/10 | 86 · 85 | 1,97 · 2,08 |
| Qwen 3.5 9B, NVFP4 | 8,40 | 25,8 | 0/5 | 17/20 | 8/10 | 80 · 83 | 2,42 · 2,38 |
| Spark X2.6 4B, BF16 | 8,35 | 19,9 | 0/5 | 19/20 | 3/10 | 72 · 69 | 2,34 · 2,22 |
| Spark X2.6 4B, 8 bit | 4,98 | 36,8 | 0/5 | 19/20 | 3/10 | 72 · 71 | 1,35 · 1,29 |
| Spark X2.6 4B, OptiQ 4 bit | 3,76 | 63,1 | 0/5 | 19/20 | 2/10 | 61 · 68 | 1,02 · 0,96 |
| Qwen 3.5 2B, 4 bit | 1,88 | 110,4 | 0/5 | 11/20 | 3/10 | 51 · 49 | 0,71 · 0,73 |

\* MLX'te çalışmıyor, yapımcısının kendi motoruyla ölçüldü. Hız ve bellek değerleri motoru da ölçer.

- **Günlük kullanım için Gemma 4 12B, 4 bit seçildi.** Doğruluğu en yüksek grupta ve o gruptaki en hızlı, en az bellek kullanan seçenek. 5 bit ve OptiQ ile doğruluk farkı şans payı içinde.
- **Düşünmeyi açmak Gemma'ya belirgin bir şey kazandırmadı** (105 · 105) ama medyanı yaklaşık 5 saniyeye çıkardı. En çok Spark BF16'ya yaradı (72 · 69 → 87 · 89).
- **Gemma'nın hızında MTP'nin payı var.** Diğer modellerde taslak model yok.
- **Türkçe puanlarını ve yanıtların doğruluğunu Claude verdi.** Diğer sütunlar kodla puanlandı.

20 ayarın bütün satırları: [TABLO.md](results/standart/TABLO.md). Grafikler için `PROJECT.html` dosyasını indirip tarayıcıda aç.

### Yeni bir model denemek

```sh
.venv/bin/python fetch_mlx.py Qwen3.5-2B-4bit   # fetch_mlx.py içindeki listeden bir ad
./bilig sunucu durdur                           # iki model 16 GB'a sığmaz
./bilig standart Qwen3.5-2B-4bit                # bütün adımlar, 7–36 dakika
./bilig standart --tablo                        # hepsini yan yana koy
```

Mergen adımı ayrı ve özel bir projeye (`~/Desktop/mergen`) ihtiyaç duyar, yoksa kendiliğinden atlanır. Adımlar ve karar kuralları: [PROJECT.md](PROJECT.md#standart-model-testi).

## Sınırlar

- **Şemalı JSON yok.** Sunucu istenen JSON biçimini zorlamaz. Bunun için şimdilik Ollama gerekli.
- **Hızlandırmaların çoğu Gemma 12B'ye özel.** Metal çekirdeği ve matris birleştirme yalnızca NVFP4 sürümünde, MTP dört Gemma 12B sürümünde çalışır. Gemma E4B ve Spark'ta yalnızca metinden kopyalama var. Qwen'in önbelleği geri alınamadığı için onda tahminli üretim kapalıdır.
- **Süre sabitleri bu Mac'e ait.** `taslak.py` içindeki değerler M2 Pro'da ölçüldü. Başka bir Mac'te yeniden ölçmek gerekir.
- **MLX sürümü sabit.** MLX 0.33.0 ve MLX-LM 0.32.2 ile denendi. Sunucu MLX-LM'in iç parçalarını değiştirdiği için başka sürümde bozulabilir.
- **Az örnek.** Çoğu grupta 5 görev var, bir soruluk fark anlamlı değildir.

## Klasörler

| Yol | İçerik |
|:--|:--|
| `sunucu.py`, `tahmin.py`, `taslak.py` | Sunucu, tahminli üretim ve önbellek, MTP |
| `nvfp4_scale.py`, `nvfp4_metal.py`, `nvfp4_8.metal`, `verify_ops.py` | Katman ölçekleri, Metal çekirdeği, matris birleştirme |
| `reuse_mlx.py`, `fetch_mlx.py` | Ollama'dan aktarma, sabit sürümle indirme |
| `belge.py`, `hesap.py` | Belge komutu ve hesap aracı |
| `standart.py`, `*_olc.py`, `*_bench.py`, `verify_*.py` | Testler ve ölçümler |
| `cases/`, `experiments/`, `results/` | Test soruları, Metal deneyleri, ham kayıtlar |
| [`PROJECT.md`](PROJECT.md) | Bütün çalışma, sırayla ve ayrıntılı |
| [`docs/OLCUMLER.md`](docs/OLCUMLER.md) | İlk iki turun ölçümleri ve Ollama karşılaştırması |

Metal çekirdeği Apple'ın MLX kodundan uyarlandı ([MIT lisansı](MLX-LICENSE.txt)). Modellerin kendi lisansları geçerlidir.
