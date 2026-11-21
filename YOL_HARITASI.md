# AIQ — Geliştirme yol haritası ve notlar

*Son güncelleme: 21 Kasım 2026, 16:15*

## Hedefler (öncelik sırasıyla)

1. **Dosya boyutu:** Aynı kalitede daha küçük dosya. Ana hedef bu.
2. **Kalite, her açıdan:** Bulanıklık, bloklaşma, renk ve doku dahil. Sadece SSIM'e göre değil, insan gözüne yakın ölçümlerle de iyi olmalı.
3. **Hız:** Olabildiğince kazanmak, en azından kaybetmemek.
4. **Açıcı (decoder):** Her dosyayı her bilgisayarda düzgün ve bit bit aynı açmalı.

Her değişiklik bu dördüyle, sabit test setlerinde eski sürümle karşılaştırılarak ölçülecek. Boyutu küçültüp kaliteyi bozan ya da çok yavaşlatan değişiklik alınmayacak.

## Temel tasarım kararları

- **Zekâ encoder'da, decoder basit kalır.** Sinir ağı sadece sıkıştırırken çalışır. Kararlarını (quantization modu, bulanıklık/deblock seviyesi) dosyaya yazar. Açarken sinir ağı çalışmaz. Böylece açma hızı korunur ve farklı GPU'larda hesap farkı yüzünden bozuk açılma riski olmaz.
- **Ek bilgi ucuz kodlanır.** Blok başına yeni ayarlar (ör. bulanıklık seviyesi) önceki/komşu bloklara bakılarak tahmin edilir ve bağlamlı aritmetik kodlamayla yazılır. Kazancı maliyetinden azsa o özellik kullanılmaz.
- **Eğitim:** Colab'da PyTorch ile yapılır, ağırlıklar Rust encoder'a aktarılır. Encoder GPU varsa Burn/wgpu ile GPU'da, yoksa CPU'da küçük bir "öğrenci" modelle çalışır.
- **Yeni dosya sürümü AIQ4 olacak.** AIQ2 ve AIQ3 dosyaları açılmaya devam edecek.

## Teknik yol haritası

| # | Adım | Ne kazandırır | Hız etkisi |
|---|---|---|---|
| 0 | **Başlangıç ölçümü:** Bugünkü codec'i Colab'da derleyip test setlerinde boyut, SSIM, SSIMULACRA2, Butteraugli, renk hatası ve hızı ölçmek | Karşılaştırma çizgisi | — |
| 1 | **Komşu blok bağlamı:** Katsayılar şu an sadece aynı bloktaki önceki 2 katsayıya bakılarak kodlanıyor. Sol/üst blokların aynı frekanstaki katsayılarını bağlam olarak kullanmak (Lepton tarzı) | Boyut (tahmin %5–15, ölçülecek), kalite aynı | Açma neredeyse aynı |
| 2 | **İşaret tahmini:** AC işaretleri şu an tahminsiz 1 bit (bypass). Blok sınırı sürekliliğinden düşük frekans işaretlerini tahmin etmek | Boyut, kalite aynı | Küçük |
| 3 | **Daha iyi kalite ölçüsüyle yeniden etiketleme:** Oracle şu an `(1−SSIM)·scale + λ·bits` ile seçiyor. Renk ve dokuyu da gören bir ölçüye geçmek | Gözle görülür kalite | — |
| 4 | **Büyük model (GPU):** Bloğu daha geniş çevresiyle gören, quantization ve blok başına deblock/bulanıklık seviyesini birlikte seçen model | Boyut + kalite | Encoder GPU'da hızlı |
| 5 | **Encoder hızlandırma:** Oracle'ı GPU'ya taşıma, blokları paralel işleme | Hız | Encoder hızlanır |
| 6 | **Sinir ağıyla olasılık modeli (en son):** Katsayı olasılıklarını sinir ağıyla tahmin etmek. Decoder'da da ağ gerekir, her yerde aynı sonuç için tamsayı hesaplı küçük ağ olmalı | En büyük boyut kazancı | Açma biraz yavaşlar |

**Kanıt / referans:** Dropbox Lepton, JPEG katsayılarını komşu bloklardan tahmin edip aritmetik kodlayıcıya bağlam olarak vererek kayıpsız ~%22 tasarruf sağlıyor. AIQ zaten aritmetik kodlama kullandığı için kazanç daha az olur, ama komşu bağlamı ve işaret tahmini henüz yok.

## İşlem gücü notları

- **Mevcut model küçük:** 7.912 parametre, 86→64→32→8 MLP. Eğitim yerel GPU'da 5 dakikadan kısa sürüyor.
- **Asıl darboğaz oracle etiketleme.** CPU'da çalışıyor, 6 çekirdekte ~1,5 saat. Yeni seçenekler (bulanıklık seviyeleri) eklendikçe katlanarak büyür.
- **Colab (Google AI Pro):** GPU eğitimi için iyi. CPU'su az çekirdekli. Normal planlarda tarayıcı sekmesi açık kalmalı. Arka planda çalışma sadece Ultra / Pro+ planlarda var.
- **Colab CLI (Haziran 2026, resmi):** Terminalden Colab oturumu açar. Kendi canlı tutma programı sayesinde tarayıcı sekmesi gerekmez (en fazla 24 saat). Mac/Linux'ta çalışır, Windows'ta WSL gerekir. Bilgisayar açık kalmalı.
- **Bedava sanal makine:** Google Cloud e2-micro ve Oracle Always Free kart doğrulaması istiyor, Troy kart kabul edilmiyor. Visa/MasterCard logolu kart gerekir. Render ve Cloudflare Workers bu iş için uygun değil.
- **GitHub Actions:** Kart istemiyor. Özel depoda ayda 2.000 dakika, iş başına en fazla 6 saat. Veri hazırlamayı burada çalıştırıp sonucu Hugging Face özel veri deposuna (bedava 100 GB) koymak bir seçenek. Yarıda bırakıldı.

## Durum: yapılanlar

- [x] GitHub bağlandı, Claude GitHub App bu depoya kuruldu.
- [x] Google Drive'da `AIQ/` klasörü ve `AIQ/notebooklar/AIQ_1_veri_hazirlama.ipynb` oluşturuldu.
  - 10.000 eğitim fotoğrafı, çoğunluğu kayıpsız PNG. Kaynaklar: DIV2K, Flickr2K, CLIC pro + telefon, Unsplash2K, OST; kalan kotayı LSDIR dolduruyor.
  - Test setleri: Kodak 24, DIV2K valid 100, CLIC valid ~102. Bunlar eğitime girmez, benzerleri eğitimden çıkarılır.
  - JPEG, küçük (<512 px), siyah-beyaz, bozuk, kopya ve küçültülmüş (X2/X3/X4) sürümler eleniyor.
  - Her fotoğrafa kalite tipi atanıyor: karanlık, gürültülü, yumuşak/bulanık, çok detaylı, parlak, normal.
  - 500'lük `.tar` paketleri + `veri/manifest.csv`. Yarıda kalınca kaldığı yerden devam ediyor.
  - Mantığı sahte verilerle test edildi. Gerçek indirme adresleri ilk çalıştırmada doğrulanacak.

- [x] **Veri seti tamamlandı (21 Kasım 13:36):** 10.000 eğitim fotoğrafı (LSDIR 3.878, Flickr2K 2.590, CLIC telefon 1.038, DIV2K 794, OST 700, CLIC pro 509, Unsplash 491), hepsi PNG, Drive'da 24 paket. Test: 124 fotoğraf (Kodak 24 + CLIC 100). DIV2K valid bulunamadı.
- [x] `AIQ/notebooklar/AIQ_2_baslangic_olcumu.ipynb` hazır: codec'i Colab'da derler, AIQ'yu JPEG ile karşılaştırır (BD-rate: Butteraugli, SSIM, PSNR, Cb/Cr; hız; açıcı tutarlılığı). Sonuçlar `AIQ/olcumler/baslangic/`.
  - İlk denemede Butteraugli kuruldu (apt `libjxl-devtools`). SSIMULACRA2 kurulamadı (paket içermiyor, `cargo install ssimulacra2_rs` derleme hatası); sonraki notebook'ta başka yolla eklenecek.
  - Ölçüm 21 Kasım 16:06'da tamamlandı, sonuçlar aşağıda.

## Sıradaki adım (sen, bilgisayar başında)

1. `GITHUB_TOKEN` secret'ı Colab'da ekli olmalı (yoksa aşağıdaki 9. adım).
2. `AIQ_2_baslangic_olcumu` → **Runtime → Change runtime type → CPU** → **Run all**. ~30–60 dk, sekme açık ve bilgisayar uyanık kalsın.
3. Bitince "6) Rapor" çıktısını Claude'a gönder (ya da "baksana" de, Drive'dan okur).

## Başlangıç ölçümü sonuçları (21 Kasım 2026, commit c183c4e)

124 test fotoğrafı (Kodak 24 + CLIC 100), web uygulaması ayarları. BD-rate: aynı kalitede AIQ dosyası JPEG'e göre (negatif = AIQ daha küçük).

| Ölçü | Ortalama | Medyan | AIQ'nun daha iyi olduğu fotoğraf |
|---|---|---|---|
| Butteraugli (göze en yakın) | **−10,2%** | −7,7% | %66 |
| SSIM (parlaklık) | −35,7% | −32,0% | %100 |
| PSNR-RGB | −31,5% | −29,0% | %100 |
| Renk Cb / Cr | −22,0% / −22,0% | −23,7% / −24,7% | %82 |

- **Düşük bit hızında** (q20–40) güçlü: Butteraugli −19%. **Yüksek bit hızında** (q55–85) zayıf: Butteraugli −4%.
- **Kodak'ta Butteraugli'ye göre JPEG'den %2,5 kötü**, CLIC'te −13%.
- AIQ en yüksek q85'te ~0,96 bpp'ye çıkıyor; yüksek kalite aralığı (1–3 bpp) ölçülmedi.
- **Hız** (ms/megapiksel): AIQ sıkıştırma 233, açma 72. JPEG (libjpeg-turbo) sıkıştırma 13, açma 10. Açma ~7 kat yavaş.
- **Açıcı tutarlılığı:** Kusursuz (en büyük fark 0,005 dB, yuvarlama).
- SSIMULACRA2 ölçülemedi (araç kurulamadı).

**Sonuç:** Model SSIM'e göre eğitildiği için SSIM'de çok iyi, göze yakın ölçüde (Butteraugli) kazanç küçük. Öncelikler buna göre güncellendi:
1. Entropi kodlama (komşu bağlamı + işaret tahmini): kaliteyi değiştirmeden tüm ölçülerde boyut kazancı.
2. Algısal ölçüyle yeniden etiketleme (Butteraugli/SSIMULACRA2'ye yakın bir ölçü): göze görünen kalite.
3. Decoder hızlandırma (SIMD IDCT, deblock): açma hızı JPEG'e yaklaşmalı.
4. Ölçüme yüksek kalite aralığını (q90–98) ve SSIMULACRA2'yi eklemek.

## Senin yapacakların (ilk kurulum, tamamlandı)

1. **Hugging Face:** Hesap aç → huggingface.co/ofsoundof/LSDIR koşullarını kabul et → Settings → Access Tokens → **Read** token oluştur.
2. **Drive'da 40–60 GB boş yer** olduğunu kontrol et.
3. Drive → `AIQ/notebooklar/AIQ_1_veri_hazirlama` → Colab'da aç.
4. Soldaki 🔑 **Secrets → + Add new secret** → Name: `HF_TOKEN`, Value: token → **Notebook access** aç.
5. **Runtime → Change runtime type → CPU → Save** (High RAM kapalı kalabilir).
6. **Runtime → Run all** → uyarıda **Run anyway** → Drive izninde **Connect to Google Drive** → hesabı seç → **Allow**.
7. Sekmeyi açık bırak, bilgisayar uyumasın (1–3 saat). Koparsa tekrar **Run all**.
8. En alttaki **"3) Rapor"** çıktısını ve `!!` ile başlayan satırları Claude'a gönder.
9. (Sonraki notebook için) GitHub → **Settings → Developer settings → Fine-grained token**, sadece bu depo, **Contents: Read and write** → Colab Secrets'a `GITHUB_TOKEN`.

## Bilinen engeller ve çözümleri

- **Claude ortamında Rust derlenemiyor** (crates.io'ya erişim kapalı). Çözümler:
  - (A) Claude ayarlarında ağ erişimi / paket kurulumu iznini açıp yeni sohbet başlatmak.
  - (B) Colab'da `cargo vendor` ile bağımlılıkları depoda ayrı bir `vendor` dalına yüklemek; Claude o dalı çekip internetsiz derler.
- **Doğrulanmamış indirme adresleri:** CLIC 2020 resmi zip adresleri ve Hugging Face depolarının dosya düzeni ilk çalıştırmada belli olacak. Bir kaynak inmezse atlanıyor, açığı LSDIR kapatıyor.

## Sıradaki adımlar (Claude)

1. Veri raporu geldikten sonra **2. notebook**: Codec'i Colab'da derle, başlangıç ölçümlerini al (boyut, SSIM, SSIMULACRA2, Butteraugli, hız).
2. Bit dağılımı deneyi: DC, AC, işaretler ve modlar ne kadar yer kaplıyor; komşu bağlamı ne kadar kazandırır.
3. Komşu blok bağlamı + işaret tahmini (AIQ4 taslağı).
