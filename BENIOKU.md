# AIQ v0.9 — Yapay zekâ destekli uyarlamalı niceleme ile fotoğraf sıkıştırma

*Salih Hamza Güldiken · İstanbul Medipol Üniversitesi · Aralık 2026* · 🇬🇧 **[English README](README.md)** · 🌐 **[Canlı Sonuçlar & Eğriler](https://salih-hamza.github.io/aiq-image-compression/site/index.html)** · 🧪 **[Nasıl çalışır? (Etkileşimli)](https://salih-hamza.github.io/aiq-image-compression/nasil-calisir.html)**

> **Hızlı geçiş:** [Kurulum](#1-kurulum-ve-uygulama) · [BD-Rate & v0.8→v0.9](#2-sonuçlar-özeti-bd-rate-ve-v08--v09-dönüşümü) · [Hız-Bozulma Eğrileri](#3-hızbozulma-eğrileri-4-metrik) · [Kalite Bantları](#4-kalite-bantlarına-göre-tasarruf-q1040--q9197) · [Ablasyon & AI Payı](#5-adım-adım-ablasyon-izole-ai-ve-rdoq) · [4:2:0 vs 4:4:4](#6-renk-örnekleme-420-ve-444) · [Model Kartı & `aiq eval`](#7-model-kartı-ve-gerçek-aiq-eval-doğrulaması) · [Hız](#8-kodlama-ve-çözme-hızı) · [Görsel Örnekler](#9-görsel-karşılaştırma-ve-örnekler-kodak) · [Klasörler & CLI](#10-klasörler-ve-komut-satırı)

**AIQ**, Rust ile yazılmış DCT tabanlı bir fotoğraf kodlayıcısıdır. JPEG bütün bloklara aynı niceleme tablosunu uygularken, AIQ **sadece kodlayıcıda çalışan** küçücük bir sinir ağına (**`aiq_v5`**, **19.912 parametre**, 251 KB) **her 8×8 blok için 8 MS-SSIM niceleme gücünden birini seçtirir.** Gözün hatayı kolay gördüğü düz alanlar (gökyüzü, cilt, keskin kenarlar) ince; hatanın gizlendiği dokulu alanlar (yaprak, çakıl, kumaş) kaba nicelenir. **Çözücüde sıfır yapay zekâ vardır** ve her dosya `--verify` ile bit-bit aynı çözüldüğü doğrulanır.

![AIQ v0.9 Sonuç Web Sitesi](docs/screenshot_site.png)

---

## 1. Kurulum ve Uygulama

**[Son sürümler (Releases)](../../releases/latest)** sayfasından indirin:

| Sistem | Dosya | İçerik |
|---|---|---|
| **Windows** | `AIQ-Setup-windows-x64.exe` | Kurulum (yönetici izni gerekmez): Başlat menüsü, **`.aiq` çift tıkla açma**, PNG/JPG sağ tık *"AIQ ile sıkıştır"*, **gömülü resmî `libjxl v0.13.0` (`cjxl`/`djxl`)** |
| **macOS** (Apple Silicon + Intel) | `AIQ-macos.dmg` | Evrensel `AIQ.app` + **gömülü evrensel `libjxl v0.13.0` (`cjxl`/`djxl`)** |
| **Linux** | `aiq-linux-x64.tar.gz` | Açın ve `sh install.sh` çalıştırın (isteğe bağlı JPEG XL: `libjxl` veya `AIQ_JXL_BIN`) |

* **Windows imzasız uyarısı çıkarsa:** *Ek bilgi → Yine de çalıştır*.
* Bir fotoğrafı (PNG/JPG) pencereye sürükleyin veya yerleşik 4K / Kodak örneklerinden seçin; **JPEG** veya **JPEG XL** ile yan yana (*Eşit kalite, en küçük dosya* veya *Eşit boyut, en iyi kalite*) kıyaslayın, **4:2:0 / 4:4:4** seçin, **8 renkli AI karar haritasını** inceleyin. *Boşluk (Space)* tuşunu basılı tutunca orijinal görünür.
* Her şey **%100 yerel** olarak işlemcinizde çalışır; fotoğraflar hiçbir yere yüklenmez. Canlı sonuç sitesi (`/results/`) ve etkileşimli anlatım (`/results/nasil-calisir.html`) uygulamanın içine gömülüdür.

![AIQ v0.9 Uygulaması](docs/screenshot_app.png)

---

## 2. Sonuçlar Özeti: BD-Rate ve `v0.8 → v0.9` Dönüşümü

BD-rate, **aynı kalite eğrisi üzerinde ortalama dosya boyutu farkını** gösterir (**eksi = daha küçük dosya**). Temel JPEG (`libjpeg`, 4:2:0) ve resmî **JPEG XL (`libjxl v0.13.0`, `cjxl -e 7`)** ile `--verify` doğrulamalı ölçülmüştür. AIQ v0.9, **16 / 16** veri seti × metrik hücresinin tamamında JPEG XL'ın önündedir.

![BD-Rate Özeti ve v0.8 → v0.9 Dönüşümü](docs/charts/bdrate_turnaround.png)

### Tüm 4 Veri Setinde Genel BD-Rate (`aiq_v5`, 4:2:0)

| Veri seti | Görsel | Nokta | Karşı | PSNR-YUV | PSNR-RGB | SSIM | SSIMULACRA2 |
|---|---:|---:|---|---:|---:|---:|---:|
| **Tecnick 1200×1200** *(son test, hiç görülmemiş)* | 40 | 22 q | **JPEG XL** | **−12,88 %** | **−24,26 %** | **−8,74 %** | **−4,92 %** |
| **Tecnick 1200×1200** | 40 | 22 q | JPEG | −48,10 % | −60,25 % | −43,49 % | −60,79 % |
| **CLIC 2020 valid** *(hiç görülmemiş)* | 100 | 15 q | **JPEG XL** | **−1,23 %** | **−8,35 %** | **−7,19 %** | **−13,95 %** |
| **CLIC 2020 valid** | 100 | 15 q | JPEG | −38,12 % | −49,33 % | −39,03 % | −58,12 % |
| **6× 4K CC0 kamera fotoğrafı** (`samples/`) | 6 | 15 q | **JPEG XL** | **−9,61 %** | **−17,97 %** | **−9,46 %** | **−10,76 %** |
| **6× 4K CC0 kamera fotoğrafı** (`samples/`) | 6 | 15 q | JPEG | −44,84 % | −55,87 % | −43,19 % | −63,94 % |
| **Kodak** | 24 | 22 q | **JPEG XL** | **−1,75 %** | **−8,46 %** | **−5,58 %** | **−15,57 %** |
| **Kodak** | 24 | 22 q | JPEG | −29,17 % | −39,88 % | −29,96 % | −51,16 % |

### Nesil Sıçraması: `v0.8 (aiq_v4)` → `v0.9 (aiq_v5)` (JPEG XL'a Karşı)

Saf-SSIM `aiq_v4` (`psnrhvs`) modelinden karma öğretmenli `aiq_v5` (`AIQ_MIX = 0,45`, `AIQ_LAM_POW = 0,75`, `MS-SSIM` tabloları, CfL ve RDOQ) sürümüne geçmek PSNR kaybını tamamen tersine çevirirken algısal metrikleri de ileri taşıdı:

| Veri seti | Ölçüm zemini | PSNR-YUV (`v0.8 → v0.9`) | PSNR-RGB (`v0.8 → v0.9`) | SSIM (`v0.8 → v0.9`) | SSIMULACRA2 (`v0.8 → v0.9`) |
|---|---|---:|---:|---:|---:|
| **Kodak 24** | Yayınlanan v0.8 → v0.9 | +21,69 → **−1,75 %** *(−23,44 p)* | +12,59 → **−8,46 %** *(−21,05 p)* | +1,98 → **−5,58 %** *(−7,56 p)* | −9,71 → **−15,57 %** *(−5,86 p)* |
| **Kodak 24** | Aynı v0.9 ikilisi | +13,78 → **−1,75 %** *(−15,53 p)* | +8,99 → **−8,46 %** *(−17,45 p)* | −0,98 → **−5,58 %** *(−4,60 p)* | −11,06 → **−15,57 %** *(−4,51 p)* |
| **CLIC 2020 (100)** | Aynı v0.9 ikilisi | +15,95 → **−1,23 %** *(−17,18 p)* | +11,10 → **−8,35 %** *(−19,45 p)* | −3,55 → **−7,19 %** *(−3,64 p)* | −9,79 → **−13,95 %** *(−4,16 p)* |
| **6× 4K CC0** | Aynı v0.9 ikilisi | +2,90 → **−9,61 %** *(−12,51 p)* | +0,50 → **−17,97 %** *(−18,47 p)* | −4,31 → **−9,46 %** *(−5,15 p)* | −6,07 → **−10,76 %** *(−4,69 p)* |
| **Tecnick 40** | Aynı JSON koşusu | −7,39 → **−12,88 %** *(−5,49 p)* | −21,94 → **−24,26 %** *(−2,32 p)* | −8,44 → **−8,74 %** *(−0,30 p)* | −4,16 → **−4,92 %** *(−0,76 p)* |

---

## 3. Hız–Bozulma Eğrileri (4 Metrik)

Aşağıdaki tüm grafikler doğrudan `docs/data/v09_*.json` dosyalarından [`scripts/generate_readme_charts.py`](scripts/generate_readme_charts.py) ile üretilmiştir. **Sol üst = aynı kalitede daha küçük dosya (bpp).** Fareyle nokta nokta incelemek için [canlı sonuç sitesini](https://salih-hamza.github.io/aiq-image-compression/site/index.html) açabilirsiniz.

### SSIMULACRA2 (Algısal)

![Hız-Bozulma Eğrileri — SSIMULACRA2](docs/charts/curves_ssimulacra2.png)

### SSIM (Yapısal)

![Hız-Bozulma Eğrileri — SSIM](docs/charts/curves_ssim.png)

### PSNR-RGB (dB)

![Hız-Bozulma Eğrileri — PSNR-RGB](docs/charts/curves_psnr_rgb.png)

### PSNR-YUV (dB)

![Hız-Bozulma Eğrileri — PSNR-YUV](docs/charts/curves_psnr_yuv.png)

---

## 4. Kalite Bantlarına Göre Tasarruf (`q10–40` → `q91–97`)

AIQ v0.9 özellikle **düşük (`q10–40`) ve web (`q45–75`)** bit hızlarında açık ara öndedir; **telefon (`q78–90`)** bandında JPEG XL ile başa baştır; **kayıpsıza yakın (`q91–97`)** algısal SSIMULACRA2'de ise JPEG XL ~%5–8 öne geçer (Tecnick ve 4K PSNR-RGB'de AIQ önde kalır).

![Kalite Bantları Özeti](docs/charts/bands_overview.png)

> **Örtüşme notu (`n`):** `q10–40` bandında JPEG XL'ın en düşük `q=5` ayarı çoğu sahnede JPEG `q=10` kalitesini zaten geçtiği için, `n < toplam görsel` olan hücrelerde gerçek örtüşme sayısı parantez içinde verilmiştir.

### Doğrudan `AIQ v0.9 (4:2:0)` vs `JPEG XL v0.13` Bant Farkı *(eksi = AIQ daha küçük)*

| Veri seti | Metrik | `q10–40` (Düşük) | `q45–75` (Web) | `q78–90` (Telefon) | `q91–97` (Yüksek) |
|---|---|---:|---:|---:|---:|
| **Tecnick 40** | SSIMULACRA2 | **−4,04 %** *(n=2)* | +1,21 % | +5,83 % | +6,31 % |
| **Tecnick 40** | SSIM | **−9,69 %** *(n=16)* | **−1,08 %** | **−0,62 %** | **−14,43 %** *(n=27)* |
| **Tecnick 40** | PSNR-RGB | **−29,09 %** *(n=12)* | **−25,98 %** | **−25,09 %** | **−21,67 %** |
| **CLIC 100** | SSIMULACRA2 | **−19,56 %** *(n=9)* | **−7,79 %** | **−0,12 %** | +5,49 % *(n=96)* |
| **CLIC 100** | SSIM | **−14,58 %** *(n=56)* | **−2,19 %** | +6,96 % | **−0,66 %** *(n=94)* |
| **CLIC 100** | PSNR-RGB | **−18,50 %** *(n=40)* | **−11,91 %** | **−2,91 %** | +0,98 % |
| **6× 4K CC0** | SSIMULACRA2 | **−17,08 %** *(n=1)* | **−8,28 %** | +0,23 % | +7,91 % *(n=5)* |
| **6× 4K CC0** | SSIM | **−10,63 %** *(n=4)* | **−6,88 %** | +2,71 % | **−6,07 %** *(n=2)* |
| **6× 4K CC0** | PSNR-RGB | **−19,71 %** *(n=3)* | **−19,29 %** | **−13,02 %** | **−10,76 %** *(n=5)* |
| **Kodak 24** | SSIMULACRA2 | **−20,99 %** *(n=6)* | **−5,46 %** | +1,35 % | +6,85 % |
| **Kodak 24** | SSIM | **−16,84 %** *(n=23)* | **−2,12 %** | +8,90 % | +7,44 % |
| **Kodak 24** | PSNR-RGB | **−20,64 %** *(n=14)* | **−6,58 %** | +1,45 % | +4,80 % |

*(Temel JPEG'e karşı tüm 4 veri seti × 3 metrik bant tablosu için [README.md](README.md#equal-quality-savings-vs-baseline-jpeg-all-4-datasets) ve [`docs/data/band_savings_vs_jpeg.csv`](docs/data/band_savings_vs_jpeg.csv).)*

---

## 5. Adım Adım Ablasyon, İzole AI ve RDOQ

![Adım Adım Ablasyon Grafiği](docs/charts/ablation_waterfall.png)

### Kodak 24 Kademeli Katkı Tablosu (JPEG'e Karşı BD-Rate, 22 Kalite)

| # | Kodek bileşeni | Tür | PSNR-YUV | PSNR-RGB | SSIM | Δ SSIM | SSIMULACRA2 | Δ S2 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Temel AIQ (`8×8` DCT + aralık kodlayıcı) | Kodek | −23,82 % | −26,94 % | −21,96 % | — | −31,19 % | — |
| 2 | `+` Blok izi temizleme (`~db`) | Kodek | −25,12 % | −28,57 % | −23,49 % | −1,53 p | −35,77 % | −4,58 p |
| 3 | `+` `16×16` büyük bloklar (`~16`) | Kodek | −24,02 % | −26,79 % | −22,80 % | +0,69 p | −27,08 % | +8,69 p |
| 4 | `+` `32×32` bloklar ve EPF (`~32~epf`) | Kodek | −26,68 % | −29,83 % | −24,70 % | −1,90 p | −29,34 % | −2,26 p |
| 5 | `+` Gradyan geri kazanımı ve ince DC (`~gr~dcf`) | Kodek | −27,31 % | −31,12 % | −24,42 % | +0,28 p | −35,06 % | −5,72 p |
| 6 | `+` CfL — luma'dan renk tahmini (`~cfl`) | Kodek | −27,17 % | −33,10 % | −24,17 % | +0,25 p | −35,47 % | −0,41 p |
| 7 | `+` MS-SSIM tablo şekli (`fixed0@msssim:1.2`, **AI yok**) | Kodek | **−30,27 %** | **−39,95 %** | −24,43 % | −0,26 p | −46,54 % | −11,07 p |
| 8 | **`+` Blok başına AI güç seçimi (`aiq_v5`, 8 ölçek)** | **AI** | −29,17 % | −39,88 % | **−29,96 %** | **−5,53 p** | **−51,16 %** | **−4,62 p** |

* **İzole RDOQ (`λ = 0 → 0,03`, Kodak 24 vs JPEG):** PSNR-YUV `−28,52 → −29,17 %` (`−0,65 p`) · PSNR-RGB `−39,41 → −39,88 %` (`−0,47 p`) · SSIM `−29,34 → −29,96 %` (`−0,62 p`) · SSIMULACRA2 `−49,62 → −51,16 %` (`−1,54 p`).
* **İzole AI (`fixed0@msssim:1.2 → aiq_v5`, JPEG'e karşı):**
  * **Kodak 24:** SSIM **−5,53 p**, SSIMULACRA2 **−4,62 p** *(YUV +1,10 p, RGB +0,07 p)*
  * **CLIC 100:** YUV **−1,35 p**, RGB **−2,75 p**, SSIM **−6,44 p**, SSIMULACRA2 **−5,58 p**
  * **6× 4K CC0:** YUV **−3,41 p**, RGB **−3,14 p**, SSIM **−8,56 p**, SSIMULACRA2 **−6,22 p**

---

## 6. Renk Örnekleme: `4:2:0` ve `4:4:4`

| Veri seti | Mod | JPEG'e karşı (`YUV / RGB / SSIM / S2`) | JPEG XL'a karşı (`YUV / RGB / SSIM / S2`) |
|---|---|---|---|
| **Kodak 24** | **4:2:0** *(varsayılan)* | **−29,17 / −39,88 / −29,96 / −51,16 %** | **−1,75 / −8,46 / −5,58 / −15,57 %** |
| **Kodak 24** | 4:4:4 *(tam renk)* | −10,76 / −31,39 / −10,04 / −42,41 % | +23,54 / +1,75 / +21,19 / **−3,83 %** |
| **CLIC 100** | **4:2:0** *(varsayılan)* | **−38,12 / −49,33 / −39,03 / −58,12 %** | **−1,23 / −8,35 / −7,19 / −13,95 %** |
| **CLIC 100** | 4:4:4 *(tam renk)* | −19,01 / −41,25 / −17,55 / −48,22 % | +30,28 / +2,09 / +26,86 / +4,03 % |
| **6× 4K CC0** | **4:2:0** *(varsayılan)* | **−44,84 / −55,87 / −43,19 / −63,94 %** | **−9,61 / −17,97 / −9,46 / −10,76 %** |
| **6× 4K CC0** | 4:4:4 *(tam renk)* | −22,85 / −48,41 / −18,42 / −52,18 % | +27,33 / **−9,53** / +30,71 / +12,47 % |

---

## 7. Model Kartı ve Gerçek `aiq eval` Doğrulaması

![Model Doğrulama ve 4K Hız Grafiği](docs/charts/model_and_speed.png)

```text
RGB → YCbCr (4:2:0 / 4:4:4) → 8×8 / 16×16 / 32×32 DCT
  → aiq_v5 MLP (86 → 128 → 64 → 8, 19.912 param) 8 MS-SSIM ölçeğinden 1'ini seçer
  → Niceleme + RDOQ (λ = 0,03) → DC/işaret tahmini + CfL
  → Bağlam uyarlamalı ikili aralık kodlayıcı (256 satırlık paralel şeritler) → .aiq (AIQ6)

Çözücü (SIFIR AI, bit-bit doğrulanmış):
  → Paralel şerit çözme → Ters DCT → Gradyan + İnce DC → EPF → Deblocking → sRGB
```

| Katman / Özellik | Detay |
|---|---|
| Mimari ve parametre hesabı | `86→128` (`11.008+128=11.136`) + `128→64` (`8.192+64=8.256`) + `64→8` (`512+8=520`) = **`19.912` parametre** (`19.712` MAC/blok, **251 KB** düz metin `models/aiq_v5.txt`) |
| 86 giriş (`src/select.rs`) | `1` DC artığı + `63` AC katsayısı (`√(\|katsayı\|/adım)`) + `4` skaler (kanal, `q/100`, blok parlaklığı, genel doku) + `18` one-hot komşu modu (`9` sol + `9` üst) |
| Öğretmen ve eğitim | `J = D + λ·R`, `D = 0,55·(1−SSIM) + 0,45·SSE`, `λ ∝ (ortalama adım²)^0,75 = adım^1,5`; 3.000 foto × 9 kalite ≈ **9 milyon blok**, PyTorch (Colab L4), 15 epoch |
| Tablo ölçekleri (`MS-SSIM`) | `0.5, 0.7, 0.9, 1.2, 1.6, 2.1, 2.8, 3.7` |

| Model | Sürüm | Tablo ailesi | Görülmemiş blok | Oracle uyumu | Model pişmanlığı | En iyi tek sabit mod | İyileşme |
|---|---|---|---:|---:|---:|---|---:|
| **`aiq_v5`** | **v0.9** | **`msssim` × 8** | **827.186** | **%85,1** | **1,313 bit/blok** | mod 7 (`11,090`, %59,4) | **8,4× düşük** |
| `aiq_v4` | v0.5–v0.8 | `psnrhvs` × 8 | 827.186 | %78,6 | 11,356 bit/blok | mod 2 (`39,574`, %3,1) | 3,5× düşük |
| `aiq_v3` | v0.3–v0.4 | `flat` × 8 | 828.553 | %82,1 | 3,081 bit/blok | mod 5 (`29,642`, %9,4) | 9,6× düşük |

---

## 8. Kodlama ve Çözme Hızı

Ortanca süreler **`q = 40..95` (`kodlama / çözme ms/megapiksel`)**:

| Veri seti | Temel JPEG | JPEG XL (`cjxl -e 7`) | **AIQ v0.9 (`4:2:0`)** | AIQ v0.9 (`4:4:4`) | AI'sız aynı kodek |
|---|---:|---:|---:|---:|---:|
| **6× 4K CC0** | 22,6 / 7,9 | 615,4 / 136,4 | **608,4 / 89,6** | 1160,0 / 157,5 | 448,8 / 89,7 |
| **Tecnick 40** | 19,9 / 6,7 | 535,1 / 185,1 | **577,5 / 134,8** | — | — |
| **CLIC 100** *(Colab paralel)* | 34,0 / 13,4 | 903,7 / 208,8 | **1541,6 / 313,5** | 2734,5 / 506,2 | 1359,3 / 273,1 |
| **Kodak 24** *(Colab paralel)* | 39,9 / 16,3 | 1002,0 / 237,4 | **1977,2 / 283,1** | 3270,2 / 607,1 | 1532,8 / 278,6 |

*(4K çözme süresi AI'lı ve AI'sızda birebir aynıdır: **`89,6` vs `89,7 ms/MP`** — çözücüde yapay zekâ yoktur.)*

---

## 9. Görsel Karşılaştırma ve Örnekler (Kodak)

| JPEG `q85` (`57.971 B`) | JPEG XL `q85` (`40.889 B`) | **AIQ v0.9 `q96` (`48.533 B`)** | 8 Renkli AI Karar Haritası |
|---|---|---|---|
| ![kodim23 JPEG q85](docs/site/pics/kodim23_jpeg.png) | ![kodim23 JPEG XL](docs/site/pics/kodim23_jxl_same_quality.png) | ![kodim23 AIQ v0.9](docs/site/pics/kodim23_ai_same_quality.png) | ![kodim23 AI haritası](docs/site/pics/kodim23_ai_map.png) |

| Görsel | JPEG `q85` | AIQ v0.9 | Tasarruf | SSIM (`JPEG → AIQ`) | PSNR (`JPEG → AIQ`) |
|---|---:|---:|---:|---|---|
| [`kodim03`](examples/kodim03/) | 61.259 B | 54.215 B | **−11,5 %** | 0,9726 → 0,9776 | 38,38 → 40,49 dB |
| [`kodim07`](examples/kodim07/) | 72.183 B | 52.666 B | **−27,0 %** | 0,9780 → 0,9792 | 37,74 → 38,68 dB |
| [`kodim15`](examples/kodim15/) | 71.956 B | 54.617 B | **−24,1 %** | 0,9612 → 0,9630 | 36,65 → 37,49 dB |
| [`kodim23`](examples/kodim23/) | 57.971 B | 48.533 B | **−16,3 %** | 0,9694 → 0,9713 | 38,24 → 39,82 dB |

*(3'lü `JPEG / AIQ v0.9 / JPEG XL` eşit-SSIM ve eşit-boyut tablosu için [README.md](README.md#3-way-metrics-equal-ssim--equal-size-docssitepicspicsjs).)*

---

## 10. Klasörler ve Komut Satırı

| Yol | İçerik |
|---|---|
| `src/codec.rs` | `8/16/32` DCT, niceleme, RDOQ, CfL, `AIQ6` paralel şeritler ve filtreler |
| `src/select.rs` | 86 blok özniteliği ve `aiq_v5` çıkarımı (yalnızca kodlayıcı) |
| `src/quant.rs` | 9 taban niceleme tablosu (MS-SSIM dahil) ve `λ` ölçekleme |
| `src/rc.rs` | Bağlam uyarlamalı ikili aralık kodlayıcı |
| `models/aiq_v5.txt` | Gömülü v0.9 modeli (`19.912` parametre, `251 KB` düz metin) |
| `docs/site/` | Canlı v0.9 sonuç web sitesi (etkileşimli eğriler, model kartı, 3'lü kaydırıcı) |
| `docs/charts/` | README içine gömülü 8 adet otomatik koyu-tema PNG grafik |
| `docs/nasil-calisir.html` | Etkileşimli Türkçe anlatım ve canlı deneyler |
| `docs/data/` | Doğrulanmış JSON & CSV ölçüm verileri |
| `scripts/` | `build_site_data.py`, `generate_readme_charts.py`, `AIQ_v09_Tam_Olcum.ipynb` |

```sh
cargo build --release --features gui
./target/release/aiq serve
./target/release/aiq encode foto.png foto.aiq --q 85 --deblock --big --big32 --epf --grad --dcfine --cfl
./target/release/aiq decode foto.aiq foto_cozulmus.png
```

Tam komut listesi: [`docs/HOW_TO_USE.txt`](docs/HOW_TO_USE.txt) · Dürüst sınırlamalar ve kodek mimarisi matrisi: [`README.md`](README.md#honest-limitations).
