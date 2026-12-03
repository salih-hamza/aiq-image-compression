# AIQ v0.9 — Yapay zekâ destekli uyarlamalı niceleme ile fotoğraf sıkıştırma

*Salih Hamza Güldiken · İstanbul Medipol Üniversitesi · Aralık 2026* · [English README](README.md) · [Sonuçlar & Eğriler](https://salih-hamza.github.io/aiq-image-compression/site/index.html) · [Nasıl çalışır? (Etkileşimli)](https://salih-hamza.github.io/aiq-image-compression/nasil-calisir.html)

**AIQ**, JPEG gibi 8×8 DCT tabanlı bir fotoğraf kodlayıcısıdır. Tek farkı şu: JPEG bütün
bloklara aynı niceleme tablosunu uygular, AIQ ise **her 8×8 blok için 8 niceleme
gücünden birini küçük bir sinir ağına seçtirir.** Gözün hatayı kolay gördüğü düz alanlar
(gökyüzü, cilt) ince, hatanın gizlendiği dokulu alanlar (çimen, metal, kumaş) kaba nicelenir.

## 1. Denemek için (Windows, 2 dakika)

1. **[Releases](../../releases/latest)** sayfasından `AIQ-Setup-windows-x64.exe` dosyasını indirin.
2. Çalıştırın (yönetici izni gerekmez). İmzasız olduğu için Windows uyarı verirse:
   *Ek bilgi → Yine de çalıştır*.
3. Başlat menüsünden **AIQ**'yu açın ve bir fotoğrafı (PNG/JPG) pencereye sürükleyin.
   AIQ, seçilen JPEG kalitesiyle **aynı görsel kalitedeki (SSIM) en küçük dosyayı** üretir
   ve alt çubukta iki boyutu karşılaştırır. *Boşluk* tuşunu basılı tutunca orijinal görünür.
4. `.aiq` dosyaları çift tıklayınca AIQ ile açılır. Örnekler: `examples/` klasörü.

Mac (`AIQ-macos.dmg`) ve Linux (`aiq-linux-x64.tar.gz`) paketleri de aynı sayfada. Windows ve macOS kurulumlarında JPEG XL karşılaştırması için resmî `libjxl v0.13.0` (`cjxl`/`djxl`) araçları paketle birlikte gelir.
Her şey bilgisayarınızda çalışır; fotoğraflar hiçbir yere yüklenmez.

## 2. Nasıl çalışıyor (sinyal işleme açısından)

```
RGB → YCbCr (4:2:0) → 8×8 DCT → [sinir ağı: tablo seçimi] → niceleme (RDOQ) → bağlam uyarlamalı aritmetik kodlama
                                         ↑
              öğretmen: 8 tabloyu da dener, en küçük J = D + λ·R olanı seçer
```

* **Niceleme tabloları:** MS-SSIM'e göre biçimlendirilmiş bir taban tablonun 8 ölçeği:
  `0.5, 0.7, 0.9, 1.2, 1.6, 2.1, 2.8, 3.7`.
* **Öğretmen (oracle):** her blok için 8 tabloyla gerçekten kodlar ve hız-bozulma maliyeti
  `J = D + λ·R` en küçük olanı seçer. `D = 0,55·(1 − SSIM) + 0,45·SSE` (algısal ve
  piksel hatası karışımı), `λ ∝ (ortalama adım²)^0,75 = adım^1,5` (`AIQ_LAM_POW=0,75`). Doğru ama yavaştır (blok başına 8 kodlama).
* **Öğrenci (sinir ağı `aiq_v5`):** 86 giriş (64 normalize DCT katsayısı + 4 skaler [kanal, kalite, parlaklık, genel doku] + 18 sol/üst komşu one-hot) → `128 → 64 → 8`, **19.912 parametre** (`251 KB`). 3.000 fotoğraftan
  ~9 milyon blokla, yanlış seçimin bit cinsinden bedelini (pişmanlık) en aza indirecek
  şekilde eğitildi. **Sadece kodlayıcıda çalışır;** çözücü yalnızca seçilen tablo numarasını
  okur, açarken yapay zekâ yoktur.
* **Diğer araçlar (`AIQ6`):** 16×16 / 32×32 büyük bloklar, isteğe bağlı `4:4:4` tam renk, renk için luma'dan tahmin (CfL),
  hız-bozulma optimizasyonlu niceleme (RDOQ, `λ=0,03`), 256 satırlık paralel şeritler, çözücüde blok izi giderme, kenar koruyan
  filtre (EPF), ince DC ve degrade düzeltme. Her dosya `--verify` ile çözücüde bit-bit aynı çıktığı
  doğrulanır.

## 3. Sonuçlar

BD-rate: aynı kalite eğrisi üzerinde ortalama dosya boyutu farkı (**eksi = daha küçük
dosya**). 22 kalite noktası; karşılaştırma `libjxl 0.13.0` (`cjxl -e 7`) ve temel JPEG ile.

| Veri seti | Karşı | PSNR-YUV | PSNR-RGB | SSIM | SSIMULACRA2 |
|---|---|---|---|---|---|
| Tecnick 1200×1200 (40 foto, 22 kalite, görülmemiş) | JPEG XL | **−12,9 %** | **−24,3 %** | **−8,7 %** | **−4,9 %** |
| Tecnick 1200×1200 (40 foto, 22 kalite) | JPEG | −48,1 % | −60,3 % | −43,5 % | −60,8 % |
| CLIC 2020 valid (100 foto, 15 kalite, görülmemiş) | JPEG XL | **−1,2 %** | **−8,4 %** | **−7,2 %** | **−14,0 %** |
| CLIC 2020 valid (100 foto, 15 kalite) | JPEG | −38,1 % | −49,3 % | −39,0 % | −58,1 % |
| 6× 4K CC0 (`samples/`, 15 kalite) | JPEG XL | **−9,6 %** | **−18,0 %** | **−9,5 %** | **−10,8 %** |
| 6× 4K CC0 (`samples/`, 15 kalite) | JPEG | −44,8 % | −55,9 % | −43,2 % | −63,9 % |
| Kodak (24 foto, 22 kalite) | JPEG XL | **−1,8 %** | **−8,5 %** | **−5,6 %** | **−15,6 %** |
| Kodak (24 foto, 22 kalite) | JPEG | −29,2 % | −39,9 % | −30,0 % | −51,2 % |

* **Gerçek `aiq eval` doğrulaması (Kodak 24 + CLIC 100, `827.186` görülmemiş blok):** `aiq_v5` oracle ile **%85,1** uyum ve **1,313 bit/blok** pişmanlık sağlar (en iyi tek sabit tablo: %59,4 uyum, `11,090 bit/blok` — **8,4× daha düşük pişmanlık**).
* **İzole yapay zekâ ve RDOQ katkısı (aynı v0.9 kodek):** Sabit `msssim:1.2` yerine `aiq_v5` eklemek Kodak'ta SSIM'de **−5,5 puan**, SSIMULACRA2'de **−4,6 puan**; CLIC 100'de SSIM'de **−6,4 puan**, SSIMULACRA2'de **−5,6 puan**, PSNR-RGB'de **−2,8 puan** ek kazanç getirir. `RDOQ (0,03)` tek başına Kodak'ta SSIMULACRA2'yi **−1,5 puan** iyileştirir.

Bir önceki modelle (`aiq_v4`) Kodak'ta JPEG XL'a göre `+18,0 / +6,9 / +3,2 / −13,7 %` idi:
asıl iyileşme algısal öğretmenden ve renk düzlemine konmuş bir seçim sınırının
kaldırılmasından geldi (model, öğretmeninin 1–3 puan yakınına geldi). Tecnick'te eski model
zaten JPEG XL'dan iyiydi (`−7,4 / −21,9 / −8,4 / −4,2 %`); orada iyileşme daha küçük.

## 4. Klasörler

| Yol | İçerik |
|---|---|
| `src/codec.rs` | Kodlayıcı/çözücü: DCT, niceleme, RDOQ, büyük bloklar, filtreler |
| `src/select.rs` | Sinir ağı (çıkarım) ve blok öznitelikleri |
| `src/quant.rs` | Niceleme tabloları ve λ |
| `src/rc.rs` | Bağlam uyarlamalı aritmetik kodlayıcı |
| `models/aiq_v5.txt` | Gömülü v0.9 modeli (`19.912` param, düz metin ağırlıklar) |
| `docs/site/` | Canlı v0.9 sonuç web sitesi (eğriler, model kartı, 3'lü kıyaslama) |
| `docs/nasil-calisir.html` | Etkileşimli Türkçe anlatım ve canlı deneyler |
| `docs/data/` | Tüm ölçüm sonuçları (JSON + CSV) |

Komut satırı: `aiq encode foto.png foto.aiq --q 80`, `aiq decode foto.aiq foto.png`,
`aiq bench <klasör> --modes jpeg,jxl,...` (tam liste: [`docs/HOW_TO_USE.txt`](docs/HOW_TO_USE.txt)).
