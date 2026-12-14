# Gözlem sözleşmesi v2 (TASLAK)

> Durum: **taslak**. Işılay ve Zeynep'in 14 Aralık toplantısında kesinleşecek.
> Kesinleşince "Açık kararlar" bölümü silinir ve durum "kabul edildi" yapılır.

Bu belge Unity tarafının (`FlappyBirdAgent.cs`) ne gönderdiğini ve Python tarafının
(`python/flappy_rl/obs.py`) bunu nasıl okuduğunu tanımlar. İki taraf da bu belgeye uyar;
biri değişirse önce bu belge güncellenir.

## 1. Sürümler

| Sözleşme | Derleme | Gözlem boyutu | Ne eklendi |
|---|---|---|---|
| v1 | v0.2 | 8 | kuş + 2 boru |
| v2a | v0.3a (ara derleme, isteğe bağlı) | 10 | boru dikey hızları |
| v2 | v0.3 | 13 | kar topu |

**Kural: yeni gözlemler her zaman sona eklenir, eski indeksler değişmez.**
Böylece v1 için yazılmış kod (Q-öğrenme durum kutulama, kural tabanlı ajan, testler) v2'de bozulmadan çalışır.
Python, derlemenin gönderdiği boyutu (8 / 10 / 13) kendisi okur.

## 2. Gözlemler

Tüm değerler `Clip(x) = Mathf.Clamp(x, -1, 1)` ile kırpılır. Konumlar ve konum farkları **5'e**, kuş hızı **10'a** bölünür.
`dy` her zaman "nesnenin y'si − kuşun y'si"dir (pozitif = kuşun üstünde).

| İndeks | Ad | C# hesabı | Önde nesne yokken | Sürüm |
|---|---|---|---|---|
| 0 | `kus_y` | `bird.y / 5` | — | v1 |
| 1 | `kus_hiz` | `player.VerticalVelocity / 10` | — | v1 |
| 2 | `boru1_dx` | `(pipe.x - bird.x) / 5` | `1` | v1 |
| 3 | `boru1_ust_dy` | `(pipe.GapTop - bird.y) / 5` | `(+aralık/2 - bird.y) / 5` | v1 |
| 4 | `boru1_alt_dy` | `(pipe.GapBottom - bird.y) / 5` | `(-aralık/2 - bird.y) / 5` | v1 |
| 5–7 | `boru2_dx`, `boru2_ust_dy`, `boru2_alt_dy` | boru1 ile aynı, ikinci boru | aynı | v1 |
| 8 | `boru1_vy` | `pipe.DikeyHiz / 5` | `0` | **v2a** |
| 9 | `boru2_vy` | `pipe.DikeyHiz / 5` | `0` | **v2a** |
| 10 | `kartopu_dx` | `(kartopu.x - bird.x) / 5` | `1` | **v2** |
| 11 | `kartopu_dy` | `(kartopu.y - bird.y) / 5` | `0` | **v2** |
| 12 | `kartopu_var` | önde kar topu varsa `1` | `0` | **v2** |

Notlar:
- **Boru hızı neden 5'e bölünüyor (10'a değil)?** Konumla aynı ölçekte olursa "hız = konumun türevi" ilişkisi normalize değerlerde de geçerli kalır
  (`Δ(boru1_ust_dy + kus_y) / 0.02 ≈ boru1_vy`). Python'daki `test_pipe_vy_matches_gap_motion` testi bunu kontrol eder.
  En büyük boru hızı `0.8 · 2π · 0.4 ≈ 2.0` birim/sn, normalize hali `≈ 0.40`.
- **"Önde kar topu":** sağ kenarı henüz kuşu geçmemiş en yakın kar topu (boruların `GetPipesAhead` kuralıyla aynı).
- **`kartopu_var` neden gerekli?** Kar topu yokken `dy = 0` olur; bu, "kar topu tam kuşun hizasında" ile karışır. Bayrak bu belirsizliği kaldırır.
- 1. bölümde `boru1_vy = boru2_vy = 0`; kar topu olmayan bölümlerde kar topu gözlemleri hep "yok" değerlerindedir.

## 3. Bölümler

`bolum` ortam parametresiyle seçilir (`EnvironmentParameters`, `OnEpisodeBegin`'de okunur).

| `bolum` | Borular | Kar topu |
|---|---|---|
| 1 | sabit | yok |
| 2 | dikey salınım: `y = taban + 0.8 · sin(2π · 0.4 · t + faz)` | yok |
| 3 | **karar verilecek** (sabit mi, hareketli mi?) | var |

**Python her reset'te `bolum` gönderir** (varsayılan 1). Sahnede kayıtlı varsayılan şu an `bolum: 2`;
parametre gelmezse oyun 2. bölümle açılır.

## 4. Ortam parametreleri

| Parametre | Varsayılan | Kim gönderiyor |
|---|---|---|
| `tohum` | 0 | Python, her reset'te farklı (bkz. 7. bölüm) |
| `bolum` | 1 (Python) / 2 (sahne) | Python, her reset'te |
| `kayma_hizi` | 2.0 | genelleme senaryoları (Mina, `scripts/ortam.py`) |
| `boru_araligi` | 3.5 | genelleme senaryoları |
| `yercekimi` | -24.525 | genelleme senaryoları |
| kar topu parametreleri | **karar verilecek** | — |

## 5. Ödüller

| Olay | Ödül | Bölüm biter mi? |
|---|---|---|
| Boru geçildi | +1 | hayır |
| Zemine / tavana / boruya çarptı | -1 | evet |
| Kar topuna çarptı | -1 | evet |
| Kar topu atlatıldı | 0 | hayır |
| `MaxStep` (10 000) doldu | 0 | evet (`interrupted`, Python'da `truncated`) |

Skor = geçilen boru sayısı, tüm bölümlerde aynı anlama gelir. Ödül şekillendirme Unity'de değil,
Python'da `RewardShaping` sarmalayıcısıyla yapılır; orijinal ödül `info["base_reward"]`'da korunur.

## 6. Tohum ve rastgelelik (Unity)

- Boru dizisi `PipeSpawner.rng = new System.Random(tohum)` ile üretilir (mevcut). Çekim sırası: önce taban yükseklik, sonra (2. bölümde) faz.
- **Kar topu ayrı bir RNG kullanmalı**, örn. `new System.Random(tohum + 1)`. Aynı RNG kullanılırsa
  kar topu eklemek boru dizisini de değiştirir ve 1–2. bölüm sonuçlarıyla karşılaştırma bozulur.
- Oyun mantığında `UnityEngine.Random` **kullanılmaz** (tohumdan bağımsızdır). Kamera sarsıntısı gibi görsel efektlerde serbest.

## 7. Ortak tohum kümeleri (tüm yöntemler)

Mina'nın `train_qlearning.py` düzeni temel alınır:

| Küme | Tohumlar | Kullanım |
|---|---|---|
| Eğitim | 0, 1, 2 (koşu tohumu) | her bölümün tohumu env RNG'sinden türetilir, her bölüm farklıdır |
| Doğrulama | 1 000 000'dan başlar | en iyi modeli seçmek |
| Test | 2 000 000'dan başlar | rapordaki sayılar |

Tohumlar `2^24`'ten küçük olmalı (`float` parametre olarak tam gönderilebilmesi için).

## 8. Python tarafı

| Ne | Nerede |
|---|---|
| Gözlem adları ve sırası | `python/flappy_rl/obs.py` (`OBS_NAMES_V1`, `OBS_NAMES_V2`) |
| Unity bağlantısı, `bolum` gönderimi, boyut algılama | `python/flappy_rl/backends/unity.py` |
| Aynı sözleşmeyi üreten sahte ortam (1. ve 2. bölüm) | `python/flappy_rl/backends/mock.py` |
| Sözleşme testleri | `python/tests/test_levels.py`, `python/tests/test_env.py` |
| Bölüm bazlı duman testi | `python scripts/smoke_test.py --backend unity --unity-exe <exe> --bolum 1 2 3` |

## 9. İlk ölçüm: boru hızı gözlemi neden gerekli?

Sahte ortam, 3 tohum × 30 bölüm, bölüm sınırı 5000 adım:

| Ajan | 1. bölüm skoru | 2. bölüm skoru |
|---|---|---|
| Rastgele | 0.0 | 0.0 |
| Kural tabanlı (sadece konum) | 62.0 ± 0.0 | 1.6 ± 2.5 |
| Kural tabanlı + `boru1_vy` (0.3 sn ileri tahmin) | — | 12.6 ± 13.1 |

Hareketli borularda yalnızca konuma bakan ajan neredeyse hiç boru geçemiyor; hızı kullanınca skor ~8 kat artıyor.
Sahte ortamdaki boşluk (2.6) Unity'dekinden (3.5) dar olduğu için gerçek oyunda düşüş daha az olabilir; v0.3 ile tekrar ölçülecek.

## 10. Açık kararlar (toplantıda)

- [ ] Yeni gözlemler sona eklensin mi (öneri: evet)? İndeksler 8–12 olarak kabul mü?
- [ ] Boru hızı ölçeği `/5` kabul mü?
- [ ] Kar topunun 3. gözlemi `kartopu_var` mı, yoksa kar topu hızı mı? (öneri: `kartopu_var`)
- [ ] 3. bölüm: kar topu + sabit borular mı, kar topu + hareketli borular mı?
- [ ] Kar topu parametreleri: yatay hızı (borularla aynı mı, daha hızlı mı?), doğma aralığı, yarıçapı, doğma y aralığı. Sahte ortam aynı değerleri kullanacak.
- [ ] Kar topu için ayrı RNG (`tohum + 1`) kabul mü?
- [ ] Sahne varsayılanı `bolum: 2` → `1` yapılsın mı? (Python her durumda gönderiyor)
- [ ] **2. bölümde boru yüksekliği hep aynı:** sahnede `heightOffset = 0.8` ve `bolum2Genlik = 0.8` olduğu için
      `aralik = max(0, 0.8 - 0.8) = 0`; tüm borular aynı taban yükseklikte doğuyor, tohum yalnızca fazı değiştiriyor. Bilinçli mi?
- [ ] Ortak tohum kümeleri: test tohumu herkes için sabit `2 000 000` mı (öneri), yoksa `2 000 000 + koşu tohumu` mu?
      Koşu tohumuna bağlı olursa farklı koşular farklı test bölümlerinde ölçülür.
