# Gözlem sözleşmesi v2

> Durum: **kabul edildi** (v0.4 derlemesi, Aralık 2026). Değerler Unity kaynağından
> (`PipeSpawner.cs`, `SnowballController.cs`, `FlappyBirdAgent.cs`, `MainScene.unity`) doğrulandı.
> Tüm v0.4 eğitimleri (`python/docs/sonuclar_v04/`) bu sözleşmeyle yapıldı.

Bu belge Unity tarafının (`FlappyBirdAgent.cs`) ne gönderdiğini ve Python tarafının
(`python/flappy_rl/obs.py`) bunu nasıl okuduğunu tanımlar. İki taraf da bu belgeye uyar;
biri değişirse önce bu belge güncellenir.

## 1. Sürümler

| Sözleşme | Derleme | Gözlem boyutu | Ne eklendi |
|---|---|---|---|
| v1 | v0.2 | 8 | kuş + 2 boru |
| v2a | v0.3a (ara derleme, isteğe bağlı) | 10 | boru dikey hızları |
| v2 | v0.4 | 13 | kar topu |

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
| 3 | sabit | var |

3. bölümde borular sabittir: böylece 2. bölüm yalnızca hareketli boruların, 3. bölüm yalnızca
kar topunun etkisini ölçer.

Borular her bölümde taban yükseklik `±heightOffset (0.8)` aralığında düzgün dağılımlı doğar
(2. bölümdeki `aralik = 0` sorunu v0.4'te düzeltildi: aralık artık genlikten bağımsız).

### 3.1 Kar topu (v0.4'te uygulanan)

| Özellik | Değer (Unity) | Not |
|---|---|---|
| Hareket | sola, `kayma_hizi + snowballFlySpeed` = 2 + 1 = **3 birim/sn**; dikey hareket yok | borulardan hızlı; hız sabit olduğu için 3 gözlem (`dx`, `dy`, `var`) yeterli |
| Doğma anı | `PipeSpawner.distance` her `spawnDistance / 2`'yi geçtiğinde | |
| Doğma x'i | `playerX + (spawnX - playerX) · 3 / 2` | daha hızlı olduğu için daha sağdan doğar; kuşun x'ine iki borunun tam ortasında gelir |
| Doğma olasılığı | her boru arasında `0.5` (`snowballSpawnChance`) | |
| Doğma y'si | boşluk merkezi ofseti `± snowballHeightRange (0.8)`, düzgün dağılımlı (olasılık çekiminden sonra) | sahnedeki boşluk bandı; kuşun yolunu keser |
| Yarıçap | `0.12 · 2.3 (ölçek) ≈ 0.28` | |
| Çarpışma | `CircleCollider2D`, etiket `Obstacle` | bölüm -1 ile biter |
| RNG | `snowballRng = new System.Random(tohum + 1)`, her reset'te yeniden kurulur | boru dizisi kar topundan etkilenmez |
| "Önde" kuralı | `x + yarıçap > kuş.x`, en yakın olanı (`GetSnowballsAhead`) | |

Değerler `PipeSpawner` üzerinde `SerializeField`; ortam parametresi olarak Python'dan **değiştirilemez**.

Sahte ortam (`python/flappy_rl/backends/mock.py`) aynı kuralları uygular, ancak varsayılan değerleri ilk öneridir
(borularla aynı hız, yarıçap 0.35). Bu fark yalnızca sahte ortamdaki sayıları etkiler; v0.4 sonuçları Unity'dendir.

**Python her reset'te `bolum` gönderir** (varsayılan 1). Sahnede kayıtlı varsayılan `bolum: 3`;
parametre gelmezse (örn. oyun elle açılırsa) oyun 3. bölümle açılır.

## 4. Ortam parametreleri

| Parametre | Varsayılan | Kim gönderiyor |
|---|---|---|
| `tohum` | 0 | Python, her reset'te farklı (bkz. 7. bölüm) |
| `bolum` | 1 (Python) / 3 (sahne) | Python, her reset'te |
| `kayma_hizi` | 2.0 | genelleme senaryoları (Mina, `scripts/ortam.py`) |
| `boru_araligi` | 3.5 | genelleme senaryoları |
| `yercekimi` | -24.525 | genelleme senaryoları |
| kar topu parametreleri | — | ortam parametresi değil, sahnede sabit (bkz. 3.1) |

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
- **Kar topu ayrı bir RNG kullanır:** `new System.Random(tohum + 1)`. Böylece kar topu eklemek boru
  dizisini değiştirmez; aynı tohumda 1. ve 3. bölümün boruları aynıdır.
- Oyun mantığında `UnityEngine.Random` **kullanılmaz** (tohumdan bağımsızdır). Kamera sarsıntısı gibi görsel efektlerde serbest.

## 7. Ortak tohum kümeleri (tüm yöntemler)

Mina'nın `train_qlearning.py` düzeni temel alınır (Q-öğrenme, DQN ve PPO'da aynı):

| Küme | Tohumlar | Kullanım |
|---|---|---|
| Eğitim | koşu tohumu 0, 1, 2, 3, 4 | her bölümün tohumu koşu tohumundan türetilir, her bölüm farklıdır |
| Doğrulama | `1 000 000 + koşu tohumu`'ndan başlar | ayar seçimi ve öğrenme eğrisi |
| Test | `2 000 000 + koşu tohumu`'ndan başlar | rapordaki sayılar (her zaman **son model**) |

Aynı koşu tohumundaki farklı yöntemler aynı test bölümlerinde ölçülür.

Tohumlar `2^24`'ten küçük olmalı (`float` parametre olarak tam gönderilebilmesi için).

## 8. Python tarafı

| Ne | Nerede |
|---|---|
| Gözlem adları ve sırası | `python/flappy_rl/obs.py` (`OBS_NAMES_V1`, `OBS_NAMES_V2`) |
| Unity bağlantısı, `bolum` gönderimi, boyut algılama | `python/flappy_rl/backends/unity.py` |
| Aynı sözleşmeyi üreten sahte ortam (1., 2. ve 3. bölüm) | `python/flappy_rl/backends/mock.py` |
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
Unity v0.4'te (kural tabanlı ajan, 5 tohum, `python/docs/taban_v04/`): 1. bölüm 85.3 ± 4.9, 2. bölüm 20.1 ± 4.1,
3. bölüm 2.8 ± 0.5 boru. Düşüş gerçek oyunda da görülüyor, ama boşluk geniş (3.5) olduğu için sahte ortamdaki kadar sert değil.

### 9.1 3. bölüm (kar topu) zorluğu

Sahte ortam, 3.1'deki öneriyle, 3 tohum × 20 bölüm. "Kaçınma": kar topu kuşun yolundaysa üstünden
ya da altından geçen kural (`RuleAgent`, kar topu dalı).

| Kar topu olasılığı | Yarıçap | Kural tabanlı | Kural tabanlı + kaçınma |
|---|---|---|---|
| 0.25 | 0.25 | 8.9 | 15.1 |
| 0.25 | 0.35 | 7.9 | 13.6 |
| 0.5 | 0.25 | 5.8 | 8.7 |
| **0.5 (öneri)** | **0.35 (öneri)** | **4.7** | **7.3** |

Önerilen ayarlarla 3. bölüm basit kurallar için oldukça zor (1. bölümde aynı ajan 62 boru geçiyor).
Zorluğu en çok **doğma olasılığı** belirliyor. v0.4'te olasılık 0.5 seçildi. Sonuç: Unity'de 3. bölüm
tüm yöntemler için çok zor (kural tabanlı 2.8, en iyi RL yöntemi PPO 5.1 boru; bkz. `python/docs/grafikler/v04_ana_tablo.md`).
Olasılık `SerializeField` olduğu için daha kolay bir 3. bölüm yalnızca yeni bir derlemeyle denenebilir.

## 10. Kararlar

| Konu | Karar |
|---|---|
| Yeni gözlemlerin yeri | sona eklenir, indeksler 8–12 |
| Boru hızı ölçeği | `/5` (konumla aynı ölçek) |
| Kar topunun 3. gözlemi | `kartopu_var` |
| 3. bölüm | kar topu + sabit borular |
| Kar topu tasarımı | 3.1'deki uygulanan değerler (hız 3, olasılık 0.5, y ± 0.8, yarıçap ≈ 0.28) |
| Kar topu olasılığı Python'dan ayarlanabilir mi? | hayır, sahnede sabit |
| Kar topu RNG'si | ayrı, `tohum + 1` |
| Sahne varsayılanı | `bolum: 3` (Python her reset'te gönderdiği için eğitimi etkilemez) |
| 2. bölümde taban yükseklik | düzeltildi, `±0.8` aralığında rastgele |
| Test tohumu | `2 000 000 + koşu tohumu` |
