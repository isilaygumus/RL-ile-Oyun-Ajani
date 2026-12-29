# flappy_rl

Flappy Bird RL ajanı için Python tarafı: Gymnasium sarmalayıcısı, Unity'siz
sahte ortam, baseline ajanlar ve testler.

## Kurulum

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -e ".[test]"
# gerçek oyuna bağlanmak için ayrıca:
pip install -r requirements-unity.txt
```

## Yapı

| Dosya | İçerik |
|---|---|
| `flappy_rl/obs.py` | gözlem adları ve sırası (v1: 8, v2: 13), eylemler (0 = bekle, 1 = zıpla) |
| `flappy_rl/env.py` | `FlappyBirdEnv`: Gymnasium arayüzü (`reset(seed)`, `step(action)`), `bolum` seçimi |
| `flappy_rl/backends/mock.py` | Unity'siz sahte oyun (1. bölüm sabit, 2. bölüm hareketli borular) |
| `flappy_rl/backends/unity.py` | derlemeye ML-Agents ile bağlantı; gözlem boyutunu derlemeden okur |
| `flappy_rl/agents.py` | `RandomAgent`, `RuleAgent` |
| `flappy_rl/shaping.py` | `RewardShaping`: açılıp kapanabilen ödül şekillendirme |
| `flappy_rl/evaluation.py` | bölüm çalıştırma ve metrik özeti |
| `flappy_rl/results.py` | ortak sonuç formatı (yazma/okuma), test skoru özeti |
| `scripts/evaluate.py` | baseline değerlendirme, CSV/JSON'u `results/`'a yazar |
| `scripts/smoke_test.py` | bölüm bazlı 1000 bölümlük duman testi (`--bolum 1 2 3`) |
| `scripts/run_baselines.py` | taban çizgileri × tohumlar (`--bolum`), CSV + Markdown özet tablo |
| `scripts/compare.py` | tüm yöntemlerin sonuçlarından karşılaştırma tablosu (ortalama ± std, %95 güven aralığı, örnek verimliliği) ve grafikler |
| `scripts/train_qlearning.py`, `train_dqn.py`, `train_ppo.py` | eğitim (`--bolum`, `--tag`; Q-öğrenme `--features`, DQN/PPO `--hide-obs`) |
| `scripts/run_queue.py` | gece eğitim kuyruğu, Mac ve Windows'ta aynı (bkz. `docs/gece_rehberi.md`) |
| `scripts/sonuclari_topla.py` | Unity sonuçlarını `docs/sonuclar_v04/`'e kopyalar (GitHub'a göndermek için) |
| `scripts/eval_cross.py` | genelleme testi: bir bölümde eğitilen modelleri diğer bölümlerde test eder |
| `flappy_rl/wrappers.py` | `HideObs`: ablasyon için gözlem gizleme |

Gözlem sözleşmesi: **`../docs/gozlem_sozlesmesi_v2.md`** (indeksler, ölçekler, bölümler, ödüller, tohumlar).
`dy = boşluk kenarı y - kuş y`. Unity tarafı değişirse yalnızca `obs.py` değişir.

## Ortak sonuç formatı ve karşılaştırma

Her eğitim koşusu (Q-öğrenme, DQN, PPO, ...) `results/` altına aynı önekle iki dosya yazar;
`scripts/compare.py` hepsini okuyup tek tabloda birleştirir:

| Dosya | İçerik |
|---|---|
| `{yontem}_{backend}_bolum{b}_seed{s}_{zaman}_curve.csv` | doğrulama anları; en az `step, eval_score_mean, eval_score_std, eval_success_rate` |
| `{yontem}_{backend}_bolum{b}_seed{s}_{zaman}_summary.json` | `method, backend, bolum, seed, args, test_final, test_best` |

`test_final` / `test_best`: `flappy_rl.results.evaluate_agent(...)` çıktısı (skor ortalaması, std, medyan, başarı oranı ≥50 boru, ...).
Yeni bir eğitim betiği için: `run_stem(...)` ile dosya adını al, `write_run(stem, curve, summary)` ile yaz.
Mina'nın `train_qlearning.py` çıktıları da olduğu gibi okunur. Test, şekillendirilmemiş ödülle ve test tohumlarında
(`2 000 000 + koşu tohumu`) yapılır.

```powershell
python scripts/run_baselines.py --bolum 1 --seeds 2000000 2000001 2000002   # taban çizgileri test tohumlarında
python scripts/compare.py results/ --backend unity                            # tablo + grafikler
```

## Ana sonuçlar (v0.4, Unity)

Her bölüm × her yöntem 5 tohum (0–4); Q-öğrenme 1M adım, DQN ve PPO 200k adım (lr 1e-4).
Sayılar **son modelin** test skoru (boru), tohum başına 100 test bölümü, koşular arası ortalama ± std.
Taban çizgileri aynı test tohumlarında.

| Yöntem | 1. bölüm (sabit) | 2. bölüm (hareketli boru) | 3. bölüm (kar topu) |
|---|---|---|---|
| Rastgele | 0.00 | 0.00 | 0.00 |
| Kural tabanlı | 85.31 ± 4.94 | 20.10 ± 4.12 | 2.83 ± 0.47 |
| Q-öğrenme | 76.89 ± 38.43 | 3.74 ± 1.82 | 3.01 ± 1.63 |
| DQN | 42.18 ± 37.52 | 15.43 ± 18.61 | 2.21 ± 1.11 |
| PPO | **90.18 ± 9.63** | **86.08 ± 14.18** | **5.14 ± 1.42** |

Kar topu ablasyonu (3. bölüm, kar topu gözlemleri gizli): Q-öğrenme 6.05 ± 5.59, DQN 0.89 ± 0.56, PPO 2.18 ± 0.82.
Kar topunu görmek PPO'ya yarıyor; Q-öğrenmeye yaramıyor (durum sayısı 15 552'ye çıkıyor, 1M adım yetmiyor).

İstatistik (Kruskal-Wallis, Bonferroni düzeltmeli Mann-Whitney): 1. bölümde fark anlamlı değil (p = 0.073);
2. bölümde PPO diğer ikisinden anlamlı olarak iyi.

| Ne | Nerede |
|---|---|
| Ham sonuçlar (summary, eğri, son model) | `docs/sonuclar_v04/` |
| Birleşik tablo ve grafikler | `docs/grafikler/v04_ana_*`, `docs/grafikler/v04_ablasyon_*` |
| Taban çizgileri | `docs/taban_v04/` |
| Eşit adım bütçesi (200k) | `docs/esit_butce.md` |
| İstatistik testleri | `docs/grafikler/v04/istatistik.md` |
| Gözlem sözleşmesi | `../docs/gozlem_sozlesmesi_v2.md` |
| İstatistiği yeniden üretmek | `python scripts/analyze.py docs/sonuclar_v04 --out docs/grafikler/v04/istatistik` (scipy gerekir) |

## Kullanım

```powershell
pytest                                              # sahte ortamda tüm testler
python scripts/smoke_test.py                        # 1000 bölüm
python scripts/evaluate.py --agent random --episodes 100
python scripts/evaluate.py --agent rule --episodes 100
```

```python
from flappy_rl import FlappyBirdEnv, RuleAgent
env = FlappyBirdEnv("mock")          # veya FlappyBirdEnv("unity", exe_path="...")
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(RuleAgent().act(obs))
```

## Gerçek oyuna (v0.2) bağlama

```powershell
$exe = "..\FlappyBird_v0.2_win\flappybird.exe"   # derleme depoda yok
pytest --backend unity --unity-exe $exe
python scripts/smoke_test.py --backend unity --unity-exe $exe
python scripts/run_baselines.py --backend unity --unity-exe $exe
```

---

## İP1 - Gym sarmalayıcısı, testler ve taban çizgileri (Zeynep Nida Erdem)

### Gym sarmalayıcısı (tamamlandı)
- `FlappyBirdEnv`, Gymnasium arayüzü: `reset(seed)`, `step(action)`, gözlem `Box(8,)`, eylem `Discrete(2)`.
- Aynı arayüzün arkasında iki backend var: `mock` (Unity'siz, testler için) ve `unity` (derlenmiş oyun).
- **Tohum:** `reset(seed=s)` Unity'ye `tohum=s` gönderir. Sonraki `reset()` çağrıları env RNG'sinden **her bölüm için farklı** ama tekrarlanabilir bir tohum üretir. Böylece Mina'nın belirttiği "her bölümde aynı boru dizisi" sorunu Python tarafında oluşmaz (`test_episode_seed_sequence_reproducible`).

### Python testleri
`pytest` sahte ortamda, `pytest --backend unity --unity-exe <exe>` gerçek oyunda çalışır.

| Gereksinim | Test |
|---|---|
| Aynı tohum → aynı boru dizisi | `test_same_seed_same_pipe_sequence`, `test_same_seed_same_observations` |
| Farklı tohum → farklı dizi | `test_different_seed_different_observations` |
| Çarpışma | `test_no_flap_crashes_and_ends_episode` (+ sahte: tavan, boru) |
| Skor | `test_passing_pipe_gives_score_reward` |
| reset/step tutarlılığı | `test_reset_mid_episode_restarts_cleanly`, `test_step_after_done_raises`, `test_invalid_action_raises`, `test_truncation_at_max_steps`, çıktı şekli/tipi testleri |
| Mod eşdeğerliği | `tests/test_unity_modes.py`: grafiksiz ×20 hız ile grafikli gerçek zamanlı mod aynı gözlem/ödül dizisini vermeli |

Mod eşdeğerliği için Işılay'ın iki ayrı derlemesi geldiğinde:
`pytest tests/test_unity_modes.py --backend unity --unity-exe <grafiksiz> --unity-exe-realtime <gercek_zamanli>`

**Not:** Mod eşdeğerliği testi Windows v0.2 derlemesinde 11 çalıştırmanın 1'inde başarısız oldu. Bölüm uzunluğu ve ödüller aynıydı ama gözlemlerin %26'sı farklıydı. Tekrar üretilemedi; tekrar olursa test, ayrışmanın başladığı adımı ve gözlemi yazdırır.

### Duman testi (v0.2, Windows)
`scripts/smoke_test.py`: rastgele ajanla 1000 bölüm, 82 529 adım, 153 sn (~540 adım/sn, grafiksiz, ×20 hız). Hata, NaN veya şekil sorunu yok; 1000 bölümün hepsi çarpışmayla bitti.

### Taban çizgileri (v0.2, Windows, 3 tohum)
`python scripts/run_baselines.py --backend unity --unity-exe <exe>` (bölüm sınırı 5000 adım; değerler ortalama ± standart sapma)

| Ajan | Tohum | Bölüm | Ödül | Geçilen boru | Bölüm uzunluğu | Sınıra ulaşma |
|---|---|---|---|---|---|---|
| random | 0 | 100 | -1.00 ± 0.00 | 0.00 ± 0.00 | 82.14 ± 3.25 | %0 |
| random | 1 | 100 | -1.00 ± 0.00 | 0.00 ± 0.00 | 83.27 ± 3.61 | %0 |
| random | 2 | 100 | -1.00 ± 0.00 | 0.00 ± 0.00 | 82.66 ± 3.27 | %0 |
| random | tümü | 300 | -1.00 ± 0.00 | 0.00 ± 0.00 | 82.69 ± 3.40 | %0 |
| rule | 0 | 30 | 45.03 ± 7.81 | 45.10 ± 7.57 | 4809.33 ± 759.16 | %93 |
| rule | 1 | 30 | 43.07 ± 11.85 | 43.20 ± 11.55 | 4618.73 ± 1157.84 | %87 |
| rule | 2 | 30 | 44.27 ± 9.35 | 44.37 ± 9.08 | 4735.67 ± 910.33 | %90 |
| rule | tümü | 90 | 44.12 ± 9.73 | 44.22 ± 9.47 | 4721.24 ± 949.14 | %90 |

- Rastgele ajan hiç boru geçemiyor: ilk boru ~238. adımda geliyor, ajan ~83. adımda çarpıyor. RL ajanları için alt sınır budur.
- Kural tabanlı ajan bölümlerin %90'ında 5000 adım sınırına çarpmadan ulaşıyor (~44 boru). RL ajanlarının en az bu seviyeye ulaşması beklenir.
- 5000 adımlık sınır nedeniyle kural ajanının skoru tavan etkisi taşır; Unity'deki `MaxStep` 10000'dir.

---

## İP1 - Python ile Unity ML-Agents bağlantısı (Mina Deri)

### 1. hafta: Sürümlerin sabitlenmesi ve bağlantının doğrulanması (tamamlandı)
- Ortam: **Python 3.9** (conda, `flappy` ortamı), **mlagents-envs 0.28.0**, **protobuf 3.20.3**, **numpy 1.23.5**, gymnasium 1.1.1, torch 2.8.0, stable-baselines3 2.7.1
- **Önemli - numpy 1.23.5 şart:** mlagents-envs 0.28.0, numpy 1.24 ve sonrasında kaldırılan `np.bool` ifadesini kullanıyor. numpy 2.x kurulursa ilk `get_steps()` çağrısında `AttributeError` hatası çıkıyor.
- v0.2 Mac derlemesiyle bağlantı doğrulandı (`scripts/baglanti_testi.py`):
  - Davranış adı `FlappyBird?team=0`, gözlem `(8,)`, eylem `Discrete (2,)`. Sözleşmeye uygun.
  - Rastgele ajan: 3 bölümde yaklaşık 80 adım, ödül -1 (ilk boruya varamadan çarpıyor).

### 2. hafta: Ortam parametrelerinin Python'dan gönderilmesi (tamamlandı)
- `scripts/ortam.py` içindeki `ortam_ac(senaryo, tohum)` fonksiyonu, `EnvironmentParametersChannel` ile şu değerleri gönderiyor:

| Parametre (Unity adı) | Varsayılan | Genelleme senaryoları |
|---|---|---|
| `boru_araligi` | 3.5 | 2.975 / 4.025 (+-%15) |
| `kayma_hizi` | 2.0 | 1.6 / 2.4 (+-%20) |
| `yercekimi` | -24.525 (negatif) | -22.07 / -26.98 (+-%10) |
| `tohum` | 0 | boru dizisinin tohumu |

- Toplam 6 görülmemiş senaryo: `dar_bosluk`, `genis_bosluk`, `yavas`, `hizli`, `hafif_yercekimi`, `agir_yercekimi`
- **Doğrulama:** Dar boşluk senaryosunda gönderilen değer 2.975, gözlemlerden ölçülen boşluk **2.975**. Varsayılanda gönderilen 3.5, ölçülen **3.500**.
- **Kural tabanlı ajan** (`kural_ajani`): Boşluk merkezinin altına düşünce zıplıyor. 3000 adımda 27 boru geçti, hiç çarpmadı.

### Çalıştırma
```bash
conda activate flappy
cd python
# Mac derlemesini python/Builds/FlappyBird_v0.2_mac.app olarak koyun (depoya yüklenmez)
python scripts/baglanti_testi.py
python scripts/ortam.py
```

### Ekiple görüşülecek
- `tohum` her bölümde Python'dan aynı gelirse her bölümde aynı boru dizisi oluşur ve ajan bu diziyi ezberleyebilir. Öneri: Unity'de `tohum + CompletedEpisodes` kullanmak.

---

## İP2 - Tablo tabanlı Q-öğrenme ajanı (Mina Deri)

### Dosyalar
| Dosya | İçerik |
|---|---|
| `flappy_rl/qlearning.py` | `QLearningAgent`: NumPy ile tablo tabanlı Q-öğrenme. Taban çizgisi ajanları gibi `act(obs)` arayüzü var, `run_episodes` ile değerlendirilebilir |
| `scripts/train_qlearning.py` | Eğitim betiği: adım bütçesi, ara değerlendirmeler, öğrenme eğrisi CSV'si, Q-tablosu (`.npz`) |
| `tests/test_qlearning.py` | Kutulama, güncelleme formülü, terminal durum, epsilon azalması, kaydet/yükle, tekrarlanabilirlik |

### Yöntem (öneri, İP2)
- **Durum:** 8 gözlemden 3'ü (`kus_hiz`, `boru1_dx`, `boru1_alt_dy`), her biri eşit aralıklı kutulara bölünür (varsayılan 12, yani 12 x 12 x 12 = 1.728 durum). Aralık dışı değer en yakın uç kutuya atanır.
- **Kutu aralıkları:** Unity gözlemleri [-1, 1]'e ölçekli olduğundan `BINS_UNITY`, sahte ortam ham dünya birimleri kullandığından `BINS_MOCK` kullanılır.
- **Güncelleme:** Q(s,a) <- Q(s,a) + alfa [r + gamma max Q(s',a') - Q(s,a)]. Çarpışmada (terminated) hedef yalnızca r'dir. Adım sınırında (truncated) bir sonraki duruma göre tahmin yapılır.
- **Keşif:** Doğrusal azalan epsilon-açgözlü, 0.1'den 0.01'e (bütçenin ilk yarısında). Epsilon 1.0'dan başlayınca kuş yarı yarıya rastgele zıplayıp tavana çarpıyor ve borulara neredeyse hiç ulaşamıyor.
- **Değerlendirme:** Her `--eval-every` adımda epsilon = 0 ile, eğitim tohumlarından ayrı tohumlarda (1.000.000 + tohum). Başarı oranı = 50 ve üzeri boru geçilen bölümlerin oranı.
- Bölüm tohumları ajanın kendi RNG'sinden üretilir. Böylece ara değerlendirmeler eğitimin tohum dizisini bozmaz.

### Varsayılan hiperparametreler (taramaya aday)
| Parametre | Varsayılan | Komut satırı |
|---|---|---|
| Öğrenme oranı (alfa) | 0.1 | `--alpha` |
| İskonto faktörü (gamma) | 0.99 | `--gamma` |
| Kutu sayısı | 12 | `--n-bins` |
| Epsilon başlangıç / bitiş | 0.1 / 0.01 | `--eps-start`, `--eps-end` |
| Epsilon azalma süresi | bütçenin %50'si | `--eps-decay` |

### Çalıştırma
```bash
python scripts/train_qlearning.py --backend mock --steps 1000000 --eval-every 250000
python scripts/train_qlearning.py --backend unity --unity-exe <derleme> --steps 1000000 --seed 0 2> unity_log.txt
```

### İlk sonuçlar (ayarsız, tohum 0)
| Ortam | Bütçe | Süre | Değerlendirme skoru (boru) |
|---|---|---|---|
| Sahte (mock) | 1.000.000 adım | 25 sn | 0 -> 2.4 -> 7.5 -> 8.2, son 5.6 +- 3.8 (20 bölüm) |
| Unity v0.2 (Mac, grafiksiz, x20) | 50.000 adım | 57 sn | 0 -> 0.6, son 0.8 +- 0.5 (5 bölüm) |

- Aynı tohumla iki farklı bilgisayarda (sahte ortam) birebir aynı sonuçlar alındı.
- Unity'de kabaca saniyede 900-1.000 adım. 1 milyon adımlık koşu yaklaşık 17-19 dakika sürüyor (adım/saniye ölçümü ayrıca yapılacak).
- Mac'te grafiksiz Unity, eğitim bittikten sonra kapanırken çöküyor (`segv`, `DoQuit` / `Shader::MainThreadCleanup`). Sonuçlar daha önce kaydedildiği için veri kaybı yok.

#### Unity v0.2, 1M adım (tohum 0, ayarsız, 1 Aralık)
| Adım | 100k | 200k | 300k | 400k | 500k | 600k | 700k | 800k | 900k | 1M |
|---|---|---|---|---|---|---|---|---|---|---|
| Ortalama boru (20 bölüm) | 1.1 | 1.5 | 8.0 | 1.4 | 1.8 | 1.1 | 13.7 | **76.6** | 12.0 | 1.2 |
| Başarı (>=50 boru) | %0 | %0 | %0 | %0 | %0 | %0 | %5 | **%75** | %0 | %0 |

- Ajan 800k adımda oyunu öğreniyor (%75 başarı), sonra unutuyor. Sebep büyük ihtimalle sabit öğrenme oranı (alfa = 0.1).
- Ekipçe karar verilecek: raporda son model mi, en iyi değerlendirme anındaki model mi kullanılacak (üç yöntem için aynı kural). Taramaya alfa = 0.05 ya da azalan alfa eklenebilir.
- Süre: 1.451 sn (yaklaşık 24 dk). Ajan iyi oynadığında değerlendirme bölümleri uzadığı için süre artıyor.

---

## İP1 - Adım/saniye ölçümü ve toplam süre tahmini (Mina Deri)

`scripts/measure_speed.py`: Ortamı rastgele ajanla (sık reset) ve kural tabanlı ajanla (nadir reset) 3 x 20.000 adım çalıştırıp hızı ölçer. Tahmin için yavaş olan kullanılır.

```bash
python scripts/measure_speed.py --backend unity --unity-exe <derleme> 2> unity_log.txt
```

| Ölçüm (Mac arm64, Unity v0.2, grafiksiz, x20) | Değer |
|---|---|
| Rastgele ajan | 972 +- 4 adım/sn |
| Kural tabanlı ajan | 927 +- 20 adım/sn |
| Oyunun açılması | 5.2 sn |
| 1 koşu (1M adım) | yaklaşık 18 dk |
| 85 koşu (30 ana + 25 ablasyon + 30 ayarlama), tek bilgisayar | yaklaşık 26 sa (değerlendirme dahil en kötü durum 51 sa) |
| Aynı iş, 3 bilgisayarda paralel | kişi başı yaklaşık 9 sa |

- Plan öngörülen sürede yapılabilir. Öneride tanımlanan önlemlere (tohum sayısını 5'te tutma, bütçe azaltma) gerek görünmüyor.
- Ölçüm yalnız ortam hızıdır. DQN ve PPO'da sinir ağı hesabı eklendiği için bu yöntemler biraz daha yavaş olabilir.
- Q-öğrenmenin gerçek 1M adımlık eğitimi 24 dk sürdü (ara değerlendirmeler dahil), tahminle uyumlu.

#### Öğrenme eğrisi (Unity v0.2, tohum 0, ayarsız)
![Q-öğrenme öğrenme eğrisi](docs/qlearning_unity_seed0.png)

Grafik: `python scripts/plot_curve.py results/<eğitim>_curve.csv --out docs/<ad>.png`
