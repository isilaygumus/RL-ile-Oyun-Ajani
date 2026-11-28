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
| `flappy_rl/obs.py` | 8 gözlemin adı ve sırası, eylemler (0 = bekle, 1 = zıpla) |
| `flappy_rl/env.py` | `FlappyBirdEnv`: Gymnasium arayüzü (`reset(seed)`, `step(action)`) |
| `flappy_rl/backends/mock.py` | Unity'siz sahte oyun |
| `flappy_rl/backends/unity.py` | v0.2 build'ine ML-Agents ile bağlantı |
| `flappy_rl/agents.py` | `RandomAgent`, `RuleAgent` |
| `flappy_rl/evaluation.py` | bölüm çalıştırma ve metrik özeti |
| `scripts/evaluate.py` | baseline değerlendirme, CSV/JSON'u `results/`'a yazar |
| `scripts/smoke_test.py` | 1000 bölümlük duman testi |

Gözlem sırası: `kus_y, kus_hiz, boru1_dx, boru1_alt_dy, boru1_ust_dy, boru2_dx, boru2_alt_dy, boru2_ust_dy`.
`dy = boşluk kenarı y - kuş y`. Unity'deki sıra farklıysa yalnızca `obs.py` değişir.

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
$exe = "..\FlappyBird_v0.2_win\flappybird.exe"
pytest tests/test_env.py --backend unity --unity-exe $exe
python scripts/smoke_test.py --backend unity --unity-exe $exe
```

İlk bağlantıda kontrol edilecekler:
- Unity'deki `CollectObservations` sırası `obs.py` ile aynı mı?
- `tohum` ortam parametresi her `reset`'te okunuyor mu? (`test_same_seed_same_observations`)
- Decision Requester periyodu ve `MaxStep` değeri.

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
