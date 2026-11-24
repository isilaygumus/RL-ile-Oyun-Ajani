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
