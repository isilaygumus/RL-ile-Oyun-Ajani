# Unity v0.2 sonuçları (test seti, 100 bölüm, son model)

| Algoritma | Adım | Tohum 0 | Tohum 1 | Tohum 2 | Ortalama ± std | Başarı (>=50 boru) |
|---|---|---|---|---|---|---|
| Q-öğrenme (α 0.1, 12 kutu) | 1M | 97.00 | 87.96 | 97.00 | 93.99 ± 5.22 | %96 |
| PPO (lr 1e-4) | 200k | 84.92 | 96.93 | 55.17 | 79.01 ± 21.50 | %79 |
| DQN (lr 1e-4) | 200k | 29.75 | 10.11 | 4.45 | 14.77 ± 13.28 | %8 |

Not: Q-öğrenme 1M, DQN/PPO 200k adımla eğitildi. Tavan skor 97 (10.000 adım sınırı).
