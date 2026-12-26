# İstatistiksel karşılaştırma

Örnek: koşu (tohum) başına son modelin test ortalaması, boru sayısı. Kruskal-Wallis eşiği 0,05; ikili testlerde Bonferroni düzeltmeli eşik 0,0167.

## 2. bölüm

| Yöntem | Koşu | Ortanca | Çeyrekler arası | En az - en çok |
|---|---|---|---|---|
| Q-öğrenme | 5 | 2,8 | 2,8 - 4,4 | 1,7 - 10,8 |
| DQN | 5 | 11,1 | 10,9 - 12,0 | 6,0 - 14,4 |
| PPO | 5 | 83,2 | 73,1 - 87,7 | 24,1 - 88,1 |

Kruskal-Wallis: H = 12,02, p = 0,002 (anlamlı).

| Karşılaştırma | U | p | Sonuç |
|---|---|---|---|
| Q-öğrenme - DQN | 1,0 | 0,016 | anlamlı |
| Q-öğrenme - PPO | 0,0 | 0,008 | anlamlı |
| DQN - PPO | 0,0 | 0,008 | anlamlı |
