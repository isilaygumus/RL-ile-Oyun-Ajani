# İstatistiksel karşılaştırma

Örnek: koşu (tohum) başına son modelin test ortalaması, boru sayısı. Kruskal-Wallis eşiği 0,05; ikili testlerde Bonferroni düzeltmeli eşik 0,0167.

## 1. bölüm

| Yöntem | Koşu | Ortanca | Çeyrekler arası | En az - en çok |
|---|---|---|---|---|
| Q-öğrenme | 5 | 94,0 | 88,0 - 97,0 | 8,5 - 97,0 |
| DQN | 5 | 29,3 | 16,7 - 72,7 | 2,2 - 90,0 |
| PPO | 5 | 97,0 | 83,3 - 97,0 | 76,6 - 97,0 |

Kruskal-Wallis: H = 5,23, p = 0,073 (anlamlı değil).

Genel fark anlamlı olmadığı için ikili test yapılmadı.

## 2. bölüm

| Yöntem | Koşu | Ortanca | Çeyrekler arası | En az - en çok |
|---|---|---|---|---|
| Q-öğrenme | 5 | 3,6 | 2,8 - 4,0 | 1,7 - 6,6 |
| DQN | 5 | 5,4 | 4,5 - 17,6 | 2,8 - 47,0 |
| PPO | 5 | 91,2 | 87,9 - 92,9 | 61,4 - 97,0 |

Kruskal-Wallis: H = 10,22, p = 0,006 (anlamlı).

| Karşılaştırma | U | p | Sonuç |
|---|---|---|---|
| Q-öğrenme - DQN | 6,0 | 0,222 | anlamlı değil |
| Q-öğrenme - PPO | 0,0 | 0,008 | anlamlı |
| DQN - PPO | 0,0 | 0,008 | anlamlı |

## 3. bölüm

| Yöntem | Koşu | Ortanca | Çeyrekler arası | En az - en çok |
|---|---|---|---|---|
| Q-öğrenme | 5 | 2,7 | 2,7 - 3,9 | 0,7 - 5,1 |
| DQN | 5 | 1,5 | 1,5 - 3,2 | 1,2 - 3,6 |
| PPO | 5 | 4,8 | 4,7 - 5,2 | 3,5 - 7,4 |

Kruskal-Wallis: H = 6,51, p = 0,039 (anlamlı).

| Karşılaştırma | U | p | Sonuç |
|---|---|---|---|
| Q-öğrenme - DQN | 16,0 | 0,530 | anlamlı değil |
| Q-öğrenme - PPO | 4,0 | 0,095 | anlamlı değil |
| DQN - PPO | 1,0 | 0,021 | anlamlı değil |

## Ablasyon: 3. bölüm, kar topu gözlemi var / yok

| Yöntem | Koşu | Ortanca | Çeyrekler arası | En az - en çok |
|---|---|---|---|---|
| Q-öğrenme (var) | 5 | 2,7 | 2,7 - 3,9 | 0,7 - 5,1 |
| Q-öğrenme (yok) | 5 | 4,5 | 2,3 - 8,0 | 0,6 - 14,8 |
| DQN (var) | 5 | 1,5 | 1,5 - 3,2 | 1,2 - 3,6 |
| DQN (yok) | 5 | 0,9 | 0,9 - 1,3 | 0,0 - 1,4 |
| PPO (var) | 5 | 4,8 | 4,7 - 5,2 | 3,5 - 7,4 |
| PPO (yok) | 5 | 2,4 | 1,5 - 2,8 | 1,1 - 3,0 |

| Karşılaştırma | U | p | Sonuç |
|---|---|---|---|
| Q-öğrenme: var - yok | 10,0 | 0,690 | anlamlı değil |
| DQN: var - yok | 23,0 | 0,036 | anlamlı değil |
| PPO: var - yok | 25,0 | 0,008 | anlamlı |
