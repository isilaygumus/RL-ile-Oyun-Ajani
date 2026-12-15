# Ayar taramaları (sahte ortam)

Tüm değerler SON MODELİN doğrulama skorudur (20 bölüm, ortalama boru sayısı).
Test tohumlarına bakılmadı. Sahte ortamdaki sıralama gerçek oyuna birebir
taşınmayabilir; seçilen ayarlar gerçek oyunda ayrıca kontrol edilmelidir.

## Q-öğrenme (1M adım), tohum 0 / tohum 1 -> ortalama

| alpha \ kutu | 8 | 12 | 16 |
|---|---|---|---|
| 0.05 | 23.15 / 45.70 -> 34.4 | 4.55 / 6.30 -> 5.4 | 2.75 / 1.15 -> 2.0 |
| 0.1  | 7.50 / 117.10 -> 62.3 | 7.80 / 5.40 -> 6.6 | 3.65 / 2.05 -> 2.9 |
| 0.2  | 0.25 / 1.50 -> 0.9 | 11.80 / 27.25 -> 19.5 | 13.20 / 2.05 -> 7.6 |

Gözlem: 8 kutu genelde daha iyi. Tohumlar arası fark çok büyük.
Ana sonuçlarda alpha 0.1 / 12 kutu korunur (gerçek oyunda tohum 1: 87.96, tohum 2: 97.00).

## DQN (200k adım), tohum 0 / tohum 1 -> ortalama

| Ayar | Tohum 0 | Tohum 1 | Ortalama |
|---|---|---|---|
| A: lr 5e-4, hedef 1000 (varsayılan) | 4.10 | 68.50 | 36.3 |
| B: lr 1e-4, hedef 1000 | 84.55 | 73.35 | 79.0 |
| C: lr 1e-4, hedef 5000 | 4.30 | 1.60 | 2.9 |
| D: lr 5e-4, hedef 5000 | 3.05 | 40.60 | 21.8 |

Seçilen: B (lr 1e-4).

## PPO (200k adım), tohum 0 / tohum 1 -> ortalama

| Ayar | Tohum 0 | Tohum 1 | Ortalama |
|---|---|---|---|
| A: lr 3e-4, entropi 0 (varsayılan) | 62.45 | 77.20 | 69.8 |
| B: lr 1e-4, entropi 0 | 124.00 | 124.00 | 124.0 |
| C: lr 3e-4, entropi 0.01 | 124.00 | 92.85 | 108.4 |
| D: lr 1e-4, entropi 0.01 | 124.00 | 124.00 | 124.0 |

Seçilen: B (lr 1e-4). B ile D berabere; daha basit olan B seçildi.
