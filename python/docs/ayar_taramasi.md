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

## Q-öğrenme durum tanımı, 2. ve 3. bölüm (sahte ortam)

Sahte ortamın boşluğu Unity'deki gibi 3.5 yapıldı (varsayılan 2.6 ile 1. bölümde bile Q-öğrenme zor öğreniyor).
Değerler: 30 doğrulama bölümünün ortalaması, 3 tohum (0, 1, 2), temel gözlemler 8 kutu, bölüm sınırı 5000 adım.

| Bölüm | Durum | Adım | Doğrulama (tohum 0 / 1 / 2) | Ortalama |
|---|---|---|---|---|
| 1 | temel | 1M | 54.3 / 0.2 / 54.6 | 36.4 |
| 2 | temel | 1M | 5.1 / 1.8 / 9.4 | 5.4 |
| 2 | temel + boru1_vy (3 kutu) | 1M | 11.2 / 7.6 / 7.6 | 8.8 |
| 3 | temel | 3M | 5.3 / 1.3 / 3.0 | 3.2 |
| 3 | temel + kar topu (dx 2, dy 3) | 3M | 6.0 / 1.4 / 4.1 | 3.8 |
| 3 | temel + kar topu (dx 3, dy 3) | 3M | 5.6 / 4.0 / 4.6 | 4.7 |
| 3 | temel + kar topu (dx 4, dy 5) | 3M | 5.0 / 4.5 / 2.3 | 4.0 |

Notlar:
- 2. bölümde boru hızı Q-öğrenmeye yardım ediyor (5.4 -> 8.8).
- 3. bölümde kar topu bilgisi 1M adımda zarar verdi (durum sayısı arttığı için yeterince öğrenemedi), 3M adımda ise küçük bir fayda sağladı.
  Seçilen: dx 3, dy 3 kutu (doğrulamada en iyi, durum sayısı az). Farklar küçük ve gürültülü; kesin karar Unity'deki doğrulama skoruyla verilecek.
- 3. bölüm sahte ortamda çok zor: kural tabanlı ajan bile ~7 boru geçebiliyor (bkz. gozlem_sozlesmesi_v2.md, 9.1).
- `train_qlearning.py --bolum N` durum tanımını bölüme göre kendisi seçer (1: temel, 2: hiz, 3: kartopu); `--features` ile değiştirilebilir.
