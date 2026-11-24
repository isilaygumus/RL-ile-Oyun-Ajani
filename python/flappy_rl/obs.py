"""Gözlem ve eylem tanımları: tüm proje bu tek dosyaya bakar.

Sıra, Assets/FlappyBird/Scripts/FlappyBirdAgent.cs (CollectObservations) ile
aynıdır: her boru için önce dx, sonra üst kenar, sonra alt kenar. Unity
tarafı değişirse yalnızca OBS_NAMES sırasını güncellemek yeterli.

dy değerleri "boşluk kenarı y - kuş y" olarak tanımlıdır:
pozitif dy, kenarın kuşun üstünde olduğu anlamına gelir.

Unity gözlemleri 5'e (hız 10'a) bölünüp [-1, 1] aralığına kırpılır; önde
boru yokken dx = 1 ve boşluk y = 0 merkezli kabul edilir. Sahte ortam ise ham dünya birimleri kullanır.
"""

OBS_NAMES = (
    "kus_y",          # kuşun dikey konumu
    "kus_hiz",        # kuşun dikey hızı (+ yukarı)
    "boru1_dx",       # en yakın (henüz geçilmemiş) borunun yatay uzaklığı
    "boru1_ust_dy",   # boru1 boşluk üst kenarı - kuş y
    "boru1_alt_dy",   # boru1 boşluk alt kenarı - kuş y
    "boru2_dx",       # bir sonraki borunun yatay uzaklığı
    "boru2_ust_dy",
    "boru2_alt_dy",
)
OBS_INDEX = {name: i for i, name in enumerate(OBS_NAMES)}
OBS_DIM = len(OBS_NAMES)

NOOP = 0
FLAP = 1
N_ACTIONS = 2
