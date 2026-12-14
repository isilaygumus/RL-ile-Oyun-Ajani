"""Gözlem ve eylem tanımları: tüm proje bu tek dosyaya bakar.

Sıra, Assets/FlappyBird/Scripts/FlappyBirdAgent.cs (CollectObservations) ile
aynıdır: her boru için önce dx, sonra üst kenar, sonra alt kenar. Unity
tarafı değişirse yalnızca OBS_NAMES sırasını güncellemek yeterli.

dy değerleri "boşluk kenarı y - kuş y" olarak tanımlıdır:
pozitif dy, kenarın kuşun üstünde olduğu anlamına gelir.

Unity gözlemleri 5'e (hız 10'a) bölünüp [-1, 1] aralığına kırpılır; önde
boru yokken dx = 1 ve boşluk y = 0 merkezli kabul edilir. Sahte ortam ise ham dünya birimleri kullanır.

Sözleşme sürümleri (yeni gözlemler hep SONA eklenir; eski indeksler değişmez):
  v1 (v0.2 derlemesi)  : 8 gözlem
  v2a (v0.3a, hareketli borular): + boru1_vy, boru2_vy             -> 10
  v2 (v0.3, kar topu)  : + kartopu_dx, kartopu_dy, kartopu_var     -> 13
Derlemenin gönderdiği boyut UnityBackend'de okunur; OBS_NAMES'in ilk N adı kullanılır.
v2 eklerinin indeksleri ve ölçekleri sözleşme v2 toplantısında kesinleşecek.
"""

OBS_NAMES_V1 = (
    "kus_y",          # kuşun dikey konumu
    "kus_hiz",        # kuşun dikey hızı (+ yukarı)
    "boru1_dx",       # en yakın (henüz geçilmemiş) borunun yatay uzaklığı
    "boru1_ust_dy",   # boru1 boşluk üst kenarı - kuş y
    "boru1_alt_dy",   # boru1 boşluk alt kenarı - kuş y
    "boru2_dx",       # bir sonraki borunun yatay uzaklığı
    "boru2_ust_dy",
    "boru2_alt_dy",
)
OBS_NAMES_V2 = OBS_NAMES_V1 + (
    "boru1_vy",       # boru1'in dikey hızı (+ yukarı); 1. bölümde 0
    "boru2_vy",
    "kartopu_dx",     # en yakın (önde) kar topunun yatay uzaklığı; yoksa KARTOPU_YOK
    "kartopu_dy",     # kar topu y - kuş y
    "kartopu_var",    # önde kar topu varsa 1, yoksa 0
)
OBS_NAMES = OBS_NAMES_V2
OBS_INDEX = {name: i for i, name in enumerate(OBS_NAMES)}
OBS_DIM = len(OBS_NAMES)            # en güncel sözleşmenin boyutu (sahte ortam bunu üretir)
SUPPORTED_OBS_DIMS = (8, 10, 13)    # v1, v2a, v2

# Önde kar topu yokken gönderilecek değerler (Unity'deki "boru yok" kuralına benzer).
KARTOPU_YOK = {"kartopu_dx": 1.0, "kartopu_dy": 0.0, "kartopu_var": 0.0}

NOOP = 0
FLAP = 1
N_ACTIONS = 2
