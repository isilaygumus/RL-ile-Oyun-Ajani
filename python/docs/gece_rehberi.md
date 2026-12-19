# Gece eğitimleri: üç bilgisayarda çalıştırma rehberi

Eğitimler herkesin bilgisayarında aynı betikle (`scripts/run_queue.py`) ve aynı ayarlarla
çalışır. Betik işleri sırayla yapar, biri hata verirse devam eder ve çalıştığı sürece
bilgisayarın uykuya geçmesini engeller (Mac ve Windows). İnternet gerekmez.

## 1. Kurulum (bir kez)

Gerekenler: Python 3.9 (conda önerilir), bu depo, oyunun derlemesi (Drive: `FlappyBird_v0.4_win.zip` / `_mac.app.zip`).

```
conda create -n flappy python=3.9 -y
conda activate flappy
cd RL-ile-Oyun-Ajani/python
pip install -e ".[test,analiz]" -r requirements-unity.txt
pip install stable-baselines3==2.7.1
pytest -q
```

`pytest` geçerse kurulum tamam. Derlemeyi bir klasöre açın:
- Windows: `...\FlappyBird_v0.4_win\flappybird.exe`
- Mac: `.../FlappyBird_v0.4_mac.app` (açtıktan sonra bir kez: `xattr -cr <app>` ve `chmod -R 755 <app>`)

Oyunun açıldığını kontrol etmek için (3-5 dk):

```
python scripts/smoke_test.py --backend unity --unity-exe <oyun> --bolum 1 2 3
```

Sonda `SONUÇ: OK` görülmeli.

## 2. Gece kuyruğunu başlatma

`python` klasöründe, oyun yolunu kendi bilgisayarınıza göre yazın:

```
python scripts/run_queue.py --exe <oyun> --bolum 2 --seeds 0 1 2
```

- Ne çalışacağını görmek için sona `--dry-run` ekleyin (hiçbir şey başlatmaz).
- Belli bir saatte başlatmak için `--start-at 21:00` ekleyin.
- Her tohum için sırayla Q-öğrenme (~80 dk), PPO (~65 dk), DQN (~25 dk). 3 tohum ≈ 8,5 saat (MacBook ölçümü; bilgisayara göre değişir).
- Bilgisayar açık, şarjda ve kapak açık kalmalı; pencere kapatılmamalı. Ekranın kararması sorun değil.
- Unity her işin sonunda "Native Crash Reporting / segv" yazar: zararsızdır, sonuçlar önceden kaydedilir.
- Bittiğinde: `KUYRUK BİTTİ: ... tamam, ... hata`. Hata varsa günlüğü `results/logs/` içindedir.

Ayarlar projede seçilenlerdir ve değiştirilmemelidir (Q-öğrenme 1M adım; DQN ve PPO 200k adım,
lr 1e-4). Tohumlar ve test bölümleri herkes için aynıdır, bu yüzden hangi bilgisayarda
çalıştığı fark etmez.

## 3. Sonuçları gönderme

Sabah `python` klasöründe (`results/` git dışında tutulduğu için sonuçlar önce kopyalanır):

```
python scripts/sonuclari_topla.py
git add docs/sonuclar_v04
git commit -m "Bolum N sonuclari (isim)"
git pull --rebase
git push
```

v0.4 sonuçları `docs/sonuclar_v04/` klasörüne gider. v0.2 sonuçları `docs/sonuclar/` klasöründe ayrı kalır;
ikisi karıştırılmamalı (v0.2'deki DQN/PPO modelleri 8, v0.4'tekiler 13 gözlemle eğitildi).

## 4. Önerilen iş bölümü

| Gece | Mina (Mac) | Işılay (Windows) | Zeynep |
|---|---|---|---|
| 19 Ara | 1. bölüm, tohum 0-2 | - | - |
| 20 Ara | 3. bölüm, tohum 0-2 | 2. bölüm, tohum 0-2 | 3. bölüm ablasyon (`--ablasyon kartopu`), tohum 0-2 |
| 21 Ara | 1. bölüm, tohum 3-4 | 2. bölüm, tohum 3-4 | 3. bölüm, tohum 3-4 |
| 22 Ara | 3. bölüm ablasyon, tohum 3-4 | (yedek / curriculum) | (yedek) |

Böylece 22 Aralık'ta her bölüm 5 tohumla ve ablasyon hazır olur; kalan günler rapor için.

## 5. Analiz (eğitim gerektirmez, birkaç dakika)

```
python scripts/compare.py docs/sonuclar_v04 --backend unity --which final --out docs/grafikler/v04
python scripts/eval_cross.py --unity-exe <oyun> --bolum 1 2 3 --models docs/sonuclar_v04 --out docs/grafikler/genelleme
```

`compare.py`: her bölüm için yöntem tablosu (ortalama ± std, %95 güven aralığı, doğrulamada
50 boruya kaç adımda ulaşıldığı) ve grafikler. `eval_cross.py`: her modelin diğer bölümlerdeki
skoru (genelleme). Raporda her zaman SON model kullanılır.
