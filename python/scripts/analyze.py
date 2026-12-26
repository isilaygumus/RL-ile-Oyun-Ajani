"""İstatistiksel karşılaştırma (SRS FR-14, SDD M10).

Her eğitim koşusu (tohum) tek bir örnektir: SON modelin test bölümlerindeki ortalama boru sayısı.
  1. Kruskal-Wallis H testi: üç yöntem arasında genel fark var mı? (alfa = 0,05)
  2. Genel fark anlamlıysa Mann-Whitney U ile ikili karşılaştırma (Bonferroni: 0,05 / 3)
  3. 3. bölüm ablasyonu: kar topu gözlemi var / yok, her yöntem için Mann-Whitney U (0,05 / 3)

python/ klasöründen çalıştırın (yeni eğitim ve Unity gerekmez):

    pip install scipy==1.10.1
    python scripts/analyze.py docs/sonuclar_v04 --out docs/grafikler/v04/istatistik
    python scripts/analyze.py docs/sonuclar_v04_tekrar_win --out docs/grafikler/v04/istatistik_tekrar_win

Çıktılar: {out}.md (tablolar) ve {out}.png (kutu grafiği).
"""

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kruskal, mannwhitneyu

ALFA = 0.05
YONTEMLER = {"qlearning": "Q-öğrenme", "dqn": "DQN", "ppo": "PPO"}
ABLASYON = "-kartopsuz"


def oku(klasor: Path) -> dict:
    """{(bölüm, yöntem): [koşu başına ortalama boru]} döndürür."""
    skorlar = defaultdict(dict)
    for yol in sorted(klasor.glob("*_unity_bolum*_summary.json")):
        yontem, _, kalan = yol.name.partition("_unity_bolum")
        bolum = int(kalan.split("_")[0])
        ozet = json.loads(yol.read_text(encoding="utf-8"))
        tohum = int(ozet["args"]["seed"])
        if tohum in skorlar[bolum, yontem]:
            raise SystemExit(f"Aynı koşu iki kez var: {yontem}, bölüm {bolum}, tohum {tohum}")
        skorlar[bolum, yontem][tohum] = float(ozet["test_final"]["score_mean"])
    return {k: list(v.values()) for k, v in skorlar.items()}


def s(x: float, n: int = 1) -> str:
    return f"{x:.{n}f}".replace(".", ",")


def p_yaz(p: float) -> str:
    return "<0,001" if p < 0.001 else s(p, 3)


def ozet_satiri(ad: str, x) -> str:
    q1, ortanca, q3 = np.percentile(x, [25, 50, 75])
    return f"| {ad} | {len(x)} | {s(ortanca)} | {s(q1)} - {s(q3)} | {s(min(x))} - {s(max(x))} |"


def ikili(ad: str, a, b, esik: float) -> str:
    u, p = mannwhitneyu(a, b, alternative="two-sided")
    return f"| {ad} | {s(u)} | {p_yaz(p)} | {'anlamlı' if p < esik else 'anlamlı değil'} |"


OZET_BASLIK = ["| Yöntem | Koşu | Ortanca | Çeyrekler arası | En az - en çok |", "|---|---|---|---|---|"]
IKILI_BASLIK = ["| Karşılaştırma | U | p | Sonuç |", "|---|---|---|---|"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("klasor", type=Path)
    ap.add_argument("--out", type=Path, default=Path("results/istatistik"))
    args = ap.parse_args()

    skor = oku(args.klasor)
    if not skor:
        raise SystemExit(f"{args.klasor} içinde Unity sonucu bulunamadı.")
    esik = ALFA / 3
    md = ["# İstatistiksel karşılaştırma", "",
          "Örnek: koşu (tohum) başına son modelin test ortalaması, boru sayısı. "
          f"Kruskal-Wallis eşiği {s(ALFA, 2)}; ikili testlerde Bonferroni düzeltmeli eşik {s(esik, 4)}."]

    bolumler = [b for b in sorted({b for b, _ in skor}) if all((b, y) in skor for y in YONTEMLER)]
    for b in bolumler:
        g = {ad: skor[b, y] for y, ad in YONTEMLER.items()}
        h, p = kruskal(*g.values())
        md += ["", f"## {b}. bölüm", "", *OZET_BASLIK, *(ozet_satiri(ad, x) for ad, x in g.items()), "",
               f"Kruskal-Wallis: H = {s(h, 2)}, p = {p_yaz(p)} "
               f"({'anlamlı' if p < ALFA else 'anlamlı değil'})."]
        if p < ALFA:
            md += ["", *IKILI_BASLIK, *(ikili(f"{x} - {y}", g[x], g[y], esik) for x, y in combinations(g, 2))]
        else:
            md += ["", "Genel fark anlamlı olmadığı için ikili test yapılmadı."]

    for b in sorted({b for b, y in skor if y.endswith(ABLASYON)}):
        var = {y: ad for y, ad in YONTEMLER.items() if (b, y) in skor and (b, y + ABLASYON) in skor}
        md += ["", f"## Ablasyon: {b}. bölüm, kar topu gözlemi var / yok", "", *OZET_BASLIK]
        for y, ad in var.items():
            md += [ozet_satiri(f"{ad} (var)", skor[b, y]), ozet_satiri(f"{ad} (yok)", skor[b, y + ABLASYON])]
        md += ["", *IKILI_BASLIK,
               *(ikili(f"{ad}: var - yok", skor[b, y], skor[b, y + ABLASYON], esik) for y, ad in var.items())]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    metin = "\n".join(md) + "\n"
    Path(f"{args.out}.md").write_text(metin, encoding="utf-8")

    if bolumler:
        fig, eksenler = plt.subplots(1, len(bolumler), figsize=(4 * len(bolumler), 4), squeeze=False)
        for ax, b in zip(eksenler[0], bolumler):
            veri = [skor[b, y] for y in YONTEMLER]
            ax.boxplot(veri, showfliers=False, medianprops={"color": "black"})
            for i, x in enumerate(veri, 1):
                ax.scatter(np.linspace(i - 0.12, i + 0.12, len(x)), x, s=22, color="#2a6fbb", zorder=3)
            ax.set_xticks(range(1, len(veri) + 1))
            ax.set_xticklabels(YONTEMLER.values())
            ax.set_title(f"{b}. bölüm")
            ax.set_ylim(bottom=0)
            ax.set_xlabel("Yöntem")
        eksenler[0][0].set_ylabel("Test skoru (boru sayısı)")
        fig.tight_layout()
        fig.savefig(f"{args.out}.png", dpi=200)

    print(metin)
    print(f"Kaydedildi: {args.out}.md" + (f", {args.out}.png" if bolumler else ""))


if __name__ == "__main__":
    main()
