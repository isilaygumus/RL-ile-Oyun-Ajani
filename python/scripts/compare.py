"""Tüm yöntemlerin sonuç dosyalarını okuyup tek karşılaştırma tablosu ve grafikler üretir.

Okunanlar (bkz. flappy_rl/results.py):
  *_summary.json (+ *_curve.csv) : eğitilmiş yöntemler (Q-öğrenme, DQN, PPO, ...)
  baselines_*.csv                : scripts/run_baselines.py çıktısı (rastgele, kural tabanlı)

    python scripts/compare.py results/
    python scripts/compare.py results/ --backend unity --which final --out results/karsilastirma

Çıktılar ({out}_tablo.md, {out}_tablo.csv, {out}_egriler.png, {out}_test.png).
Değerler: koşular (tohumlar) arası ortalama ± standart sapma; her koşunun değeri
kendi test bölümlerindeki ortalama skordur.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from flappy_rl.results import Run, load_runs

BASELINES = ("random", "rule")
METHOD_ORDER = ("random", "rule", "qlearning", "dqn", "double_dqn", "dueling_dqn", "ppo")
LABELS = {"random": "Rastgele", "rule": "Kural tabanlı", "qlearning": "Q-öğrenme", "dqn": "DQN",
          "double_dqn": "Double DQN", "dueling_dqn": "Dueling DQN", "ppo": "PPO"}
BOLUM_ADLARI = {1: "sabit borular", 2: "hareketli borular", 3: "kar topu"}


def panel_title(backend: str, bolum: int, tek_ortam: bool) -> str:
    ad = BOLUM_ADLARI.get(bolum)
    baslik = f"{bolum}. bölüm" + (f" ({ad})" if ad else "")
    return baslik if tek_ortam else f"{backend}, {baslik}"


def base_method(method: str) -> str:
    return method.split("-", 1)[0]


def label(method: str) -> str:
    """'qlearning-kartopsuz' -> 'Q-öğrenme (kartopsuz)'."""
    base, _, tag = method.partition("-")
    return LABELS.get(base, base) + (f" ({tag})" if tag else "")


def order_key(method: str):
    b = base_method(method)
    return (METHOD_ORDER.index(b) if b in METHOD_ORDER else len(METHOD_ORDER), method)


# t dağılımı, iki yönlü %95 (serbestlik derecesi = koşu sayısı - 1)
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def ci95(values) -> float:
    """Ortalamanın %95 güven aralığının yarı genişliği (t dağılımı). Tek koşuda 0 (tanımsız)."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return 0.0
    return float(T95.get(len(v) - 1, 1.96) * v.std(ddof=1) / np.sqrt(len(v)))


def steps_to(run: Run, esik: float) -> float | None:
    """Örnek verimliliği: doğrulama skorunun İLK kez esik'e ulaştığı eğitim adımı (ulaşmadıysa None)."""
    for c in run.curve:
        if float(c["eval_score_mean"]) >= esik:
            return float(c["step"])
    return None


def mean_std(values) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def aggregate(runs: list[Run], esik: float = 50) -> list[dict]:
    groups: dict[tuple, list[Run]] = defaultdict(list)
    for r in runs:
        groups[(r.backend, r.bolum, r.method)].append(r)
    table = []
    for (backend, bolum, method), g in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], order_key(kv[0][2]))):
        g = sorted(g, key=lambda r: r.seed)
        score_m, score_s = mean_std([r.test["score_mean"] for r in g])
        succ_m, succ_s = mean_std([r.test["success_rate"] for r in g])
        reached = [x for x in (steps_to(r, esik) for r in g if r.curve) if x is not None]
        n_curve = sum(1 for r in g if r.curve)
        table.append({
            "backend": backend, "bolum": bolum, "method": method,
            "kosu": len(g), "tohumlar": " ".join(str(r.seed) for r in g),
            "test_bolum": sum(int(r.test.get("episodes", 0)) for r in g),
            "skor_ort": score_m, "skor_std": score_s,
            "skor_ga95": ci95([r.test["score_mean"] for r in g]),
            "skor_medyan": float(np.median([r.test.get("score_median", r.test["score_mean"]) for r in g])),
            "basari_ort": succ_m, "basari_std": succ_s,
            "esik": esik, "esige_ulasan": len(reached), "egrili_kosu": n_curve,
            "esige_adim_medyan": float(np.median(reached)) if reached else None,
        })
    return table


def write_table(table: list[dict], out: str, which: str) -> str:
    with open(f"{out}_tablo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)

    lines = [f"Test sonuçları ({'en iyi model' if which == 'best' else 'son model'}; "
             "koşular arası ortalama ± std, %95 güven aralığı)", ""]
    for (backend, bolum) in sorted({(t["backend"], t["bolum"]) for t in table}):
        lines += [f"**{backend}, {bolum}. bölüm**", "",
                  "| Yöntem | Koşu (tohum) | Test bölümü | Skor (boru) | %95 GA | Medyan | Başarı (≥50 boru) "
                  f"| Doğrulamada {table[0]['esik']:.0f} boruya adım (medyan, ulaşan) |",
                  "|---|---|---|---|---|---|---|---|"]
        for t in (t for t in table if (t["backend"], t["bolum"]) == (backend, bolum)):
            if t["egrili_kosu"]:
                adim = (f"{t['esige_adim_medyan'] / 1000:.0f}k" if t["esige_ulasan"] else "—") + \
                       f" ({t['esige_ulasan']}/{t['egrili_kosu']})"
            else:
                adim = "—"
            lines.append(
                f"| {label(t['method'])} | {t['kosu']} ({t['tohumlar']}) | {t['test_bolum']} "
                f"| {t['skor_ort']:.2f} ± {t['skor_std']:.2f} "
                f"| [{t['skor_ort'] - t['skor_ga95']:.1f}, {t['skor_ort'] + t['skor_ga95']:.1f}] "
                f"| {t['skor_medyan']:.0f} "
                f"| %{100 * t['basari_ort']:.0f} ± {100 * t['basari_std']:.0f} | {adim} |")
        lines.append("")
    md = "\n".join(lines)
    Path(f"{out}_tablo.md").write_text(md, encoding="utf-8")
    return md


def mean_curve(runs: list[Run]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tohumların eğrilerini ortak adım ızgarasına taşıyıp ortalama ve std döndürür."""
    curves = [(np.array([c["step"] for c in r.curve]), np.array([c["eval_score_mean"] for c in r.curve]))
              for r in runs if r.curve]
    end = min(x[-1] for x, _ in curves)  # en kısa koşunun sonuna kadar (hepsinin verisi olan aralık)
    grid = np.unique(np.concatenate([x[x <= end] for x, _ in curves]))
    ys = np.stack([np.interp(grid, x, y) for x, y in curves])
    return grid, ys.mean(axis=0), ys.std(axis=0, ddof=1) if len(ys) > 1 else np.zeros_like(grid, dtype=float)


def plot(runs: list[Run], table: list[dict], out: str) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = sorted({(r.backend, r.bolum) for r in runs})
    tek_ortam = len({r.backend for r in runs}) == 1
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    colors = dict(zip(METHOD_ORDER, palette))
    for i, m in enumerate(sorted({r.method for r in runs} - set(colors))):   # etiketli deneyler
        colors[m] = palette[(len(METHOD_ORDER) + i) % len(palette)]
    saved = []

    # 1) öğrenme eğrileri
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.2), squeeze=False)
    for ax, (backend, bolum) in zip(axes[0], panels):
        here = [r for r in runs if (r.backend, r.bolum) == (backend, bolum)]
        for method in sorted({r.method for r in here}, key=order_key):
            mr = [r for r in here if r.method == method]
            color = colors.get(method)
            if method in BASELINES or not any(r.curve for r in mr):
                m, _ = mean_std([r.test["score_mean"] for r in mr])
                ax.axhline(m, ls="--", lw=1.2, color=color, label=f"{label(method)} (taban)")
                continue
            x, y, s = mean_curve(mr)
            n = sum(1 for r in mr if r.curve)
            ax.plot(x / 1000, y, color=color, label=f"{label(method)} ({n} tohum)")
            ax.fill_between(x / 1000, np.clip(y - s, 0, None), y + s, color=color, alpha=0.15)
        ax.set_title(panel_title(backend, bolum, tek_ortam))
        ax.set_xlabel("Eğitim adımı (bin)")
        ax.set_ylabel("Doğrulamada geçilen boru")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}_egriler.png", dpi=150)
    plt.close(fig)
    saved.append(f"{out}_egriler.png")

    # 2) test skorları (çubuk = tohumlar arası ortalama, nokta = tek tohum)
    fig, axes = plt.subplots(1, len(panels), figsize=(6.5 * len(panels), 4.2), squeeze=False)
    for ax, (backend, bolum) in zip(axes[0], panels):
        rows = [t for t in table if (t["backend"], t["bolum"]) == (backend, bolum)]
        xs = np.arange(len(rows))
        ax.bar(xs, [t["skor_ort"] for t in rows], yerr=[t["skor_std"] for t in rows], capsize=4,
               color=[colors.get(t["method"], "gray") for t in rows], alpha=0.8)
        for i, t in enumerate(rows):
            pts = [r.test["score_mean"] for r in runs
                   if (r.backend, r.bolum, r.method) == (backend, bolum, t["method"])]
            ax.scatter(np.full(len(pts), i), pts, color="black", s=12, zorder=3)
        ax.set_xticks(xs, [label(t["method"]) for t in rows], rotation=25, ha="right")
        ax.set_title(panel_title(backend, bolum, tek_ortam))
        ax.set_ylabel("Test skoru (boru)")
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{out}_test.png", dpi=150)
    plt.close(fig)
    saved.append(f"{out}_test.png")
    return saved


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", help="sonuç klasörleri veya dosyaları")
    p.add_argument("--which", choices=["best", "final"], default="best", help="en iyi mi son model mi")
    p.add_argument("--backend", choices=["mock", "unity"], default=None, help="yalnızca bu ortam")
    p.add_argument("--out", default="results/karsilastirma")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--bolum", type=int, nargs="+", default=None, help="yalnızca bu bölümler")
    p.add_argument("--exclude", nargs="+", default=[],
                   help="yöntem adında bu ifadelerden biri geçen koşuları çıkar (ör. kartopsuz)")
    p.add_argument("--esik", type=float, default=50, help="örnek verimliliği eşiği (doğrulama skoru)")
    args = p.parse_args()

    runs = load_runs(args.paths, args.which)
    if args.backend:
        runs = [r for r in runs if r.backend == args.backend]
    if args.bolum:
        runs = [r for r in runs if r.bolum in args.bolum]
    if args.exclude:
        runs = [r for r in runs if not any(x in r.method for x in args.exclude)]
    if not runs:
        print("Sonuç dosyası bulunamadı (*_summary.json veya baselines_*.csv).")
        return 1
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    table = aggregate(runs, args.esik)
    print(write_table(table, args.out, args.which))
    saved = [f"{args.out}_tablo.md", f"{args.out}_tablo.csv"]
    if not args.no_plot:
        saved += plot(runs, table, args.out)
    print("Kaydedildi:", *saved, sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
