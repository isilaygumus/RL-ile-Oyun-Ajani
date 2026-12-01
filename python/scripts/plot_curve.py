"""train_qlearning.py'nin kaydettiği öğrenme eğrisi CSV'sinden grafik çizer.

    python scripts/plot_curve.py results/qlearning_unity_seed0_..._curve.csv
    python scripts/plot_curve.py results/..._curve.csv --out docs/egri.png --title "..."
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--out", default=None, help="varsayılan: CSV ile aynı ad, .png")
    p.add_argument("--title", default="Q-öğrenme öğrenme eğrisi")
    args = p.parse_args()

    d = pd.read_csv(args.csv)
    x = d["step"] / 1000
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, d["eval_score_mean"], marker="o", color="#2f7bd8", label="Ortalama boru")
    ax.fill_between(x, (d["eval_score_mean"] - d["eval_score_std"]).clip(lower=0),
                    d["eval_score_mean"] + d["eval_score_std"], color="#2f7bd8", alpha=0.15)
    ax.set_xlabel("Eğitim adımı (bin)")
    ax.set_ylabel("Değerlendirmede geçilen boru")
    ax.set_title(args.title)
    ax2 = ax.twinx()
    ax2.plot(x, 100 * d["eval_success_rate"], "s--", color="#d8762f", label="Başarı (%)")
    ax2.set_ylabel("Başarı oranı (>=50 boru, %)")
    ax2.set_ylim(0, 100)
    fig.legend(loc="upper left", bbox_to_anchor=(0.1, 0.88))
    fig.tight_layout()
    out = Path(args.out) if args.out else Path(args.csv).with_suffix(".png")
    fig.savefig(out, dpi=150)
    print("Kaydedildi:", out)


if __name__ == "__main__":
    main()
