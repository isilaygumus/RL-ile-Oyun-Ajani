"""results/ içindeki Unity eğitim sonuçlarını GitHub'a gidecek klasöre kopyalar (Mac ve Windows).

    python scripts/sonuclari_topla.py              # -> docs/sonuclar_v04/
    python scripts/sonuclari_topla.py --dry-run

Her koşu için summary.json, curve.csv ve SON model (Q-öğrenme: qtable.npz + qtable.json,
DQN/PPO: model.zip) kopyalanır. Sahte ortam (mock) sonuçları ve zaten kopyalanmış
dosyalar atlanır. Sonra: git add docs/sonuclar_v04 && git commit && git pull --rebase && git push
"""

import argparse
import shutil
from pathlib import Path

KEEP = ("_summary.json", "_curve.csv", "_model.zip", "_qtable.npz", "_qtable.json")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="results")
    p.add_argument("--dst", default="docs/sonuclar_v04", help="derleme sürümüne göre klasör")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    dst = Path(args.dst)
    if not args.dry_run:
        dst.mkdir(parents=True, exist_ok=True)
    copied = skipped = 0
    for f in sorted(Path(args.src).glob("*_unity_bolum*_seed*_*")):
        if not f.name.endswith(KEEP):
            continue
        if (dst / f.name).exists():
            skipped += 1
            continue
        print(("(deneme) " if args.dry_run else "") + f"kopyalandı: {f.name}")
        if not args.dry_run:
            shutil.copy2(f, dst / f.name)
        copied += 1
    print(f"{copied} dosya kopyalandı, {skipped} dosya zaten vardı -> {dst}")


if __name__ == "__main__":
    main()
