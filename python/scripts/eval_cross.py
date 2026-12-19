"""Genelleme testi: eğitilmiş modelleri, eğitilmedikleri bölümlerde (yeniden eğitmeden) test eder.

Örnek: 1. bölümde eğitilen ajanlar 2. ve 3. bölümde ne kadar boru geçiyor?

    python scripts/eval_cross.py --unity-exe <exe> --bolum 1 2 3 --models results/*bolum1*_summary.json
    python scripts/eval_cross.py --backend mock --bolum 1 2 3 --models results/

--models: *_summary.json dosyaları ya da klasörler. Her koşunun SON modeli kullanılır
(Q-öğrenme: *_qtable.npz, DQN/PPO: *_model.zip). Gizlenen gözlemler (--hide-obs ile
eğitilmiş ablasyon modelleri) testte de gizlenir.
Test tohumları eğitimdekiyle aynıdır (2 000 000 + koşu tohumu), yani bir modelin kendi
bölümündeki sonucu eğitim sonundaki test sonucuyla aynı çıkmalıdır (kontrol).
Unity'de her bölüm için oyun bir kez açılır.

Çıktılar: {out}.csv (her model ve bölüm bir satır) ve {out}.md (yöntem x bölüm tablosu).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from flappy_rl import FlappyBirdEnv
from flappy_rl.evaluation import run_episodes, summarize
from flappy_rl.qlearning import QLearningAgent
from flappy_rl.wrappers import HideObs

TEST_SEED_OFFSET = 2_000_000
LABELS = {"qlearning": "Q-öğrenme", "dqn": "DQN", "ppo": "PPO"}


class Greedy:
    def __init__(self, model):
        self.model = model

    def act(self, obs):
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action)


def find_summaries(paths) -> list[Path]:
    out = []
    for p in map(Path, paths):
        out += sorted(p.rglob("*_summary.json")) if p.is_dir() else [p]
    return [p for p in out if p.name.endswith("_summary.json")]


def load_model(summary_path: Path):
    """(isim, ajan, eğitim bölümü, tohum, gizli gözlemler) döndürür."""
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    args = s.get("args", {})
    stem = str(summary_path)[: -len("_summary.json")]
    method = s.get("method") or Path(stem).name.split("_")[0]
    algo = s.get("algo") or method.split("-")[0]
    if algo == "qlearning":
        agent = QLearningAgent.load(stem + "_qtable")
    elif algo in ("dqn", "ppo"):
        from stable_baselines3 import DQN, PPO
        agent = Greedy((DQN if algo == "dqn" else PPO).load(stem + "_model", device="cpu"))
    else:
        raise ValueError(f"Bilinmeyen yöntem: {method} ({summary_path})")
    return method, agent, int(s.get("bolum", args.get("bolum", 1))), int(args.get("seed", 0)), args.get("hide_obs") or []


def evaluate(env, agent, n: int, seed: int) -> dict:
    rows = run_episodes(env, agent, n, seed=seed)
    for r in rows:  # Unity skor bilgisi vermiyor: +1 ödüller sayılır
        if r["score"] is None:
            r["score"] = round(r["reward"] + (1 if r["terminated"] else 0))
    s = summarize(rows)
    s["success_rate"] = float(np.mean([r["score"] >= 50 for r in rows]))
    return s


def label(method: str) -> str:
    base, _, tag = method.partition("-")
    return LABELS.get(base, base) + (f" ({tag})" if tag else "")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["mock", "unity"], default="unity")
    p.add_argument("--unity-exe", default=None)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--bolum", type=int, nargs="+", default=[1, 2, 3], choices=[1, 2, 3])
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=10_000)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    summaries = find_summaries(args.models)
    if not summaries:
        print("Model bulunamadı (*_summary.json).")
        return 1
    models = [load_model(sp) for sp in summaries]
    print(f"{len(models)} model: " + ", ".join(f"{m} (bölüm {b}, tohum {s})" for m, _, b, s, _ in models), flush=True)
    out = Path(args.out or f"results/genelleme_{args.backend}_{datetime.now():%Y%m%d_%H%M%S}")
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for bolum in args.bolum:
        kw = {"exe_path": args.unity_exe} if args.backend == "unity" else {}
        base_env = FlappyBirdEnv(args.backend, max_episode_steps=args.max_steps, bolum=bolum, **kw)
        try:
            for method, agent, train_bolum, seed, hide in models:
                env = HideObs(base_env, hide) if hide else base_env
                r = evaluate(env, agent, args.episodes, TEST_SEED_OFFSET + seed)
                rows.append({"method": method, "egitim_bolumu": train_bolum, "seed": seed, "test_bolumu": bolum,
                             "episodes": r["episodes"], "score_mean": r["score_mean"],
                             "score_std": r.get("score_std", 0.0), "success_rate": r["success_rate"]})
                print(f"[test bölüm {bolum}] {label(method):24s} (eğitim bölüm {train_bolum}, tohum {seed}): "
                      f"skor {r['score_mean']:6.2f}, başarı %{100 * r['success_rate']:.0f}", flush=True)
        finally:
            base_env.close()

    with open(f"{out}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    groups = defaultdict(list)
    for r in rows:
        groups[(r["method"], r["egitim_bolumu"], r["test_bolumu"])].append(r["score_mean"])
    keys = sorted({(m, b) for m, b, _ in groups}, key=lambda k: (k[1], k[0]))
    lines = [f"Genelleme testi ({args.episodes} test bölümü, son model; tohumlar arası ortalama ± std)", "",
             "| Yöntem | Eğitim bölümü | " + " | ".join(f"Test: {b}. bölüm" for b in args.bolum) + " |",
             "|---|---|" + "---|" * len(args.bolum)]
    for m, b in keys:
        cells = []
        for tb in args.bolum:
            v = np.array(groups.get((m, b, tb), []), dtype=float)
            if not len(v):
                cells.append("—")
            else:
                sd = v.std(ddof=1) if len(v) > 1 else 0.0
                cell = f"{v.mean():.2f} ± {sd:.2f}"
                cells.append(f"**{cell}**" if tb == b else cell)
        lines.append(f"| {label(m)} | {b} | " + " | ".join(cells) + " |")
    lines += ["", "Kalın: modelin eğitildiği bölüm (eğitim sonundaki test sonucuyla aynı olmalı)."]
    md = "\n".join(lines)
    Path(f"{out}.md").write_text(md, encoding="utf-8")
    print("\n" + md + f"\n\nKaydedildi: {out}.csv, {out}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
