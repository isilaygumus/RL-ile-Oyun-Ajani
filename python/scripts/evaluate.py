"""Baseline ajanı N bölüm çalıştırır, özet yazdırır ve CSV kaydeder.

    python scripts/evaluate.py --agent rule --episodes 100
    python scripts/evaluate.py --agent random --backend unity --unity-exe ../FlappyBird_v0.2_win/flappybird.exe
"""

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

from flappy_rl import FlappyBirdEnv
from flappy_rl.agents import AGENTS
from flappy_rl.evaluation import run_episodes, summarize


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=AGENTS, default="rule")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=10_000)
    p.add_argument("--backend", choices=["mock", "unity"], default="mock")
    p.add_argument("--unity-exe", default=None)
    p.add_argument("--out", default="results")
    args = p.parse_args()

    kwargs = {"exe_path": args.unity_exe} if args.backend == "unity" else {}
    env = FlappyBirdEnv(args.backend, max_episode_steps=args.max_steps, **kwargs)
    agent = AGENTS[args.agent](seed=args.seed) if args.agent == "random" else AGENTS[args.agent]()

    t0 = time.perf_counter()
    try:
        rows = run_episodes(env, agent, args.episodes, seed=args.seed)
    finally:
        env.close()
    summary = summarize(rows) | {"seconds": round(time.perf_counter() - t0, 2)}

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    stem = f"{args.agent}_{args.backend}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S}"
    with open(out / f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (out / f"{stem}.json").write_text(json.dumps({"args": vars(args), "summary": summary}, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"Kaydedildi: {out / stem}.csv")


if __name__ == "__main__":
    main()
