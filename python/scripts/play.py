"""Eğitilmiş Q-öğrenme ajanını oyunda canlı oynatır (gösterim / demo videosu).

Oyun grafikli ve gerçek zamanlı (x1 hız) açılır; ajan epsilon = 0 ile oynar.
--model verilmezse results/ içindeki en yeni Unity eğitiminin modeli alınır.

    python scripts/play.py --unity-exe <derleme>                  # en yeni eğitimin son modeli
    python scripts/play.py --unity-exe <derleme> --which best     # en yeni eğitimin en iyi modeli
    python scripts/play.py --unity-exe <derleme> --model results/qlearning_unity_seed1_..._qtable
    python scripts/play.py --unity-exe <derleme> --time-scale 3   # 3 kat hızlı izle

Başka bir eğitim çalışırken açmak için --worker-id 1 verin (farklı port).
"""

import argparse
import glob
from pathlib import Path

from flappy_rl import FlappyBirdEnv
from flappy_rl.qlearning import QLearningAgent


def latest_model(which: str) -> str:
    suffix = "_best.npz" if which == "best" else "_qtable.npz"
    files = sorted(glob.glob(f"results/qlearning_unity_*{suffix}"))
    if not files:
        raise SystemExit(f"results/ içinde *{suffix} bulunamadı. Önce train_qlearning.py ile Unity'de eğitin.")
    return files[-1][: -len(".npz")]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["unity", "mock"], default="unity")
    p.add_argument("--unity-exe", default=None)
    p.add_argument("--bolum", type=int, default=1, choices=[1, 2, 3], help="oyun bölümü: 1 sabit borular, 2 hareketli borular, 3 kar topu")
    p.add_argument("--model", default=None, help="uzantısız model yolu (..._qtable veya ..._best)")
    p.add_argument("--which", choices=["final", "best"], default="final", help="--model yoksa hangisi")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=12345, help="gösterim tohumu (eğitim/test tohumlarından ayrı)")
    p.add_argument("--time-scale", type=float, default=1.0, help="1 = gerçek zamanlı")
    p.add_argument("--worker-id", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=10_000)
    args = p.parse_args()

    model = args.model or latest_model(args.which)
    model = model[: -len(".npz")] if model.endswith(".npz") else model
    agent = QLearningAgent.load(model)   # yüklenen ajan greedy (epsilon = 0)
    print(f"Model: {Path(model).name}")

    kwargs = {}
    if args.backend == "unity":
        kwargs = {"exe_path": args.unity_exe, "no_graphics": False,
                  "time_scale": args.time_scale, "worker_id": args.worker_id}
    env = FlappyBirdEnv(args.backend, max_episode_steps=args.max_steps, bolum=args.bolum, **kwargs)
    try:
        for ep in range(args.episodes):
            obs, _ = env.reset(seed=args.seed + ep)
            score, steps, done = 0, 0, False
            while not done:
                obs, r, term, trunc, _ = env.step(agent.act(obs))
                score += int(r > 0.5)
                steps += 1
                done = term or trunc
            why = "adım sınırı" if trunc else "çarptı"
            print(f"Bölüm {ep + 1}: {score} boru, {steps} adım ({why})", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
