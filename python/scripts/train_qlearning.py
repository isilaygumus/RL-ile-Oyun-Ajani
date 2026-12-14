"""Tablo tabanlı Q-öğrenme ajanını eğitir.

Eğitim belirli sayıda ortam adımı (bütçe) sürer. Her --eval-every adımda
ajan, epsilon = 0 ile eğitimden ayrı tohumlarda değerlendirilir. Öğrenme
eğrisi CSV'ye, Q-tablosu .npz'ye, ayarlar .json'a yazılır.

    python scripts/train_qlearning.py --backend mock --steps 300000
    python scripts/train_qlearning.py --backend unity --unity-exe <exe> --steps 1000000 --seed 0
"""

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from flappy_rl import FlappyBirdEnv
from flappy_rl.evaluation import run_episodes, summarize
from flappy_rl.qlearning import BINS_MOCK, BINS_UNITY, QLearningAgent

EVAL_SEED_OFFSET = 1_000_000  # değerlendirme tohumları eğitim tohumlarından ayrı


def evaluate(env, agent, n_episodes: int, seed: int) -> dict:
    agent.greedy = True
    rows = run_episodes(env, agent, n_episodes, seed=EVAL_SEED_OFFSET + seed)
    agent.greedy = False
    for r in rows:  # Unity skor bilgisi vermiyor: +1 ödüller sayılır
        if r["score"] is None:
            r["score"] = round(r["reward"] + (1 if r["terminated"] else 0))
    s = summarize(rows)
    s["success_rate"] = float(np.mean([r["score"] >= 50 for r in rows]))
    return s


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["mock", "unity"], default="mock")
    p.add_argument("--unity-exe", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1_000_000, help="eğitim bütçesi (ortam adımı)")
    p.add_argument("--max-steps", type=int, default=10_000, help="bölüm başına adım sınırı")
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--n-bins", type=int, default=12)
    p.add_argument("--eps-start", type=float, default=0.1)
    p.add_argument("--eps-end", type=float, default=0.01)
    p.add_argument("--eps-decay", type=float, default=0.5, help="epsilon'un bütçenin ne kadarında azalacağı")
    p.add_argument("--eval-every", type=int, default=50_000)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--out", default="results")
    args = p.parse_args()

    kwargs = {"exe_path": args.unity_exe} if args.backend == "unity" else {}
    env = FlappyBirdEnv(args.backend, max_episode_steps=args.max_steps, **kwargs)
    agent = QLearningAgent(
        bins=BINS_UNITY if args.backend == "unity" else BINS_MOCK,
        n_bins=args.n_bins, alpha=args.alpha, gamma=args.gamma,
        eps_start=args.eps_start, eps_end=args.eps_end,
        eps_decay_steps=int(args.eps_decay * args.steps), seed=args.seed,
    )
    # Bölüm tohumlarını kendi RNG'mizden üretiyoruz; ara değerlendirmeler
    # env.reset(seed=...) çağırsa da eğitim tohum dizisi bozulmaz.
    seed_rng = np.random.default_rng(args.seed)

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    stem = out / f"qlearning_{args.backend}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S}"
    curve, episodes = [], []
    step, episode, next_eval = 0, 0, 0
    best = {"score": float("-inf"), "steps": None}
    t0 = time.perf_counter()

    def save_if_best(c: dict) -> None:
        # Değerlendirme skoru o ana kadarki en iyiyse Q-tablosunu _best olarak kaydet.
        if c["eval_score_mean"] > best["score"]:
            best["score"], best["step"] = c["eval_score_mean"], c["step"]
            agent.save(f"{stem}_best")
            print(f"  -> en iyi model kaydedildi (adım {c['step']:,}, skor {c['eval_score_mean']:.2f})", flush=True)


    try:
        while step < args.steps:
            if step >= next_eval:
                ev = evaluate(env, agent, args.eval_episodes, args.seed)
                curve.append({"step": step, "episodes": episode, "epsilon": round(agent.epsilon, 4),
                              "eval_score_mean": ev["score_mean"], "eval_score_std": ev.get("score_std", 0.0),
                              "eval_success_rate": ev["success_rate"], "eval_length_mean": ev["length_mean"],
                              "states_visited": int((agent.visits > 0).sum()),
                              "seconds": round(time.perf_counter() - t0, 1)})
                c = curve[-1]
                print(f"adım {step:>9,} | bölüm {episode:>6} | eps {c['epsilon']:.3f} | "
                      f"değerlendirme skoru {c['eval_score_mean']:6.2f} ± {c['eval_score_std']:5.2f} | "
                      f"başarı %{100 * c['eval_success_rate']:.0f} | {c['seconds']:.0f} sn", flush=True)
                save_if_best(c)
                next_eval += args.eval_every

            obs, info = env.reset(seed=int(seed_rng.integers(0, 2**24)))
            total, length, terminated, truncated = 0.0, 0, False, False
            while not (terminated or truncated) and step < args.steps:
                a = agent.act(obs)
                obs2, r, terminated, truncated, step_info = env.step(a)
                agent.learn(obs, a, r, obs2, terminated)
                obs, total, length, step = obs2, total + r, length + 1, step + 1
            episodes.append({"episode": episode, "seed": info["seed"], "reward": total, "length": length,
                             "terminated": terminated, "truncated": truncated})
            episode += 1

        ev = evaluate(env, agent, args.eval_episodes, args.seed)
        curve.append({"step": step, "episodes": episode, "epsilon": round(agent.epsilon, 4),
                      "eval_score_mean": ev["score_mean"], "eval_score_std": ev.get("score_std", 0.0),
                      "eval_success_rate": ev["success_rate"], "eval_length_mean": ev["length_mean"],
                      "states_visited": int((agent.visits > 0).sum()),
                      "seconds": round(time.perf_counter() - t0, 1)})
        save_if_best(curve[-1])
    finally:
        env.close()

    for name, rows in (("curve", curve), ("episodes", episodes)):
        if rows:
            with open(f"{stem}_{name}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)
    agent.save(f"{stem}_qtable")
    Path(f"{stem}_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    c = curve[-1]
    print(f"\nBitti: {step:,} adım, {episode} bölüm, {c['seconds']:.0f} sn")
    print(f"Son değerlendirme ({args.eval_episodes} bölüm): skor {c['eval_score_mean']:.2f} ± "
          f"{c['eval_score_std']:.2f}, başarı (>=50 boru) %{100 * c['eval_success_rate']:.0f}")
    print(f"Kaydedildi: {stem}_*.csv / _qtable.npz")

    if best["step"] is not None:
        print(f"En iyi model: {stem}_best (adım {best['step']:,}, skor {best['score']:.2f})")


if __name__ == "__main__":
    main()