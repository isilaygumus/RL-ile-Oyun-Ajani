"""Tablo tabanlı Q-öğrenme ajanını eğitir.

Eğitim belirli sayıda ortam adımı (bütçe) sürer. Her --eval-every adımda ajan,
epsilon = 0 ile DOĞRULAMA tohumlarında değerlendirilir. Doğrulama skoru en yüksek
olan an, "en iyi model" olarak ayrıca kaydedilir.

Eğitim bitince hem son model hem en iyi model, hiç görmedikleri TEST tohumlarında
--test-episodes bölüm değerlendirilir. Raporda kullanılacak sayılar bunlardır:
en iyi model doğrulama tohumlarına göre seçildiği için, aynı tohumlardaki skoru
şanslı bir seçimi olduğundan iyi gösterebilir (seçim yanlılığı).

Tohum grupları (birbirinden ayrı):
    eğitim     : --seed ile başlatılan RNG'den
    doğrulama  : 1.000.000 + seed   (en iyi anı seçmek için)
    test       : 2.000.000 + seed   (rapor için)

    python scripts/train_qlearning.py --backend mock --steps 1000000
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
from flappy_rl.qlearning import BINS_MOCK, BINS_UNITY, FEATURE_SETS, QLearningAgent, default_features

VAL_SEED_OFFSET = 1_000_000   # doğrulama: en iyi anı seçmek için
TEST_SEED_OFFSET = 2_000_000  # test: rapordaki sayılar için


def evaluate(env, agent, n_episodes: int, seed: int) -> dict:
    agent.greedy = True
    rows = run_episodes(env, agent, n_episodes, seed=seed)
    agent.greedy = False
    for r in rows:  # Unity skor bilgisi vermiyor: +1 ödüller sayılır
        if r["score"] is None:
            r["score"] = round(r["reward"] + (1 if r["terminated"] else 0))
    s = summarize(rows)
    s["success_rate"] = float(np.mean([r["score"] >= 50 for r in rows]))
    s["score_median"] = float(np.median([r["score"] for r in rows]))
    return s


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["mock", "unity"], default="mock")
    p.add_argument("--unity-exe", default=None)
    p.add_argument("--bolum", type=int, default=1, choices=[1, 2, 3], help="oyun bölümü: 1 sabit borular, 2 hareketli borular, 3 kar topu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=1_000_000, help="eğitim bütçesi (ortam adımı)")
    p.add_argument("--max-steps", type=int, default=10_000, help="bölüm başına adım sınırı")
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--n-bins", type=int, default=12, help="temel gözlemlerin kutu sayısı")
    p.add_argument("--features", choices=sorted(FEATURE_SETS), default=None,
                   help="durum tanımı; verilmezse bölüme göre (1: temel, 2: hiz, 3: kartopu)")
    p.add_argument("--eps-start", type=float, default=0.1)
    p.add_argument("--eps-end", type=float, default=0.01)
    p.add_argument("--eps-decay", type=float, default=0.5, help="epsilon'un bütçenin ne kadarında azalacağı")
    p.add_argument("--eval-every", type=int, default=50_000)
    p.add_argument("--eval-episodes", type=int, default=20, help="doğrulama bölümü sayısı")
    p.add_argument("--test-episodes", type=int, default=100, help="eğitim sonu test bölümü sayısı")
    p.add_argument("--tag", default="", help="deney etiketi (ör. kartopsuz); dosya adına ve yöntem adına eklenir")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    kwargs = {"exe_path": args.unity_exe} if args.backend == "unity" else {}
    env = FlappyBirdEnv(args.backend, max_episode_steps=args.max_steps, bolum=args.bolum, **kwargs)
    agent = QLearningAgent(
        bins=BINS_UNITY if args.backend == "unity" else BINS_MOCK,
        n_bins=args.n_bins, alpha=args.alpha, gamma=args.gamma,
        features=FEATURE_SETS[args.features] if args.features else default_features(args.bolum),
        eps_start=args.eps_start, eps_end=args.eps_end,
        eps_decay_steps=int(args.eps_decay * args.steps), seed=args.seed,
    )
    # Bölüm tohumlarını kendi RNG'mizden üretiyoruz; ara değerlendirmeler
    # env.reset(seed=...) çağırsa da eğitim tohum dizisi bozulmaz.
    seed_rng = np.random.default_rng(args.seed)
    print(f"Durum: {', '.join(agent.features)} -> {int(np.prod(agent.q.shape[:-1])):,} durum", flush=True)
    val_seed = VAL_SEED_OFFSET + args.seed
    test_seed = TEST_SEED_OFFSET + args.seed

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    method = "qlearning" + (f"-{args.tag}" if args.tag else "")
    stem = out / f"{method}_{args.backend}_bolum{args.bolum}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S}"
    curve, episodes = [], []
    step, episode, next_eval = 0, 0, 0
    best = {"score": -1.0, "step": None}
    t0 = time.perf_counter()

    def checkpoint() -> None:
        ev = evaluate(env, agent, args.eval_episodes, val_seed)
        is_best = ev["score_mean"] > best["score"]
        if is_best:
            best.update(score=ev["score_mean"], step=step)
            agent.save(f"{stem}_best")
        curve.append({"step": step, "episodes": episode, "epsilon": round(agent.epsilon, 4),
                      "eval_score_mean": ev["score_mean"], "eval_score_std": ev.get("score_std", 0.0),
                      "eval_success_rate": ev["success_rate"], "eval_length_mean": ev["length_mean"],
                      "states_visited": int((agent.visits > 0).sum()), "is_best": is_best,
                      "seconds": round(time.perf_counter() - t0, 1)})
        c = curve[-1]
        print(f"adım {step:>9,} | bölüm {episode:>6} | eps {c['epsilon']:.3f} | "
              f"doğrulama skoru {c['eval_score_mean']:6.2f} ± {c['eval_score_std']:5.2f} | "
              f"başarı %{100 * c['eval_success_rate']:.0f} | {c['seconds']:.0f} sn"
              f"{'  <- en iyi' if is_best else ''}", flush=True)

    try:
        while step < args.steps:
            if step >= next_eval:
                checkpoint()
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

        checkpoint()
        agent.save(f"{stem}_qtable")

        # Test: son model ve en iyi model, aynı test tohumlarında
        print(f"\nTest ({args.test_episodes} bölüm, test tohumları {test_seed}...) çalışıyor...", flush=True)
        test_final = evaluate(env, agent, args.test_episodes, test_seed)
        best_agent = QLearningAgent.load(f"{stem}_best")
        test_best = evaluate(env, best_agent, args.test_episodes, test_seed)
    finally:
        env.close()

    for name, rows in (("curve", curve), ("episodes", episodes)):
        if rows:
            with open(f"{stem}_{name}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)

    summary = {
        "bolum": args.bolum,
        "method": method,
        "features": list(agent.features),
        "args": vars(args),
        "seeds": {"validation_start": val_seed, "test_start": test_seed},
        "best_step": best["step"],
        "best_validation_score": best["score"],
        "test_final": test_final,
        "test_best": test_best,
        "train_seconds": round(time.perf_counter() - t0, 1),
    }
    Path(f"{stem}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    Path(f"{stem}_args.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    def line(name, s):
        return (f"  {name:28s} skor {s['score_mean']:6.2f} ± {s.get('score_std', 0.0):5.2f} "
                f"(medyan {s['score_median']:.0f}), başarı (>=50 boru) %{100 * s['success_rate']:.0f}")

    print(f"\nBitti: {step:,} adım, {episode} bölüm, {summary['train_seconds']:.0f} sn")
    print(f"En iyi an: {best['step']:,}. adım (doğrulama skoru {best['score']:.2f})")
    print(f"TEST SONUÇLARI ({args.test_episodes} bölüm, rapor için bunlar kullanılır):")
    print(line("son model", test_final))
    print(line(f"en iyi model ({best['step']:,}. adım)", test_best))
    print(f"Kaydedildi: {stem}_*.csv / _qtable.npz / _best.npz / _summary.json")


if __name__ == "__main__":
    main()
