"""DQN ajanını (stable-baselines3) eğitir.

train_qlearning.py ile aynı düzen: her --eval-every adımda DOĞRULAMA tohumlarında
değerlendirme, en yüksek doğrulama skorlu an "en iyi model" olarak kaydedilir,
eğitim sonunda son model ve en iyi model TEST tohumlarında ölçülür.
Raporda SON MODEL kullanılır.

Değerlendirme ayrı bir ortamda yapılır (eğitim ortamının akışı bozulmasın diye).
Unity'de bu, ikinci bir oyun penceresi (worker-id + 1) demektir.

    python scripts/train_dqn.py --backend mock --steps 200000
    python scripts/train_dqn.py --backend unity --unity-exe <exe> --steps 200000 --seed 0
"""

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback

from flappy_rl import FlappyBirdEnv
from flappy_rl.evaluation import run_episodes, summarize
from flappy_rl.wrappers import HIDEABLE, HideObs

VAL_SEED_OFFSET = 1_000_000
TEST_SEED_OFFSET = 2_000_000


class Greedy:
    """SB3 modelini run_episodes'un beklediği act(obs) arayüzüne sarar (keşif yok)."""

    def __init__(self, model):
        self.model = model

    def act(self, obs):
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action)


def evaluate(env, model, n_episodes: int, seed: int) -> dict:
    rows = run_episodes(env, Greedy(model), n_episodes, seed=seed)
    for r in rows:  # Unity skor bilgisi vermiyor: +1 ödüller sayılır
        if r["score"] is None:
            r["score"] = round(r["reward"] + (1 if r["terminated"] else 0))
    s = summarize(rows)
    s["success_rate"] = float(np.mean([r["score"] >= 50 for r in rows]))
    s["score_median"] = float(np.median([r["score"] for r in rows]))
    return s


class Checkpoint(BaseCallback):
    def __init__(self, eval_env, every, n_eval, val_seed, stem, t0):
        super().__init__()
        self.eval_env, self.every, self.n_eval = eval_env, every, n_eval
        self.val_seed, self.stem, self.t0 = val_seed, stem, t0
        self.next_eval = 0
        self.curve = []
        self.best = {"score": -1.0, "step": None}

    def run(self) -> None:
        ev = evaluate(self.eval_env, self.model, self.n_eval, self.val_seed)
        step = self.model.num_timesteps
        is_best = ev["score_mean"] > self.best["score"]
        if is_best:
            self.best.update(score=ev["score_mean"], step=step)
            self.model.save(f"{self.stem}_best")
        eps = self.model.exploration_schedule(self.model._current_progress_remaining)
        c = {"step": step, "epsilon": round(eps, 4),
             "eval_score_mean": ev["score_mean"], "eval_score_std": ev.get("score_std", 0.0),
             "eval_success_rate": ev["success_rate"], "eval_length_mean": ev["length_mean"],
             "is_best": is_best, "seconds": round(time.perf_counter() - self.t0, 1)}
        self.curve.append(c)
        print(f"adım {step:>9,} | eps {c['epsilon']:.3f} | "
              f"doğrulama skoru {c['eval_score_mean']:6.2f} ± {c['eval_score_std']:5.2f} | "
              f"başarı %{100 * c['eval_success_rate']:.0f} | {c['seconds']:.0f} sn"
              f"{'  <- en iyi' if is_best else ''}", flush=True)

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self.run()
            self.next_eval += self.every
        return True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["mock", "unity"], default="mock")
    p.add_argument("--unity-exe", default=None)
    p.add_argument("--bolum", type=int, default=1, choices=[1, 2, 3], help="oyun bölümü: 1 sabit borular, 2 hareketli borular, 3 kar topu")
    p.add_argument("--worker-id", type=int, default=0, help="eğitim portu; değerlendirme +1 kullanır")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=200_000, help="eğitim bütçesi (ortam adımı)")
    p.add_argument("--max-steps", type=int, default=10_000, help="bölüm başına adım sınırı")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--buffer", type=int, default=100_000)
    p.add_argument("--learning-starts", type=int, default=10_000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--train-freq", type=int, default=4)
    p.add_argument("--target-update", type=int, default=1_000)
    p.add_argument("--explore-fraction", type=float, default=0.2, help="epsilon'un bütçenin ne kadarında azalacağı")
    p.add_argument("--eps-end", type=float, default=0.01)
    p.add_argument("--net", default="64,64", help="gizli katman boyutları")
    p.add_argument("--eval-every", type=int, default=10_000)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--test-episodes", type=int, default=100)
    p.add_argument("--tag", default="", help="deney etiketi (ör. kartopsuz); dosya adına ve yöntem adına eklenir")
    p.add_argument("--hide-obs", nargs="*", default=[], choices=HIDEABLE, help="ablasyon: bu gözlemleri gizle (ör. kartopu)")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    def make_env(worker_id):
        kw = {"exe_path": args.unity_exe, "worker_id": worker_id} if args.backend == "unity" else {}
        e = FlappyBirdEnv(args.backend, max_episode_steps=args.max_steps, bolum=args.bolum, **kw)
        return HideObs(e, args.hide_obs) if args.hide_obs else e

    env = make_env(args.worker_id)
    eval_env = make_env(args.worker_id + 1)
    val_seed = VAL_SEED_OFFSET + args.seed
    test_seed = TEST_SEED_OFFSET + args.seed

    method = "dqn" + (f"-{args.tag}" if args.tag else "")
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    stem = out / f"{method}_{args.backend}_bolum{args.bolum}_seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S}"
    t0 = time.perf_counter()

    model = DQN(
        "MlpPolicy", env, seed=args.seed, verbose=0, device="cpu",
        learning_rate=args.lr, gamma=args.gamma, buffer_size=args.buffer,
        learning_starts=args.learning_starts, batch_size=args.batch,
        train_freq=args.train_freq, target_update_interval=args.target_update,
        exploration_fraction=args.explore_fraction, exploration_final_eps=args.eps_end,
        policy_kwargs={"net_arch": [int(n) for n in args.net.split(",")]},
    )
    cb = Checkpoint(eval_env, args.eval_every, args.eval_episodes, val_seed, stem, t0)
    try:
        model.learn(total_timesteps=args.steps, callback=cb)
        if cb.curve[-1]["step"] != model.num_timesteps:
            cb.run()
        model.save(f"{stem}_model")

        print(f"\nTest ({args.test_episodes} bölüm, test tohumları {test_seed}...) çalışıyor...", flush=True)
        test_final = evaluate(eval_env, model, args.test_episodes, test_seed)
        test_best = evaluate(eval_env, DQN.load(f"{stem}_best", device="cpu"), args.test_episodes, test_seed)
    finally:
        env.close()
        eval_env.close()

    with open(f"{stem}_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cb.curve[0].keys())
        w.writeheader()
        w.writerows(cb.curve)

    summary = {
        "bolum": args.bolum,
        "algo": "dqn",
        "method": method,
        "args": vars(args),
        "seeds": {"validation_start": val_seed, "test_start": test_seed},
        "best_step": cb.best["step"],
        "best_validation_score": cb.best["score"],
        "test_final": test_final,
        "test_best": test_best,
        "train_seconds": round(time.perf_counter() - t0, 1),
    }
    Path(f"{stem}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    def line(name, s):
        return (f"  {name:28s} skor {s['score_mean']:6.2f} ± {s.get('score_std', 0.0):5.2f} "
                f"(medyan {s['score_median']:.0f}), başarı (>=50 boru) %{100 * s['success_rate']:.0f}")

    print(f"\nBitti: {model.num_timesteps:,} adım, {summary['train_seconds']:.0f} sn")
    print(f"En iyi an: {cb.best['step']:,}. adım (doğrulama skoru {cb.best['score']:.2f})")
    print(f"TEST SONUÇLARI ({args.test_episodes} bölüm, rapor için bunlar kullanılır):")
    print(line("son model", test_final))
    print(line(f"en iyi model ({cb.best['step']:,}. adım)", test_best))
    print(f"Kaydedildi: {stem}_model.zip / _best.zip / _curve.csv / _summary.json")


if __name__ == "__main__":
    main()
