"""Kaydedilmiş Q-öğrenme ajanını oyun penceresinde, gerçek hızda oynatır.

    python scripts/watch_agent.py --model results/qlearning_unity_seed0_<tarih>_best --unity-exe <exe>

--model: train_qlearning.py'nin kaydettiği dosyanın adı, uzantısız
(yanında aynı adla .npz ve .json olmalı).
"""

import argparse

from flappy_rl import FlappyBirdEnv
from flappy_rl.qlearning import QLearningAgent


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="kayıtlı Q-tablosu (uzantısız)")
    p.add_argument("--unity-exe", default=None, help="boş bırakılırsa Unity Editor'a bağlanır (Play'e basın)")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--time-scale", type=float, default=1.0, help="1 = gerçek hız")
    p.add_argument("--max-steps", type=int, default=3000, help="bölüm başına adım sınırı (3000 = 1 dakika)")
    p.add_argument("--seed", type=int, default=2_000_000, help="eğitim ve değerlendirmede kullanılmayan tohumlar")
    args = p.parse_args()

    agent = QLearningAgent.load(args.model)  # yüklenen ajan rastgelelik kapalı (greedy) oynar
    env = FlappyBirdEnv("unity", max_episode_steps=args.max_steps, exe_path=args.unity_exe,
                        no_graphics=False, time_scale=args.time_scale, timeout_wait=120)
    try:
        for ep in range(args.episodes):
            obs, info = env.reset(seed=args.seed + ep)
            total, length, terminated, truncated = 0.0, 0, False, False
            while not (terminated or truncated):
                obs, reward, terminated, truncated, _ = env.step(agent.act(obs))
                total += reward
                length += 1
            boru = round(total + (1 if terminated else 0))  # çarpışmanın -1'i boru sayısından düşülmez
            sonuc = "çarptı" if terminated else "süre doldu, çarpmadı"
            print(f"Bölüm {ep + 1}: {boru} boru, {length} adım ({length / 50:.0f} sn), {sonuc}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
