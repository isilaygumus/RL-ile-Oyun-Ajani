"""Duman testi: rastgele ajanla çok sayıda bölüm, hata/NaN/şekil kontrolü.

    python scripts/smoke_test.py                       # sahte ortam, 1000 bölüm
    python scripts/smoke_test.py --backend unity --unity-exe ../FlappyBird_v0.2_win/flappybird.exe
"""

import argparse
import sys
import time
from collections import Counter

import numpy as np

from flappy_rl import OBS_DIM, FlappyBirdEnv, RandomAgent


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=2_000)
    p.add_argument("--backend", choices=["mock", "unity"], default="mock")
    p.add_argument("--unity-exe", default=None)
    args = p.parse_args()

    kwargs = {"exe_path": args.unity_exe} if args.backend == "unity" else {}
    env = FlappyBirdEnv(args.backend, max_episode_steps=args.max_steps, **kwargs)
    agent = RandomAgent(seed=args.seed)

    errors: list[str] = []
    endings: Counter = Counter()
    total_steps = 0
    t0 = time.perf_counter()
    try:
        for ep in range(args.episodes):
            obs, _ = env.reset(seed=args.seed if ep == 0 else None)
            done = False
            while not done:
                obs, reward, terminated, truncated, _ = env.step(agent.act(obs))
                total_steps += 1
                if obs.shape != (OBS_DIM,) or not np.all(np.isfinite(obs)) or not np.isfinite(reward):
                    errors.append(f"bölüm {ep}, adım {total_steps}: obs={obs}, reward={reward}")
                done = terminated or truncated
            endings["terminated" if terminated else "truncated"] += 1
            if (ep + 1) % 100 == 0:
                print(f"{ep + 1}/{args.episodes} bölüm")
    except Exception as e:  # duman testinin amacı her hatayı yakalayıp raporlamak
        errors.append(f"istisna: {e!r}")
    finally:
        env.close()

    dt = time.perf_counter() - t0
    print(f"\n{sum(endings.values())} bölüm, {total_steps} adım, {dt:.1f} sn "
          f"({total_steps / max(dt, 1e-9):.0f} adım/sn), bitişler: {dict(endings)}")
    if errors:
        print(f"HATA ({len(errors)}):", *errors[:10], sep="\n  ")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
