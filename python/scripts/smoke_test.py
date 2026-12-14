"""Duman testi: rastgele ajanla çok sayıda bölüm, hata/NaN/şekil kontrolü.

Her oyun bölümü (level) ayrı çalıştırılır ve bölümün kendi özelliği de kontrol edilir:
  1. bölüm: boru_vy hep 0 (borular sabit)
  2. bölüm: boru_vy en az bir kez 0'dan farklı (borular hareket ediyor)
  3. bölüm: kartopu_var en az bir kez 1 (kar topu çıkıyor)
Bu kontroller yalnızca derleme ilgili gözlemi gönderiyorsa yapılır (bkz. obs.py).

    python scripts/smoke_test.py                                  # sahte ortam, 1. bölüm
    python scripts/smoke_test.py --bolum 1 2
    python scripts/smoke_test.py --backend unity --unity-exe <exe> --bolum 1 2 3
"""

import argparse
import sys
import time
from collections import Counter

import numpy as np

from flappy_rl import OBS_INDEX, FlappyBirdEnv, RandomAgent


def level_checks(bolum: int, obs_dim: int, saw_vy: bool, saw_kartopu: bool) -> list[str]:
    errors = []
    has_vy = obs_dim > OBS_INDEX["boru2_vy"]
    has_kartopu = obs_dim > OBS_INDEX["kartopu_var"]
    if has_vy and bolum == 1 and saw_vy:
        errors.append("1. bölümde boru_vy 0'dan farklı geldi (borular sabit olmalı)")
    if has_vy and bolum == 2 and not saw_vy:
        errors.append("2. bölümde boru_vy hep 0 (borular hareket etmiyor ya da hız gözlemi gelmiyor)")
    if has_kartopu and bolum == 3 and not saw_kartopu:
        errors.append("3. bölümde hiç kar topu görülmedi (kartopu_var hep 0)")
    return errors


def run_level(args, bolum: int) -> list[str]:
    kwargs = {"exe_path": args.unity_exe} if args.backend == "unity" else {}
    env = FlappyBirdEnv(args.backend, max_episode_steps=args.max_steps, bolum=bolum, **kwargs)
    agent = RandomAgent(seed=args.seed)
    obs_dim = env.obs_dim
    vy_idx = [OBS_INDEX["boru1_vy"], OBS_INDEX["boru2_vy"]] if obs_dim > OBS_INDEX["boru2_vy"] else []
    kt_idx = OBS_INDEX["kartopu_var"] if obs_dim > OBS_INDEX["kartopu_var"] else None

    errors: list[str] = []
    endings: Counter = Counter()
    total_steps = 0
    saw_vy = saw_kartopu = False
    t0 = time.perf_counter()
    try:
        for ep in range(args.episodes):
            obs, _ = env.reset(seed=args.seed if ep == 0 else None)
            done = False
            while not done:
                obs, reward, terminated, truncated, _ = env.step(agent.act(obs))
                total_steps += 1
                if obs.shape != (obs_dim,) or not np.all(np.isfinite(obs)) or not np.isfinite(reward):
                    errors.append(f"bölüm {ep}, adım {total_steps}: obs={obs}, reward={reward}")
                if vy_idx and np.any(np.abs(obs[vy_idx]) > 1e-6):
                    saw_vy = True
                if kt_idx is not None and obs[kt_idx] > 0.5:
                    saw_kartopu = True
                done = terminated or truncated
            endings["terminated" if terminated else "truncated"] += 1
            if (ep + 1) % 250 == 0:
                print(f"  {ep + 1}/{args.episodes} bölüm")
    except Exception as e:  # duman testinin amacı her hatayı yakalayıp raporlamak
        errors.append(f"istisna: {e!r}")
    finally:
        env.close()

    errors += level_checks(bolum, obs_dim, saw_vy, saw_kartopu)
    dt = time.perf_counter() - t0
    print(f"[bölüm {bolum}] gözlem {obs_dim}, {sum(endings.values())} bölüm, {total_steps} adım, {dt:.1f} sn "
          f"({total_steps / max(dt, 1e-9):.0f} adım/sn), bitişler: {dict(endings)}, "
          f"boru hareketi görüldü: {saw_vy}, kar topu görüldü: {saw_kartopu}")
    return errors


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=2_000)
    p.add_argument("--bolum", type=int, nargs="+", default=[1], help="test edilecek oyun bölümleri")
    p.add_argument("--backend", choices=["mock", "unity"], default="mock")
    p.add_argument("--unity-exe", default=None)
    args = p.parse_args()

    failed = False
    for bolum in args.bolum:
        errors = run_level(args, bolum)
        if errors:
            failed = True
            print(f"  HATA ({len(errors)}):", *errors[:10], sep="\n    ")
    print("\nSONUÇ:", "HATA" if failed else "OK")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
