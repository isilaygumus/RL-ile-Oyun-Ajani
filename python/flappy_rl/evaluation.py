"""Bir ajanı N bölüm çalıştırıp bölüm başına metrikleri toplar."""

from __future__ import annotations

import numpy as np

from .env import FlappyBirdEnv


def run_episodes(env: FlappyBirdEnv, agent, n_episodes: int, seed: int | None = 0) -> list[dict]:
    """İlk reset seed ile yapılır; sonraki bölüm tohumları env RNG'sinden türer."""
    rows = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=seed if ep == 0 else None)
        total, length = 0.0, 0
        terminated = truncated = False
        while not (terminated or truncated):
            obs, reward, terminated, truncated, step_info = env.step(agent.act(obs))
            total += reward
            length += 1
        rows.append({
            "episode": ep,
            "seed": info["seed"],
            "reward": total,
            "length": length,
            "score": step_info.get("score"),
            "terminated": terminated,
            "truncated": truncated,
            "crash": step_info.get("crash"),
        })
    return rows


def summarize(rows: list[dict]) -> dict:
    out = {"episodes": len(rows)}
    for key in ("reward", "length", "score"):
        vals = np.array([r[key] for r in rows if r[key] is not None], dtype=float)
        if len(vals):
            out[f"{key}_mean"] = float(vals.mean())
            out[f"{key}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    out["truncated_rate"] = float(np.mean([r["truncated"] for r in rows]))
    return out
