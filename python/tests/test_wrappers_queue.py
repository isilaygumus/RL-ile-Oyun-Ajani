"""Gözlem gizleme, kuyruk betiği ve karşılaştırma yardımcılarının testleri (Unity gerektirmez)."""
import sys
from pathlib import Path

import numpy as np

from flappy_rl import FlappyBirdEnv
from flappy_rl.obs import OBS_INDEX
from flappy_rl.results import Run
from flappy_rl.wrappers import HideObs, expand

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_hide_obs_sets_absent_values_every_step():
    env = HideObs(FlappyBirdEnv("mock", bolum=3), ["kartopu"])
    assert expand(["kartopu"]) == ("kartopu_dx", "kartopu_dy", "kartopu_var")
    obs, _ = env.reset(seed=3)
    seen_raw = False
    for _ in range(400):
        obs, r, term, trunc, _ = env.step(0 if obs[OBS_INDEX["kus_hiz"]] > -3 else 1)
        assert obs[OBS_INDEX["kartopu_var"]] == 0.0 and obs[OBS_INDEX["kartopu_dy"]] == 0.0
        assert obs[OBS_INDEX["kartopu_dx"]] == env.unwrapped.backend.config.kartopu_yok_dx
        seen_raw |= env.unwrapped.backend.snowballs != []
        if term or trunc:
            obs, _ = env.reset()
    assert seen_raw   # kar topları oyunda vardı, ajan görmedi


def test_compare_ci_and_steps_to_threshold():
    import compare
    assert compare.ci95([5.0]) == 0.0
    assert np.isclose(compare.ci95([1.0, 2.0, 3.0]), 4.303 * 1.0 / np.sqrt(3))
    run = Run("ppo", "mock", 1, 0, {}, curve=[{"step": 0, "eval_score_mean": 0}, {"step": 20000, "eval_score_mean": 60},
                                              {"step": 40000, "eval_score_mean": 10}])
    assert compare.steps_to(run, 50) == 20000 and compare.steps_to(run, 80) is None
    assert compare.label("qlearning-kartopsuz") == "Q-öğrenme (kartopsuz)"


def test_run_queue_builds_expected_commands():
    import argparse
    import run_queue
    args = argparse.Namespace(bolum=[3], seeds=[0, 1], methods=["qlearning", "ppo"], backend="unity", exe="oyun.app",
                              tag="", ablasyon="kartopu", extra=[])
    jobs = run_queue.build_jobs(args)
    assert [n for n, _ in jobs] == ["qlearning-kartopsuz_bolum3_seed0", "ppo-kartopsuz_bolum3_seed0",
                                    "qlearning-kartopsuz_bolum3_seed1", "ppo-kartopsuz_bolum3_seed1"]
    q, ppo = jobs[0][1], jobs[1][1]
    assert "--features" in q and q[q.index("--features") + 1] == "temel"
    assert "--hide-obs" in ppo and "--lr" in ppo and "--unity-exe" in ppo
