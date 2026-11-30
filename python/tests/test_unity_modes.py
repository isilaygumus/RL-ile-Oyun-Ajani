"""Mod eşdeğerliği: grafiksiz/hızlı mod ile grafikli/gerçek zamanlı mod aynı oyunu oynamalı.

    pytest tests/test_unity_modes.py --backend unity --unity-exe <exe>
    pytest tests/test_unity_modes.py --backend unity --unity-exe <grafiksiz> --unity-exe-realtime <gercek_zamanli>
"""

import numpy as np
import pytest

from flappy_rl import OBS_NAMES, FlappyBirdEnv, RuleAgent

N_STEPS = 600  # ~4 boru


def play(env, seed):
    agent = RuleAgent()
    obs, _ = env.reset(seed=seed)
    observations, rewards = [obs], []
    for _ in range(N_STEPS):
        obs, reward, terminated, truncated, _ = env.step(agent.act(obs))
        observations.append(obs)
        rewards.append(reward)
        if terminated or truncated:
            break
    return np.stack(observations), np.array(rewards)


def test_headless_and_realtime_modes_equivalent(request, backend_name):
    if backend_name != "unity":
        pytest.skip("yalnızca --backend unity ile çalışır")
    exe = request.config.getoption("--unity-exe")
    exe_rt = request.config.getoption("--unity-exe-realtime") or exe

    modes = {
        "grafiksiz_hizli": dict(exe_path=exe, no_graphics=True, time_scale=20.0, worker_id=1),
        "grafikli_gercek_zamanli": dict(exe_path=exe_rt, no_graphics=False, time_scale=1.0, worker_id=2),
    }
    results = {}
    for name, kwargs in modes.items():
        env = FlappyBirdEnv("unity", **kwargs)
        try:
            results[name] = play(env, seed=21)
        finally:
            env.close()

    (obs_a, rew_a), (obs_b, rew_b) = results.values()
    n = min(len(obs_a), len(obs_b))
    diff = np.abs(obs_a[:n] - obs_b[:n])
    bad = np.where(diff.max(axis=1) > 1e-5)[0]
    if len(bad):
        t = int(bad[0])
        features = [OBS_NAMES[i] for i in np.where(diff[t] > 1e-5)[0]]
        pytest.fail(
            f"modlar {t}. adımda ayrışıyor ({len(bad)}/{n} adım farklı), farklı gözlemler: {features}\n"
            f"  grafiksiz: {obs_a[t]}\n  grafikli : {obs_b[t]}"
        )
    assert len(obs_a) == len(obs_b), "bölüm uzunlukları farklı"
    np.testing.assert_array_equal(rew_a, rew_b)
