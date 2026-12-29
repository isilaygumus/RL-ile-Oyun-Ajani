"""Ortak testler: hem sahte ortamda hem gerçek oyunda geçmeli.

    pytest                                     # sahte ortam
    pytest --backend unity --unity-exe <exe>   # v0.2
"""

import numpy as np
import pytest

from flappy_rl import FLAP, NOOP
from flappy_rl.obs import SUPPORTED_OBS_DIMS


def rollout(env, seed, actions):
    obs, _ = env.reset(seed=seed)
    trajectory = [obs]
    for a in actions:
        obs, _, terminated, truncated, _ = env.step(a)
        trajectory.append(obs)
        if terminated or truncated:
            break
    return np.stack(trajectory)


def test_spaces(env):
    assert env.obs_dim in SUPPORTED_OBS_DIMS
    assert env.observation_space.shape == (env.obs_dim,)
    assert env.action_space.n == 2


def test_reset_output_shape(env):
    obs, info = env.reset(seed=0)
    assert obs.shape == (env.obs_dim,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert isinstance(info, dict)


def test_step_output_types(env):
    env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(NOOP)
    assert obs.shape == (env.obs_dim,) and obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert isinstance(reward, float)
    assert isinstance(terminated, bool) and isinstance(truncated, bool)
    assert isinstance(info, dict)


def test_same_seed_same_observations(env):
    actions = [FLAP if i % 7 == 0 else NOOP for i in range(200)]
    a = rollout(env, 123, actions)
    b = rollout(env, 123, actions)
    np.testing.assert_array_equal(a, b)


def rollout_agent(env, seed, agent, n_steps):
    obs, _ = env.reset(seed=seed)
    trajectory = [obs]
    for _ in range(n_steps):
        obs, _, terminated, truncated, _ = env.step(agent.act(obs))
        trajectory.append(obs)
        if terminated or truncated:
            break
    return np.stack(trajectory)


def test_different_seed_different_observations(env):
    # Unity'de ilk boru ~238. adımda görünür; tohum yalnızca boruları etkiler.
    from flappy_rl import RuleAgent

    a = rollout_agent(env, 1, RuleAgent(), 400)
    b = rollout_agent(env, 2, RuleAgent(), 400)
    n = min(len(a), len(b))
    assert not np.array_equal(a[:n], b[:n])


def test_no_flap_crashes_and_ends_episode(env):
    """Hiç zıplamayan kuş yere çarpmalı ve bölüm terminated ile bitmeli."""
    env.reset(seed=0)
    for _ in range(5_000):
        _, reward, terminated, truncated, _ = env.step(NOOP)
        if terminated or truncated:
            break
    assert terminated and not truncated
    assert reward < 0


def test_step_after_done_raises(env):
    env.reset(seed=0)
    terminated = False
    while not terminated:
        _, _, terminated, _, _ = env.step(NOOP)
    with pytest.raises(RuntimeError):
        env.step(NOOP)


@pytest.mark.parametrize("bad", [2, -1, 0.5, "1"])
def test_invalid_action_raises(env, bad):
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(bad)


def pipe_sequence(env, seed, n_steps):
    """Kural ajanıyla oynayıp karşılaşılan boru boşluklarının (üst, alt) mutlak y dizisini döndürür."""
    from flappy_rl import OBS_INDEX, RuleAgent

    y, ust, alt = OBS_INDEX["kus_y"], OBS_INDEX["boru1_ust_dy"], OBS_INDEX["boru1_alt_dy"]
    agent = RuleAgent()
    obs, _ = env.reset(seed=seed)
    gaps = []
    for _ in range(n_steps):
        gap = (round(float(obs[ust] + obs[y]), 3), round(float(obs[alt] + obs[y]), 3))
        if not gaps or gap != gaps[-1]:
            gaps.append(gap)
        obs, _, terminated, truncated, _ = env.step(agent.act(obs))
        if terminated or truncated:
            break
    return gaps


def test_same_seed_same_pipe_sequence(env):
    # Unity'de ilk boru ~238. adımda, sonra ~100 adımda bir gelir.
    # 3. bölümde kural ajanı kar topuna erken çarpabilir: en az 3 boru görülen bir tohum aranır.
    for seed in range(11, 31):
        a = pipe_sequence(env, seed, 800)
        b = pipe_sequence(env, seed, 800)
        assert a == b, f"tohum {seed}: aynı tohum farklı boru dizisi verdi"
        if len(a) >= 3:
            return
    pytest.fail("20 tohumun hiçbirinde 3 boru görülmedi")


def test_passing_pipe_gives_score_reward(env):
    from flappy_rl import RuleAgent

    agent = RuleAgent()
    # 3. bölümde kar topu yüzünden bazı tohumlarda ilk boruya varılamaz: birkaç tohum denenir.
    for seed in range(20):
        obs, _ = env.reset(seed=seed)
        for _ in range(1000):
            obs, reward, terminated, truncated, _ = env.step(agent.act(obs))
            if reward >= 1.0:
                return
            if terminated or truncated:
                break
    pytest.fail("20 tohumun hiçbirinde boru geçilmedi (skor ödülü gelmedi)")


def test_reset_mid_episode_restarts_cleanly(env):
    actions = [FLAP if i % 7 == 0 else NOOP for i in range(100)]
    first = rollout(env, 5, actions)
    env.reset(seed=9)
    for a in actions[:30]:  # bölümü yarıda bırak
        env.step(a)
    again = rollout(env, 5, actions)
    np.testing.assert_array_equal(first, again)


def test_episode_seed_sequence_reproducible(env):
    def seeds():
        out = [env.reset(seed=3)[1]["seed"]]
        out += [env.reset()[1]["seed"] for _ in range(4)]
        return out

    a, b = seeds(), seeds()
    assert a == b
    assert len(set(a)) == len(a), "her bölüm farklı tohum almalı (ezberlemeyi önler)"


def test_truncation_at_max_steps(env):
    from flappy_rl import RuleAgent

    env.max_episode_steps = 10
    agent = RuleAgent()
    obs, _ = env.reset(seed=0)
    for i in range(10):
        obs, _, terminated, truncated, _ = env.step(agent.act(obs))
        assert not terminated
    assert truncated
