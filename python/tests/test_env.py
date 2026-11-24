"""Ortak testler: hem sahte ortamda hem gerçek oyunda geçmeli.

    pytest                                     # sahte ortam
    pytest --backend unity --unity-exe <exe>   # v0.2
"""

import numpy as np
import pytest

from flappy_rl import FLAP, NOOP, OBS_DIM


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
    assert env.observation_space.shape == (OBS_DIM,)
    assert env.action_space.n == 2


def test_reset_output_shape(env):
    obs, info = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert isinstance(info, dict)


def test_step_output_types(env):
    env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(NOOP)
    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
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


def test_truncation_at_max_steps(env):
    from flappy_rl import RuleAgent

    env.max_episode_steps = 10
    agent = RuleAgent()
    obs, _ = env.reset(seed=0)
    for i in range(10):
        obs, _, terminated, truncated, _ = env.step(agent.act(obs))
        assert not terminated
    assert truncated
