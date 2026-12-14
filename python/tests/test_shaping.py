import numpy as np
import pytest

from flappy_rl import FLAP, NOOP, OBS_INDEX, FlappyBirdEnv, RewardShaping, RuleAgent


def play(env, seed=0, n_steps=3000, actions=None):
    agent = RuleAgent()
    obs, _ = env.reset(seed=seed)
    infos, rewards = [], []
    for i in range(n_steps):
        a = actions[i] if actions is not None else agent.act(obs)
        obs, r, terminated, truncated, info = env.step(a)
        rewards.append(r)
        infos.append(info)
        if terminated or truncated:
            break
    return np.array(rewards), infos


def test_disabled_shaping_leaves_reward_unchanged():
    base, _ = play(FlappyBirdEnv("mock"), n_steps=500)
    shaped, infos = play(RewardShaping(FlappyBirdEnv("mock"), enabled=False, hayatta=1.0, merkez=1.0), n_steps=500)
    np.testing.assert_array_equal(base, shaped)
    assert all(i["shaping"] == 0.0 for i in infos)


def test_base_reward_always_reported():
    rewards, infos = play(RewardShaping(FlappyBirdEnv("mock"), hayatta=0.5), n_steps=200)
    base = np.array([i["base_reward"] for i in infos])
    np.testing.assert_allclose(rewards - base, 0.5)


def test_flap_penalty():
    env = RewardShaping(FlappyBirdEnv("mock"), zipla_cezasi=0.3)
    env.reset(seed=0)
    _, _, _, _, info_flap = env.step(FLAP)
    _, _, _, _, info_noop = env.step(NOOP)
    assert info_flap["shaping"] == pytest.approx(-0.3)
    assert info_noop["shaping"] == pytest.approx(0.0)


def test_potential_shaping_telescopes():
    """gamma=1 iken toplam şekillendirme = Φ(son) - Φ(ilk); çarpışmayla bitince Φ(son)=0."""
    env = RewardShaping(FlappyBirdEnv("mock"), merkez=1.0, gamma=1.0)
    obs, _ = env.reset(seed=3)
    phi0 = env.potential(obs)
    _, infos = play_from_current(env, [NOOP] * 2000)
    assert infos[-1]["crash"] is not None  # bölüm çarpışmayla bitti
    total = sum(i["shaping"] for i in infos)
    assert total == pytest.approx(-phi0, abs=1e-5)


def play_from_current(env, actions):
    infos, rewards = [], []
    for a in actions:
        _, r, terminated, truncated, info = env.step(a)
        rewards.append(r)
        infos.append(info)
        if terminated or truncated:
            break
    return rewards, infos


def test_center_potential_rewards_moving_toward_gap():
    env = RewardShaping(FlappyBirdEnv("mock"), merkez=1.0, gamma=1.0)
    far = np.zeros(env.obs_dim, dtype=np.float32)
    near = far.copy()
    far[OBS_INDEX["boru1_ust_dy"]], far[OBS_INDEX["boru1_alt_dy"]] = 3.0, 1.0   # merkez 2 birim yukarıda
    near[OBS_INDEX["boru1_ust_dy"]], near[OBS_INDEX["boru1_alt_dy"]] = 1.5, -0.5  # merkez 0.5 birim yukarıda
    assert env.potential(near) > env.potential(far)
