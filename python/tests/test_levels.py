"""Bölüm (level) testleri: hareketli borular ve gözlem sözleşmesi v2.

Ortak testler hem sahte ortamda hem gerçek oyunda çalışır:
    pytest tests/test_levels.py                                   # sahte ortam
    pytest tests/test_levels.py --backend unity --unity-exe <exe> --bolum 2
Gerçek oyunda boru_vy gözlemi olmayan derlemelerde (v0.2) ilgili testler atlanır.
"""

import numpy as np
import pytest

from flappy_rl import OBS_INDEX, FlappyBirdEnv, RuleAgent
from flappy_rl.backends.mock import MockBackend

DT = 0.02  # Unity Time.fixedDeltaTime; her step bir FixedUpdate
Y, UST, DX = OBS_INDEX["kus_y"], OBS_INDEX["boru1_ust_dy"], OBS_INDEX["boru1_dx"]
VY = OBS_INDEX["boru1_vy"]


def play_rule(env, seed, n_steps):
    agent = RuleAgent()
    obs, _ = env.reset(seed=seed)
    out = [obs]
    for _ in range(n_steps):
        obs, _, terminated, truncated, _ = env.step(agent.act(obs))
        out.append(obs)
        if terminated or truncated:
            break
    return np.stack(out)


def same_pipe_steps(traj):
    """Ardışık iki adımda boru1 aynı boru ve ekranda mı (dx azalıyor, dx < 1, kırpılmamış)?"""
    dx, top = traj[:, DX], traj[:, UST] + traj[:, Y]
    ok = (dx[1:] < dx[:-1]) & (dx[1:] < 0.999) & (np.abs(traj[1:, UST]) < 0.999) & (np.abs(traj[:-1, UST]) < 0.999)
    return ok, top


# --- ortak sözleşme testi (mock + unity) -------------------------------------

def test_pipe_vy_matches_gap_motion(env, bolum):
    """Sözleşme: boru_vy, boşluk konumunun zamana göre türevi olmalı; 1. bölümde 0."""
    if env.obs_dim <= VY:
        pytest.skip(f"bu derleme boru_vy göndermiyor (gözlem {env.obs_dim})")
    traj = play_rule(env, seed=4, n_steps=800)
    ok, top = same_pipe_steps(traj)
    assert ok.sum() > 50, "karşılaştırılacak yeterli adım yok"

    vy = traj[:, VY]
    finite_diff = (top[1:] - top[:-1]) / DT
    mean_vy = (vy[1:] + vy[:-1]) / 2
    if bolum == 1:
        np.testing.assert_array_equal(vy, 0.0)
        np.testing.assert_allclose(finite_diff[ok], 0.0, atol=1e-3)
    else:
        assert np.any(np.abs(vy) > 1e-3), "borular hareket etmiyor"
        np.testing.assert_allclose(finite_diff[ok], mean_vy[ok], atol=0.02)


# --- yalnızca sahte ortam --------------------------------------------------

def test_mock_level1_pipes_static():
    b = MockBackend(bolum=1)
    b.reset(seed=0)
    before = [p.gap_center for p in b.pipes]
    for _ in range(20):
        b.step(0)
    assert [p.gap_center for p in b.pipes[: len(before)]] == before
    assert all(p.vy == 0.0 for p in b.pipes)


def test_mock_level2_pipes_oscillate_within_amplitude():
    b = MockBackend(bolum=2)
    b.reset(seed=0)
    c = b.config
    p = b.pipes[0]
    centers = []
    for _ in range(int(1 / c.bolum2_frekans / c.dt)):  # bir tam periyot
        centers.append(p.gap_center)
        p.t += c.dt
    centers = np.array(centers)
    assert np.isclose(centers.max() - p.base_y, c.bolum2_genlik, atol=0.01)
    assert np.isclose(p.base_y - centers.min(), c.bolum2_genlik, atol=0.01)


def test_mock_level2_gap_stays_inside_screen():
    c = MockBackend().config
    half = c.boru_araligi / 2
    lo, hi = c.zemin_y + c.bosluk_kenar_payi + half, c.tavan_y - c.bosluk_kenar_payi - half
    for seed in range(50):
        b = MockBackend(bolum=2)
        b.reset(seed=seed)
        for p in b.pipes:
            assert lo <= p.base_y - p.genlik and p.base_y + p.genlik <= hi


def test_mock_level2_same_seed_same_motion():
    env = FlappyBirdEnv("mock", bolum=2)
    a = play_rule(env, 7, 400)
    b = play_rule(env, 7, 400)
    np.testing.assert_array_equal(a, b)


def test_mock_levels_differ_for_same_seed():
    a = play_rule(FlappyBirdEnv("mock", bolum=1), 7, 200)
    b = play_rule(FlappyBirdEnv("mock", bolum=2), 7, 200)
    assert not np.array_equal(a, b)


def test_mock_unknown_level_raises():
    with pytest.raises(ValueError):
        FlappyBirdEnv("mock", bolum=9)


def test_mock_no_snowball_defaults():
    env = FlappyBirdEnv("mock")
    obs, _ = env.reset(seed=0)
    assert obs[OBS_INDEX["kartopu_var"]] == 0.0
    assert obs[OBS_INDEX["kartopu_dy"]] == 0.0
    assert obs[OBS_INDEX["kartopu_dx"]] == env.backend.config.kartopu_yok_dx


@pytest.mark.parametrize("dim", [8, 10, 13])
def test_mock_can_emulate_older_contracts(dim):
    """v0.2 (8) ve v0.3a (10) derlemelerini taklit eder; ajanlar her boyutla çalışmalı."""
    env = FlappyBirdEnv(MockBackend(obs_dim=dim))
    obs, _ = env.reset(seed=0)
    assert env.obs_dim == dim and obs.shape == (dim,)
    obs, *_ = env.step(RuleAgent().act(obs))
    assert obs.shape == (dim,)
