"""Bölüm (level) testleri: hareketli borular ve gözlem sözleşmesi v2.

Ortak testler hem sahte ortamda hem gerçek oyunda çalışır:
    pytest tests/test_levels.py                                   # sahte ortam
    pytest tests/test_levels.py --backend unity --unity-exe <exe> --bolum 2
Gerçek oyunda boru_vy gözlemi olmayan derlemelerde (v0.2) ilgili testler atlanır.
"""

import numpy as np
import pytest

from flappy_rl import FLAP, NOOP, OBS_INDEX, FlappyBirdEnv, RuleAgent
from flappy_rl.backends.mock import MockBackend, MockConfig, Snowball
from flappy_rl.evaluation import run_episodes

DT = 0.02  # Unity Time.fixedDeltaTime; her step bir FixedUpdate
Y, UST, DX = OBS_INDEX["kus_y"], OBS_INDEX["boru1_ust_dy"], OBS_INDEX["boru1_dx"]
VY = OBS_INDEX["boru1_vy"]
KX, KY, KV = OBS_INDEX["kartopu_dx"], OBS_INDEX["kartopu_dy"], OBS_INDEX["kartopu_var"]
HAREKETLI_BORU_BOLUMLERI = {2}   # sözleşme v2, 3. bölüm: kar topu + sabit borular (öneri)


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
    """Sözleşme: boru_vy, boşluk konumunun zamana göre türevi olmalı; sabit borulu bölümlerde 0."""
    if env.obs_dim <= VY:
        pytest.skip(f"bu derleme boru_vy göndermiyor (gözlem {env.obs_dim})")
    traj = play_rule(env, seed=4, n_steps=800)
    ok, top = same_pipe_steps(traj)
    assert ok.sum() > 50, "karşılaştırılacak yeterli adım yok"

    vy = traj[:, VY]
    finite_diff = (top[1:] - top[:-1]) / DT
    mean_vy = (vy[1:] + vy[:-1]) / 2
    if bolum not in HAREKETLI_BORU_BOLUMLERI:
        np.testing.assert_array_equal(vy, 0.0)
        np.testing.assert_allclose(finite_diff[ok], 0.0, atol=1e-3)
    else:
        assert np.any(np.abs(vy) > 1e-3), "borular hareket etmiyor"
        np.testing.assert_allclose(finite_diff[ok], mean_vy[ok], atol=0.02)


def test_snowball_contract(env, bolum, backend_name):
    """Sözleşme: kar topu yalnızca 3. bölümde; borularla aynı hızda gider; yokken varsayılan değerler."""
    if env.obs_dim <= KV:
        pytest.skip(f"bu derleme kar topu göndermiyor (gözlem {env.obs_dim})")
    traj = play_rule(env, seed=8, n_steps=1500)
    var = traj[:, KV]
    absent_dx = env.backend.config.kartopu_yok_dx if backend_name == "mock" else 1.0
    absent = var < 0.5
    np.testing.assert_allclose(traj[absent, KX], absent_dx)
    np.testing.assert_allclose(traj[absent, KY], 0.0)
    if bolum != 3:
        assert not np.any(var > 0.5), f"{bolum}. bölümde kar topu görüldü"
        return
    assert np.any(var > 0.5), "3. bölümde hiç kar topu görülmedi"
    # aynı kar topu ve aynı boru ardışık adımlarda izleniyorsa ikisinin dx'i aynı hızla azalmalı
       
    kx_lim = 0.999 if backend_name == "unity" else np.inf
    both = (var[1:] > 0.5) & (var[:-1] > 0.5) & (traj[1:, KX] < traj[:-1, KX]) \
        & (traj[1:, DX] < traj[:-1, DX]) & (traj[1:, DX] < 0.999) \
        & (traj[:-1, KX] < kx_lim)
    assert both.sum() > 20

    kx = np.diff(traj[:, KX])[both]
    dx = np.diff(traj[:, DX])[both]
    np.testing.assert_allclose(kx, np.median(kx), atol=1e-4)
    assert np.median(kx) <= np.median(dx) + 1e-4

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


def run_level(bolum, seed, n_steps=600):
    """Kural ajanıyla oynar; görülen tüm boru ve kar topu nesnelerini döndürür."""
    b = MockBackend(bolum=bolum)
    obs, _ = b.reset(seed=seed)
    pipes, balls = {id(p): p for p in b.pipes}, {id(s): s for s in b.snowballs}
    agent = RuleAgent()
    for _ in range(n_steps):
        obs, _, terminated, _, _ = b.step(agent.act(obs))
        pipes.update({id(p): p for p in b.pipes})
        balls.update({id(s): s for s in b.snowballs})
        if terminated:
            break
    return b, list(pipes.values()), list(balls.values())


def test_mock_level3_pipe_sequence_same_as_level1():
    """Kar topu ayrı RNG kullanır: aynı tohumda borular 1. bölümle aynı olmalı."""
    b1, b3 = MockBackend(bolum=1), MockBackend(bolum=3)
    b1.reset(seed=12)
    b3.reset(seed=12)
    for _ in range(300):
        b1.step(NOOP if b1.bird_y > 0 else FLAP)
        b3.step(NOOP if b3.bird_y > 0 else FLAP)
    assert [p.base_y for p in b1.pipes] == [p.base_y for p in b3.pipes]
    assert len(b3.snowballs) > 0 and len(b1.snowballs) == 0


def test_mock_level3_same_seed_same_snowballs():
    a = MockBackend(bolum=3)
    b = MockBackend(bolum=3)
    a.reset(seed=4)
    b.reset(seed=4)
    assert [(s.x, s.y) for s in a.snowballs] == [(s.x, s.y) for s in b.snowballs]
    c = MockBackend(bolum=3)
    c.reset(seed=5)
    assert [(s.x, s.y) for s in a.snowballs] != [(s.x, s.y) for s in c.snowballs]


def test_mock_level3_snowballs_never_overlap_pipes():
    c = MockConfig()
    for seed in range(30):
        b = MockBackend(bolum=3)
        b.reset(seed=seed)
        for _ in range(400):
            b.step(NOOP if b.bird_y > 0 else FLAP)
            for s in b.snowballs:
                if abs(s.x - c.kus_x) > 1.0:
                    continue
                for p in b.pipes:
                    assert abs(s.x - p.x) >= c.boru_yari_genislik + s.r


def test_mock_level3_spawn_probability():
    n_slots = n_balls = 0
    for seed in range(2000):  # 4000 deneme: std ~0.008 (200 tohum tek başına 0.415 verebiliyor)
        b = MockBackend(bolum=3)
        b.reset(seed=seed)
        n_slots += len(b.pipes)
        n_balls += len(b.snowballs)
    assert abs(n_balls / n_slots - MockConfig().kartopu_olasilik) < 0.03


def test_mock_snowball_collision_ends_episode():
    b = MockBackend(bolum=3)
    b.reset(seed=0)
    c = b.config
    b.snowballs = [Snowball(x=c.kus_x + 0.05, y=b.bird_y, r=c.kartopu_yaricap)]
    _, reward, terminated, _, info = b.step(FLAP)
    assert terminated and info["crash"] == "kartopu"
    assert reward == c.odul_carpisma


def test_mock_snowball_observation_is_nearest_ahead():
    b = MockBackend(bolum=3)
    b.reset(seed=0)
    c = b.config
    behind = Snowball(x=c.kus_x - 2.0, y=1.0, r=c.kartopu_yaricap)   # geçildi, sayılmaz
    near = Snowball(x=c.kus_x + 1.5, y=0.7, r=c.kartopu_yaricap)
    far = Snowball(x=c.kus_x + 3.5, y=-1.0, r=c.kartopu_yaricap)
    b.snowballs = [far, behind, near]
    obs = b._obs()
    assert obs[KV] == 1.0
    assert np.isclose(obs[KX], near.x - c.kus_x) and np.isclose(obs[KY], near.y - b.bird_y)


def test_rule_agent_dodges_snowball_in_its_path():
    obs = np.zeros(13, dtype=np.float32)
    obs[OBS_INDEX["boru1_ust_dy"]], obs[OBS_INDEX["boru1_alt_dy"]] = 1.3, -1.3   # boşluk merkezi tam hizada
    # Kuş [hedef - 0.1, hedef + 0.9] bandında salınır; pay = 0.65.
    obs[KX], obs[KY], obs[KV] = 0.5, 0.6, 1.0      # top önde, 0.6 yukarıda: üstten 1.35, alttan 0.95 kaydırma
    assert RuleAgent(kartopu=False).act(obs) == NOOP      # kaçınmasız: hedef 0, zıplamaz
    assert RuleAgent().act(obs) == NOOP                    # alttan geçmek daha yakın: hedef -0.95, zıplama
    obs[KY] = -0.3                                         # top 0.3 aşağıda: üstten 0.45, alttan 1.85
    assert RuleAgent().act(obs) == FLAP                    # üstünden geç: hedef +0.45, zıpla
    obs[KX] = 3.0                                          # top uzakta: kaçınma yok
    assert RuleAgent().act(obs) == NOOP


def test_rule_agent_avoidance_improves_level3():
    env = FlappyBirdEnv("mock", bolum=3, max_episode_steps=3000)
    plain = np.mean([r["score"] for r in run_episodes(env, RuleAgent(kartopu=False), 30, seed=0)])
    dodge = np.mean([r["score"] for r in run_episodes(env, RuleAgent(), 30, seed=0)])
    assert dodge > plain


def test_rule_agent_avoidance_does_not_change_levels_1_2():
    for bolum in (1, 2):
        env = FlappyBirdEnv("mock", bolum=bolum, max_episode_steps=1000)
        a = [r["score"] for r in run_episodes(env, RuleAgent(kartopu=False), 5, seed=0)]
        b = [r["score"] for r in run_episodes(env, RuleAgent(), 5, seed=0)]
        assert a == b


@pytest.mark.parametrize("dim", [8, 10, 13])
def test_mock_can_emulate_older_contracts(dim):
    """v0.2 (8) ve v0.3a (10) derlemelerini taklit eder; ajanlar her boyutla çalışmalı."""
    env = FlappyBirdEnv(MockBackend(obs_dim=dim))
    obs, _ = env.reset(seed=0)
    assert env.obs_dim == dim and obs.shape == (dim,)
    obs, *_ = env.step(RuleAgent().act(obs))
    assert obs.shape == (dim,)
