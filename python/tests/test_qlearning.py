"""Q-öğrenme ajanının birim testleri (Unity gerektirmez)."""
import numpy as np

from flappy_rl import FlappyBirdEnv
from flappy_rl.obs import OBS_DIM, OBS_INDEX
from flappy_rl.qlearning import BINS_MOCK, QLearningAgent

BINS = {"kus_hiz": (-1.0, 1.0), "boru1_dx": (0.0, 1.0), "boru1_alt_dy": (-1.0, 1.0)}


def obs_with(hiz=0.0, dx=0.5, alt=0.0):
    o = np.zeros(OBS_DIM, dtype=np.float32)
    o[OBS_INDEX["kus_hiz"]], o[OBS_INDEX["boru1_dx"]], o[OBS_INDEX["boru1_alt_dy"]] = hiz, dx, alt
    return o


def test_state_bins_and_clipping():
    a = QLearningAgent(bins=BINS, n_bins=10)
    assert a.state(obs_with(-1.0, 0.0, -1.0)) == (0, 0, 0)
    assert a.state(obs_with(0.99, 0.99, 0.99)) == (9, 9, 9)
    assert a.state(obs_with(5.0, -3.0, 7.0)) == (9, 0, 9)   # aralık dışı -> uç kutu


def test_update_rule():
    a = QLearningAgent(bins=BINS, alpha=0.5, gamma=0.9)
    s, s2 = obs_with(0.0), obs_with(0.5)
    a.q[a.state(s2)] = [2.0, 4.0]
    a.learn(s, 1, 1.0, s2, terminated=False)
    assert np.isclose(a.q[a.state(s) + (1,)], 0.5 * (1.0 + 0.9 * 4.0))


def test_terminal_does_not_bootstrap():
    a = QLearningAgent(bins=BINS, alpha=1.0, gamma=0.9)
    s, s2 = obs_with(0.0), obs_with(0.5)
    a.q[a.state(s2)] = [100.0, 100.0]
    a.learn(s, 0, -1.0, s2, terminated=True)
    assert np.isclose(a.q[a.state(s) + (0,)], -1.0)


def test_epsilon_decays_linearly_and_greedy_is_zero():
    a = QLearningAgent(bins=BINS, eps_start=1.0, eps_end=0.0, eps_decay_steps=100)
    assert a.epsilon == 1.0
    a.steps = 50
    assert np.isclose(a.epsilon, 0.5)
    a.steps = 1000
    assert a.epsilon == 0.0
    a.steps, a.greedy = 0, True
    assert a.epsilon == 0.0


def test_save_load_roundtrip(tmp_path):
    a = QLearningAgent(bins=BINS, seed=3)
    a.q[...] = np.random.default_rng(0).normal(size=a.q.shape)
    a.save(tmp_path / "q")
    b = QLearningAgent.load(tmp_path / "q")
    assert np.array_equal(a.q, b.q) and b.greedy and b.n_bins == a.n_bins


def test_training_is_reproducible_on_mock():
    def run(seed):
        env = FlappyBirdEnv("mock", max_episode_steps=2000)
        a = QLearningAgent(bins=BINS_MOCK, seed=seed)
        rng = np.random.default_rng(seed)
        for _ in range(20):
            obs, _ = env.reset(seed=int(rng.integers(0, 2**24)))
            done = False
            while not done:
                act = a.act(obs)
                obs2, r, term, trunc, _ = env.step(act)
                a.learn(obs, act, r, obs2, term)
                obs, done = obs2, term or trunc
        return a.q
    assert np.array_equal(run(1), run(1))
    assert not np.array_equal(run(1), run(2))


def test_greedy_act_does_not_touch_rng():
    a = QLearningAgent(bins=BINS, seed=5)
    before = a.rng.bit_generator.state
    a.greedy = True
    for v in np.linspace(-1, 1, 20):
        a.act(obs_with(v, 0.5, -v))
    assert a.rng.bit_generator.state == before


def test_feature_sets_add_dimensions_and_roundtrip(tmp_path):
    from flappy_rl.qlearning import BINS_UNITY, default_features
    assert default_features(1) == ("kus_hiz", "boru1_dx", "boru1_alt_dy")
    assert "boru1_vy" in default_features(2)
    assert "kartopu_dx" in default_features(3) and "kartopu_dy" in default_features(3)
    a = QLearningAgent(bins=BINS_UNITY, n_bins=8, features=default_features(3), seed=0)
    assert a.q.shape == (8, 8, 8, 3, 3, 2)
    o = obs_with(0.0, 0.5, 0.0)
    o[OBS_INDEX["kartopu_dx"]] = 1.0          # kar topu yok -> en uzak kutu
    assert a.state(o)[3] == 2
    o[OBS_INDEX["kartopu_dx"]] = 0.05         # yakın kar topu -> ilk kutu
    assert a.state(o)[3] == 0
    a.q[a.state(o)] = [0.0, 1.0]
    a.save(tmp_path / "m")
    b = QLearningAgent.load(tmp_path / "m")
    assert b.features == a.features and b.q.shape == a.q.shape and b.act(o) == 1


def test_old_saved_models_still_load(tmp_path):
    import json
    a = QLearningAgent(bins=BINS, n_bins=6, seed=0)
    a.save(tmp_path / "eski")
    cfg = json.loads((tmp_path / "eski.json").read_text())
    cfg.pop("features")                        # eski kayıtlarda alan yoktu
    (tmp_path / "eski.json").write_text(json.dumps(cfg))
    assert QLearningAgent.load(tmp_path / "eski").features == ("kus_hiz", "boru1_dx", "boru1_alt_dy")
