import numpy as np

from flappy_rl import FLAP, NOOP, OBS_DIM, OBS_INDEX, RandomAgent, RuleAgent


def make_obs(alt_dy, ust_dy):
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    obs[OBS_INDEX["boru1_alt_dy"]] = alt_dy
    obs[OBS_INDEX["boru1_ust_dy"]] = ust_dy
    return obs


def test_rule_agent_flaps_below_gap_center():
    # merkez kuşun 0.5 üstünde -> zıpla
    assert RuleAgent().act(make_obs(-0.8, 1.8)) == FLAP


def test_rule_agent_waits_above_gap_center():
    # merkez kuşun 0.5 altında -> bekle
    assert RuleAgent().act(make_obs(-1.8, 0.8)) == NOOP


def test_random_agent_is_seeded_and_valid():
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    r1, r2 = RandomAgent(seed=3), RandomAgent(seed=3)
    s1 = [r1.act(obs) for _ in range(100)]
    s2 = [r2.act(obs) for _ in range(100)]
    assert s1 == s2
    assert set(s1) == {NOOP, FLAP}
