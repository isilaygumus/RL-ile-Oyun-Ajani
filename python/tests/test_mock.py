"""Yalnızca sahte ortamın iç mantığını test eder."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from flappy_rl import FLAP, NOOP, OBS_INDEX, FlappyBirdEnv, RandomAgent, RuleAgent
from flappy_rl.backends.mock import MockBackend, Pipe
from flappy_rl.evaluation import run_episodes, summarize


@pytest.mark.filterwarnings("ignore:.*Box observation space.*infinity")
def test_gymnasium_env_checker():
    check_env(FlappyBirdEnv("mock"), skip_render_check=True)


def test_always_flap_hits_ceiling():
    env = FlappyBirdEnv("mock")
    env.reset(seed=0)
    terminated = False
    while not terminated:
        _, _, terminated, _, info = env.step(FLAP)
    assert info["crash"] == "tavan"


def test_pipe_collision_ends_episode():
    b = MockBackend()
    b.reset(seed=0)
    c = b.config
    # boşluğu kuşun çok üstüne koy, boruyu kuşun hemen önüne al
    b.pipes = [Pipe(x=c.kus_x + 0.1, gap_center=b.bird_y + 3.0)]
    _, reward, terminated, _, info = b.step(NOOP)
    assert terminated and info["crash"] == "boru"
    assert reward == c.odul_carpisma


def test_passing_pipe_gives_reward_and_score():
    b = MockBackend()
    b.reset(seed=0)
    c = b.config
    # boruyu kuşun hemen arkasına, boşluğu kuşun hizasına koy
    edge = c.kus_x - c.kus_yaricap - c.boru_yari_genislik
    b.pipes = [Pipe(x=edge + 0.01, gap_center=b.bird_y), Pipe(x=edge + c.boru_mesafesi, gap_center=0.0)]
    _, reward, terminated, _, info = b.step(FLAP)
    assert not terminated
    assert info["score"] == 1
    assert reward > c.odul_boru


def test_observation_matches_state():
    b = MockBackend()
    obs, _ = b.reset(seed=5)
    c = b.config
    p = b.pipes[0]
    assert obs[OBS_INDEX["kus_y"]] == np.float32(b.bird_y)
    assert np.isclose(obs[OBS_INDEX["boru1_dx"]], p.x - c.kus_x)
    assert np.isclose(obs[OBS_INDEX["boru1_alt_dy"]], p.gap_center - c.boru_araligi / 2 - b.bird_y)
    assert np.isclose(obs[OBS_INDEX["boru1_ust_dy"]], p.gap_center + c.boru_araligi / 2 - b.bird_y)
    assert obs[OBS_INDEX["boru2_dx"]] > obs[OBS_INDEX["boru1_dx"]]


def test_rule_agent_beats_random():
    env = FlappyBirdEnv("mock", max_episode_steps=3_000)
    rand = summarize(run_episodes(env, RandomAgent(seed=0), 20, seed=0))
    rule = summarize(run_episodes(env, RuleAgent(), 20, seed=0))
    assert rule["score_mean"] > rand["score_mean"] + 5
