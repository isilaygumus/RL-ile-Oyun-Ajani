"""scripts/compare.py ve flappy_rl/results.py: ortak sonuç formatı okunup doğru birleştiriliyor mu?"""

import csv
import json
import sys
from pathlib import Path

import pytest

from flappy_rl import FlappyBirdEnv, RuleAgent
from flappy_rl.evaluation import run_episodes
from flappy_rl.results import evaluate_agent, load_runs, run_stem, score_summary, write_run

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import compare  # noqa: E402


def fake_test(score):
    return {"episodes": 10, "score_mean": score, "score_std": 1.0, "score_median": score,
            "success_rate": score / 100, "length_mean": 100.0}


def write_fake_run(out, method, bolum, seed, final_score, best_score):
    curve = [{"step": s, "eval_score_mean": final_score * s / 1000, "eval_score_std": 1.0,
              "eval_success_rate": 0.0} for s in (0, 500, 1000)]
    stem = run_stem(out, method, "mock", bolum, seed)
    stem = stem.with_name(stem.name + f"_{method}{seed}")  # aynı saniyede yazılınca ad çakışmasın
    write_run(stem, curve, {"method": method, "backend": "mock", "bolum": bolum, "seed": seed, "args": {},
                            "test_final": fake_test(final_score), "test_best": fake_test(best_score)})


@pytest.fixture
def results_dir(tmp_path):
    for seed, (fin, best) in enumerate([(10, 12), (20, 22)]):
        write_fake_run(tmp_path, "dqn", 1, seed, fin, best)
    write_fake_run(tmp_path, "ppo", 1, 0, 30, 31)
    write_fake_run(tmp_path, "dqn", 2, 0, 5, 6)

    # Mina'nın mevcut train_qlearning.py formatı: method/bolum/seed yalnızca dosya adında ve args'ta
    stem = tmp_path / "qlearning_mock_seed0_20261201_120000"
    Path(f"{stem}_summary.json").write_text(json.dumps({
        "args": {"backend": "mock", "seed": 0}, "test_final": fake_test(40), "test_best": fake_test(44)}))
    with open(f"{stem}_curve.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", "eval_score_mean", "eval_score_std", "eval_success_rate"])
        w.writeheader()
        w.writerows([{"step": 0, "eval_score_mean": 0, "eval_score_std": 0, "eval_success_rate": 0},
                     {"step": 800, "eval_score_mean": 40, "eval_score_std": 2, "eval_success_rate": 0.1}])

    # run_baselines.py formatı
    rows = []
    for seed, score in ((0, 2), (1, 4)):
        for ep in range(3):
            rows.append({"agent": "rule", "backend": "mock", "bolum": 1, "run_seed": seed, "episode": ep,
                         "seed": seed, "reward": score, "length": 50, "score": score,
                         "terminated": True, "truncated": False, "crash": "boru"})
    with open(tmp_path / "baselines_mock_bolum1_20261214_120000.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return tmp_path


def by_key(table):
    return {(t["bolum"], t["method"]): t for t in table}


def test_aggregate_best_and_final(results_dir):
    best = by_key(compare.aggregate(load_runs([results_dir], "best")))
    final = by_key(compare.aggregate(load_runs([results_dir], "final")))
    assert best[(1, "dqn")]["kosu"] == 2
    assert best[(1, "dqn")]["skor_ort"] == pytest.approx(17.0)          # (12 + 22) / 2
    assert best[(1, "dqn")]["skor_std"] == pytest.approx(7.0711, abs=1e-3)
    assert final[(1, "dqn")]["skor_ort"] == pytest.approx(15.0)
    assert best[(2, "dqn")]["kosu"] == 1 and best[(2, "dqn")]["skor_std"] == 0.0


def test_reads_mina_qlearning_format(results_dir):
    t = by_key(compare.aggregate(load_runs([results_dir], "best")))[(1, "qlearning")]
    assert t["skor_ort"] == 44 and t["backend"] == "mock"


def test_reads_baselines(results_dir):
    t = by_key(compare.aggregate(load_runs([results_dir])))[(1, "rule")]
    assert t["kosu"] == 2 and t["skor_ort"] == pytest.approx(3.0)


def test_method_order_in_table(results_dir):
    methods = [t["method"] for t in compare.aggregate(load_runs([results_dir])) if t["bolum"] == 1]
    assert methods == ["rule", "qlearning", "dqn", "ppo"]


def test_outputs_written(results_dir, tmp_path):
    out = str(tmp_path / "rapor" / "k")
    Path(out).parent.mkdir()
    runs = load_runs([results_dir])
    table = compare.aggregate(runs)
    md = compare.write_table(table, out, "best")
    assert "| DQN | 2 (0 1) |" in md and "mock, 2. bölüm" in md
    for f in compare.plot(runs, table, out):
        assert Path(f).stat().st_size > 1000


def test_write_run_requires_keys(tmp_path):
    with pytest.raises(ValueError):
        write_run(tmp_path / "x", [], {"method": "dqn"})


def test_score_summary_counts_pipes_from_unity_rewards():
    # Unity: skor yok; 3 boru + çarpışma = ödül 2, 5 boru + sınır = ödül 5
    rows = [{"score": None, "reward": 2.0, "terminated": True, "truncated": False, "length": 10},
            {"score": None, "reward": 5.0, "terminated": False, "truncated": True, "length": 20}]
    s = score_summary(rows)
    assert s["score_mean"] == 4.0 and s["truncated_rate"] == 0.5


def test_evaluate_agent_matches_run_episodes():
    env = FlappyBirdEnv("mock", max_episode_steps=300)
    s = evaluate_agent(env, RuleAgent(), 3, seed=5)
    assert s == score_summary(run_episodes(env, RuleAgent(), 3, seed=5))
