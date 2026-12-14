"""Ortak sonuç formatı: tüm yöntemler bunu yazar, scripts/compare.py bunu okur.

Her eğitim koşusu aynı önekle (stem) iki dosya yazar:

  {stem}_curve.csv     öğrenme eğrisi, her doğrulama anı bir satır. Zorunlu sütunlar:
                       step, eval_score_mean, eval_score_std, eval_success_rate
                       (ek sütunlar serbest: epsilon, seconds, is_best, ...)
  {stem}_summary.json  {"method", "backend", "bolum", "seed", "args",
                        "test_final": score_summary(...), "test_best": score_summary(...), ...}

  stem = results/{method}_{backend}_bolum{bolum}_seed{seed}_{YYYYmmdd_HHMMSS}

Mina'nın train_qlearning.py çıktıları da okunur: method dosya adından ("qlearning"),
bolum argümanlarda yoksa 1 kabul edilir.

Test her zaman ŞEKİLLENDİRİLMEMİŞ ödülle yapılmalıdır: değerlendirme ortamını
RewardShaping ile sarmayın (skor, Unity'de ödüllerden hesaplanır).
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from .evaluation import run_episodes

SUCCESS_THRESHOLD = 50          # "başarılı bölüm": en az 50 boru (Mina ile aynı)
VALIDATION_SEED_START = 1_000_000
TEST_SEED_START = 2_000_000


# --- yazma ------------------------------------------------------------------

def episode_score(row: dict) -> int:
    """Geçilen boru sayısı. Unity skor bilgisi vermez: +1 ödüller sayılır, çarpışmanın -1'i geri eklenir."""
    if row.get("score") is not None:
        return int(row["score"])
    return int(round(row["reward"] + (1 if row["terminated"] else 0)))


def score_summary(rows: list[dict]) -> dict:
    scores = np.array([episode_score(r) for r in rows], dtype=float)
    lengths = np.array([r["length"] for r in rows], dtype=float)
    return {
        "episodes": len(rows),
        "score_mean": float(scores.mean()),
        "score_std": float(scores.std(ddof=1)) if len(scores) > 1 else 0.0,
        "score_median": float(np.median(scores)),
        "success_rate": float(np.mean(scores >= SUCCESS_THRESHOLD)),
        "length_mean": float(lengths.mean()),
        "reward_mean": float(np.mean([r["reward"] for r in rows])),
        "truncated_rate": float(np.mean([r["truncated"] for r in rows])),
    }


def evaluate_agent(env, agent, n_episodes: int, seed: int) -> dict:
    """agent.act(obs) ile n bölüm oynar ve score_summary döndürür (keşfi kapatmak çağıranın işi)."""
    return score_summary(run_episodes(env, agent, n_episodes, seed=seed))


def run_stem(out: str | Path, method: str, backend: str, bolum: int, seed: int) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    return out / f"{method}_{backend}_bolum{bolum}_seed{seed}_{datetime.now():%Y%m%d_%H%M%S}"


def write_run(stem: str | Path, curve: list[dict], summary: dict) -> None:
    for key in ("method", "backend", "bolum", "seed", "test_final", "test_best"):
        if key not in summary:
            raise ValueError(f"summary'de '{key}' eksik (bkz. flappy_rl/results.py)")
    if curve:
        with open(f"{stem}_curve.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(curve[0].keys()))
            w.writeheader()
            w.writerows(curve)
    Path(f"{stem}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


# --- okuma ------------------------------------------------------------------

@dataclass
class Run:
    method: str
    backend: str
    bolum: int
    seed: int
    test: dict                       # seçilen test özeti (final ya da best)
    curve: list[dict] = field(default_factory=list)
    source: str = ""


def _read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def load_training_run(summary_path: Path, which: str = "best") -> Run:
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    args = s.get("args", {})
    method = s.get("method") or summary_path.name.split("_")[0]
    test = s.get(f"test_{which}") or s.get("test_final")
    curve_path = Path(str(summary_path).replace("_summary.json", "_curve.csv"))
    return Run(
        method=method,
        backend=s.get("backend") or args.get("backend", "?"),
        bolum=int(s.get("bolum", args.get("bolum", 1))),
        seed=int(s.get("seed", args.get("seed", 0))),
        test=test,
        curve=_read_csv(curve_path) if curve_path.exists() else [],
        source=str(summary_path),
    )


def load_baseline_runs(csv_path: Path) -> list[Run]:
    """scripts/run_baselines.py çıktısı: her (ajan, tohum) bir koşu sayılır."""
    rows = _read_csv(csv_path)
    m = re.match(r"baselines_([a-z]+)_", csv_path.name)
    backend_from_name = m.group(1) if m else "?"
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        for k in ("terminated", "truncated"):
            r[k] = str(r[k]) == "True"
        r["score"] = None if r.get("score") in ("", None) else r["score"]
        key = (r["agent"], r.get("backend", backend_from_name), int(r.get("bolum", 1)), int(r["run_seed"]))
        groups.setdefault(key, []).append(r)
    return [Run(method=a, backend=b, bolum=lv, seed=sd, test=score_summary(g), source=str(csv_path))
            for (a, b, lv, sd), g in groups.items()]


def load_runs(paths: list[str | Path], which: str = "best") -> list[Run]:
    files: list[Path] = []
    for p in map(Path, paths):
        files += sorted(p.rglob("*")) if p.is_dir() else [p]
    runs: list[Run] = []
    for f in files:
        if f.name.endswith("_summary.json"):
            runs.append(load_training_run(f, which))
        elif f.name.startswith("baselines_") and f.suffix == ".csv":
            runs += load_baseline_runs(f)
    return runs
