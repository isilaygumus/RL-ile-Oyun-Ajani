"""Rastgele ve kural tabanlı taban çizgilerini birden fazla tohumla çalıştırır.

Her (ajan, tohum) çifti için N bölüm oynatır; tüm bölümleri tek CSV'ye,
tohum bazında ve genel özeti Markdown tabloya yazar.

    python scripts/run_baselines.py --backend unity --unity-exe <exe>
    python scripts/run_baselines.py --seeds 0 1 2 --episodes random=100 rule=30
    python scripts/run_baselines.py --bolum 2 --seeds 2000000 2000001 2000002   # test tohumlarında

Eğitilmiş yöntemlerle karşılaştırmak için (scripts/compare.py) taban çizgilerini
test tohumlarında (2 000 000 + koşu tohumu) çalıştırın.
"""

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from flappy_rl import FlappyBirdEnv, RandomAgent, RuleAgent
from flappy_rl.evaluation import run_episodes


def make_agent(name: str, seed: int, backend: str = "mock"):
    if name == "random":
        return RandomAgent(seed=seed)
    return RuleAgent(olcek=0.2 if backend == "unity" else 1.0)  # Unity gözlemleri 5'e bölünmüş


def mean_std(values) -> str:
    v = np.asarray(values, dtype=float)
    return f"{v.mean():.2f} ± {v.std(ddof=1) if len(v) > 1 else 0.0:.2f}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--episodes", nargs="+", default=["random=100", "rule=30"],
                   help="ajan=bölüm_sayısı çiftleri")
    p.add_argument("--max-steps", type=int, default=5_000)
    p.add_argument("--bolum", type=int, default=1, help="oyun bölümü (level)")
    p.add_argument("--backend", choices=["mock", "unity"], default="mock")
    p.add_argument("--unity-exe", default=None)
    p.add_argument("--out", default="results")
    args = p.parse_args()
    episodes = {k: int(v) for k, v in (e.split("=") for e in args.episodes)}

    kwargs = {"exe_path": args.unity_exe} if args.backend == "unity" else {}
    env = FlappyBirdEnv(args.backend, max_episode_steps=args.max_steps, bolum=args.bolum, **kwargs)
    rows = []
    t0 = time.perf_counter()
    try:
        for agent_name, n in episodes.items():
            for seed in args.seeds:
                t = time.perf_counter()
                for r in run_episodes(env, make_agent(agent_name, seed, args.backend), n, seed=seed):
                    rows.append({"agent": agent_name, "backend": args.backend, "bolum": args.bolum,
                                 "run_seed": seed, **r})
                print(f"{agent_name:6s} tohum={seed}: {n} bölüm, {time.perf_counter() - t:.0f} sn")
    finally:
        env.close()

    # bölüm başına "geçilen boru": Unity'de skor bilgisi yok, +1 ödüller sayılır
    for r in rows:
        if r["score"] is None:
            r["score"] = round(r["reward"] + (1 if r["terminated"] else 0))

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    stem = f"baselines_{args.backend}_bolum{args.bolum}_{datetime.now():%Y%m%d_%H%M%S}"
    with open(out / f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        f"Ortam: {args.backend}, bölüm sınırı: {args.max_steps} adım, tohumlar: {args.seeds}",
        "",
        "| Ajan | Tohum | Bölüm | Ödül | Geçilen boru | Bölüm uzunluğu | Sınıra ulaşma |",
        "|---|---|---|---|---|---|---|",
    ]
    for agent_name in episodes:
        groups = [(s, [r for r in rows if r["agent"] == agent_name and r["run_seed"] == s]) for s in args.seeds]
        groups.append(("tümü", [r for r in rows if r["agent"] == agent_name]))
        for seed, g in groups:
            lines.append(
                f"| {agent_name} | {seed} | {len(g)} | {mean_std([r['reward'] for r in g])} "
                f"| {mean_std([r['score'] for r in g])} | {mean_std([r['length'] for r in g])} "
                f"| %{100 * np.mean([r['truncated'] for r in g]):.0f} |"
            )
    table = "\n".join(lines)
    (out / f"{stem}.md").write_text(table + "\n", encoding="utf-8")
    (out / f"{stem}.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    print(f"\n{table}\n\nToplam {time.perf_counter() - t0:.0f} sn. Kaydedildi: {out / stem}.csv / .md")


if __name__ == "__main__":
    main()
