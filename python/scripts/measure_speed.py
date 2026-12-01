"""Ortamın saniyede kaç adım ürettiğini ölçer ve tüm deneylerin süresini tahmin eder.

İP1 görevi: "Adım/saniye ölç, toplam eğitim süresini hesapla".
Ajan hesabı süreye katılmasın diye ucuz taban çizgisi ajanları kullanılır:
rastgele ajan çok sık reset yapar (kısa bölümler), kural tabanlı ajan neredeyse
hiç reset yapmaz (uzun bölümler). Gerçek eğitim ikisinin arasında kalır;
tahmin için daha yavaş olanı (temkinli) kullanılır.
Her zaman ölçeği için ortam bir kez açılır (açılış süresi ayrıca ölçülür),
sonra --repeats kez --steps adım çalıştırılır; bölüm bitince reset yapılır
(reset süresi de ölçüme dahildir, gerçek eğitimdeki gibi).

    python scripts/measure_speed.py --backend unity --unity-exe <derleme>
    python scripts/measure_speed.py --backend unity --unity-exe <derleme> --time-scales 20 50 100
"""

import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from flappy_rl import FlappyBirdEnv, RandomAgent, RuleAgent

# Öneri, Yöntem: ana deneyler 3 yöntem x 10 tohum = 30, ablasyonlar 15 + 10 = 25,
# hiperparametre ayarlama yaklaşık 30 koşu -> toplam yaklaşık 85 koşu
RUNS = {"ana deneyler (3 yöntem x 10 tohum)": 30,
        "ablasyon (3x5 + 2x5)": 25,
        "hiperparametre ayarlama": 30}
BUDGET = 1_000_000          # koşu başına eğitim adımı
EVAL_EPISODES = 100         # koşu sonunda değerlendirme bölümü
MAX_EP_STEPS = 10_000       # bölüm sınırı


def measure(env, n_steps: int, seed: int, agent_name: str = "rule") -> tuple[float, int]:
    agent = RuleAgent() if agent_name == "rule" else RandomAgent(seed=seed)
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=int(rng.integers(2**24)))
    episodes = 0
    t0 = time.perf_counter()
    for _ in range(n_steps):
        obs, _, term, trunc, _ = env.step(agent.act(obs))
        if term or trunc:
            episodes += 1
            obs, _ = env.reset(seed=int(rng.integers(2**24)))
    return n_steps / (time.perf_counter() - t0), episodes


def hms(seconds: float) -> str:
    h, m = divmod(int(round(seconds / 60)), 60)
    return f"{h} sa {m:02d} dk"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["mock", "unity"], default="mock")
    p.add_argument("--unity-exe", default=None)
    p.add_argument("--time-scales", type=float, nargs="+", default=[20.0])
    p.add_argument("--steps", type=int, default=20_000, help="tekrar başına adım")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--parallel", type=int, default=1, help="aynı anda çalışacak koşu sayısı (tahmin için)")
    p.add_argument("--out", default="results")
    args = p.parse_args()

    results = []
    for ts in args.time_scales:
        kwargs = {"exe_path": args.unity_exe, "time_scale": ts} if args.backend == "unity" else {}
        t0 = time.perf_counter()
        env = FlappyBirdEnv(args.backend, max_episode_steps=MAX_EP_STEPS, **kwargs)
        startup = time.perf_counter() - t0
        try:
            measure(env, 1_000, seed=999)   # ısınma
            for agent_name in ("random", "rule"):
                rates = []
                for r in range(args.repeats):
                    rate, n_ep = measure(env, args.steps, seed=r, agent_name=agent_name)
                    rates.append(rate)
                    print(f"zaman ölçeği {ts:g}, {agent_name:6s}: tekrar {r + 1}/{args.repeats}: "
                          f"{rate:,.0f} adım/sn ({n_ep} bölüm)", flush=True)
                rates = np.array(rates)
                results.append({"time_scale": ts, "agent": agent_name, "startup_s": round(startup, 1),
                                "steps_per_s_mean": float(rates.mean()),
                                "steps_per_s_std": float(rates.std(ddof=1)) if len(rates) > 1 else 0.0,
                                "steps_per_s_all": [round(float(x), 1) for x in rates]})
        finally:
            env.close()

    print("\n=== Ölçüm ===")
    print(f"Ortam: {args.backend}, makine: {platform.system()} {platform.machine()}, "
          f"tekrar başına {args.steps:,} adım x {args.repeats}")
    for r in results:
        print(f"zaman ölçeği {r['time_scale']:g}, {r['agent']:6s}: {r['steps_per_s_mean']:,.0f} ± {r['steps_per_s_std']:,.0f} adım/sn "
              f"(açılış {r['startup_s']} sn)")

    first_ts = [r for r in results if r["time_scale"] == results[0]["time_scale"]]
    best = min(first_ts, key=lambda r: r["steps_per_s_mean"])   # temkinli: yavaş olan
    rate = best["steps_per_s_mean"]
    n_runs = sum(RUNS.values())
    train_s = BUDGET / rate + best["startup_s"]
    # değerlendirme: en kötü durumda her bölüm sınıra kadar sürer
    eval_worst = EVAL_EPISODES * MAX_EP_STEPS / rate
    print(f"\n=== Tahmin (zaman ölçeği {best['time_scale']:g}, {best['agent']} ajan hızı {rate:,.0f} adım/sn, "
          f"{args.parallel} paralel) ===")
    print(f"1 koşu eğitimi ({BUDGET:,} adım): {hms(train_s)}")
    print(f"1 koşu son değerlendirmesi ({EVAL_EPISODES} bölüm): en iyi durumda birkaç dakika, "
          f"en kötü durumda (her bölüm {MAX_EP_STEPS:,} adım) {hms(eval_worst)}")
    for name, n in RUNS.items():
        print(f"  {name}: {n} koşu -> {hms(n * train_s / args.parallel)}")
    total_min = n_runs * train_s / args.parallel
    total_max = n_runs * (train_s + eval_worst) / args.parallel
    print(f"TOPLAM {n_runs} koşu: yalnız eğitim {hms(total_min)}, "
          f"değerlendirme dahil en kötü durum {hms(total_max)}")

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    path = out / f"speed_{args.backend}_{datetime.now():%Y%m%d_%H%M%S}.json"
    path.write_text(json.dumps({"args": vars(args), "machine": f"{platform.system()} {platform.machine()}",
                                "results": results, "runs": RUNS,
                                "estimate_hours": {"train_only": total_min / 3600,
                                                   "with_worst_case_eval": total_max / 3600}},
                               indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nKaydedildi: {path}")


if __name__ == "__main__":
    main()
