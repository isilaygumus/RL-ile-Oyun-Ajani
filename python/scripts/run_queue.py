"""Gece eğitim kuyruğu: eğitimleri sırayla çalıştırır, Mac'te ve Windows'ta aynı şekilde.

Her iş bitince sıradakine geçer; biri hata verirse not alır ve devam eder. Kuyruk
çalıştığı sürece bilgisayarın uykuya geçmesi engellenir (Mac: caffeinate, Windows:
SetThreadExecutionState). Kapağı kapatmayın, şarjı takılı bırakın.

Örnekler (python klasöründe çalıştırın):

    # 2. bölüm, 3 tohum, üç yöntem (her tohum için Q-öğrenme -> PPO -> DQN)
    python scripts/run_queue.py --exe <oyun> --bolum 2 --seeds 0 1 2

    # yalnızca ek tohumlar
    python scripts/run_queue.py --exe <oyun> --bolum 1 2 3 --seeds 3 4

    # ablasyon: 3. bölüm, kar topu gözlemleri gizli
    python scripts/run_queue.py --exe <oyun> --bolum 3 --seeds 0 1 2 --ablasyon kartopu

    # saat 21:00'de başla; ne çalışacağını görmek için --dry-run
    python scripts/run_queue.py --exe <oyun> --bolum 2 --seeds 0 1 2 --start-at 21:00 --dry-run

Oyun yolu: Mac'te .../FlappyBird_v0.4_mac.app, Windows'ta ...\\FlappyBird_v0.4_win\\flappybird.exe
Ayarlar projede seçilenlerdir (Q-öğrenme 1M adım; DQN ve PPO 200k adım, lr 1e-4).
Çıktılar results/ klasörüne, iş günlükleri results/logs/ klasörüne yazılır.
"""

from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent

DEFAULTS = {
    "qlearning": ["--steps", "1000000"],
    "ppo": ["--steps", "200000", "--lr", "1e-4", "--eval-every", "20000"],
    "dqn": ["--steps", "200000", "--lr", "1e-4", "--eval-every", "20000"],
}
SCRIPTS = {"qlearning": "train_qlearning.py", "ppo": "train_ppo.py", "dqn": "train_dqn.py"}
# Süre tahmini (dakika, MacBook'ta 1. bölüm ölçümleri): sadece bilgi için
MINUTES = {"qlearning": 80, "ppo": 65, "dqn": 25}


def build_jobs(args) -> list[tuple[str, list[str]]]:
    jobs = []
    for bolum in args.bolum:
        for seed in args.seeds:
            for m in args.methods:
                cmd = [sys.executable, str(HERE / SCRIPTS[m]), "--backend", args.backend, "--bolum", str(bolum),
                       "--seed", str(seed), *DEFAULTS[m]]
                if args.backend == "unity":
                    cmd += ["--unity-exe", args.exe]
                tag = args.tag
                if args.ablasyon:
                    tag = tag or ("kartopsuz" if args.ablasyon == "kartopu" else f"{args.ablasyon}siz")
                    # Q-öğrenmede gizlemek = durum tanımına o gözlemleri koymamak
                    cmd += (["--features", "temel"] if m == "qlearning" else ["--hide-obs", args.ablasyon])
                if tag:
                    cmd += ["--tag", tag]
                if args.extra:
                    cmd += args.extra
                name = f"{m}{'-' + tag if tag else ''}_bolum{bolum}_seed{seed}"
                jobs.append((name, cmd))
    return jobs


class KeepAwake:
    """Kuyruk çalışırken sistem uykusunu engeller (ekran kararabilir, sorun değil)."""

    def __enter__(self):
        self.proc = None
        system = platform.system()
        if system == "Darwin":
            self.proc = subprocess.Popen(["caffeinate", "-i", "-w", str(__import__("os").getpid())])
        elif system == "Windows":
            import ctypes
            ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        return self

    def __exit__(self, *exc):
        if self.proc:
            self.proc.terminate()
        if platform.system() == "Windows":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def wait_until(hhmm: str) -> None:
    now = datetime.now()
    h, m = map(int, hhmm.split(":"))
    start = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if start <= now:
        start += timedelta(days=1)
    print(f"{start:%H:%M} bekleniyor ({(start - now).seconds // 60} dk). Pencereyi kapatmayın.", flush=True)
    while datetime.now() < start:
        time.sleep(30)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exe", help="oyun dosyası (.app veya .exe)")
    p.add_argument("--backend", choices=["unity", "mock"], default="unity")
    p.add_argument("--bolum", type=int, nargs="+", required=True, choices=[1, 2, 3])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--methods", nargs="+", default=["qlearning", "ppo", "dqn"], choices=list(SCRIPTS))
    p.add_argument("--ablasyon", choices=["kartopu", "hiz"], default=None, help="bu gözlemleri gizleyerek eğit")
    p.add_argument("--tag", default="", help="deney etiketi (dosya adına eklenir)")
    p.add_argument("--start-at", default=None, help="SS:DD saatinde başla, ör. 21:00")
    p.add_argument("--dry-run", action="store_true", help="komutları yazdır, çalıştırma")
    p.add_argument("extra", nargs="*", help="-- sonrasında verilenler her işe eklenir (ör. -- --steps 2000)")
    args = p.parse_args()
    if args.backend == "unity" and not args.exe:
        p.error("--exe gerekli (oyun dosyası)")
    if args.exe and not Path(args.exe).exists():
        p.error(f"Oyun bulunamadı: {args.exe}")

    jobs = build_jobs(args)
    est = sum(MINUTES[n.split("-")[0].split("_")[0]] for n, _ in jobs)
    print(f"{len(jobs)} iş, tahmini {est // 60} sa {est % 60} dk:", *[f"  {i + 1}. {n}" for i, (n, _) in enumerate(jobs)],
          sep="\n", flush=True)
    if args.dry_run:
        for n, cmd in jobs:
            print(" ".join(cmd))
        return 0

    logs = Path("results") / "logs"   # results/ git dışında
    logs.mkdir(parents=True, exist_ok=True)
    done, failed = [], []
    with KeepAwake():
        if args.start_at:
            wait_until(args.start_at)
        t_all = time.time()
        for i, (name, cmd) in enumerate(jobs, 1):
            print(f"\n== [{i}/{len(jobs)}] {name}  ({datetime.now():%H:%M})", flush=True)
            t0 = time.time()
            with open(logs / f"{name}.txt", "w", encoding="utf-8") as err:
                # Windows'ta alt süreç boruya yerel kodlamayla (cp1254) yazar: UTF-8'e zorla.
                env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, text=True, encoding="utf-8",
                                        errors="replace", bufsize=1, env=env)
                for line in proc.stdout:
                    print(line, end="", flush=True)
                code = proc.wait()
            mins = (time.time() - t0) / 60
            (done if code == 0 else failed).append(name)
            print(f"== {name}: {'tamam' if code == 0 else f'HATA (kod {code}), günlük: results/logs/{name}.txt'} ({mins:.0f} dk)",
                  flush=True)
    print(f"\nKUYRUK BİTTİ ({(time.time() - t_all) / 3600:.1f} sa): {len(done)} tamam, {len(failed)} hata")
    for n in failed:
        print(f"  HATA: {n} (results/logs/{n}.txt)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
