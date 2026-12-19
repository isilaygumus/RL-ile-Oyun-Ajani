"""Tablo tabanlı Q-öğrenme ajanı (Watkins ve Dayan, 1992). NumPy ile yazıldı.

Öneride tanımlandığı gibi:
  * Durum: gözlemlerin küçük bir alt kümesi, her biri eşit aralıklı kutulara
    bölünür; aralık dışı değer en yakın uç kutuya atanır. 1. bölümde
    (kus_hiz, boru1_dx, boru1_alt_dy); 2. bölümde + boru1_vy; 3. bölümde
    + kartopu_dx, kartopu_dy (bkz. FEATURE_SETS).
  * Güncelleme: Q(s,a) <- Q(s,a) + alfa * [r + gamma * max_a' Q(s',a') - Q(s,a)]
    Bölüm çarpışmayla bittiyse (terminated) hedef yalnızca r'dir; adım
    sınırıyla kesildiyse (truncated) sonraki duruma göre tahmin yapılır.
  * Keşif: doğrusal azalan epsilon-açgözlü. Varsayılan başlangıç 0.1:
    epsilon = 1.0 ile kuş yarı yarıya rastgele zıplayıp tavana çarpıyor ve
    borulara neredeyse hiç ulaşamıyor (sahte ortamda denendi).

Kullanım (taban çizgisi ajanlarıyla aynı arayüz):
    agent = QLearningAgent(bins=BINS_UNITY, seed=0)
    a = agent.act(obs)                # eğitimde epsilon-açgözlü
    agent.learn(obs, a, r, obs2, terminated)
    agent.greedy = True               # değerlendirmede rastgelelik yok
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .obs import N_ACTIONS, OBS_INDEX

# Q-öğrenmede kullanılan gözlemler (öneri, Yöntem İP2)
FEATURES = ("kus_hiz", "boru1_dx", "boru1_alt_dy")

# Bölümlere göre durum tanımları. 1. bölümde temel 3 gözlem yeterli;
# 2. bölümde borunun dikey hızı, 3. bölümde kar topunun konumu eklenir.
# kartopu_var ayrıca kullanılmaz: kar topu yokken kartopu_dx en uzak kutuya düşer
# ("uzakta ya da yok"), böylece durum sayısı yarıya iner.
FEATURE_SETS = {
    "temel": FEATURES,
    "hiz": FEATURES + ("boru1_vy",),
    "kartopu": FEATURES + ("kartopu_dx", "kartopu_dy"),
    "hiz_kartopu": FEATURES + ("boru1_vy", "kartopu_dx", "kartopu_dy"),
}
DEFAULT_FEATURE_SET = {1: "temel", 2: "hiz", 3: "kartopu"}

# Kutu aralıkları (alt, üst). Unity gözlemleri [-1, 1]'e ölçekli,
# sahte ortam ise ham dünya birimleri kullanıyor (bkz. obs.py).
BINS_UNITY = {"kus_hiz": (-1.0, 1.0), "boru1_dx": (-0.2, 1.0), "boru1_alt_dy": (-1.0, 1.0),
              "boru1_vy": (-0.4, 0.4),          # en büyük boru hızı ~0.40 (sözleşme v2)
              "kartopu_dx": (0.0, 0.6),         # 3 birimden uzak (veya yok) -> son kutu
              "kartopu_dy": (-0.5, 0.5),        # +-2.5 birim
              "kartopu_var": (-0.5, 1.5)}
BINS_MOCK = {"kus_hiz": (-8.0, 6.0), "boru1_dx": (-0.8, 4.2), "boru1_alt_dy": (-6.0, 4.0),
             "boru1_vy": (-2.0, 2.0),
             "kartopu_dx": (0.0, 3.0),
             "kartopu_dy": (-2.5, 2.5),
             "kartopu_var": (-0.5, 1.5)}

# Ek gözlemlerin kutu sayıları (n_bins bir sayı verilirse yalnızca temel gözlemlere uygulanır).
# boru1_vy: aşağı / duruyor / yukarı. kartopu_dx: yakın / orta / uzak-yok. kartopu_dy: altta / hizada / üstte.
# (sahte ortamda 2x3, 3x3 ve 4x5 denendi; 3x3 doğrulamada en iyisiydi, bkz. docs/ayar_taramasi.md)
EXTRA_N_BINS = {"boru1_vy": 3, "kartopu_dx": 3, "kartopu_dy": 3, "kartopu_var": 2}


def default_features(bolum: int) -> tuple[str, ...]:
    return FEATURE_SETS[DEFAULT_FEATURE_SET.get(int(bolum), "temel")]


class QLearningAgent:
    name = "qlearning"

    def __init__(
        self,
        bins: dict[str, tuple[float, float]] = BINS_UNITY,
        n_bins: int | dict[str, int] = 12,
        features: tuple[str, ...] | list[str] = FEATURES,
        alpha: float = 0.1,
        gamma: float = 0.99,
        eps_start: float = 0.1,
        eps_end: float = 0.01,
        eps_decay_steps: int = 500_000,
        seed: int | None = None,
    ) -> None:
        self.features = tuple(features)
        self.bins = {k: tuple(map(float, bins[k])) for k in self.features}
        if isinstance(n_bins, dict):
            self.n_bins = {k: int(n_bins[k]) for k in self.features}
        else:
            self.n_bins = {k: int(EXTRA_N_BINS[k] if k in EXTRA_N_BINS else n_bins) for k in self.features}
        self.alpha = alpha
        self.gamma = gamma
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros([self.n_bins[k] for k in self.features] + [N_ACTIONS], dtype=np.float64)
        self.visits = np.zeros(self.q.shape[:-1], dtype=np.int64)
        self.steps = 0          # learn() çağrısı sayısı -> epsilon bununla azalır
        self.greedy = False     # True: değerlendirme modu (epsilon = 0)

    # --- durum ayrıklaştırma -------------------------------------------------
    def state(self, obs: np.ndarray) -> tuple[int, ...]:
        idx = []
        for k in self.features:
            lo, hi = self.bins[k]
            n = self.n_bins[k]
            b = int(np.floor((float(obs[OBS_INDEX[k]]) - lo) / (hi - lo) * n))
            idx.append(min(max(b, 0), n - 1))   # aralık dışı -> uç kutu
        return tuple(idx)

    # --- eylem seçimi -------------------------------------------------------------
    @property
    def epsilon(self) -> float:
        if self.greedy:
            return 0.0
        frac = min(1.0, self.steps / max(1, self.eps_decay_steps))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, obs: np.ndarray) -> int:
        qs = self.q[self.state(obs)]
        best = np.flatnonzero(qs == qs.max())
        if self.greedy:
            # Değerlendirmede RNG'ye dokunma: böylece değerlendirme sıklığı
            # eğitimin rastgele sayı dizisini (ve sonucunu) değiştirmez.
            return int(best[0])
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        return int(best[0] if len(best) == 1 else self.rng.choice(best))   # eşitlikte rastgele

    # --- öğrenme ------------------------------------------------------------------
    def learn(self, obs, action: int, reward: float, next_obs, terminated: bool) -> float:
        s, s2 = self.state(obs), self.state(next_obs)
        target = reward if terminated else reward + self.gamma * self.q[s2].max()
        td = target - self.q[s + (action,)]
        self.q[s + (action,)] += self.alpha * td
        self.visits[s] += 1
        self.steps += 1
        return float(td)

    # --- kaydet / yükle -----------------------------------------------------------
    def config(self) -> dict:
        return {"features": list(self.features), "bins": self.bins, "n_bins": self.n_bins, "alpha": self.alpha,
                "gamma": self.gamma, "eps_start": self.eps_start, "eps_end": self.eps_end,
                "eps_decay_steps": self.eps_decay_steps, "seed": self.seed}

    def save(self, path: str | Path) -> None:
        path = Path(path)
        np.savez_compressed(path.with_suffix(".npz"), q=self.q, visits=self.visits, steps=self.steps)
        path.with_suffix(".json").write_text(json.dumps(self.config(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "QLearningAgent":
        path = Path(path)
        cfg = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        cfg["features"] = tuple(cfg.get("features", FEATURES))   # eski kayıtlarda temel 3 gözlem
        agent = cls(**cfg)
        data = np.load(path.with_suffix(".npz"))
        agent.q, agent.visits, agent.steps = data["q"], data["visits"], int(data["steps"])
        agent.greedy = True
        return agent
