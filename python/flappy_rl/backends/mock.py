"""Unity'siz çalışan sahte Flappy Bird.

Fizik basit tutuldu; amaç gerçek oyunu taklit etmek değil, sarmalayıcıyı,
ajanları ve testleri Unity olmadan geliştirebilmek. Gözlem ve eylem
sözleşmesi gerçek oyunla aynıdır (bkz. flappy_rl/obs.py).
Parametre adları Unity ortam parametrelerine karşılık gelir
(yercekimi, kayma_hizi, boru_araligi, tohum).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..obs import FLAP, OBS_DIM, OBS_INDEX


@dataclass
class MockConfig:
    dt: float = 0.02               # Unity FixedUpdate adımı
    yercekimi: float = -20.0
    zipla_hizi: float = 6.0        # zıplamada hız bu değere ayarlanır
    kayma_hizi: float = 2.5        # boruların sola kayma hızı
    boru_araligi: float = 2.6      # boşluğun dikey yüksekliği
    boru_mesafesi: float = 4.0     # ardışık borular arası yatay mesafe
    boru_yari_genislik: float = 0.5
    kus_x: float = 0.0
    kus_yaricap: float = 0.25
    zemin_y: float = -4.0
    tavan_y: float = 5.0
    ilk_boru_x: float = 4.0
    bosluk_kenar_payi: float = 0.5
    # ödüller (yalnızca sahte ortam için; gerçek ödüller Unity'den gelir)
    odul_hayatta: float = 0.01
    odul_boru: float = 1.0
    odul_carpisma: float = -1.0


@dataclass
class Pipe:
    x: float
    gap_center: float
    scored: bool = False


@dataclass
class MockBackend:
    config: MockConfig = field(default_factory=MockConfig)

    def __post_init__(self) -> None:
        self._rng = np.random.default_rng()
        self.bird_y = 0.0
        self.velocity = 0.0
        self.pipes: list[Pipe] = []
        self.score = 0

    # --- Backend arayüzü -------------------------------------------------
    def reset(self, seed: int) -> tuple[np.ndarray, dict]:
        c = self.config
        self._rng = np.random.default_rng(seed)
        self.bird_y = 0.0
        self.velocity = 0.0
        self.score = 0
        self.pipes = []
        x = c.ilk_boru_x
        while x < c.kus_x + 3 * c.boru_mesafesi:
            self.pipes.append(self._new_pipe(x))
            x += c.boru_mesafesi
        return self._obs(), {"score": 0}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        c = self.config
        if action == FLAP:
            self.velocity = c.zipla_hizi
        self.velocity += c.yercekimi * c.dt
        self.bird_y += self.velocity * c.dt
        for p in self.pipes:
            p.x -= c.kayma_hizi * c.dt

        reward = c.odul_hayatta
        for p in self.pipes:
            if not p.scored and p.x + c.boru_yari_genislik < c.kus_x - c.kus_yaricap:
                p.scored = True
                self.score += 1
                reward += c.odul_boru

        self.pipes = [p for p in self.pipes if p.x > c.kus_x - 2 * c.boru_mesafesi]
        while self.pipes[-1].x < c.kus_x + 3 * c.boru_mesafesi:
            self.pipes.append(self._new_pipe(self.pipes[-1].x + c.boru_mesafesi))

        crash = self._collision()
        if crash:
            reward = c.odul_carpisma
        return self._obs(), reward, crash is not None, False, {"score": self.score, "crash": crash}

    def close(self) -> None:
        pass

    # --- yardımcılar -----------------------------------------------------
    def _new_pipe(self, x: float) -> Pipe:
        c = self.config
        half = c.boru_araligi / 2
        lo = c.zemin_y + c.bosluk_kenar_payi + half
        hi = c.tavan_y - c.bosluk_kenar_payi - half
        return Pipe(x=x, gap_center=float(self._rng.uniform(lo, hi)))

    def _pipes_ahead(self) -> list[Pipe]:
        c = self.config
        return [p for p in self.pipes if p.x + c.boru_yari_genislik >= c.kus_x - c.kus_yaricap]

    def _obs(self) -> np.ndarray:
        c = self.config
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        obs[OBS_INDEX["kus_y"]] = self.bird_y
        obs[OBS_INDEX["kus_hiz"]] = self.velocity
        half = c.boru_araligi / 2
        for i, p in enumerate(self._pipes_ahead()[:2], start=1):
            obs[OBS_INDEX[f"boru{i}_dx"]] = p.x - c.kus_x
            obs[OBS_INDEX[f"boru{i}_alt_dy"]] = (p.gap_center - half) - self.bird_y
            obs[OBS_INDEX[f"boru{i}_ust_dy"]] = (p.gap_center + half) - self.bird_y
        return obs

    def _collision(self) -> str | None:
        c = self.config
        r = c.kus_yaricap
        if self.bird_y - r <= c.zemin_y:
            return "zemin"
        if self.bird_y + r >= c.tavan_y:
            return "tavan"
        half = c.boru_araligi / 2
        for p in self.pipes:
            if abs(p.x - c.kus_x) < c.boru_yari_genislik + r:
                if self.bird_y - r < p.gap_center - half or self.bird_y + r > p.gap_center + half:
                    return "boru"
        return None
