"""Unity'siz çalışan sahte Flappy Bird.

Fizik basit tutuldu; amaç gerçek oyunu taklit etmek değil, sarmalayıcıyı,
ajanları ve testleri Unity olmadan geliştirebilmek. Gözlem ve eylem
sözleşmesi gerçek oyunla aynıdır (bkz. flappy_rl/obs.py).
Parametre adları Unity ortam parametrelerine karşılık gelir
(yercekimi, kayma_hizi, boru_araligi, tohum, bolum).

Bölümler (Unity PipeSpawner.SetBolum ile aynı):
  1: sabit borular
  2: borular y = taban + genlik * sin(2π * frekans * t + faz) ile salınır;
     taban aralığı genlik kadar daralır, faz tohumdan gelir (önce taban, sonra faz çekilir).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..obs import FLAP, KARTOPU_YOK, OBS_DIM, OBS_INDEX

BOLUMLER = (1, 2)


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
    # 2. bölüm: hareketli borular (Unity: bolum2Genlik, bolum2Frekans)
    bolum2_genlik: float = 0.8
    bolum2_frekans: float = 0.4    # Hz
    # önde kar topu yokken kartopu_dx (Unity'deki normalize 1.0 = 5 birim)
    kartopu_yok_dx: float = 5.0
    # ödüller (yalnızca sahte ortam için; gerçek ödüller Unity'den gelir)
    odul_hayatta: float = 0.01
    odul_boru: float = 1.0
    odul_carpisma: float = -1.0


@dataclass
class Pipe:
    x: float
    base_y: float                  # salınımın merkezi (1. bölümde sabit boşluk merkezi)
    genlik: float = 0.0
    frekans: float = 0.0
    faz: float = 0.0
    t: float = 0.0                 # doğduğundan beri geçen süre
    scored: bool = False

    @property
    def gap_center(self) -> float:
        if self.genlik <= 0.0:
            return self.base_y
        return self.base_y + self.genlik * math.sin(2 * math.pi * self.frekans * self.t + self.faz)

    @property
    def vy(self) -> float:
        if self.genlik <= 0.0:
            return 0.0
        w = 2 * math.pi * self.frekans
        return self.genlik * w * math.cos(w * self.t + self.faz)


@dataclass
class MockBackend:
    config: MockConfig = field(default_factory=MockConfig)
    bolum: int = 1
    obs_dim: int = OBS_DIM

    def __post_init__(self) -> None:
        if self.bolum not in BOLUMLER:
            raise ValueError(f"Sahte ortamda bilinmeyen bölüm: {self.bolum} (desteklenen: {BOLUMLER})")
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
        for p in self.pipes:  # Unity PipeController.FixedUpdate sırası: x, süre, dikey konum
            p.x -= c.kayma_hizi * c.dt
            p.t += c.dt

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
        genlik, frekans = (c.bolum2_genlik, c.bolum2_frekans) if self.bolum == 2 else (0.0, 0.0)
        # Salınan boşluk da sınırların içinde kalsın: taban aralığı genlik kadar daralır.
        half = c.boru_araligi / 2
        lo = c.zemin_y + c.bosluk_kenar_payi + half + genlik
        hi = c.tavan_y - c.bosluk_kenar_payi - half - genlik
        base_y = float(self._rng.uniform(lo, hi))
        faz = float(self._rng.uniform(0.0, 2 * math.pi)) if genlik > 0 else 0.0
        return Pipe(x=x, base_y=base_y, genlik=genlik, frekans=frekans, faz=faz)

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
            center = p.gap_center
            obs[OBS_INDEX[f"boru{i}_dx"]] = p.x - c.kus_x
            obs[OBS_INDEX[f"boru{i}_alt_dy"]] = (center - half) - self.bird_y
            obs[OBS_INDEX[f"boru{i}_ust_dy"]] = (center + half) - self.bird_y
            obs[OBS_INDEX[f"boru{i}_vy"]] = p.vy
        # Kar topu henüz yok (Çarşamba): "önde kar topu yok" değerleri.
        obs[OBS_INDEX["kartopu_dx"]] = c.kartopu_yok_dx
        obs[OBS_INDEX["kartopu_dy"]] = KARTOPU_YOK["kartopu_dy"]
        obs[OBS_INDEX["kartopu_var"]] = KARTOPU_YOK["kartopu_var"]
        return obs[: self.obs_dim]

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
                center = p.gap_center
                if self.bird_y - r < center - half or self.bird_y + r > center + half:
                    return "boru"
        return None
