"""Taban çizgisi (baseline) ajanları."""

from __future__ import annotations

import numpy as np

from .obs import FLAP, NOOP, OBS_INDEX


class RandomAgent:
    """Her adımda flap_prob olasılıkla zıplar."""

    name = "random"

    def __init__(self, seed: int | None = None, flap_prob: float = 0.5) -> None:
        self.rng = np.random.default_rng(seed)
        self.flap_prob = flap_prob

    def act(self, obs: np.ndarray) -> int:
        return FLAP if self.rng.random() < self.flap_prob else NOOP


class RuleAgent:
    """Kuş, hedefin altındaysa zıplar. Hedef: en yakın borunun boşluk merkezi.

    boru1_alt_dy ve boru1_ust_dy ortalaması = boşluk merkezi - kuş y.
    Bu değer > esik ise hedef kuşun üstündedir, yani zıpla.

    Kar topu kaçınma (yalnızca gözlemde kar topu varsa, 3. bölüm):
    Kuş zıpladıktan sonra hedefin ~SALINIM kadar üstüne çıkar; yani hedefin etrafında
    [hedef - 0.1, hedef + SALINIM] bandında salınır. Yakındaki kar topu bu bandı
    kesiyorsa hedef, topun üstüne ya da altına (hangisi daha az kaydırma gerektiriyorsa)
    taşınır. Sahte ortamda 3 tohum × 20 bölümde skoru 4.7'den 7.3'e çıkarır.

    olcek: gözlem birimi. Sahte ortam ham birim kullanır (1.0); Unity gözlemleri 5'e
    bölünmüş gelir (0.2). Kaçınma eşikleri sahte ortam fiziğine göre ayarlandı; Unity'de
    v0.3 gelince yeniden ayarlanmalı.
    """

    name = "rule"

    SALINIM = 0.9        # zıplama tepesi: zipla_hizi^2 / (2 * |yercekimi|) = 36 / 40
    KACINMA_DX = 1.0     # kar topu bu kadar yakınsa kaçın
    KACINMA_PAY = 0.65   # kar topu yarıçapı + kuş yarıçapı + küçük pay

    def __init__(self, esik: float = 0.0, kartopu: bool = True, olcek: float = 1.0) -> None:
        self.esik = esik
        self.kartopu = kartopu
        self.olcek = olcek

    def act(self, obs: np.ndarray) -> int:
        target = (obs[OBS_INDEX["boru1_alt_dy"]] + obs[OBS_INDEX["boru1_ust_dy"]]) / 2
        if self.kartopu and len(obs) > OBS_INDEX["kartopu_var"] and obs[OBS_INDEX["kartopu_var"]] > 0.5:
            target = self._avoid(obs, target)
        return FLAP if target > self.esik else NOOP

    def _avoid(self, obs: np.ndarray, target: float) -> float:
        k = self.olcek
        dx, ky = obs[OBS_INDEX["kartopu_dx"]], obs[OBS_INDEX["kartopu_dy"]]
        if not (-0.6 * k < dx < self.KACINMA_DX * k):
            return target
        pay, salinim = self.KACINMA_PAY * k, self.SALINIM * k
        if ky - pay < target + salinim and ky + pay > target - 0.1 * k:   # top kuşun yolunda
            up, down = ky + pay + 0.1 * k, ky - pay - salinim
            return up if abs(up - target) <= abs(down - target) else down
        return target


AGENTS = {"random": RandomAgent, "rule": RuleAgent}
