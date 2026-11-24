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
    """Kuş, en yakın borunun boşluk merkezinin altındaysa zıplar.

    boru1_alt_dy ve boru1_ust_dy ortalaması = boşluk merkezi - kuş y.
    Bu değer > esik ise merkez kuşun üstündedir, yani zıpla.
    """

    name = "rule"

    def __init__(self, esik: float = 0.0) -> None:
        self.esik = esik

    def act(self, obs: np.ndarray) -> int:
        center_dy = (obs[OBS_INDEX["boru1_alt_dy"]] + obs[OBS_INDEX["boru1_ust_dy"]]) / 2
        return FLAP if center_dy > self.esik else NOOP


AGENTS = {"random": RandomAgent, "rule": RuleAgent}
