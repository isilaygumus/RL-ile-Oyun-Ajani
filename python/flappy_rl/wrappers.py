"""Gözlem gizleme sarmalayıcısı (ablasyon deneyleri için).

Seçilen gözlemleri her adımda "nesne yok" değerine sabitler; ajan o bilgiyi hiç görmez.
Örnek: 3. bölümde kar topu gözlemleri gizlenirse ajan kar topunu göremez ama
kar topu yine oyunda vardır ve çarparsa bölüm biter.

    env = HideObs(FlappyBirdEnv("unity", bolum=3, ...), ["kartopu"])

Gruplar: "kartopu" = kartopu_dx, kartopu_dy, kartopu_var; "hiz" = boru1_vy, boru2_vy.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from .obs import KARTOPU_YOK, OBS_INDEX

GROUPS = {
    "kartopu": ("kartopu_dx", "kartopu_dy", "kartopu_var"),
    "hiz": ("boru1_vy", "boru2_vy"),
}
HIDEABLE = tuple(sorted(set(GROUPS) | {n for g in GROUPS.values() for n in g}))


def expand(names) -> tuple[str, ...]:
    out: list[str] = []
    for n in names or ():
        for m in GROUPS.get(n, (n,)):
            if m not in OBS_INDEX:
                raise ValueError(f"Bilinmeyen gözlem: {m}")
            if m not in out:
                out.append(m)
    return tuple(out)


class HideObs(gym.ObservationWrapper):
    def __init__(self, env: gym.Env, names) -> None:
        super().__init__(env)
        self.hidden = expand(names)
        # Sahte ortam ham birim kullanır: "kar topu yok" uzaklığı onun ayarından alınır.
        backend = getattr(env.unwrapped, "backend", None)
        yok_dx = getattr(getattr(backend, "config", None), "kartopu_yok_dx", KARTOPU_YOK["kartopu_dx"])
        fill = {**KARTOPU_YOK, "kartopu_dx": yok_dx, "boru1_vy": 0.0, "boru2_vy": 0.0}
        dim = env.observation_space.shape[0]
        self._idx = np.array([OBS_INDEX[n] for n in self.hidden if OBS_INDEX[n] < dim], dtype=int)
        self._val = np.array([fill[n] for n in self.hidden if OBS_INDEX[n] < dim], dtype=np.float32)

    def observation(self, obs):
        obs = np.array(obs, dtype=np.float32, copy=True)
        obs[self._idx] = self._val
        return obs
