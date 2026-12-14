"""Açılıp kapanabilen ödül şekillendirme (İP2: ödül tasarımı ve şekillendirme analizi).

Ortamın üstüne sarılır; sahte ortamda da gerçek oyunda da aynı şekilde çalışır:

    env = RewardShaping(FlappyBirdEnv("unity", ...), hayatta=0.01, merkez=0.1)
    env = RewardShaping(FlappyBirdEnv("mock"), enabled=False)   # kapalı: ödül değişmez

Terimler (hepsi varsayılan olarak 0, yani etkisiz):
  hayatta      : her adımda sabit bonus.
  merkez       : potansiyel tabanlı şekillendirme (Ng, Harada ve Russell, 1999):
                 F = gamma * Φ(s') - Φ(s),  Φ(s) = -merkez * |boşluk merkezi - kuş y|
                 Bölüm çarpışmayla bitince Φ(s') = 0 alınır. Bu terim en iyi
                 politikayı değiştirmez; yalnızca öğrenmeyi hızlandırabilir.
  zipla_cezasi : her zıplamada düşülen sabit ceza.

Orijinal (şekillendirilmemiş) ödül info["base_reward"], eklenen kısım info["shaping"]
içindedir. Yöntemler karşılaştırılırken her zaman base_reward kullanılmalıdır.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from .obs import FLAP, OBS_INDEX

_UST, _ALT = OBS_INDEX["boru1_ust_dy"], OBS_INDEX["boru1_alt_dy"]


class RewardShaping(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        *,
        enabled: bool = True,
        hayatta: float = 0.0,
        merkez: float = 0.0,
        gamma: float = 0.99,
        zipla_cezasi: float = 0.0,
    ) -> None:
        super().__init__(env)
        self.enabled = enabled
        self.hayatta = hayatta
        self.merkez = merkez
        self.gamma = gamma
        self.zipla_cezasi = zipla_cezasi
        self._phi_prev = 0.0

    @property
    def obs_dim(self) -> int:
        return self.env.unwrapped.obs_dim

    def potential(self, obs: np.ndarray) -> float:
        center_dy = (float(obs[_UST]) + float(obs[_ALT])) / 2  # boşluk merkezi - kuş y
        return -self.merkez * abs(center_dy)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._phi_prev = self.potential(obs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = {**info, "base_reward": reward, "shaping": 0.0}
        if not self.enabled:
            return obs, reward, terminated, truncated, info

        phi_next = 0.0 if terminated else self.potential(obs)
        shaping = self.hayatta + self.gamma * phi_next - self._phi_prev
        if int(action) == FLAP:
            shaping -= self.zipla_cezasi
        self._phi_prev = phi_next
        info["shaping"] = shaping
        return obs, reward + shaping, terminated, truncated, info
