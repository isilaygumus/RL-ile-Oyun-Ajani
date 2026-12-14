"""Gymnasium sarmalayıcısı.

Ajanlar ve eğitim kodu yalnızca FlappyBirdEnv'i görür. Oyunun kendisi bir
"backend" arkasındadır: MockBackend (Unity'siz) veya UnityBackend (v0.2).
Her backend şu arayüzü sağlar:

    obs_dim: int   (8, 10 veya 13; bkz. obs.py)
    reset(seed: int) -> (obs, info)
    step(action: int) -> (obs, reward, terminated, truncated, info)
    close() -> None

Bölüm seçimi: FlappyBirdEnv("unity", bolum=2, ...) veya FlappyBirdEnv("mock", bolum=2).
"""

from __future__ import annotations

from typing import Any, Protocol

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .obs import N_ACTIONS, OBS_NAMES


class Backend(Protocol):
    obs_dim: int

    def reset(self, seed: int) -> tuple[np.ndarray, dict]: ...
    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]: ...
    def close(self) -> None: ...


def make_backend(name: str, **kwargs: Any) -> Backend:
    if name == "mock":
        from .backends.mock import MockBackend
        return MockBackend(**kwargs)
    if name == "unity":
        from .backends.unity import UnityBackend
        return UnityBackend(**kwargs)
    raise ValueError(f"Bilinmeyen backend: {name!r} (mock | unity)")


class FlappyBirdEnv(gym.Env):
    """8/10/13 boyutlu gözlem (derlemeye göre), 2 eylem (0 = bekle, 1 = zıpla)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        backend: Backend | str = "mock",
        max_episode_steps: int | None = 10_000,
        **backend_kwargs: Any,
    ) -> None:
        super().__init__()
        self.backend = make_backend(backend, **backend_kwargs) if isinstance(backend, str) else backend
        self.obs_dim = int(self.backend.obs_dim)
        self.obs_names = OBS_NAMES[: self.obs_dim]
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(self.obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.max_episode_steps = max_episode_steps
        self._steps = 0
        self._done = True

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        # seed verilmezse bölüm tohumu env'in kendi RNG'sinden gelir; böylece
        # ilk reset(seed=s) sonrası tüm bölüm dizisi tekrarlanabilir olur.
        episode_seed = seed if seed is not None else int(self.np_random.integers(0, 2**24))
        obs, info = self.backend.reset(episode_seed)
        self._steps = 0
        self._done = False
        return self._as_obs(obs), {**info, "seed": episode_seed}

    def step(self, action):
        if self._done:
            raise RuntimeError("Bölüm bitti; step() çağırmadan önce reset() çağırın.")
        if not self.action_space.contains(action):
            raise ValueError(f"Geçersiz eylem: {action!r} (0 veya 1 olmalı)")

        obs, reward, terminated, truncated, info = self.backend.step(int(action))
        self._steps += 1
        if self.max_episode_steps is not None and self._steps >= self.max_episode_steps and not terminated:
            truncated = True
        self._done = bool(terminated or truncated)
        return self._as_obs(obs), float(reward), bool(terminated), bool(truncated), {**info, "steps": self._steps}

    def close(self) -> None:
        self.backend.close()

    def _as_obs(self, obs) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32)
        if arr.shape != (self.obs_dim,):
            raise ValueError(f"Gözlem şekli {arr.shape}, beklenen ({self.obs_dim},)")
        return arr
