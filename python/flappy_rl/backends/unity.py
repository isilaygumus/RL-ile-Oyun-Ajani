"""FlappyBird v0.2 (Unity ML-Agents) bağlantısı.

v0.2 build'i ML-Agents 2.0.2 / iletişim protokolü 1.5.0 kullanıyor;
Python tarafında mlagents-envs ile bağlanılır (bkz. requirements-unity.txt).

v0.2 ile ölçülen davranış:
  * gözlemler [-1, 1]'e normalize; sıra flappy_rl/obs.py'de
  * "tohum" parametresi env.reset()'te okunuyor (aynı tohum = aynı borular)
  * ödül: boru geçişi +1, çarpışma (zemin/tavan/boru) -1, diğer adımlar 0
  * ilk boru ~238. adımda görünür

v0.3'ten itibaren:
  * "bolum" parametresi her reset'te gönderilir. Sahnenin kayıtlı varsayılanı 2
    olduğu için göndermemek, farkında olmadan hareketli borularda çalışmak demektir.
    v0.2 bu parametreyi tanımaz ve yok sayar.
  * gözlem boyutu derlemeden okunur: 8 (v1), 10 (v2a), 13 (v2); bkz. obs.py
"""

from __future__ import annotations

import numpy as np

from ..obs import N_ACTIONS, SUPPORTED_OBS_DIMS

_SEED_RANGE = 2**24  # float32 ile tam temsil edilebilen tamsayı aralığı


class UnityBackend:
    def __init__(
        self,
        exe_path: str | None = None,
        *,
        bolum: int = 1,
        no_graphics: bool = True,
        time_scale: float = 20.0,
        worker_id: int = 0,
        timeout_wait: int = 60,
        env_params: dict[str, float] | None = None,
    ) -> None:
        """exe_path=None ise Unity Editor'a bağlanır (Play'e basın)."""
        try:
            from mlagents_envs.environment import UnityEnvironment
            from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
            from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
        except ImportError as e:
            raise ImportError("Unity backend için: pip install -r requirements-unity.txt") from e

        self._params = EnvironmentParametersChannel()
        engine = EngineConfigurationChannel()
        self._env = UnityEnvironment(
            file_name=exe_path,
            worker_id=worker_id,
            no_graphics=no_graphics,
            timeout_wait=timeout_wait,
            side_channels=[engine, self._params],
        )
        engine.set_configuration_parameters(time_scale=time_scale)
        # kayma_hizi, yercekimi, boru_araligi gibi parametreler
        for key, value in (env_params or {}).items():
            self._params.set_float_parameter(key, float(value))
        self.bolum = int(bolum)
        self._params.set_float_parameter("bolum", float(self.bolum))

        self._env.reset()
        self._behavior = next(iter(self._env.behavior_specs))
        spec = self._env.behavior_specs[self._behavior]
        obs_shapes = [o.shape for o in spec.observation_specs]
        if len(obs_shapes[0]) != 1 or obs_shapes[0][0] not in SUPPORTED_OBS_DIMS:
            raise ValueError(f"Unity gözlem şekli {obs_shapes}, desteklenen boyutlar {SUPPORTED_OBS_DIMS}")
        self.obs_dim = int(obs_shapes[0][0])
        if tuple(spec.action_spec.discrete_branches) != (N_ACTIONS,):
            raise ValueError(f"Unity eylem dalları {spec.action_spec.discrete_branches}, beklenen ({N_ACTIONS},)")

    def reset(self, seed: int) -> tuple[np.ndarray, dict]:
        self._params.set_float_parameter("bolum", float(self.bolum))
        self._params.set_float_parameter("tohum", float(seed % _SEED_RANGE))
        self._env.reset()
        decision, terminal = self._env.get_steps(self._behavior)
        while len(decision) == 0:
            self._env.step()
            decision, terminal = self._env.get_steps(self._behavior)
        return np.asarray(decision.obs[0][0], dtype=np.float32), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        from mlagents_envs.base_env import ActionTuple

        self._env.set_actions(self._behavior, ActionTuple(discrete=np.array([[action]], dtype=np.int32)))
        self._env.step()
        decision, terminal = self._env.get_steps(self._behavior)
        while len(decision) == 0 and len(terminal) == 0:
            self._env.step()
            decision, terminal = self._env.get_steps(self._behavior)

        if len(terminal) > 0:
            # interrupted = Unity'deki MaxStep'e ulaşıldı (çarpışma değil)
            interrupted = bool(terminal.interrupted[0])
            obs = np.asarray(terminal.obs[0][0], dtype=np.float32)
            return obs, float(terminal.reward[0]), not interrupted, interrupted, {}
        return np.asarray(decision.obs[0][0], dtype=np.float32), float(decision.reward[0]), False, False, {}

    def close(self) -> None:
        self._env.close()
