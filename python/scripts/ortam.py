from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel

OYUN = "Builds/FlappyBird_v0.2_win/flappybird.exe"

# Unity'deki varsayilanlar (FlappyBirdAgent.cs / PlayerController.cs)
VARSAYILAN = {"kayma_hizi": 2.0, "boru_araligi": 3.5, "yercekimi": -24.525}

# Senaryolar: varsayilana gore carpanlar (TUBITAK: aralik +-15, hiz +-20, yercekimi +-10)
SENARYOLAR = {
    "varsayilan":      {},
    "dar_bosluk":      {"boru_araligi": 0.85},
    "genis_bosluk":    {"boru_araligi": 1.15},
    "yavas":           {"kayma_hizi": 0.80},
    "hizli":           {"kayma_hizi": 1.20},
    "hafif_yercekimi": {"yercekimi": 0.90},
    "agir_yercekimi":  {"yercekimi": 1.10},
}

def senaryo_degerleri(senaryo):
    d = dict(VARSAYILAN)
    for ad, carpan in SENARYOLAR[senaryo].items():
        d[ad] = VARSAYILAN[ad] * carpan   # negatif yercekimi negatif kalir
    return d

def ortam_ac(senaryo="varsayilan", tohum=0, no_graphics=False, worker_id=0):
    kanal = EnvironmentParametersChannel()
    for ad, deger in senaryo_degerleri(senaryo).items():
        kanal.set_float_parameter(ad, float(deger))
    kanal.set_float_parameter("tohum", float(tohum))
    env = UnityEnvironment(file_name=OYUN, seed=tohum, side_channels=[kanal],
                           no_graphics=no_graphics, worker_id=worker_id, timeout_wait=120)
    return env, kanal

def kural_ajani(obs):
    # obs: [kus_y, hiz, dx1, ust1, alt1, dx2, ust2, alt2]
    bosluk_merkezi = (obs[3] + obs[4]) / 2   # >0 ise kus merkezin altinda
    return 1 if (bosluk_merkezi > 0 and obs[1] < 0) else 0

if __name__ == "__main__":
    import numpy as np
    from mlagents_envs.base_env import ActionTuple
    for senaryo in ["varsayilan", "dar_bosluk"]:
        env, _ = ortam_ac(senaryo, tohum=7)
        env.reset()
        name = list(env.behavior_specs)[0]
        boru, adim = 0, 0
        while adim < 3000:
            dec, term = env.get_steps(name)
            if len(term) > 0:
                break
            a = kural_ajani(dec.obs[0][0])
            env.set_actions(name, ActionTuple(discrete=np.array([[a]], dtype=np.int32)))
            env.step()
            adim += 1
            dec2, term2 = env.get_steps(name)
            r = term2.reward[0] if len(term2) > 0 else dec2.reward[0]
            boru += int(r > 0.5)
        env.close()
        print(f"{senaryo:12s} {senaryo_degerleri(senaryo)} -> {adim} adim, {boru} boru")
