from mlagents_envs.environment import UnityEnvironment

# file_name="Builds/FlappyBird_v0.2_mac.app" -> Unity Editor'e baglanir (Play'e basmani bekler)
# Derleme hazir olunca: file_name="Builds/FlappyBird.app"
env = UnityEnvironment(file_name="Builds/FlappyBird_v0.2_win/flappybird.exe", seed=42, timeout_wait=120)
env.reset()

name = list(env.behavior_specs)[0]
spec = env.behavior_specs[name]
print("Davranis adi :", name)
print("Gozlem boyutu:", [o.shape for o in spec.observation_specs])
print("Eylem        :", spec.action_spec)

for ep in range(3):
    env.reset()
    dec, term = env.get_steps(name)
    toplam, adim = 0.0, 0
    while True:
        env.set_actions(name, spec.action_spec.random_action(len(dec)))
        env.step()
        dec, term = env.get_steps(name)
        adim += 1
        if len(term) > 0:
            toplam += term.reward[0]
            break
        toplam += dec.reward[0]
    print(f"Bolum {ep}: {adim} adim, toplam odul = {toplam:.2f}")

env.close()
print("Baglanti testi basarili")

