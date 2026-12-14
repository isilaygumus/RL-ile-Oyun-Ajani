import pytest

from flappy_rl import FlappyBirdEnv


def pytest_addoption(parser):
    parser.addoption("--backend", default="mock", choices=["mock", "unity"],
                     help="Ortak testlerin çalışacağı ortam")
    parser.addoption("--unity-exe", default=None,
                     help="flappybird.exe yolu (boş: Unity Editor'a bağlan)")
    parser.addoption("--unity-exe-realtime", default=None,
                     help="Mod eşdeğerliği için gerçek zamanlı derleme (boş: --unity-exe grafikli modda)")
    parser.addoption("--bolum", type=int, default=1,
                     help="Ortak testlerin oynanacağı oyun bölümü (1, 2, 3)")


@pytest.fixture(scope="session")
def bolum(request):
    return request.config.getoption("--bolum")


@pytest.fixture(scope="session")
def backend_name(request):
    return request.config.getoption("--backend")


@pytest.fixture(scope="session")
def _session_env(request, backend_name, bolum):
    # Unity'yi her test için yeniden başlatmak yavaş: tek ortam paylaşılır.
    kwargs = {"bolum": bolum}
    if backend_name == "unity":
        kwargs["exe_path"] = request.config.getoption("--unity-exe")
    env = FlappyBirdEnv(backend_name, **kwargs)
    yield env
    env.close()


@pytest.fixture
def env(_session_env):
    _session_env.max_episode_steps = 10_000
    return _session_env
