import importlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src import config
from src.cache import SemanticCache
from src.providers import OllamaProvider, ProviderResponse


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path)
    monkeypatch.setattr(config, "CACHE_ENABLED", True)
    monkeypatch.setattr(SemanticCache, "_embed", lambda self, text: np.array([1.0, 0.0], dtype=np.float32))
    return SemanticCache()


def test_cache_contexts_are_isolated(cache):
    cache.put("question", "default", "one")
    cache.put("question", "forced", "two", context="forced-model")
    assert cache.get("question")["response"] == "default"
    assert cache.get("question", context="forced-model")["response"] == "forced"
    assert cache.get("question", context="different") is None


def test_forced_model_does_not_reuse_default_cache(cache, monkeypatch):
    gateway = importlib.import_module("src.gateway")
    monkeypatch.setattr(gateway, "_cache", cache)
    monkeypatch.setattr(config, "LANGFUSE_ENABLED", False)
    cache.put("question", "default", "one")
    provider = Mock(return_value=(ProviderResponse("forced", "ollama/local", "ollama", 1, 1), ""))
    monkeypatch.setattr(gateway, "resilient_complete", provider)
    result = gateway.process_request("question", force_model="ollama/local")
    assert not result.cached and result.response == "forced"
    assert gateway.process_request("question", force_model="ollama/local").cached
    provider.assert_called_once()


def test_concurrent_cache_updates_preserve_rows(cache):
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: cache.put(str(i), str(i), "model"), range(20)))
    restored = SemanticCache()
    assert len(restored._entries) == 20
    assert restored._embeddings.shape == (20, 2)
    assert {entry["prompt"] for entry in restored._entries} == {str(i) for i in range(20)}


def test_cache_is_capped_and_evicts_oldest(cache, monkeypatch):
    monkeypatch.setattr(config, "CACHE_MAX_ENTRIES", 3)
    capped = SemanticCache()
    assert len(capped._entries) == 0
    for i in range(5):
        capped.put(str(i), str(i), "model")
    assert [entry["prompt"] for entry in capped._entries] == ["2", "3", "4"]
    assert capped._embeddings.shape == (3, 2)
    restored = SemanticCache()
    assert [entry["prompt"] for entry in restored._entries] == ["2", "3", "4"]
    assert restored._embeddings.shape == (3, 2)


def test_cache_written_with_a_larger_cap_is_trimmed_on_load(cache, monkeypatch):
    for i in range(4):
        cache.put(str(i), str(i), "model")
    monkeypatch.setattr(config, "CACHE_MAX_ENTRIES", 2)
    restored = SemanticCache()
    assert [entry["prompt"] for entry in restored._entries] == ["2", "3"]
    assert restored._embeddings.shape == (2, 2)


@pytest.mark.parametrize("vectors", [np.ones((2, 2)), np.array([1, 2]), np.array([[np.nan, 0]])])
def test_corrupt_cache_is_discarded(cache, vectors):
    cache._jsonl.write_text(json.dumps({"prompt": "x", "response": "y", "model": "z"}) + "\n")
    np.save(cache._npy, vectors)
    restored = SemanticCache()
    assert restored.get("question") is None


def test_initialization_failure_can_reach_fallback(monkeypatch):
    from src import fallback
    monkeypatch.setattr(config, "MAX_RETRIES", 0)
    monkeypatch.setattr(config, "FALLBACK_MODEL", "ollama/local")
    monkeypatch.setattr(fallback, "_breaker", fallback.CircuitBreaker(3, 30))
    response = ProviderResponse("local answer", "ollama/local", "ollama", 1, 1)
    provider = Mock(side_effect=[RuntimeError("missing provider configuration"), response])
    monkeypatch.setattr(fallback, "complete", provider)
    actual, note = fallback.resilient_complete("gemini-test", "hello")
    assert actual is response and "respaldo" in note
    assert provider.call_count == 2


@pytest.mark.parametrize("model", ["ollama/local", "ollama:local"])
def test_ollama_prefixes_are_normalized(monkeypatch, model):
    client = Mock()
    client.generate.return_value = {"response": "ok", "prompt_eval_count": 1, "eval_count": 1}
    monkeypatch.setitem(sys.modules, "ollama", SimpleNamespace(Client=Mock(return_value=client)))
    OllamaProvider().complete(model, "hello")
    client.generate.assert_called_once_with(model="local", prompt="hello")


def _api_client(monkeypatch, key=""):
    from fastapi.testclient import TestClient

    gateway = importlib.import_module("src.gateway")
    monkeypatch.setattr(config, "GATEWAY_API_KEY", key)
    monkeypatch.setattr(config, "GATEWAY_ALLOWED_MODELS", [])
    result = gateway.GatewayResult("ok", "gemini-2.5-flash", "gemini", False, 1, 0.0, 0.0, "test")
    process = Mock(return_value=result)
    monkeypatch.setattr(gateway, "process_request", process)
    return TestClient(gateway.app), process


def test_api_key_is_enforced_when_configured(monkeypatch):
    client, process = _api_client(monkeypatch, key="s3cret")
    assert client.post("/v1/chat", json={"prompt": "hola"}).status_code == 401
    assert client.get("/stats", headers={"Authorization": "Bearer nope"}).status_code == 401
    ok = client.post("/v1/chat", json={"prompt": "hola"}, headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code == 200
    process.assert_called_once()


def test_force_model_must_be_allowlisted(monkeypatch):
    client, process = _api_client(monkeypatch)
    rejected = client.post("/v1/chat", json={"prompt": "hola", "force_model": "gpt-4-32k"})
    assert rejected.status_code == 400
    process.assert_not_called()
    allowed = client.post("/v1/chat", json={"prompt": "hola", "force_model": config.ROUTER_CHEAP_MODEL})
    assert allowed.status_code == 200


def test_open_circuits_of_both_models_do_not_call_the_provider(monkeypatch):
    from src import fallback

    monkeypatch.setattr(config, "MAX_RETRIES", 0)
    monkeypatch.setattr(config, "FALLBACK_MODEL", "gemini-2.5-flash")
    breaker = fallback.CircuitBreaker(threshold=1, cooldown=30)
    breaker.record_failure(fallback._breaker_key("gemini-2.5-pro"))
    breaker.record_failure(fallback._breaker_key("gemini-2.5-flash"))
    monkeypatch.setattr(fallback, "_breaker", breaker)
    provider = Mock(side_effect=AssertionError("should not call open circuit provider"))
    monkeypatch.setattr(fallback, "complete", provider)
    with pytest.raises(RuntimeError, match="Circuito abierto"):
        fallback.resilient_complete("gemini-2.5-pro", "hello")
    provider.assert_not_called()


def test_primary_retries_do_not_open_the_circuit_of_a_same_provider_fallback(monkeypatch):
    from src import fallback

    # Valores por defecto: tres intentos del primario (MAX_RETRIES=2) con umbral 3.
    monkeypatch.setattr(config, "MAX_RETRIES", 2)
    monkeypatch.setattr(config, "RETRY_BACKOFF", 0.0)
    monkeypatch.setattr(config, "FALLBACK_MODEL", "gemini-2.5-flash")
    monkeypatch.setattr(fallback, "_breaker", fallback.CircuitBreaker(threshold=3, cooldown=30))
    ok = ProviderResponse("flash answer", "gemini-2.5-flash", "gemini", 1, 1)

    def complete(model, prompt):
        if model == "gemini-2.5-pro":
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return ok

    provider = Mock(side_effect=complete)
    monkeypatch.setattr(fallback, "complete", provider)
    actual, note = fallback.resilient_complete("gemini-2.5-pro", "hello")
    assert actual is ok and "respaldo" in note
    called = [c.args[0] for c in provider.call_args_list]
    assert called == ["gemini-2.5-pro"] * 3 + ["gemini-2.5-flash"]
    # Con el circuito del primario ya abierto, la siguiente petición va directa al respaldo
    actual, note = fallback.resilient_complete("gemini-2.5-pro", "hello")
    assert actual is ok and "circuito abierto" in note
    assert provider.call_count == 5 and provider.call_args_list[-1].args[0] == "gemini-2.5-flash"


def test_provider_outage_is_503_without_details(monkeypatch):
    client, process = _api_client(monkeypatch)
    process.side_effect = RuntimeError("https://provider.internal/v1?key=SECRET")
    r = client.post("/v1/chat", json={"prompt": "hola"})
    assert r.status_code == 503
    assert "SECRET" not in r.text


def test_fallback_note_does_not_echo_provider_message(monkeypatch):
    from src import fallback

    monkeypatch.setattr(config, "MAX_RETRIES", 0)
    monkeypatch.setattr(config, "FALLBACK_MODEL", "ollama/qwen3")
    monkeypatch.setattr(fallback, "_breaker", fallback.CircuitBreaker(threshold=5, cooldown=30))
    ok = ProviderResponse(text="ok", model="ollama/qwen3", provider="ollama",
                          input_tokens=1, output_tokens=1)

    def complete(model, prompt):
        if model == "gemini-2.5-pro":
            raise RuntimeError("upstream said: key=SECRET prompt=hello")
        return ok

    monkeypatch.setattr(fallback, "complete", complete)
    resp, note = fallback.resilient_complete("gemini-2.5-pro", "hello")
    assert resp is ok
    assert "SECRET" not in note and "RuntimeError" in note


def test_slm_router_failure_reason_carries_no_exception_message(monkeypatch):
    router = importlib.import_module("src.router")
    providers = importlib.import_module("src.providers")
    monkeypatch.setattr(config, "ROUTER_MODE", "slm")

    def boom(model, prompt):
        raise ConnectionError("http://ollama.internal:11434/api/generate refused: secret-body")

    monkeypatch.setattr(providers, "complete", boom)
    model, reason = router.route("hola")
    assert model == config.ROUTER_CHEAP_MODEL
    assert "ConnectionError" in reason
    assert "ollama.internal" not in reason and "secret-body" not in reason


def test_circuit_breaker_counts_concurrent_failures():
    fallback = importlib.import_module("src.fallback")
    breaker = fallback.CircuitBreaker(threshold=10_000, cooldown=30)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: breaker.record_failure("p:m"), range(2000)))
    assert breaker._fails["p:m"] == 2000


def test_langfuse_trace_uses_current_api_and_one_client(monkeypatch):
    gateway = importlib.import_module("src.gateway")
    client = Mock()
    get_client = Mock(return_value=client)
    monkeypatch.setitem(sys.modules, "langfuse", SimpleNamespace(get_client=get_client))
    monkeypatch.setattr(gateway, "_langfuse_client", None)
    resp = ProviderResponse("answer", "gemini-2.5-flash", "gemini", 3, 5)
    gateway._maybe_langfuse("q", resp, 0.001, "rules")
    gateway._maybe_langfuse("q", resp, 0.001, "rules")
    get_client.assert_called_once()
    assert client.start_observation.call_count == 2
    kwargs = client.start_observation.call_args.kwargs
    assert kwargs["as_type"] == "generation" and kwargs["model"] == "gemini-2.5-flash"
    assert client.start_observation.return_value.end.call_count == 2


def test_cache_embedding_model_is_loaded_once_under_concurrent_calls(tmp_path, monkeypatch):
    import threading
    import time

    built = []
    lock = threading.Lock()

    class SlowTextEmbedding:
        def __init__(self, model_name=None):
            time.sleep(0.05)
            with lock:
                built.append(self)

        def embed(self, texts):
            return [np.array([1.0, 0.0], dtype=np.float32) for _ in texts]

    monkeypatch.setitem(sys.modules, "fastembed", SimpleNamespace(TextEmbedding=SlowTextEmbedding))
    monkeypatch.setattr(config, "CACHE_PATH", tmp_path)
    monkeypatch.setattr(config, "CACHE_ENABLED", True)
    cache = SemanticCache()
    # `_embed()` corre fuera del lock de la caché: la carga perezosa del modelo
    # tiene que seguir siendo única aunque lleguen las primeras peticiones a la vez.
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda i: cache.put(f"pregunta {i}", "respuesta", "modelo"), range(8)))
    assert len(built) == 1
    assert cache.get("pregunta 0") is not None


class _ProviderHTTPError(Exception):
    """Como google.genai.errors.APIError (``code``) u ollama.ResponseError (``status_code``)."""

    def __init__(self, status: int, attr: str = "code") -> None:
        super().__init__(f"HTTP {status}")
        setattr(self, attr, status)


@pytest.mark.parametrize("attr", ["code", "status_code"])
def test_rejected_request_neither_retries_nor_opens_circuits(monkeypatch, attr):
    from src import fallback

    monkeypatch.setattr(config, "MAX_RETRIES", 2)
    monkeypatch.setattr(config, "RETRY_BACKOFF", 0.0)
    monkeypatch.setattr(config, "FALLBACK_MODEL", "gemini-2.5-flash")
    breaker = fallback.CircuitBreaker(threshold=3, cooldown=30)
    monkeypatch.setattr(fallback, "_breaker", breaker)
    provider = Mock(side_effect=_ProviderHTTPError(400, attr))
    monkeypatch.setattr(fallback, "complete", provider)
    with pytest.raises(_ProviderHTTPError):
        fallback.resilient_complete("gemini-2.5-pro", "prompt que el proveedor rechaza")
    # Un intento en el primario y otro en el respaldo, sin reintentos...
    assert [c.args[0] for c in provider.call_args_list] == ["gemini-2.5-pro", "gemini-2.5-flash"]
    # ...y ningún circuito abierto: el resto de clientes sigue usando los dos modelos.
    assert not breaker.is_open(fallback._breaker_key("gemini-2.5-pro"))
    assert not breaker.is_open(fallback._breaker_key("gemini-2.5-flash"))


@pytest.mark.parametrize("status", [429, 500, 503])
def test_transient_provider_errors_are_still_retried(monkeypatch, status):
    from src import fallback

    monkeypatch.setattr(config, "MAX_RETRIES", 2)
    monkeypatch.setattr(config, "RETRY_BACKOFF", 0.0)
    monkeypatch.setattr(fallback, "_breaker", fallback.CircuitBreaker(threshold=10, cooldown=30))
    ok = ProviderResponse("ok", "gemini-2.5-pro", "gemini", 1, 1)
    provider = Mock(side_effect=[_ProviderHTTPError(status), _ProviderHTTPError(status), ok])
    monkeypatch.setattr(fallback, "complete", provider)
    actual, note = fallback.resilient_complete("gemini-2.5-pro", "hello")
    assert actual is ok and note == "" and provider.call_count == 3


class _BrokenCache:
    """Caché cuyo modelo de embeddings no se puede cargar (sin red, disco lleno...)."""

    def __init__(self, fail_get: bool = True, fail_put: bool = True) -> None:
        self.fail_get, self.fail_put = fail_get, fail_put
        self.puts = 0

    def get(self, prompt, *, context=""):
        if self.fail_get:
            raise OSError("no se pudo descargar BAAI/bge-small-en-v1.5")

    def put(self, prompt, response, model, *, context=""):
        self.puts += 1
        if self.fail_put:
            raise OSError("No space left on device")


@pytest.mark.parametrize("fail_get,fail_put", [(True, True), (False, True), (True, False)])
def test_a_broken_cache_does_not_take_the_gateway_down(monkeypatch, fail_get, fail_put):
    """La caché es una optimización: si falla, la petición sigue sin ella.

    Antes su excepción subía hasta /v1/chat como un 503 «ningún proveedor
    disponible» aunque el proveedor respondiera, o tiraba una respuesta ya cobrada.
    """
    gateway = importlib.import_module("src.gateway")
    monkeypatch.setattr(config, "LANGFUSE_ENABLED", False)
    broken = _BrokenCache(fail_get=fail_get, fail_put=fail_put)
    monkeypatch.setattr(gateway, "_cache", broken)
    answer = ProviderResponse("respuesta", "gemini-2.5-flash", "gemini", 3, 5)
    provider = Mock(return_value=(answer, ""))
    monkeypatch.setattr(gateway, "resilient_complete", provider)
    before = gateway.stats_snapshot()["requests"]

    result = gateway.process_request("hola")

    assert result.response == "respuesta" and not result.cached
    provider.assert_called_once()
    assert broken.puts == 1
    assert gateway.stats_snapshot()["requests"] == before + 1


@pytest.mark.parametrize("status", [400, 413, 422])
def test_a_rejected_prompt_is_a_4xx_not_a_retry_later_503(monkeypatch, status):
    """El proveedor rechaza la petición: repetirla da lo mismo. La API respondía 503
    «reintenta más tarde» y el cliente la repetía sin fin; ahora, su mismo código."""
    client, process = _api_client(monkeypatch)
    error = _ProviderHTTPError(status, "status_code")
    error.args = ("upstream https://provider.internal/v1?key=SECRET rechazó: hola",)
    process.side_effect = error
    r = client.post("/v1/chat", json={"prompt": "hola"})
    assert r.status_code == status
    assert "SECRET" not in r.text and "hola" not in r.text


def test_a_prompt_rejected_by_primary_and_fallback_reaches_the_client_as_4xx(monkeypatch):
    from fastapi.testclient import TestClient

    from src import fallback

    gateway = importlib.import_module("src.gateway")
    monkeypatch.setattr(config, "GATEWAY_API_KEY", "")
    monkeypatch.setattr(config, "MAX_RETRIES", 2)
    monkeypatch.setattr(config, "RETRY_BACKOFF", 0.0)
    monkeypatch.setattr(config, "FALLBACK_MODEL", "gemini-2.5-flash")
    monkeypatch.setattr(fallback, "_breaker", fallback.CircuitBreaker(threshold=3, cooldown=30))
    provider = Mock(side_effect=_ProviderHTTPError(400, "code"))
    monkeypatch.setattr(fallback, "complete", provider)
    r = TestClient(gateway.app).post(
        "/v1/chat", json={"prompt": "prompt que el proveedor rechaza", "use_cache": False}
    )
    assert r.status_code == 400
    # Un intento en el modelo elegido y otro en el respaldo, sin reintentos.
    assert provider.call_count == 2


def test_a_provider_outage_after_a_rejection_is_still_503(monkeypatch):
    client, process = _api_client(monkeypatch)
    process.side_effect = _ProviderHTTPError(503, "code")
    assert client.post("/v1/chat", json={"prompt": "hola"}).status_code == 503


@pytest.mark.parametrize(
    ("primary_status", "fallback_status"),
    [(503, 400), (400, 503)],
    ids=["primario-caido-respaldo-rechaza", "primario-rechaza-respaldo-caido"],
)
def test_a_rejection_is_only_a_4xx_when_no_model_was_just_down(
    monkeypatch, primary_status, fallback_status
):
    """Si uno de los dos modelos solo estaba caído, el rechazo del otro no es definitivo:
    el cliente debe reintentar más tarde (503), no dar el prompt por inválido."""
    from fastapi.testclient import TestClient

    from src import fallback

    gateway = importlib.import_module("src.gateway")
    monkeypatch.setattr(config, "GATEWAY_API_KEY", "")
    monkeypatch.setattr(config, "MAX_RETRIES", 0)
    monkeypatch.setattr(config, "RETRY_BACKOFF", 0.0)
    monkeypatch.setattr(config, "FALLBACK_MODEL", "gemini-2.5-flash")
    monkeypatch.setattr(fallback, "_breaker", fallback.CircuitBreaker(threshold=3, cooldown=30))
    models: list[str] = []

    def provider(model, prompt):
        models.append(model)
        raise _ProviderHTTPError(fallback_status if model == "gemini-2.5-flash" else primary_status)

    monkeypatch.setattr(fallback, "complete", provider)
    r = TestClient(gateway.app).post(
        "/v1/chat", json={"prompt": "prompt que el proveedor rechaza", "use_cache": False}
    )
    assert models[-1] == "gemini-2.5-flash" and models[0] != "gemini-2.5-flash"
    assert r.status_code == 503


# Estado de cada modelo -> resultado para el cliente: "ok", 413 (rechazo definitivo,
# el código del proveedor) o 503 (reintenta más tarde). Un rechazo solo es definitivo
# si lo han dado todos los modelos que podían atender la petición: si uno estaba caído
# o con el circuito abierto, puede aceptarla en cuanto se recupere.
_PRIMARY, _FALLBACK = "gemini-2.5-pro", "gemini-2.5-flash"
_COMBINATIONS = [
    ("ok", "rechaza", "ok"),
    ("rechaza", "ok", "ok"),
    ("rechaza", "rechaza", 413),
    ("rechaza", "caído", 503),
    ("rechaza", "circuito", 503),
    ("caído", "ok", "ok"),
    ("caído", "rechaza", 503),
    ("caído", "caído", 503),
    ("caído", "circuito", 503),
    ("circuito", "ok", "ok"),
    ("circuito", "rechaza", 503),
    ("circuito", "caído", 503),
    ("circuito", "circuito", 503),
]


@pytest.mark.parametrize(("primary", "fallback_state", "expected"), _COMBINATIONS)
def test_every_primary_and_fallback_combination(monkeypatch, primary, fallback_state, expected):
    from src import fallback

    monkeypatch.setattr(config, "MAX_RETRIES", 0)
    monkeypatch.setattr(config, "RETRY_BACKOFF", 0.0)
    monkeypatch.setattr(config, "FALLBACK_MODEL", _FALLBACK)
    breaker = fallback.CircuitBreaker(threshold=1, cooldown=30)
    monkeypatch.setattr(fallback, "_breaker", breaker)
    states = {_PRIMARY: primary, _FALLBACK: fallback_state}
    for model, state in states.items():
        if state == "circuito":
            breaker.record_failure(fallback._breaker_key(model))

    def provider(model, prompt):
        state = states[model]
        assert state != "circuito", f"{model} tiene el circuito abierto y no debía llamarse"
        if state == "ok":
            return ProviderResponse("ok", model, "gemini", 1, 1)
        raise _ProviderHTTPError(413 if state == "rechaza" else 503)

    monkeypatch.setattr(fallback, "complete", provider)
    try:
        fallback.resilient_complete(_PRIMARY, "prompt")
        outcome = "ok"
    except Exception as exc:  # noqa: BLE001 - se clasifica igual que en gateway.chat
        outcome = fallback.request_error_status(exc) or 503
    assert outcome == expected


@pytest.mark.parametrize(("state", "expected"), [("rechaza", 413), ("caído", 503), ("circuito", 503)])
def test_a_request_routed_to_the_fallback_model_itself_has_no_second_chance(monkeypatch, state, expected):
    """Sin otro modelo al que pasar la petición, su rechazo es definitivo."""
    from src import fallback

    monkeypatch.setattr(config, "MAX_RETRIES", 0)
    monkeypatch.setattr(config, "FALLBACK_MODEL", _FALLBACK)
    breaker = fallback.CircuitBreaker(threshold=1, cooldown=30)
    if state == "circuito":
        breaker.record_failure(fallback._breaker_key(_FALLBACK))
    monkeypatch.setattr(fallback, "_breaker", breaker)
    monkeypatch.setattr(
        fallback, "complete", Mock(side_effect=_ProviderHTTPError(413 if state == "rechaza" else 503))
    )
    with pytest.raises(Exception) as excinfo:
        fallback.resilient_complete(_FALLBACK, "prompt")
    assert (fallback.request_error_status(excinfo.value) or 503) == expected
