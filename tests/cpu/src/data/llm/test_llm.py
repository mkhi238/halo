import json
import threading
import time
from pathlib import Path

import duckdb
import httpx
import pytest

from src.data.llm.llm import (
    MAX_ATTEMPTS,
    BudgetExceeded,
    LLMClient,
    Model,
    Provider,
    ProviderError,
    load_providers,
)

KEY = "sk-test-secret-value"
MESSAGES = [{"role": "user", "content": "hi"}]


def _provider(stop_usd: float = 80.0, cap_usd: float = 100.0) -> Provider:
    model = Model(input_usd_per_1m=1.0, output_usd_per_1m=10.0, price_verified=True)
    return Provider("fake", "https://fake.test/v1", "FAKE_API_KEY", stop_usd, cap_usd, {"m": model})


def _ok(tokens_in: int = 1000, tokens_out: int = 100, text: str = "answer") -> httpx.Response:
    body = {
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": tokens_in, "completion_tokens": tokens_out},
    }
    return httpx.Response(200, json=body)


def _client(handler, provider: Provider | None = None, con=None, sleeps: list | None = None) -> LLMClient:
    provider = provider or _provider()
    sleeps = [] if sleeps is None else sleeps
    return LLMClient(
        providers={provider.name: provider},
        con=con or duckdb.connect(),
        transport=httpx.MockTransport(handler),
        env_file=Path("/nonexistent/.env"),
        sleep=sleeps.append,
    )


def _ledger(client: LLMClient) -> list[tuple]:
    return client._con.execute(
        "SELECT provider, model, purpose, tokens_in, tokens_out, cost_usd, ok, error FROM spend.calls ORDER BY ts"
    ).fetchall()


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("FAKE_API_KEY", KEY)


def test_cost_is_per_million_tokens():
    model = Model(input_usd_per_1m=0.30, output_usd_per_1m=1.20, price_verified=True)
    assert model.cost(1_000_000, 0) == pytest.approx(0.30)
    assert model.cost(0, 1_000_000) == pytest.approx(1.20)
    assert model.cost(2_000, 500) == pytest.approx(0.0006 + 0.0006)


def test_successful_call_returns_reply_and_records_it():
    requests = []

    def handler(request):
        requests.append(request)
        return _ok(1000, 100)

    client = _client(handler)
    reply = client.chat("fake", "m", MESSAGES, max_tokens=200, temperature=0.5, purpose="descriptions")
    assert (reply.text, reply.tokens_in, reply.tokens_out, reply.finish_reason) == ("answer", 1000, 100, "stop")
    assert reply.cost_usd == pytest.approx(1000 / 1e6 + 100 * 10 / 1e6)
    assert str(requests[0].url) == "https://fake.test/v1/chat/completions"
    assert requests[0].headers["authorization"] == f"Bearer {KEY}"
    assert json.loads(requests[0].content) == {
        "model": "m",
        "messages": MESSAGES,
        "max_tokens": 200,
        "temperature": 0.5,
    }
    assert _ledger(client) == [("fake", "m", "descriptions", 1000, 100, pytest.approx(reply.cost_usd), True, None)]
    assert client.spent("fake") == pytest.approx(reply.cost_usd)


def test_refuses_a_call_that_could_pass_stop_without_sending_it():
    requests = []
    client = _client(lambda request: requests.append(request) or _ok(), _provider(stop_usd=1.0))
    client._con.execute("INSERT INTO spend.calls VALUES (now()::TIMESTAMP, 'fake', 'm', 'x', 0, 0, 0.999, true, NULL)")
    # Worst case of max_tokens=1000 at $10/1M is $0.01, which would pass the $1 stop.
    with pytest.raises(BudgetExceeded, match=r"would pass \$1$"):
        client.chat("fake", "m", MESSAGES, max_tokens=1000, temperature=0, purpose="x")
    assert requests == []
    client.chat("fake", "m", MESSAGES, max_tokens=10, temperature=0, purpose="x")
    assert len(requests) == 1


def test_retries_429_and_5xx_then_succeeds():
    statuses = iter([429, 503])
    sleeps = []

    def handler(request):
        status = next(statuses, None)
        return _ok() if status is None else httpx.Response(status, json={"error": {"message": "busy"}})

    client = _client(handler, sleeps=sleeps)
    reply = client.chat("fake", "m", MESSAGES, max_tokens=100, temperature=0, purpose="x")
    assert reply.text == "answer"
    assert len(sleeps) == 2
    assert [row[6] for row in _ledger(client)] == [True]


def test_gives_up_after_max_attempts():
    calls = []
    client = _client(lambda request: calls.append(1) or httpx.Response(500, text="down"))
    with pytest.raises(ProviderError, match=f"after {MAX_ATTEMPTS} attempts.*HTTP 500: down"):
        client.chat("fake", "m", MESSAGES, max_tokens=100, temperature=0, purpose="x")
    assert len(calls) == MAX_ATTEMPTS
    assert [(row[5], row[6]) for row in _ledger(client)] == [(0.0, False)]


def test_timeout_is_charged_worst_case_and_retries_stay_under_cap():
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    # Each attempt's worst case is about $0.01 (1000 output tokens at $10/1M), so the cap stops the third attempt.
    client = _client(handler, _provider(stop_usd=0.015, cap_usd=0.025))
    with pytest.raises(BudgetExceeded, match=r"would pass \$0\.025$"):
        client.chat("fake", "m", MESSAGES, max_tokens=1000, temperature=0, purpose="x")
    rows = _ledger(client)
    assert len(rows) == 2
    assert all(not ok and "ReadTimeout" in error for *_, ok, error in rows)
    assert client.spent("fake") <= 0.025


def test_non_retryable_4xx_raises_with_the_provider_message():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(400, json={"error": {"message": "model not found"}})

    client = _client(handler)
    with pytest.raises(ProviderError, match="HTTP 400: model not found") as info:
        client.chat("fake", "m", MESSAGES, max_tokens=100, temperature=0, purpose="x")
    assert KEY not in str(info.value)
    assert len(calls) == 1
    assert [(row[5], row[6]) for row in _ledger(client)] == [(0.0, False)]


def test_missing_key_names_the_env_var(monkeypatch):
    monkeypatch.delenv("FAKE_API_KEY")
    requests = []
    client = _client(lambda request: requests.append(request) or _ok())
    with pytest.raises(RuntimeError, match="FAKE_API_KEY is not set"):
        client.chat("fake", "m", MESSAGES, max_tokens=10, temperature=0, purpose="x")
    assert requests == []


def test_key_is_read_from_the_env_file(monkeypatch, tmp_path):
    monkeypatch.delenv("FAKE_API_KEY")
    env_file = tmp_path / ".env"
    env_file.write_text(f"# comment\nOTHER=1\nFAKE_API_KEY='{KEY}'\n")
    client = LLMClient(providers={"fake": _provider()}, con=duckdb.connect(), env_file=env_file)
    assert client.find_api_key(_provider()) == KEY
    env_file.write_text("FAKE_API_KEY=\n")
    client = LLMClient(providers={"fake": _provider()}, con=duckdb.connect(), env_file=env_file)
    assert client.find_api_key(_provider()) is None


def test_concurrent_calls_never_pass_stop():
    # Each call's worst case is $0.0101 (1000 output tokens at $10/1M plus the prompt); stop $0.05 admits four.
    def handler(request):
        time.sleep(0.02)
        return _ok(10, 1000)

    client = _client(handler, _provider(stop_usd=0.05, cap_usd=0.06))
    barrier = threading.Barrier(20)
    outcomes = []

    def call():
        barrier.wait()
        try:
            client.chat("fake", "m", MESSAGES, max_tokens=1000, temperature=0, purpose="x")
            outcomes.append("ok")
        except BudgetExceeded:
            outcomes.append("refused")

    threads = [threading.Thread(target=call) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert outcomes.count("ok") == 4
    assert outcomes.count("refused") == 16
    assert client.spent("fake") <= 0.05
    assert len(_ledger(client)) == 4


def test_configured_providers_load():
    providers = load_providers()
    assert {name: (p.stop_usd, p.cap_usd) for name, p in providers.items()} == {
        "mistral": (80, 100),
        "nebius": (114, 115),
        "openrouter": (42, 44),
    }
    for provider in providers.values():
        assert provider.base_url.startswith("https://") and not provider.base_url.endswith("/")
        assert all(m.input_usd_per_1m > 0 and m.output_usd_per_1m > 0 for m in provider.models.values())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
