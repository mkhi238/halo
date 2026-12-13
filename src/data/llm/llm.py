"""Budgeted chat calls to OpenAI-compatible providers, each recorded in the DuckDB spend ledger.

`python -m src.data.llm.llm --check` lists each provider's models and spend; `--ping PROVIDER MODEL` makes one tiny call.
"""

import argparse
import json
import logging
import os
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

import duckdb
import httpx
import yaml

from src.data.store import connect

logger = logging.getLogger(__name__)

PROVIDERS_FILE = Path(__file__).with_name("llm_providers.yaml")
ENV_FILE = Path(__file__).resolve().parents[3] / ".env"
MAX_ATTEMPTS = 6
MAX_BACKOFF_S = 60.0
REQUEST_TIMEOUT_S = 600.0
PROMPT_CHARS_PER_TOKEN = 2
OPENROUTER_TEACHER = "deepseek/deepseek-v4.1-flash-1017"
LEDGER_DDL = """
CREATE SCHEMA IF NOT EXISTS spend;
CREATE TABLE IF NOT EXISTS spend.calls (
    ts TIMESTAMP, provider VARCHAR, model VARCHAR, purpose VARCHAR,
    tokens_in BIGINT, tokens_out BIGINT, cost_usd DOUBLE, ok BOOLEAN, error VARCHAR
);
"""

_default_client_lock = threading.Lock()


class BudgetExceeded(RuntimeError):
    """A call could take a provider's spend past its limit."""


class ProviderError(RuntimeError):
    """A provider refused a call or kept failing it."""


@dataclass(frozen=True)
class Model:
    input_usd_per_1m: float
    output_usd_per_1m: float
    price_verified: bool
    request: dict = field(default_factory=dict)

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        return (tokens_in * self.input_usd_per_1m + tokens_out * self.output_usd_per_1m) / 1e6


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    key_env: str
    stop_usd: float
    cap_usd: float
    models: dict[str, Model]

    def require_model(self, model: str) -> Model:
        if model not in self.models:
            raise ValueError(f"{self.name} has no priced model {model!r}; configured: {sorted(self.models)}")
        return self.models[model]


@dataclass(frozen=True)
class Reply:
    text: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    finish_reason: str | None


def load_providers(path: Path = PROVIDERS_FILE) -> dict[str, Provider]:
    """Providers from the YAML file; raises if a stop is above its cap."""
    providers = {}
    for name, spec in yaml.safe_load(path.read_text()).items():
        models = {model_id: Model(**prices) for model_id, prices in spec.pop("models").items()}
        provider = Provider(name=name, models=models, **spec)
        if provider.stop_usd > provider.cap_usd:
            raise ValueError(f"{name}: stop_usd {provider.stop_usd} is above cap_usd {provider.cap_usd}")
        providers[name] = provider
    return providers


def _read_env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    values = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.removeprefix("export ").split("=", 1)
            values[key.strip()] = value.strip().strip("'\"")
    return values


def _estimate_prompt_tokens(messages: list[dict]) -> int:
    return len(json.dumps(messages)) // PROMPT_CHARS_PER_TOKEN + 1


def _error_message(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:500]
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return error["message"]
        for key in ("error", "message", "detail"):
            if isinstance(body.get(key), str):
                return body[key]
    return json.dumps(body)[:500]


def _backoff_s(attempt: int, response: httpx.Response | None) -> float:
    retry_after = response.headers.get("retry-after", "") if response is not None else ""
    if retry_after.replace(".", "", 1).isdigit():
        return min(float(retry_after), MAX_BACKOFF_S)
    return min(2.0**attempt, MAX_BACKOFF_S) * random.uniform(0.5, 1.0)


class LLMClient:
    """Chat calls held under each provider's stop and cap; one instance is safe to share between threads."""

    def __init__(
        self,
        providers: dict[str, Provider] | None = None,
        con: duckdb.DuckDBPyConnection | None = None,
        transport: httpx.BaseTransport | None = None,
        env_file: Path = ENV_FILE,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.providers = load_providers() if providers is None else providers
        self._con = connect() if con is None else con
        self._con.execute(LEDGER_DDL)
        self._http = httpx.Client(transport=transport, timeout=REQUEST_TIMEOUT_S)
        self._env = _read_env_file(env_file)
        self._env_file = env_file
        self._sleep = sleep
        self._lock = threading.Lock()
        self._reserved = dict.fromkeys(self.providers, 0.0)

    def chat(
        self,
        provider: str,
        model: str,
        messages: list[dict],
        *,
        max_tokens: int,
        temperature: float,
        purpose: str,
    ) -> Reply:
        """One chat completion; raises BudgetExceeded before a call that could pass stop_usd (retries: cap_usd)."""
        spec = self._require_provider(provider)
        price = spec.require_model(model)
        headers = {"Authorization": f"Bearer {self._require_api_key(spec)}"}
        body = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            **price.request,
        }
        worst = price.cost(_estimate_prompt_tokens(messages), max_tokens)
        limit = spec.stop_usd
        failure = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self._reserve(spec, worst, limit)
            limit = spec.cap_usd
            response = None
            try:
                response = self._http.post(f"{spec.base_url}/chat/completions", json=body, headers=headers)
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                self._settle(spec, worst)
                failure = f"{type(exc).__name__}: {exc}"
            except httpx.TransportError as exc:
                failure = f"{type(exc).__name__}: {exc}"
                # The request reached the server and may have been billed, so the ledger assumes the worst case.
                self._settle(spec, worst, (model, purpose, 0, 0, worst, False, f"{failure} (cost assumed)"))
            else:
                if response.status_code == 200:
                    return self._complete(spec, model, purpose, price, worst, response)
                self._settle(spec, worst)
                failure = f"HTTP {response.status_code}: {_error_message(response)}"
                if response.status_code != 429 and response.status_code < 500:
                    self._settle(spec, 0.0, (model, purpose, 0, 0, 0.0, False, failure))
                    raise ProviderError(f"{provider} {model}: {failure}")
            logger.warning("%s %s attempt %d/%d failed: %s", provider, model, attempt, MAX_ATTEMPTS, failure)
            if attempt < MAX_ATTEMPTS:
                self._sleep(_backoff_s(attempt, response))
        self._settle(spec, 0.0, (model, purpose, 0, 0, 0.0, False, failure))
        raise ProviderError(f"{provider} {model}: failed after {MAX_ATTEMPTS} attempts: {failure}")

    def spent(self, provider: str) -> float:
        with self._lock:
            return self._spent(provider)

    def find_api_key(self, provider: Provider) -> str | None:
        return os.environ.get(provider.key_env) or self._env.get(provider.key_env) or None

    def list_models(self, provider: str) -> set[str]:
        """Model ids the provider's /models endpoint lists; makes no paid call."""
        spec = self._require_provider(provider)
        headers = {"Authorization": f"Bearer {self._require_api_key(spec)}"}
        response = self._http.get(f"{spec.base_url}/models", headers=headers)
        if response.status_code != 200:
            raise ProviderError(f"{provider} /models: HTTP {response.status_code}: {_error_message(response)}")
        return {entry["id"] for entry in response.json()["data"]}

    def _require_provider(self, provider: str) -> Provider:
        if provider not in self.providers:
            raise ValueError(f"unknown provider {provider!r}; configured: {sorted(self.providers)}")
        return self.providers[provider]

    def _require_api_key(self, provider: Provider) -> str:
        key = self.find_api_key(provider)
        if key is None:
            raise RuntimeError(f"{provider.key_env} is not set: export it or add it to {self._env_file}")
        return key

    def _spent(self, provider: str) -> float:
        (total,) = self._con.execute(
            "SELECT coalesce(sum(cost_usd), 0) FROM spend.calls WHERE provider = ?", [provider]
        ).fetchone()
        return float(total)

    def _reserve(self, provider: Provider, amount: float, limit: float) -> None:
        with self._lock:
            committed = self._spent(provider.name) + self._reserved[provider.name]
            if committed + amount > limit:
                raise BudgetExceeded(
                    f"{provider.name}: ${committed:.4f} spent or in flight plus this call's worst case "
                    f"${amount:.4f} would pass ${limit:g}"
                )
            self._reserved[provider.name] += amount

    def _settle(self, provider: Provider, reserved: float, row: tuple | None = None) -> None:
        with self._lock:
            self._reserved[provider.name] -= reserved
            if row is not None:
                self._con.execute(
                    "INSERT INTO spend.calls VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [datetime.now(UTC).replace(tzinfo=None), provider.name, *row],
                )

    def _complete(
        self, provider: Provider, model: str, purpose: str, price: Model, worst: float, response: httpx.Response
    ) -> Reply:
        try:
            payload = response.json()
            usage = payload["usage"]
            tokens_in, tokens_out = int(usage["prompt_tokens"]), int(usage["completion_tokens"])
            choice = payload["choices"][0]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            error = f"malformed 200 response ({type(exc).__name__}: {exc}); cost assumed"
            self._settle(provider, worst, (model, purpose, 0, 0, worst, False, error))
            raise ProviderError(f"{provider.name} {model}: {error}") from exc
        cost = price.cost(tokens_in, tokens_out)
        self._settle(provider, worst, (model, purpose, tokens_in, tokens_out, cost, True, None))
        text = choice.get("message", {}).get("content") or ""
        return Reply(text, tokens_in, tokens_out, cost, choice.get("finish_reason"))


@cache
def _cached_default_client() -> LLMClient:
    return LLMClient()


def default_client() -> LLMClient:
    """The process-wide client on the project database, built once."""
    with _default_client_lock:
        return _cached_default_client()


def chat(
    provider: str, model: str, messages: list[dict], *, max_tokens: int, temperature: float, purpose: str
) -> Reply:
    """LLMClient.chat on the process-wide client, so every caller shares one budget."""
    return default_client().chat(
        provider, model, messages, max_tokens=max_tokens, temperature=temperature, purpose=purpose
    )


def _check(client: LLMClient) -> None:
    for name, provider in client.providers.items():
        logger.info(
            "%s: spent $%.4f (stop $%.2f, cap $%.2f)", name, client.spent(name), provider.stop_usd, provider.cap_usd
        )
        if client.find_api_key(provider) is None:
            logger.info("  %s not set; skipping /models", provider.key_env)
            continue
        listed = client.list_models(name)
        for model_id, model in provider.models.items():
            status = "listed" if model_id in listed else "MISSING"
            logger.info("  %-40s %s%s", model_id, status, "" if model.price_verified else " (price unverified)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true")
    action.add_argument("--ping", nargs=2, metavar=("PROVIDER", "MODEL"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    client = LLMClient()
    if args.check:
        _check(client)
        return
    provider, model = args.ping
    reply = client.chat(
        provider, model, [{"role": "user", "content": "Reply with OK."}], max_tokens=5, temperature=0, purpose="ping"
    )
    logger.info(
        "%s %s: %r (%d in, %d out, $%.6f)",
        provider,
        model,
        reply.text,
        reply.tokens_in,
        reply.tokens_out,
        reply.cost_usd,
    )


if __name__ == "__main__":
    main()
