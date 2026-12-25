"""LLM client protocol, the Gemini implementation and the retry policy shared with embeddings."""

import logging
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeVar

import httpx2
from google import genai
from google.genai import errors, types
from pydantic import ValidationError

from src.config import Settings
from src.schemas import LLMContractAuditResponse

logger = logging.getLogger(__name__)

TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}
REQUEST_TIMEOUT_MS = 90_000
BASE_BACKOFF_SECONDS = 2.0
MAX_BACKOFF_SECONDS = 60.0

T = TypeVar("T")


class LLMClientError(Exception):
    """The API call failed."""


class LLMUnavailableError(LLMClientError):
    """The API kept failing with transient errors (429, 5xx, network) until retries ran out."""


class LLMResponseError(LLMClientError):
    """The LLM answered, but not with valid structured output."""


@dataclass(frozen=True)
class LLMResult:
    response: LLMContractAuditResponse
    model_name: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLMClient(Protocol):
    def generate(self, system_instruction: str, user_text: str) -> LLMResult: ...


def create_genai_client(settings: Settings) -> genai.Client:
    # The SDK does not retry by default, so call_with_retry is the only retry layer.
    return genai.Client(
        api_key=settings.require_api_key(),
        http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
    )


def _server_retry_delay(error: errors.APIError) -> float:
    """Seconds requested by a google.rpc.RetryInfo detail, or 0."""
    try:
        for detail in error.details["error"]["details"]:
            if detail.get("@type", "").endswith("RetryInfo"):
                return float(detail["retryDelay"].rstrip("s"))
    except (KeyError, TypeError, ValueError, AttributeError):
        pass
    return 0.0


def call_with_retry(
    call: Callable[[], T], max_retries: int, sleep: Callable[[float], None] = time.sleep
) -> tuple[T, float]:
    """Return the result and the latency in ms of the successful attempt only."""
    for attempt in range(max_retries + 1):
        started = time.perf_counter()
        try:
            result = call()
            return result, (time.perf_counter() - started) * 1000
        except errors.APIError as exc:
            if exc.code not in TRANSIENT_STATUS_CODES:
                raise LLMClientError(f"Gemini API error {exc.code}: {exc.message}") from exc
            reason, error, server_delay = f"HTTP {exc.code}", exc, _server_retry_delay(exc)
        except httpx2.TransportError as exc:
            reason, error, server_delay = type(exc).__name__, exc, 0.0

        if attempt == max_retries:
            raise LLMUnavailableError(
                f"Gemini call failed after {attempt + 1} attempt(s): {reason}"
            ) from error
        backoff = BASE_BACKOFF_SECONDS * 2**attempt + random.uniform(0, 1)
        delay = min(max(backoff, server_delay), MAX_BACKOFF_SECONDS)
        logger.warning("Gemini %s, retrying in %.1fs", reason, delay)
        sleep(delay)
    raise AssertionError("unreachable")


class GeminiClient:
    def __init__(
        self,
        settings: Settings,
        client: genai.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._model = settings.gemini_model
        self._temperature = settings.temperature
        self._max_retries = settings.max_retries
        self._sleep = sleep
        self._client = client or create_genai_client(settings)

    def generate(
        self, system_instruction: str, user_text: str, media: Sequence[types.Part] = ()
    ) -> LLMResult:
        """Generate a structured audit.

        `media` takes image or PDF parts (`types.Part.from_bytes`). The local PII redactor only
        handles text, so anything passed here reaches the API unmasked.
        """
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=self._temperature,
            response_mime_type="application/json",
            response_schema=LLMContractAuditResponse,
        )
        response, latency_ms = call_with_retry(
            lambda: self._client.models.generate_content(
                model=self._model, contents=[*media, user_text], config=config
            ),
            self._max_retries,
            self._sleep,
        )

        if not response.text:
            raise LLMResponseError("Gemini returned no text (blocked or empty response).")
        try:
            parsed = LLMContractAuditResponse.model_validate_json(response.text)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:5]
            )
            raise LLMResponseError(f"Gemini output does not match the schema: {problems}") from exc

        usage = response.usage_metadata
        output_tokens = None
        if usage and usage.candidates_token_count is not None:
            # Thinking tokens are billed as output.
            output_tokens = usage.candidates_token_count + (usage.thoughts_token_count or 0)
        return LLMResult(
            response=parsed,
            # The API may route a retired model name to its replacement.
            model_name=response.model_version or self._model,
            latency_ms=latency_ms,
            input_tokens=usage.prompt_token_count if usage else None,
            output_tokens=output_tokens,
        )
