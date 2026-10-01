"""OpenRouter adapter for the TypeSafe Jev Decisions API."""

import asyncio
import os
from collections.abc import Awaitable, Callable
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from typing import Any

import httpx
from ..models import DecisionResponse
from .base import (
    DecisionProviderError,
    MalformedDecisionResponseError,
    normalize_decision_response,
)

OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
DEFAULT_JEV_MODEL = "typesafe/jev-1.13"


class MissingApiKeyError(DecisionProviderError):
    """Raised when OPENROUTER_API_KEY is unavailable."""


class AuthenticationError(DecisionProviderError):
    """Raised for unauthorized or forbidden provider requests."""


class InvalidModelError(DecisionProviderError):
    """Raised when OpenRouter cannot resolve the configured model."""


class InvalidRequestError(DecisionProviderError):
    """Raised when OpenRouter rejects request parameters."""


class TransientProviderError(DecisionProviderError):
    """Raised after exhausting retries on a temporary provider failure."""


class MalformedResponseError(MalformedDecisionResponseError):
    """Raised when a successful HTTP response violates the Decisions schema."""


class OpenRouterJevProvider:
    provider = "openrouter"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_JEV_MODEL,
        max_retries: int = 2,
        timeout: float = 60.0,
        client: httpx.AsyncClient | None = None,
        retry_delay: float = 0.5,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be zero or greater")
        self.api_key = api_key if api_key is not None else os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise MissingApiKeyError("OPENROUTER_API_KEY is required for OpenRouter Jev")
        self.model = model
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._sleep = sleep
        self._client = client or httpx.AsyncClient(timeout=timeout)
        self._owns_client = client is None

    async def __aenter__(self) -> "OpenRouterJevProvider":
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def close(self) -> None:
        if self._owns_client and not self._client.is_closed:
            await self._client.aclose()

    async def evaluate(
        self,
        state: dict[str, object],
        questions: dict[str, dict[str, object]],
    ) -> DecisionResponse:
        if not questions:
            raise ValueError("at least one Jev question is required")
        payload = {"model": self.model, "state": state, "questions": questions}

        for attempt in range(self.max_retries + 1):
            try:
                response = await self._client.post(
                    OPENROUTER_DECISIONS_URL,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                if attempt == self.max_retries:
                    raise TransientProviderError(
                        f"OpenRouter request failed after {attempt + 1} attempt(s): {type(exc).__name__}"
                    ) from exc
                await self._sleep(self.retry_delay * (2**attempt))
                continue

            if response.status_code in (401, 403):
                raise AuthenticationError(
                    f"OpenRouter authentication failed (HTTP {response.status_code})"
                )
            if response.status_code == 404:
                raise InvalidModelError("OpenRouter could not find the configured Jev model (HTTP 404)")
            if response.status_code == 400:
                raise InvalidRequestError("OpenRouter rejected the Decisions request (HTTP 400)")

            if response.status_code == 429 or response.status_code >= 500:
                if attempt == self.max_retries:
                    raise TransientProviderError(
                        f"OpenRouter temporary failure after {attempt + 1} attempt(s) "
                        f"(HTTP {response.status_code})"
                    )
                await self._sleep(self._retry_after(response, attempt))
                continue

            if response.is_error:
                raise DecisionProviderError(f"OpenRouter request failed (HTTP {response.status_code})")

            try:
                return normalize_decision_response(response.json(), "openrouter", self.model)
            except (TypeError, ValueError, MalformedDecisionResponseError) as exc:
                raise MalformedResponseError(
                    "OpenRouter returned a response that does not match the Decisions schema"
                ) from exc

        raise AssertionError("unreachable retry state")

    def _retry_after(self, response: httpx.Response, attempt: int) -> float:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return max(0.0, float(retry_after))
            except ValueError:
                try:
                    retry_at = parsedate_to_datetime(retry_after)
                    if retry_at.tzinfo is None:
                        retry_at = retry_at.replace(tzinfo=timezone.utc)
                    return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
                except (TypeError, ValueError, OverflowError):
                    pass
        return self.retry_delay * (2**attempt)