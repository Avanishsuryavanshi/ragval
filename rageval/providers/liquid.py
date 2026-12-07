"""Liquid adapter for the System One decisions API."""

import asyncio
import json
import os
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx

from ..models import DecisionResponse
from .base import (
    DecisionProviderError,
    MalformedDecisionResponseError,
    normalize_decision_response,
)

LIQUID_DECISIONS_URL = "https://api.liquid.ai/decisions/v1/systemone"
DEFAULT_LIQUID_MODEL = "d1.2"


class MissingLiquidApiKeyError(DecisionProviderError):
    """Raised when LIQUID_API_KEY is unavailable."""


class LiquidAuthenticationError(DecisionProviderError):
    """Raised when Liquid rejects the supplied API key."""


class LiquidInvalidModelError(DecisionProviderError):
    """Raised when Liquid cannot resolve the configured model."""


class LiquidInvalidRequestError(DecisionProviderError):
    """Raised when Liquid rejects request parameters."""


class LiquidTransientError(DecisionProviderError):
    """Raised after transient Liquid failures exhaust retries."""


class LiquidMalformedResponseError(MalformedDecisionResponseError):
    """Raised when Liquid's response cannot be normalized to DecisionResponse."""


class LiquidDecisionProvider:
    provider = "liquid"

    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_LIQUID_MODEL,
        max_retries: int = 2,
        timeout: float = 60.0,
        client: httpx.AsyncClient | None = None,
        retry_delay: float = 0.5,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if max_retries < 0:
            raise ValueError("max_retries must be zero or greater")
        self.api_key = api_key if api_key is not None else os.getenv("LIQUID_API_KEY")
        if not self.api_key:
            raise MissingLiquidApiKeyError("LIQUID_API_KEY is required for Liquid")
        self.model = model
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._sleep = sleep
        self._client = client or httpx.AsyncClient(timeout=timeout)
        self._owns_client = client is None

    async def __aenter__(self) -> "LiquidDecisionProvider":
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
            raise ValueError("at least one decision question is required")
        payload = {"model": self.model, "state": state, "questions": questions}

        for attempt in range(self.max_retries + 1):
            try:
                response = await self._client.post(
                    LIQUID_DECISIONS_URL,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                if attempt == self.max_retries:
                    raise LiquidTransientError(
                        f"Liquid request failed after {attempt + 1} attempt(s): {type(exc).__name__}"
                    ) from exc
                await self._sleep(self.retry_delay * (2**attempt))
                continue

            if response.status_code in (401, 403):
                raise LiquidAuthenticationError(
                    f"Liquid authentication failed (HTTP {response.status_code})"
                )
            if response.status_code == 404:
                raise LiquidInvalidModelError("Liquid could not find the configured model (HTTP 404)")
            if response.status_code == 400:
                raise LiquidInvalidRequestError("Liquid rejected the decisions request (HTTP 400)")
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == self.max_retries:
                    raise LiquidTransientError(
                        f"Liquid temporary failure after {attempt + 1} attempt(s) "
                        f"(HTTP {response.status_code})"
                    )
                await self._sleep(self._retry_after(response, attempt))
                continue
            if response.is_error:
                raise DecisionProviderError(f"Liquid request failed (HTTP {response.status_code})")

            try:
                payload = response.json()
                print(
                    "Liquid raw response: "
                    + json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
                )
                return normalize_decision_response(payload, "liquid", self.model)
            except (TypeError, ValueError, MalformedDecisionResponseError) as exc:
                raise LiquidMalformedResponseError(
                    "Liquid returned a response that does not match the decisions contract"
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
