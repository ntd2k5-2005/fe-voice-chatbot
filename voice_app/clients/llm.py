from __future__ import annotations

import time
from typing import Iterable

import httpx

from ..contracts import ChatMessage, LLMResult, ServiceStatus
from ..errors import ContractError, ServiceError
from .base import clean_base_url, expect_json_object, response_error


class LLMClient:
    """Adapter for current modular LLM-Model POST /v1/chat."""

    service_name = "LLM"

    def __init__(self, base_url: str, timeout_s: float = 180.0) -> None:
        self.base_url = clean_base_url(base_url)
        self.client = httpx.Client(timeout=httpx.Timeout(timeout_s))

    def close(self) -> None:
        self.client.close()

    def health(self) -> ServiceStatus:
        started = time.perf_counter()
        try:
            r = self.client.get(f"{self.base_url}/health/ready")
            latency = (time.perf_counter() - started) * 1000
            if r.status_code != 200:
                return ServiceStatus(
                    service=self.service_name,
                    reachable=True,
                    ready=False,
                    latency_ms=latency,
                    message=f"HTTP {r.status_code}",
                )
            data = expect_json_object(self.service_name, r)
            return ServiceStatus(
                service=self.service_name,
                reachable=True,
                ready=data.get("status") == "healthy",
                latency_ms=latency,
                message="Qwen/Ollama service ready",
                details=data,
            )
        except Exception as exc:
            return ServiceStatus(
                service=self.service_name,
                reachable=False,
                ready=False,
                latency_ms=(time.perf_counter() - started) * 1000,
                message=str(exc),
            )

    def chat(
        self,
        messages: Iterable[ChatMessage | dict],
        *,
        temperature: float,
        top_p: float,
        max_tokens: int,
    ) -> LLMResult:
        normalized = []
        for msg in messages:
            if isinstance(msg, ChatMessage):
                normalized.append(msg.model_dump())
            else:
                normalized.append(ChatMessage.model_validate(msg).model_dump())

        payload = {
            "messages": normalized,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_tokens": int(max_tokens),
        }

        started = time.perf_counter()
        try:
            r = self.client.post(f"{self.base_url}/v1/chat", json=payload)
        except httpx.TimeoutException as exc:
            raise ServiceError(self.service_name, "Chat request timed out") from exc
        except httpx.HTTPError as exc:
            raise ServiceError(self.service_name, f"HTTP error: {exc}") from exc

        client_ms = (time.perf_counter() - started) * 1000
        if r.status_code != 200:
            raise response_error(self.service_name, r)

        body = expect_json_object(self.service_name, r)
        message = body.get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ContractError(
                "LLM: response missing message.content string"
            )

        return LLMResult(
            text=message["content"].strip(),
            model=body.get("model"),
            timestamp=body.get("timestamp"),
            request_id=r.headers.get("X-Request-ID"),
            client_latency_ms=client_ms,
        )
