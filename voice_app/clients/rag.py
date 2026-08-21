from __future__ import annotations

import time
from typing import Any

import httpx

from ..contracts import RAGContext, RAGLatency, RAGResult, ServiceStatus
from ..errors import ContractError, ServiceError
from .base import clean_base_url, expect_json_object, response_error


class RAGClient:
    """Adapter for ntdd2k5-2005/rag-service POST /v1/retrieval."""

    service_name = "RAG"

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = 120.0,
        require_rerank_applied: bool = True,
    ) -> None:
        self.base_url = clean_base_url(base_url)
        self.require_rerank_applied = require_rerank_applied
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
                ready=data.get("status") == "ready",
                latency_ms=latency,
                message="RAG service ready",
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

    def retrieve(
        self,
        query: str,
        *,
        mode: str,
        rerank: bool,
        top_k: int,
        candidate_k: int,
        filters: list[dict[str, Any]] | None = None,
        debug: bool = False,
    ) -> RAGResult:
        if not query.strip():
            raise ServiceError(self.service_name, "Query is empty")
        if candidate_k < top_k:
            raise ServiceError(
                self.service_name,
                "candidate_k must be >= top_k",
            )

        # RAG RetrievalRequest is strict (extra='forbid'), so keep this
        # payload exactly aligned to current upstream fields.
        payload = {
            "query": query.strip(),
            "mode": mode,
            "rerank": bool(rerank),
            "top_k": int(top_k),
            "candidate_k": int(candidate_k),
            "filters": filters or [],
            "debug": bool(debug),
        }

        started = time.perf_counter()
        try:
            r = self.client.post(f"{self.base_url}/v1/retrieval", json=payload)
        except httpx.TimeoutException as exc:
            raise ServiceError(self.service_name, "Retrieval timed out") from exc
        except httpx.HTTPError as exc:
            raise ServiceError(self.service_name, f"HTTP error: {exc}") from exc

        client_ms = (time.perf_counter() - started) * 1000
        if r.status_code != 200:
            raise response_error(self.service_name, r)

        body = expect_json_object(self.service_name, r)
        required = {"query", "mode", "rerank_requested", "rerank_applied", "contexts", "latency"}
        missing = required - set(body)
        if missing:
            raise ContractError(f"RAG: response missing fields: {sorted(missing)}")

        if (
            rerank
            and self.require_rerank_applied
            and not bool(body.get("rerank_applied"))
        ):
            diagnostics = body.get("diagnostics")
            raise ServiceError(
                self.service_name,
                "Reranker was requested but upstream returned rerank_applied=false",
                details=diagnostics,
            )

        contexts = [RAGContext.model_validate(x) for x in body["contexts"]]
        latency = RAGLatency.model_validate(body["latency"])

        return RAGResult(
            query=body["query"],
            mode=body["mode"],
            rerank_requested=bool(body["rerank_requested"]),
            rerank_applied=bool(body["rerank_applied"]),
            contexts=contexts,
            latency=latency,
            client_latency_ms=client_ms,
        )
