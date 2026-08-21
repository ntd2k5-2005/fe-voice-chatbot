from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .clients import LLMClient, RAGClient, STTClient, TTSClient
from .config import AppSettings
from .contracts import (
    ChatMessage,
    PipelineResult,
    PipelineTimings,
    SourceView,
)
from .prompt_builder import PromptBuilder


class VoiceOrchestrator:
    """Coordinates STT -> RAG -> LLM -> TTS without importing model code."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        *,
        stt_client: STTClient | None = None,
        rag_client: RAGClient | None = None,
        llm_client: LLMClient | None = None,
        tts_client: TTSClient | None = None,
    ) -> None:
        self.settings = settings or AppSettings()

        self.stt = stt_client or STTClient(
            self.settings.stt_base_url,
            timeout_s=self.settings.stt_timeout_s,
        )
        self.rag = rag_client or RAGClient(
            self.settings.rag_base_url,
            timeout_s=self.settings.rag_timeout_s,
            require_rerank_applied=self.settings.rag_require_rerank_applied,
        )
        self.llm = llm_client or LLMClient(
            self.settings.llm_base_url,
            timeout_s=self.settings.llm_timeout_s,
        )
        self.tts = tts_client or TTSClient(
            self.settings.tts_base_url,
            timeout_s=self.settings.tts_timeout_s,
            sample_rate=self.settings.tts_sample_rate,
            channels=self.settings.tts_channels,
            dtype=self.settings.tts_dtype,
            reject_all_silence=self.settings.tts_reject_all_silence,
            output_dir=self.settings.tts_output_dir,
            keep_last_files=self.settings.tts_keep_last_files,
        )

        self.prompt_builder = PromptBuilder(
            system_prompt=self.settings.system_prompt,
            max_context_chars_per_item=self.settings.max_context_chars_per_item,
            max_history_turns=self.settings.max_history_turns,
        )

    def close(self) -> None:
        for client in (self.stt, self.rag, self.llm, self.tts):
            close = getattr(client, "close", None)
            if callable(close):
                close()

    def health(self) -> dict[str, Any]:
        statuses = {
            "stt": self.stt.health(),
            "rag": self.rag.health(),
            "llm": self.llm.health(),
            "tts": self.tts.health(),
        }
        reachable = all(s.reachable for s in statuses.values())
        known_not_ready = any(s.ready is False for s in statuses.values())
        return {
            "reachable": reachable,
            "ready": reachable and not known_not_ready,
            "note": (
                "TTS current upstream exposes API reachability but not model readiness; "
                "the first synthesis request is therefore the real TTS readiness check."
            ),
            "services": {
                name: status.model_dump(mode="json")
                for name, status in statuses.items()
            },
        }

    def _sources(self, rag_result) -> list[SourceView]:
        limit = self.settings.source_excerpt_chars
        views: list[SourceView] = []
        for ctx in rag_result.contexts:
            excerpt = ctx.text.strip()
            if len(excerpt) > limit:
                excerpt = excerpt[:limit].rstrip() + "…"
            views.append(
                SourceView(
                    rank=ctx.rank,
                    document_id=ctx.document_id,
                    chunk_id=ctx.chunk_id,
                    score=ctx.score,
                    score_source=ctx.score_source,
                    source=ctx.source,
                    section=ctx.section,
                    page=ctx.page,
                    heading_path=ctx.heading_path,
                    excerpt=excerpt,
                )
            )
        return views

    def process(
        self,
        *,
        audio_path: str | Path | None = None,
        query_text: str | None = None,
        history: Sequence[ChatMessage] | None = None,
        synthesize: bool = True,
        rag_mode: str | None = None,
        rerank: bool | None = None,
        top_k: int | None = None,
        voice_index: int | None = None,
    ) -> PipelineResult:
        """
        Execute one complete turn.

        `query_text` is an intentional debug path: when provided, STT is skipped.
        This lets the team validate RAG/LLM/TTS before microphone/STT is ready.
        """
        started_total = time.perf_counter()

        stt_result = None
        transcript = (query_text or "").strip()
        if not transcript:
            if audio_path is None:
                raise ValueError("Provide audio_path or query_text")
            stt_result = self.stt.transcribe(audio_path)
            transcript = stt_result.text.strip()

        if not transcript:
            raise ValueError("STT returned an empty transcript")

        mode = (rag_mode or self.settings.rag_mode).strip().lower()
        rerank_value = self.settings.rag_rerank if rerank is None else bool(rerank)
        top_k_value = top_k or self.settings.rag_top_k

        rag_result = self.rag.retrieve(
            transcript,
            mode=mode,
            rerank=rerank_value,
            top_k=top_k_value,
            candidate_k=max(self.settings.rag_candidate_k, top_k_value),
            debug=False,
        )

        messages = self.prompt_builder.build(
            question=transcript,
            contexts=rag_result.contexts,
            history=history,
        )

        llm_result = self.llm.chat(
            messages,
            temperature=self.settings.llm_temperature,
            top_p=self.settings.llm_top_p,
            max_tokens=self.settings.llm_max_tokens,
        )

        tts_result = None
        if synthesize:
            tts_result = self.tts.synthesize(
                llm_result.text,
                voice_index=(
                    self.settings.tts_voice_index
                    if voice_index is None
                    else int(voice_index)
                ),
            )

        total_ms = (time.perf_counter() - started_total) * 1000
        stt_ms = stt_result.client_latency_ms if stt_result else 0.0

        timings = PipelineTimings(
            stt_ms=stt_ms,
            rag_ms=rag_result.client_latency_ms,
            llm_ms=llm_result.client_latency_ms,
            tts_ms=tts_result.total_ms if tts_result else 0.0,
            total_ms=total_ms,
            rag_internal_ms=rag_result.latency.total_ms,
            stt_inference_ms=stt_result.inference_ms if stt_result else None,
            tts_ttfb_ms=tts_result.ttfb_ms if tts_result else None,
        )

        return PipelineResult(
            transcript=transcript,
            answer=llm_result.text,
            audio_path=tts_result.audio_path if tts_result else None,
            sources=self._sources(rag_result),
            timings=timings,
            rag_mode=rag_result.mode,
            rerank_applied=rag_result.rerank_applied,
            llm_model=llm_result.model,
            service_details={
                "stt": stt_result.model_dump(mode="json") if stt_result else {"skipped": True},
                "rag": {
                    "mode": rag_result.mode,
                    "rerank_requested": rag_result.rerank_requested,
                    "rerank_applied": rag_result.rerank_applied,
                    "latency": rag_result.latency.model_dump(mode="json"),
                    "context_count": len(rag_result.contexts),
                },
                "llm": {
                    "model": llm_result.model,
                    "request_id": llm_result.request_id,
                    "client_latency_ms": llm_result.client_latency_ms,
                },
                "tts": tts_result.model_dump(mode="json") if tts_result else {"skipped": True},
            },
        )
