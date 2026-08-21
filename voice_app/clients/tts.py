from __future__ import annotations

import time
import uuid
from pathlib import Path

import httpx
import numpy as np
from scipy.io import wavfile

from ..contracts import ServiceStatus, TTSResult
from ..errors import ContractError, ServiceError
from .base import clean_base_url, expect_json_object, response_error


_DTYPE_MAP = {
    "float32": np.dtype("<f4"),
    "int16": np.dtype("<i2"),
}


def decode_raw_pcm(
    raw: bytes,
    *,
    dtype: str,
    channels: int,
) -> np.ndarray:
    if dtype not in _DTYPE_MAP:
        raise ContractError(f"TTS: unsupported configured dtype {dtype!r}")
    if channels < 1:
        raise ContractError("TTS: channels must be >= 1")

    np_dtype = _DTYPE_MAP[dtype]
    frame_bytes = np_dtype.itemsize * channels
    if not raw:
        raise ContractError("TTS: upstream returned an empty audio stream")
    if len(raw) % frame_bytes != 0:
        raise ContractError(
            "TTS: raw byte length is not aligned to configured dtype/channels "
            f"(bytes={len(raw)}, frame_bytes={frame_bytes})"
        )

    samples = np.frombuffer(raw, dtype=np_dtype)
    if channels > 1:
        samples = samples.reshape(-1, channels)

    if dtype == "float32" and not np.isfinite(samples).all():
        raise ContractError("TTS: audio contains NaN/Inf values")
    return samples


def write_wav(path: Path, sample_rate: int, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, sample_rate, samples)


class TTSClient:
    """
    Adapter for current PhatTran-71/API-TTS POST /api/tts.

    Upstream returns concatenated RAW PCM chunks as application/octet-stream.
    Current VieNeu v3 Turbo upstream documents infer() as float32 mono @ 48 kHz.
    These values are configuration, not hidden assumptions.
    """

    service_name = "TTS"

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = 180.0,
        sample_rate: int = 48000,
        channels: int = 1,
        dtype: str = "float32",
        reject_all_silence: bool = True,
        output_dir: str | Path = "/tmp/voice_app_audio",
        keep_last_files: int = 50,
    ) -> None:
        self.base_url = clean_base_url(base_url)
        self.sample_rate = sample_rate
        self.channels = channels
        self.dtype = dtype
        self.reject_all_silence = reject_all_silence
        self.output_dir = Path(output_dir)
        self.keep_last_files = max(1, int(keep_last_files))
        self.client = httpx.Client(timeout=httpx.Timeout(timeout_s))

    def close(self) -> None:
        self.client.close()

    def health(self) -> ServiceStatus:
        """
        Current TTS API has no readiness endpoint. We verify FastAPI reachability
        and that /api/tts exists in OpenAPI. Model readiness remains unknown.
        """
        started = time.perf_counter()
        try:
            r = self.client.get(f"{self.base_url}/openapi.json")
            latency = (time.perf_counter() - started) * 1000
            if r.status_code != 200:
                return ServiceStatus(
                    service=self.service_name,
                    reachable=True,
                    ready=None,
                    latency_ms=latency,
                    message=f"FastAPI reachable but OpenAPI returned HTTP {r.status_code}",
                )
            data = expect_json_object(self.service_name, r)
            has_endpoint = "/api/tts" in (data.get("paths") or {})
            return ServiceStatus(
                service=self.service_name,
                reachable=True,
                ready=None if has_endpoint else False,
                latency_ms=latency,
                message=(
                    "TTS API contract reachable; upstream does not expose model readiness"
                    if has_endpoint
                    else "OpenAPI does not contain /api/tts"
                ),
                details={
                    "api_contract_present": has_endpoint,
                    "model_readiness_exposed": False,
                    "configured_audio": {
                        "sample_rate": self.sample_rate,
                        "channels": self.channels,
                        "dtype": self.dtype,
                    },
                },
            )
        except Exception as exc:
            return ServiceStatus(
                service=self.service_name,
                reachable=False,
                ready=False,
                latency_ms=(time.perf_counter() - started) * 1000,
                message=str(exc),
            )

    def _prune_outputs(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(
            self.output_dir.glob("tts-*.wav"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for old in files[self.keep_last_files :]:
            try:
                old.unlink()
            except OSError:
                pass

    def synthesize(self, text: str, *, voice_index: int) -> TTSResult:
        text = text.strip()
        if not text:
            raise ServiceError(self.service_name, "Text is empty")

        payload = {"text": text, "voice_index": int(voice_index)}
        started = time.perf_counter()
        first_byte_at: float | None = None
        chunks: list[bytes] = []

        try:
            with self.client.stream(
                "POST",
                f"{self.base_url}/api/tts",
                json=payload,
            ) as r:
                if r.status_code != 200:
                    # Streaming response body must be read before surfacing error.
                    r.read()
                    raise response_error(self.service_name, r)

                content_type = (r.headers.get("content-type") or "").lower()
                if "application/octet-stream" not in content_type:
                    raise ContractError(
                        "TTS: expected application/octet-stream, got "
                        f"{content_type or '<missing>'}"
                    )

                for chunk in r.iter_bytes():
                    if not chunk:
                        continue
                    if first_byte_at is None:
                        first_byte_at = time.perf_counter()
                    chunks.append(chunk)

        except ServiceError:
            raise
        except httpx.TimeoutException as exc:
            raise ServiceError(self.service_name, "Synthesis timed out") from exc
        except httpx.HTTPError as exc:
            raise ServiceError(self.service_name, f"HTTP error: {exc}") from exc

        ended = time.perf_counter()
        raw = b"".join(chunks)
        samples = decode_raw_pcm(
            raw,
            dtype=self.dtype,
            channels=self.channels,
        )

        # Current TTS code silently returns zero arrays if `vieneu` is missing.
        # Reject that fallback so a demo cannot appear "successful" while
        # producing fake/silent audio.
        if self.reject_all_silence:
            peak = float(np.max(np.abs(samples))) if samples.size else 0.0
            if peak <= 1e-8:
                raise ServiceError(
                    self.service_name,
                    "Upstream returned all-silence audio. Current TTS source does "
                    "this when the 'vieneu' package/model is unavailable.",
                )

        frame_count = samples.shape[0]
        duration_s = frame_count / float(self.sample_rate)

        self._prune_outputs()
        out = self.output_dir / f"tts-{uuid.uuid4().hex}.wav"
        write_wav(out, self.sample_rate, samples)

        return TTSResult(
            audio_path=str(out),
            sample_rate=self.sample_rate,
            channels=self.channels,
            dtype=self.dtype,
            duration_s=duration_s,
            byte_count=len(raw),
            ttfb_ms=(
                (first_byte_at - started) * 1000
                if first_byte_at is not None
                else None
            ),
            total_ms=(ended - started) * 1000,
        )
