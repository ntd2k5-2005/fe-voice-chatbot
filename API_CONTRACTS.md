# API contract snapshot used by `voice-integration-app`

Checked against the current `main` branches on **2026-08-21**.

This file documents only fields that the adapters actually consume. If an
upstream repository changes its API, run `voice-check` and update the relevant
adapter instead of leaking upstream changes into the UI.

## 1. STT — YuluWusu/Speech-to-Text-Long

Source:
- https://github.com/YuluWusu/Speech-to-Text-Long
- Current API app reports version `2.0.0`.

### Demo V1 endpoint

`POST /transcribe`, `multipart/form-data`, field `file`.

Consumed response:

```json
{
  "success": true,
  "model": "vinai/PhoWhisper-base",
  "text": "...",
  "audio": {
    "sample_rate": 16000,
    "duration_seconds": 3.52
  },
  "inference": {
    "time_seconds": 0.18,
    "rtf": 0.051
  }
}
```

Health: `GET /health`.

### Streaming endpoint already present upstream

`WS /ws/transcribe`

Wire input: PCM signed 16-bit little-endian, mono, 16 kHz.

Events include: `ready`, `started`, `speech_start`, `speech_end`,
`transcript`, `error`, `session_end`.

The first demo intentionally uses the file endpoint because Gradio returns a
completed microphone recording and this keeps integration debugging simple.

**Upstream issue observed at check time:** `app.py` imports `silero_vad`, but
the repository's `requirements.txt` does not list `silero-vad`. A fresh STT
environment therefore needs `pip install silero-vad` unless the upstream repo
is fixed.

## 2. RAG — ntd2k5-2005/rag-service

Source:
- https://github.com/ntd2k5-2005/rag-service

Health: `GET /health/ready`.

Retrieval: `POST /v1/retrieval`.

Current request schema is strict (`extra="forbid"`):

```json
{
  "query": "...",
  "mode": "dense",
  "rerank": false,
  "top_k": 5,
  "candidate_k": 50,
  "filters": [],
  "debug": false
}
```

Consumed response:
- `query`
- `mode`
- `rerank_requested`
- `rerank_applied`
- `contexts[]`
- `latency`

Each context includes document/chunk IDs, text, provenance fields, score and
score source. The integration prompt builder passes context text to the LLM
and keeps provenance for the developer panel.

## 3. LLM — tsuk1shima-cs/LLM-Model

Source:
- https://github.com/tsuk1shima-cs/LLM-Model
- Modular service path is currently `LLM-Model/LLM-Model/`.

Health: `GET /health/ready`.

Chat: `POST /v1/chat`.

Request:

```json
{
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."}
  ],
  "temperature": 0.3,
  "top_p": 0.9,
  "max_tokens": 300
}
```

Consumed response:

```json
{
  "message": {
    "role": "assistant",
    "content": "..."
  },
  "model": "qwen3.5:4b",
  "timestamp": "..."
}
```

The integration layer also captures the `X-Request-ID` response header and
measures client-side LLM wall time because `/v1/chat` does not currently
return generation metrics.

## 4. TTS — PhatTran-71/API-TTS

Source:
- https://github.com/PhatTran-71/API-TTS

Endpoint: `POST /api/tts`.

Request:

```json
{
  "text": "...",
  "voice_index": 2
}
```

Current response: streaming `application/octet-stream`, where each sentence
is synthesized and `audio_array.tobytes()` is yielded. There is no WAV header.

Current VieNeu v3 Turbo upstream documents `infer()` as a **float32, 48 kHz
waveform**, and the current service's helper also uses 48 kHz. The integration
adapter therefore defaults to:
- dtype: float32 little-endian
- sample rate: 48000 Hz
- channels: 1

All three values are configurable in `.env`.

The adapter concatenates the raw PCM chunks, validates them, wraps them in a
WAV file, and returns that WAV path to Gradio.

There is currently no TTS readiness endpoint. `voice-check` verifies
`/openapi.json` and the presence of `/api/tts`. The adapter additionally
rejects an all-zero stream because the current TTS source returns silence as a
fallback when the `vieneu` package/model is unavailable.
