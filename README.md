# Voice Integration App

One module/repository for:

- adapter clients for **STT / RAG / LLM / TTS**
- orchestration: `STT -> RAG -> LLM -> TTS`
- a **Gradio demo frontend**
- an optional FastAPI gateway for a future React/mobile frontend
- system health + latency/source developer panels

The integration layer communicates with all four AI modules **only through
their APIs**. It never imports model implementation code.

## Architecture

```text
Gradio UI
   |
   v
VoiceOrchestrator
   |
   +--> STTClient  -> :8000 /transcribe
   |       |
   |       v
   |    transcript
   |
   +--> RAGClient  -> :8001 /v1/retrieval
   |       |
   |       v
   |    contexts + sources
   |
   +--> PromptBuilder
   |       |
   |       v
   |    messages[]
   |
   +--> LLMClient  -> :8002 /v1/chat
   |       |
   |       v
   |     answer
   |
   +--> TTSClient  -> :8003 /api/tts
           |
           v
      raw PCM -> validated WAV
           |
           v
        Gradio
```

## Why the adapters exist

Each upstream team is free to refactor internally. Only the client adapter
knows the upstream schema. The UI and orchestrator use normalized internal
contracts from `voice_app/contracts.py`.

## Install

```bash
python -m venv .venv
# activate it
pip install -e ".[demo,api,dev]"
cp .env.example .env
```

## Check services

```bash
voice-check
```

Optional text-only smoke test:

```bash
voice-check --text "Thủ tục này được quy định như thế nào?" --no-tts
```

This bypasses STT and checks RAG -> LLM.

Run it without `--no-tts` to include TTS.

## Run the Gradio demo

```bash
voice-demo
```

Default UI: `:7860`.

The demo supports:
- microphone or uploaded audio
- a direct-text debug input that intentionally bypasses STT
- Dense / Sparse / Hybrid selector
- optional reranking
- TTS on/off
- transcript
- final answer
- WAV playback
- retrieved sources
- per-module/total latency
- service health

The demo starts with the completed-file STT endpoint. The upstream STT already
has Silero VAD + WebSocket utterance streaming, but that path is intentionally
deferred until the basic end-to-end chain is stable.

## Optional integration gateway

```bash
voice-gateway
```

Default port: `8010`.

Endpoints:
- `GET /health/live`
- `GET /health/ready`
- `POST /v1/chat/text`
- `POST /v1/chat/voice`

The gateway is optional for the Gradio demo. It exists so the same adapter and
orchestrator layer can later sit behind React/mobile without being rewritten.

## Configuration

See `.env.example`.

Important defaults:

```text
STT  http://127.0.0.1:8000
RAG  http://127.0.0.1:8001
LLM  http://127.0.0.1:8002
TTS  http://127.0.0.1:8003

RAG mode      dense
RAG rerank    false
RAG top_k     5
candidate_k   50

LLM temp      0.3
LLM top_p     0.9
max tokens    300

TTS wire      float32 / mono / 48 kHz
voice_index   2
```

The TTS wire format is configurable. The adapter turns upstream raw PCM into a
WAV file so the frontend does not need to understand raw audio.

## API compatibility snapshot

Read `API_CONTRACTS.md`. It records the exact current upstream endpoints and
fields used by this project and also calls out upstream caveats.

## Colab

Read `COLAB_RUNBOOK.md`.

The recommended setup is one venv per model service plus one venv for this
integration module. This avoids dependency collisions and makes failures much
easier to diagnose.

## Tests

The unit tests do not need real model services:

```bash
pytest
```

They cover:
- prompt/context construction
- raw TTS PCM -> WAV conversion
- complete orchestrator flow using fake clients

Live model/service behavior must still be verified on Colab/hardware; this ZIP
cannot truthfully claim end-to-end runtime PASS without those services running.
