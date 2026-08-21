# Colab runbook

The integration module assumes four upstream services are separate processes.
Using separate virtual environments is strongly recommended because the model
stacks have different dependency constraints.

Suggested ports:
- STT: 8000
- RAG: 8001
- LLM: 8002
- TTS: 8003
- optional gateway: 8010
- Gradio: 7860

## STT

```bash
git clone https://github.com/YuluWusu/Speech-to-Text-Long.git
python -m venv /content/venvs/stt
/content/venvs/stt/bin/pip install -U pip
/content/venvs/stt/bin/pip install -r Speech-to-Text-Long/requirements.txt

# Current upstream requirements.txt is missing this dependency:
 /content/venvs/stt/bin/pip install silero-vad

cd Speech-to-Text-Long
nohup /content/venvs/stt/bin/uvicorn app:app \
  --host 127.0.0.1 --port 8000 \
  > /content/stt.log 2>&1 &
```

## RAG

```bash
git clone https://github.com/ntd2k5-2005/rag-service.git
python -m venv /content/venvs/rag
/content/venvs/rag/bin/pip install -U pip
/content/venvs/rag/bin/pip install -e "./rag-service[api]"

cd rag-service
RAG_API_HOST=127.0.0.1 RAG_API_PORT=8001 \
nohup /content/venvs/rag/bin/python -m rag.api \
  > /content/rag.log 2>&1 &
```

Remember: a fresh RAG runtime has no knowledge. Ingest the intended knowledge
before expecting useful retrieval.

## LLM

```bash
git clone https://github.com/tsuk1shima-cs/LLM-Model.git
python -m venv /content/venvs/llm
/content/venvs/llm/bin/pip install -U pip
/content/venvs/llm/bin/pip install -e "./LLM-Model/LLM-Model[api]"

curl -fsSL https://ollama.com/install.sh | sh
nohup ollama serve > /content/ollama.log 2>&1 &
ollama pull qwen3.5:4b

cd LLM-Model/LLM-Model
API_PORT=8002 \
nohup /content/venvs/llm/bin/python -m api.main \
  > /content/llm.log 2>&1 &
```

## TTS

```bash
git clone https://github.com/PhatTran-71/API-TTS.git
python -m venv /content/venvs/tts
/content/venvs/tts/bin/pip install -U pip
/content/venvs/tts/bin/pip install -e "./API-TTS/API-TTS[api]"

cd API-TTS/API-TTS
nohup /content/venvs/tts/bin/uvicorn api:app \
  --host 127.0.0.1 --port 8003 \
  > /content/tts.log 2>&1 &
```

## Integration/demo

```bash
cd voice-integration-app
python -m venv /content/venvs/voice
/content/venvs/voice/bin/pip install -U pip
/content/venvs/voice/bin/pip install -e ".[demo,api]"

cp .env.example .env
/content/venvs/voice/bin/voice-check
/content/venvs/voice/bin/voice-demo
```

The Gradio app uses a public share URL when `DEMO_SHARE=true`.

## Recommended bring-up order

1. Start one upstream service.
2. Verify its health endpoint / OpenAPI.
3. Start the next service.
4. Run `nvidia-smi` after all four are resident.
5. Run `voice-check`.
6. Test text-only (`voice-check --text "..." --no-tts`) to validate RAG+LLM.
7. Test text with TTS.
8. Test microphone/full STT pipeline.
9. Only after that, move to WebSocket STT/VAD UI.
