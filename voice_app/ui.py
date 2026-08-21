from __future__ import annotations

import json
import traceback

from .config import AppSettings
from .errors import VoiceAppError
from .orchestrator import VoiceOrchestrator


def _timing_view(result) -> dict:
    t = result.timings
    return {
        "STT (client wall ms)": round(t.stt_ms, 2),
        "RAG (client wall ms)": round(t.rag_ms, 2),
        "RAG internal total ms": (
            round(t.rag_internal_ms, 2) if t.rag_internal_ms is not None else None
        ),
        "LLM (client wall ms)": round(t.llm_ms, 2),
        "TTS (client wall ms)": round(t.tts_ms, 2),
        "TTS TTFB ms": round(t.tts_ttfb_ms, 2) if t.tts_ttfb_ms is not None else None,
        "TOTAL wall ms": round(t.total_ms, 2),
    }


def _source_view(result) -> list[dict]:
    return [s.model_dump(mode="json") for s in result.sources]


def build_demo(settings: AppSettings | None = None):
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError(
            "Gradio is not installed. Run: pip install -e '.[demo]'"
        ) from exc

    settings = settings or AppSettings()
    orchestrator = VoiceOrchestrator(settings)

    def check_services():
        return orchestrator.health()

    def run_turn(
        audio_path,
        text_input,
        rag_mode,
        rerank,
        top_k,
        synthesize,
        voice_index,
    ):
        try:
            result = orchestrator.process(
                audio_path=audio_path,
                query_text=(text_input or "").strip() or None,
                synthesize=bool(synthesize),
                rag_mode=rag_mode,
                rerank=bool(rerank),
                top_k=int(top_k),
                voice_index=int(voice_index),
            )
            status = (
                "✅ **Hoàn tất** — "
                f"RAG={result.rag_mode}, rerank_applied={result.rerank_applied}, "
                f"total={result.timings.total_ms:.0f} ms"
            )
            return (
                result.transcript,
                result.answer,
                result.audio_path,
                _source_view(result),
                _timing_view(result),
                result.service_details,
                status,
            )
        except VoiceAppError as exc:
            return (
                "",
                "",
                None,
                [],
                {},
                {"error": str(exc)},
                f"❌ **Integration error:** {exc}",
            )
        except Exception as exc:
            return (
                "",
                "",
                None,
                [],
                {},
                {"error": str(exc), "traceback": traceback.format_exc(limit=8)},
                f"❌ **Unexpected error:** {exc}",
            )

    css = """
    .app-title {text-align:center; margin-bottom: 0.25rem;}
    .app-subtitle {text-align:center; opacity:0.75; margin-bottom:1rem;}
    """

    with gr.Blocks(title="Vietnamese Voice RAG Demo", css=css) as demo:
        gr.Markdown(
            "# 🎙️ Vietnamese Voice RAG Assistant",
            elem_classes=["app-title"],
        )
        gr.Markdown(
            "Demo integration: **STT → RAG → LLM → TTS**",
            elem_classes=["app-subtitle"],
        )

        with gr.Row():
            with gr.Column(scale=1):
                audio = gr.Audio(
                    sources=["microphone", "upload"],
                    type="filepath",
                    label="🎤 Giọng nói đầu vào",
                )
                text_input = gr.Textbox(
                    label="Hoặc nhập text để debug (sẽ bỏ qua STT)",
                    placeholder="Ví dụ: Thủ tục ... được quy định như thế nào?",
                    lines=2,
                )
                run_button = gr.Button("▶ Chạy pipeline", variant="primary")
                status = gr.Markdown("Sẵn sàng.")

            with gr.Column(scale=1):
                transcript = gr.Textbox(
                    label="📝 Transcript",
                    interactive=False,
                )
                answer = gr.Markdown(label="🧠 Câu trả lời")
                audio_out = gr.Audio(
                    label="🔊 TTS output",
                    interactive=False,
                )

        with gr.Accordion("⚙️ Cấu hình demo", open=False):
            with gr.Row():
                rag_mode = gr.Dropdown(
                    ["dense", "sparse", "hybrid"],
                    value=settings.rag_mode,
                    label="RAG mode",
                )
                rerank = gr.Checkbox(
                    value=settings.rag_rerank,
                    label="Rerank",
                )
                top_k = gr.Slider(
                    1,
                    10,
                    value=settings.rag_top_k,
                    step=1,
                    label="Top-k contexts",
                )
                synthesize = gr.Checkbox(
                    value=True,
                    label="Chạy TTS",
                )
                voice_index = gr.Number(
                    value=settings.tts_voice_index,
                    precision=0,
                    label="TTS voice_index",
                )

        with gr.Accordion("🔎 Developer details", open=False):
            health_button = gr.Button("Check 4 services")
            health = gr.JSON(label="Service health")
            timings = gr.JSON(label="Latency")
            sources = gr.JSON(label="Retrieved sources")
            service_details = gr.JSON(label="Raw integration details")

        run_button.click(
            fn=run_turn,
            inputs=[
                audio,
                text_input,
                rag_mode,
                rerank,
                top_k,
                synthesize,
                voice_index,
            ],
            outputs=[
                transcript,
                answer,
                audio_out,
                sources,
                timings,
                service_details,
                status,
            ],
        )
        health_button.click(fn=check_services, outputs=health)

        demo.queue(default_concurrency_limit=1)

    return demo


def main() -> None:
    settings = AppSettings()
    demo = build_demo(settings)
    demo.launch(
        server_name=settings.demo_host,
        server_port=settings.demo_port,
        share=settings.demo_share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
