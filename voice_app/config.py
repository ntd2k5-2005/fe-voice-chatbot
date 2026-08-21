from __future__ import annotations

from pathlib import Path

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .errors import ConfigurationError


DEFAULT_SYSTEM_PROMPT = """Bạn là trợ lý tiếng Việt cho lĩnh vực hành chính/pháp lý.
Chỉ sử dụng thông tin trong phần NGỮ CẢNH ĐƯỢC TRUY XUẤT để trả lời các câu hỏi
cần căn cứ tài liệu. Không tự bịa điều khoản, số liệu hoặc nguồn.
Nếu ngữ cảnh không đủ để kết luận, hãy nói rõ rằng dữ liệu truy xuất hiện tại
chưa đủ và đề nghị người dùng cung cấp thêm thông tin.
Trả lời tự nhiên, súc tích, phù hợp để đọc thành giọng nói.
Khi viện dẫn tài liệu, có thể dùng nhãn [Nguồn 1], [Nguồn 2], ... tương ứng
với danh sách ngữ cảnh được cung cấp."""


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Upstream service URLs. Ports are integration conventions, not hard
    # requirements: change them in .env if a module runs elsewhere.
    stt_base_url: str = "http://127.0.0.1:8000"
    rag_base_url: str = "http://127.0.0.1:8001"
    llm_base_url: str = "http://127.0.0.1:8002"
    tts_base_url: str = "http://127.0.0.1:8003"

    stt_timeout_s: float = 180.0
    rag_timeout_s: float = 120.0
    llm_timeout_s: float = 180.0
    tts_timeout_s: float = 180.0

    rag_mode: str = "dense"
    rag_rerank: bool = False
    rag_top_k: int = 5
    rag_candidate_k: int = 50
    rag_require_rerank_applied: bool = True

    llm_temperature: float = 0.3
    llm_top_p: float = 0.9
    llm_max_tokens: int = 300
    max_history_turns: int = 3

    # Current TTS API returns raw PCM bytes. These defaults are verified
    # against current VieNeu v3 Turbo upstream (float32 mono, 48 kHz) and
    # remain configurable so the adapter does not hard-code an upstream detail.
    tts_voice_index: int = 2
    tts_sample_rate: int = 48000
    tts_channels: int = 1
    tts_dtype: str = "float32"
    tts_reject_all_silence: bool = True
    tts_output_dir: Path = Path("/tmp/voice_app_audio")
    tts_keep_last_files: int = 50

    max_context_chars_per_item: int = 3500
    source_excerpt_chars: int = 500
    system_prompt: str = DEFAULT_SYSTEM_PROMPT

    demo_host: str = "0.0.0.0"
    demo_port: int = 7860
    demo_share: bool = True

    gateway_host: str = "0.0.0.0"
    gateway_port: int = 8010

    @field_validator("rag_mode")
    @classmethod
    def validate_rag_mode(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in {"dense", "sparse", "hybrid"}:
            raise ValueError("rag_mode must be dense, sparse, or hybrid")
        return value

    @field_validator("tts_dtype")
    @classmethod
    def validate_tts_dtype(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in {"float32", "int16"}:
            raise ValueError("tts_dtype must be float32 or int16")
        return value

    @model_validator(mode="after")
    def validate_windows(self) -> "AppSettings":
        if self.rag_candidate_k < self.rag_top_k:
            raise ConfigurationError("rag_candidate_k must be >= rag_top_k")
        if self.tts_channels < 1:
            raise ConfigurationError("tts_channels must be >= 1")
        return self
