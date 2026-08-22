import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
DEFAULT_MODEL_PATH = DEFAULT_ASSETS_DIR / "model_int8.onnx"
DEFAULT_TOKENIZER_DIR = DEFAULT_ASSETS_DIR

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # Core Guardrail Configuration
    BUSINESS_SCOPE_IDLE_TIMEOUT: int = 300  # seconds before auto-unloading model
    BUSINESS_SCOPE_INTRA_OP_THREADS: int = 2
    BUSINESS_SCOPE_INTER_OP_THREADS: int = 1
    BUSINESS_SCOPE_MAX_LENGTH: int = 256
    BUSINESS_SCOPE_CONTEXT_TURNS: int = 5
    BUSINESS_SCOPE_DEFAULT_SCOPE: str = "Venta y asesoría de coches/sillas para bebé y productos relacionados"

    # Model and Tokenizer Paths
    BUSINESS_SCOPE_MODEL_PATH: str = str(DEFAULT_MODEL_PATH)
    BUSINESS_SCOPE_TOKENIZER_DIR: str = str(DEFAULT_TOKENIZER_DIR)
    BUSINESS_SCOPE_MODEL_NAME: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 (ONNX INT8)"

    # Server Configuration
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    LOG_LEVEL: str = "info"

    # Optional Redis state
    BUSINESS_SCOPE_REDIS_URL: Optional[str] = None
    BUSINESS_SCOPE_SESSION_TTL: int = 3600

settings = Settings()
