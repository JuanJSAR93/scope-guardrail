import os
import time
import logging
import threading
import urllib.request
from pathlib import Path
from typing import Tuple, Optional
import onnxruntime as ort
from transformers import AutoTokenizer

from .config import settings
from .memory import trim_process_memory, get_process_rss_mb

logger = logging.getLogger("business_scope_guardrail.model_manager")

DEFAULT_ONNX_DOWNLOAD_URL = "https://huggingface.co/Xenova/paraphrase-multilingual-MiniLM-L12-v2/resolve/main/onnx/model_quantized.onnx"

class ModelManager:
    """
    Thread-safe model lifecycle manager supporting lazy-loading,
    Single-Flight concurrency protection, and auto-unload on inactivity.
    """
    def __init__(self):
        self._lock = threading.Lock()
        self._session: Optional[ort.InferenceSession] = None
        self._tokenizer: Optional[AutoTokenizer] = None
        self._last_used: float = time.time()
        self._monitor_thread: Optional[threading.Thread] = None
        self._running_monitor: bool = False

    def is_loaded(self) -> bool:
        """Check if model session is currently loaded in memory."""
        return self._session is not None and self._tokenizer is not None

    @property
    def last_used(self) -> float:
        """Get timestamp of last inference request."""
        return self._last_used

    def idle_seconds(self) -> float:
        """Return number of seconds since last inference activity."""
        return max(0.0, time.time() - self._last_used)

    def touch(self) -> None:
        """Update last used timestamp to current time."""
        self._last_used = time.time()

    def _ensure_model_exists(self) -> None:
        """Ensure ONNX model binary is present, downloading it if missing."""
        model_path = Path(settings.BUSINESS_SCOPE_MODEL_PATH)
        if model_path.exists() and model_path.stat().st_size > 1024 * 1024:
            return

        model_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"ONNX model not found at {model_path}. Downloading from Hugging Face...")
        try:
            temp_path = model_path.with_suffix(".tmp")
            urllib.request.urlretrieve(DEFAULT_ONNX_DOWNLOAD_URL, str(temp_path))
            temp_path.replace(model_path)
            logger.info(f"Downloaded ONNX model successfully ({model_path.stat().st_size / 1024 / 1024:.1f} MB).")
        except Exception as e:
            logger.error(f"Failed to auto-download ONNX model: {e}")
            raise FileNotFoundError(
                f"ONNX model file not found at {settings.BUSINESS_SCOPE_MODEL_PATH} "
                f"and auto-download failed: {e}"
            )

    def load(self) -> Tuple[ort.InferenceSession, AutoTokenizer]:
        """
        Load ONNX InferenceSession and Tokenizer with Single-Flight lock.
        Thread-safe: only one thread executes loading if concurrent requests arrive.
        """
        if self.is_loaded():
            self.touch()
            return self._session, self._tokenizer

        with self._lock:
            # Double-checked locking
            if self.is_loaded():
                self.touch()
                return self._session, self._tokenizer

            self._ensure_model_exists()

            logger.info(f"Loading ONNX model from: {settings.BUSINESS_SCOPE_MODEL_PATH} (RSS: {get_process_rss_mb():.1f} MB)")
            t0 = time.perf_counter()

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = settings.BUSINESS_SCOPE_INTRA_OP_THREADS
            opts.inter_op_num_threads = settings.BUSINESS_SCOPE_INTER_OP_THREADS
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            self._session = ort.InferenceSession(
                settings.BUSINESS_SCOPE_MODEL_PATH,
                opts,
                providers=["CPUExecutionProvider"]
            )
            self._tokenizer = AutoTokenizer.from_pretrained(settings.BUSINESS_SCOPE_TOKENIZER_DIR)
            self.touch()

            load_ms = (time.perf_counter() - t0) * 1000.0
            logger.info(f"Model successfully loaded in {load_ms:.1f}ms. Post-load RSS: {get_process_rss_mb():.1f} MB")
            return self._session, self._tokenizer

    def unload(self) -> None:
        """
        Safely unload ONNX model and tokenizer from memory and trim process RSS.
        """
        with self._lock:
            if not self.is_loaded():
                return

            logger.info(f"Auto-unload triggered after {self.idle_seconds():.1f}s idle. Pre-unload RSS: {get_process_rss_mb():.1f} MB")
            
            self._session = None
            self._tokenizer = None

            trim_process_memory()
            logger.info(f"Model unloaded. Post-unload RSS: {get_process_rss_mb():.1f} MB")

    def get_model(self) -> Tuple[ort.InferenceSession, AutoTokenizer]:
        """Get loaded model session, loading it on-demand if necessary."""
        return self.load()

    def start_idle_monitor(self) -> None:
        """Start background daemon thread to monitor inactivity timeout."""
        if self._running_monitor:
            return

        self._running_monitor = True
        self._monitor_thread = threading.Thread(
            target=self._idle_worker,
            name="BusinessScope-IdleMonitor",
            daemon=True
        )
        self._monitor_thread.start()
        logger.info(f"Background Idle Monitor started (Timeout: {settings.BUSINESS_SCOPE_IDLE_TIMEOUT}s)")

    def stop_idle_monitor(self) -> None:
        """Stop background idle monitor."""
        self._running_monitor = False

    def _idle_worker(self) -> None:
        """Background loop checking idle duration."""
        while self._running_monitor:
            try:
                time.sleep(5)
                timeout = settings.BUSINESS_SCOPE_IDLE_TIMEOUT
                if timeout > 0 and self.is_loaded() and self.idle_seconds() >= timeout:
                    self.unload()
            except Exception as e:
                logger.error(f"Error in idle monitor loop: {e}", exc_info=True)

model_manager = ModelManager()
