import sys
import time
import threading
from pathlib import Path
import pytest

src_path = Path(__file__).resolve().parent.parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from business_scope_guardrail.model_manager import model_manager
from business_scope_guardrail.config import settings

def setup_function():
    model_manager.unload()

def test_single_flight_concurrent_loading():
    """
    Test that spawning multiple concurrent threads when the model is unloaded
    safely loads the model exactly once without race conditions.
    """
    assert model_manager.is_loaded() is False
    errors = []
    sessions = []

    def worker():
        try:
            session, tok = model_manager.get_model()
            sessions.append(session)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(errors) == 0
    assert len(sessions) == 10
    assert model_manager.is_loaded() is True
    # All threads should have received the exact same session object
    for s in sessions:
        assert s is sessions[0]

def test_auto_unload_after_timeout(monkeypatch):
    """
    Test that the background idle worker automatically unloads
    the model after the idle timeout expires.
    """
    # Set short 2 second timeout for testing
    monkeypatch.setattr(settings, "BUSINESS_SCOPE_IDLE_TIMEOUT", 2)
    
    model_manager.load()
    assert model_manager.is_loaded() is True

    # Start idle monitor
    model_manager.start_idle_monitor()

    # Wait 6 seconds (timeout 2s + worker sleep 5s)
    time.sleep(6)

    assert model_manager.is_loaded() is False
    model_manager.stop_idle_monitor()
