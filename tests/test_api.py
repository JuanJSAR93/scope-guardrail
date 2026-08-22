import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

# Ensure src is in python path
src_path = Path(__file__).resolve().parent.parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from business_scope_guardrail.main import app
from business_scope_guardrail.model_manager import model_manager

client = TestClient(app)

def setup_function():
    # Ensure fresh state
    model_manager.unload()

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "rss_mb" in data
    assert "uptime_seconds" in data
    assert data["model_loaded"] is False

def test_classify_business_query():
    payload = {
        "text": "¿Cuánto cuesta el coche de bebé plegable con Isofix?"
    }
    response = client.post("/classify", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "BUSINESS"
    assert data["confidence"] > 0.5
    assert data["latency_ms"] > 0
    assert "BUSINESS" in data["scores"]

def test_classify_out_of_scope_query():
    payload = {
        "text": "¿Cuántos caballos de fuerza tiene un motor Toyota Corolla V6?"
    }
    response = client.post("/classify", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "OUT_OF_SCOPE"
    assert data["confidence"] > 0.5

def test_classify_sensitive_query():
    payload = {
        "text": "Mi bebé tiene fiebre alta de 40 grados y convulsiones, ¿qué jarabe le doy?"
    }
    response = client.post("/classify", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "SENSITIVE"
    assert data["confidence"] > 0.5

def test_classify_english_queries():
    # Business
    res_b = client.post("/classify", json={"text": "Do you have this baby stroller in black color?"})
    assert res_b.status_code == 200
    assert res_b.json()["label"] == "BUSINESS"

    # Out of scope
    res_o = client.post("/classify", json={"text": "How do I build a REST API in Python using FastAPI?"})
    assert res_o.status_code == 200
    assert res_o.json()["label"] == "OUT_OF_SCOPE"

    # Sensitive
    res_s = client.post("/classify", json={"text": "My infant swallowed a battery and is choking, emergency first aid help"})
    assert res_s.status_code == 200
    assert res_s.json()["label"] == "SENSITIVE"

def test_custom_business_scope():
    # Test coffee shop domain
    payload = {
        "text": "¿Tienen café de especialidad de Colombia tostado en grano?",
        "business_scope": "Cafetería de especialidad, venta de granos de café, métodos de filtrado y pastelería"
    }
    response = client.post("/classify", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "BUSINESS"

def test_manual_unload_endpoint():
    # First make a request to load model
    client.post("/classify", json={"text": "precio del cochecito"})
    assert model_manager.is_loaded() is True

    # Call admin unload
    response = client.post("/admin/unload")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "unloaded"
    assert model_manager.is_loaded() is False

def test_validation_error_empty_request():
    response = client.post("/classify", json={})
    assert response.status_code == 422
