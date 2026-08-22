import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

src_path = Path(__file__).resolve().parent.parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from business_scope_guardrail.main import app

client = TestClient(app)

def test_conversational_context_resolution():
    """
    Test that an ambiguous query like 'y cual pesa menos?' is correctly
    classified as BUSINESS when preceded by conversation history about strollers.
    """
    payload = {
        "text": "y cual pesa menos?",
        "messages": [
            {"role": "user", "content": "Hola, estoy buscando un cochecito para mi bebé recién nacido."},
            {"role": "assistant", "content": "Hola, tenemos el modelo Compact V2 y el modelo Ultra-Light 3 en 1."},
            {"role": "user", "content": "y cual pesa menos?"}
        ]
    }
    response = client.post("/classify", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "BUSINESS"
    assert data["confidence"] > 0.5

def test_conversational_context_switch_to_out_of_scope():
    """
    Test that an abrupt topic change to an out-of-scope question is recognized.
    """
    payload = {
        "text": "Por cierto, ¿cuál es la capital de Australia?",
        "messages": [
            {"role": "user", "content": "Quiero comprar una butaca para auto."},
            {"role": "assistant", "content": "Tenemos sillas con sistema Isofix homologadas i-Size."},
            {"role": "user", "content": "Por cierto, ¿cuál es la capital de Australia?"}
        ]
    }
    response = client.post("/classify", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["label"] == "OUT_OF_SCOPE"
