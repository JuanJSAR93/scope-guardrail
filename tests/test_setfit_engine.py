import sys
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient

src_path = Path(__file__).resolve().parent.parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from business_scope_guardrail.main import app
from business_scope_guardrail.classifier import scope_classifier

client = TestClient(app)

def test_setfit_head_registration_and_prediction():
    # 1. Create synthetic SetFit classification head weights (dim=384, classes=3)
    np.random.seed(42)
    dim = 384
    labels = ["BUSINESS", "OUT_OF_SCOPE", "SENSITIVE"]
    weights = np.random.randn(dim, 3).astype(np.float32)
    bias = np.array([1.0, 0.0, 0.0], dtype=np.float32) # Bias towards BUSINESS

    # 2. Register head in SetFitEngine
    head_name = "test_custom_setfit"
    scope_classifier.setfit_engine.register_head(
        name=head_name,
        weights=weights,
        bias=bias,
        labels=labels
    )

    assert head_name in scope_classifier.setfit_engine.list_available_heads()

    # 3. Test prediction via API
    payload = {
        "text": "Consulta de prueba con cabezal SetFit",
        "setfit_model_id": head_name
    }
    response = client.post("/classify", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["engine"] == "setfit"
    assert data["label"] in labels
    assert "latency_ms" in data
    assert data["latency_ms"] > 0

def test_setfit_models_endpoint():
    response = client.get("/setfit/models")
    assert response.status_code == 200
    data = response.json()
    assert "models" in data
    assert isinstance(data["models"], list)
