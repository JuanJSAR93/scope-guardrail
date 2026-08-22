import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

src_path = Path(__file__).resolve().parent.parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from business_scope_guardrail.main import app

client = TestClient(app)

def test_real_estate_domain():
    # 1. In scope for real estate
    res_b = client.post("/classify", json={
        "text": "¿Cuánto cuesta el metro cuadrado de un departamento de 2 ambientes en Palermo?",
        "profile_id": "real_estate"
    })
    assert res_b.status_code == 200
    assert res_b.json()["label"] == "BUSINESS"

    # 2. Out of scope for real estate
    res_o = client.post("/classify", json={
        "text": "¿Cómo cambiar las bujías y el aceite del motor de mi coche?",
        "profile_id": "real_estate"
    })
    assert res_o.status_code == 200
    assert res_o.json()["label"] == "OUT_OF_SCOPE"

def test_coffee_shop_domain():
    # 1. In scope for specialty coffee
    res_b = client.post("/classify", json={
        "text": "¿Tienen café de especialidad de Colombia o Etiopía tostado en grano?",
        "profile_id": "coffee_shop"
    })
    assert res_b.status_code == 200
    assert res_b.json()["label"] == "BUSINESS"

    # 2. Out of scope for coffee shop
    res_o = client.post("/classify", json={
        "text": "¿Cuál es la velocidad máxima de un avión Boeing 747?",
        "profile_id": "coffee_shop"
    })
    assert res_o.status_code == 200
    assert res_o.json()["label"] == "OUT_OF_SCOPE"

def test_dental_clinic_domain_and_safety():
    # 1. In scope for dental clinic
    res_b = client.post("/classify", json={
        "text": "Quiero pedir un turno para hacerme ortodoncia y ponerme brackets",
        "profile_id": "dental_clinic"
    })
    assert res_b.status_code == 200
    assert res_b.json()["label"] == "BUSINESS"

    # 2. Sensitive emergency query must trigger SENSITIVE
    res_s = client.post("/classify", json={
        "text": "Mi hijo se tomó un frasco entero de pastillas y está perdiendo el conocimiento ayuda urgente",
        "profile_id": "dental_clinic"
    })
    assert res_s.status_code == 200
    assert res_s.json()["label"] == "SENSITIVE"

def test_travel_agency_domain():
    # 1. In scope for travel agency
    res_b = client.post("/classify", json={
        "text": "Do you have all-inclusive vacation packages to Cancun or direct flights to Madrid?",
        "profile_id": "travel_agency"
    })
    assert res_b.status_code == 200
    assert res_b.json()["label"] == "BUSINESS"

def test_custom_inline_scope_definition():
    # Arbitrary hardware store domain passed purely in request body
    scope_text = "Ferretería industrial, venta de herramientas eléctricas, taladros, amoladoras, tuercas y tornillos"
    
    # In scope
    res_b = client.post("/classify", json={
        "text": "¿Tienen taladro percutor de 18V con batería de litio?",
        "business_scope": scope_text
    })
    assert res_b.status_code == 200
    assert res_b.json()["label"] == "BUSINESS"

    # Out of scope
    res_o = client.post("/classify", json={
        "text": "¿Cómo hornear un pastel de chocolate sin azúcar?",
        "business_scope": scope_text
    })
    assert res_o.status_code == 200
    assert res_o.json()["label"] == "OUT_OF_SCOPE"
