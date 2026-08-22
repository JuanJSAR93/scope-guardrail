import sys
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

src_path = Path(__file__).resolve().parent.parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from business_scope_guardrail.main import app

client = TestClient(app)

def test_list_and_get_profiles():
    # List default profiles
    response = client.get("/profiles")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] >= 5
    ids = [p["id"] for p in data["profiles"]]
    assert "real_estate" in ids
    assert "coffee_shop" in ids

    # Get specific profile
    res_one = client.get("/profiles/coffee_shop")
    assert res_one.status_code == 200
    assert res_one.json()["id"] == "coffee_shop"

def test_create_and_delete_profile():
    new_profile = {
        "id": "pet_shop_test",
        "name": "Tienda de Mascotas y Veterinaria",
        "business_scope": "Alimentos balanceados para perros y gatos, juguetes, accesorios y atención veterinaria",
        "examples": {
            "BUSINESS": [
                "cuál es el mejor alimento para cachorro",
                "tienen pipetas antipulgas para gatos"
            ]
        }
    }

    # 1. Create profile
    res_create = client.post("/profiles", json=new_profile)
    assert res_create.status_code == 201
    assert res_create.json()["id"] == "pet_shop_test"

    # 2. Use profile in classification
    res_class = client.post("/classify", json={
        "text": "¿Tienen alimento húmedo en lata para gatos adultos?",
        "profile_id": "pet_shop_test"
    })
    assert res_class.status_code == 200
    assert res_class.json()["label"] == "BUSINESS"

    # 3. Delete profile
    res_del = client.delete("/profiles/pet_shop_test")
    assert res_del.status_code == 200
    assert res_del.json()["status"] == "deleted"

    # Verify 404 on deleted
    res_get = client.get("/profiles/pet_shop_test")
    assert res_get.status_code == 404
