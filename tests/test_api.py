from fastapi.testclient import TestClient
from app import main

client = TestClient(main.app)

VALID_DATA = {
    "age_years": 5,
    "km_driven": 25000,
    "engine_cc": 150,
    "owners": 1,
    "service_records": 2,
    "accidents": 0,
    "brand_tier": "mid",
    "city_zone": "North"
}

class FakeModel:
    def predict(self, data):
        return [45000.0]

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_prediction(monkeypatch):
    monkeypatch.setattr(main, "model", FakeModel())
    response = client.post("/predict", json=VALID_DATA)
    assert response.status_code == 200
    assert response.json()["prediction"] == 45000.0

def test_age_validation():
    data = {**VALID_DATA, "age_years": 31}
    response = client.post("/predict", json=data)
    assert response.status_code == 422

def test_service_records_validation():
    data = {**VALID_DATA, "service_records": -1}
    response = client.post("/predict", json=data)
    assert response.status_code == 422
