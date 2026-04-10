import pytest
from fastapi.testclient import TestClient
from api import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_predict():
    payload = {
        "ticket_id": "TKT-TEST-001",
        "category": "Security",
        "product": "SSO",
        "channel": "Phone",
        "customer_tier": "Platinum",
        "ticket_text": "Executive users report MFA outage and severe access failure in sso; urgent investigation needed.",
        "affected_users": 75,
        "sla_hours": 1,
        "attachment_count": 2,
        "has_error_code": 1
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "ticket_id" in data
    assert "predicted_priority" in data
    assert data["predicted_priority"] in ["Low", "Medium", "High"]

def test_predict_invalid_data():
    payload = {
        "ticket_id": "TKT-TEST-002",
        "category": "Invalid",
        "product": "SSO",
        "channel": "Phone",
        "customer_tier": "Platinum",
        "ticket_text": "",
        "affected_users": -1,
        "sla_hours": 1,
        "attachment_count": 2,
        "has_error_code": 1
    }
    response = client.post("/predict", json=payload)
    # Should still work as the model handles unknown categories
    assert response.status_code == 200