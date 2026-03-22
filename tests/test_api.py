from fastapi.testclient import TestClient
from src.app import app

client = TestClient(app)
def test_home():
    response = client.get("/")
    assert response.status_code == 200
def test_prediction():
    response = client.post(
"/predict",
json={
"ticket_7d":2,
"ticket_30d":4,
"ticket_90d":9,
"sentiment":-0.2,
"charge_change":4,
"days_between_tickets":10,
"billing_tickets":1,
"technical_tickets":1,
"MonthlyCharges":70,
"tenure":20,
"Contract":1
}

)
    assert response.status_code == 200
