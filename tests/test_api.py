from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


def test_health():

    response = client.get("/")

    assert response.status_code == 200


def test_predict():

    response = client.post(
        "/predict",
        json={
            "age": 35,
            "income": 50000,
            "loan_amount": 10000,
            "credit_score": 700
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert "prediction" in data