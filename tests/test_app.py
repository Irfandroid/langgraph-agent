from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_page():
    assert client.get("/").status_code == 200

def test_tool_call_runs():
    response = client.post("/run", data={"message": "12 * (3 + 4)"})
    assert response.status_code == 200
    assert "The answer is 84." in response.text
    assert "calculator" in response.text
