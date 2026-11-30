from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)

# def test_health():
#     r = client.get("/health")
#     assert r.status_code == 200
#     assert r.json()["status"] == "ok"

# # Pour les passages inexistants, on s'attend à une erreur 404    
# def test_passage_inconnu():
#     r = client.get("/passages/identifiant-inexistant-xyz")
#     assert r.status_code == 404

# def test_pagination_invalide():
#     r = client.get("/passages?limit=0")
#     assert r.status_code == 422


# Utilisation du fixture `client` pour les tests afin d'avoir une base de données isolée pour chaque test

def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_passage_inconnu(client):
    response = client.get(
        "/passages/identifiant-inexistant-xyz"
    )

    assert response.status_code == 404


def test_pagination_invalide(client):
    response = client.get("/passages?limit=0")

    assert response.status_code == 422
