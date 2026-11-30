
"""
Tests automatisés de l'API CAMPUS_ASSIST NLP.

La fixture `client`, définie dans conftest.py,
fournit une base SQLite temporaire et isolée
pour chaque test.
"""


# ============================================================
# 1. TESTS DE SANTÉ DE L'API
# ============================================================

def test_health(client):
    """Vérifie que l'API est opérationnelle."""

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# ============================================================
# 2. TESTS DE GESTION DES PASSAGES
# ============================================================

def test_passage_inconnu(client):
    """Vérifie qu'un passage inexistant retourne une erreur 404."""

    response = client.get(
        "/passages/identifiant-inexistant-xyz"
    )

    assert response.status_code == 404


def test_liste_passages_vide(client):
    """Vérifie que l'API retourne une liste vide sans passage."""

    response = client.get("/passages")

    assert response.status_code == 200
    assert response.json() == []


# ============================================================
# 3. TESTS DE PAGINATION
# ============================================================

def test_pagination_invalide(client):
    """Vérifie qu'une limite de pagination invalide est rejetée."""

    response = client.get("/passages?limit=0")

    assert response.status_code == 422


# ============================================================
# 4. TESTS DES STATISTIQUES
# ============================================================

def test_stats_initiales(client):
    """Vérifie les statistiques d'une base temporaire vide."""

    response = client.get("/stats")

    assert response.status_code == 200

    assert response.json() == {
        "passages": 0,
        "questions": 0
    }
