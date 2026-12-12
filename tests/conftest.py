
"""
Configuration globale des tests de l'API CAMPUS_ASSIST NLP.

Chaque test utilise une base de données SQLite temporaire et isolée.
La base réelle database/campus_assist.db n'est jamais modifiée.
"""

import pytest
from fastapi.testclient import TestClient

import backend.database as database
import backend.main as main_module
from backend.main import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    """
    Fournit un client HTTP connecté à une base SQLite temporaire.

    - tmp_path crée un répertoire temporaire pour chaque test.
    - monkeypatch redirige la base de données vers ce répertoire.
    - TestClient déclenche l'initialisation de l'application.
    """

    # 1. Définir le chemin de la base temporaire
    test_db_path = tmp_path / "campus_assist_test.db"

    # 2. Rediriger la base de données de l'application et vider le cache moteur
    monkeypatch.setattr(database, "DB", test_db_path)
    main_module._ENGINE_CACHE.clear()

    # 3. Démarrer l'application et fournir le client HTTP
    with TestClient(app) as test_client:
        yield test_client
