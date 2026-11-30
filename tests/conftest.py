
# tests/conftest.py

import sqlite3
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

import backend.database as database
import backend.main as main


# Conserver la véritable fonction d'initialisation
original_initialize = database.initialize


@pytest.fixture
def client(tmp_path, monkeypatch):
    """
    Fournit un client HTTP utilisant une base SQLite temporaire.
    Chaque test dispose de sa propre base isolée.
    """

    # Création du chemin de la base temporaire
    test_db_path = tmp_path / "campus_assist_test.db"

    @contextmanager
    def test_connect():
        """Connexion à la base temporaire."""

        con = sqlite3.connect(test_db_path)
        con.row_factory = sqlite3.Row

        # Activation des clés étrangères
        con.execute("PRAGMA foreign_keys = ON")

        try:
            yield con
            con.commit()

        except Exception:
            con.rollback()
            raise

        finally:
            con.close()

    # Remplacement des connexions de l'application
    monkeypatch.setattr(database, "connect", test_connect)
    monkeypatch.setattr(main, "connect", test_connect)

    # L'initialisation utilisera également la connexion temporaire
    monkeypatch.setattr(main, "initialize", original_initialize)

    # Démarrage de l'application et exécution des tests
    with TestClient(main.app) as test_client:
        yield test_client
