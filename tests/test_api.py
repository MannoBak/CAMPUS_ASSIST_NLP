"""Tests automatisés de l'API CAMPUS_ASSIST NLP (Phase 1 + Phase 7 + Robustesse)."""

from __future__ import annotations

import backend.database as database
import backend.import_data as import_data


def _seed_sample_db():
    """Insère deux passages et une question avec réponse de référence cachée."""
    with database.connect() as con:
        con.execute(
            """
            INSERT INTO passages (passage_id, chapitre, texte_extrait, page_pdf, section)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                "CH1-P001",
                "1",
                "Le langage naturel désigne l'ensemble des langues utilisées par les êtres humains.",
                "5",
                "1.1.1",
            ),
        )
        con.execute(
            """
            INSERT INTO passages (passage_id, chapitre, texte_extrait, page_pdf, section)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                "CH2-P007",
                "2",
                "La tokenisation découpe un texte en unités élémentaires appelées tokens.",
                "9",
                "1.2.1",
            ),
        )
        con.execute(
            """
            INSERT INTO questions (question_id, question, reponse_reference, passage_id, repondabilite)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                "CH1-Q001",
                "Qu'est-ce que le langage naturel ?",
                "SECRET_REFERENCE_NE_PAS_DIVULGUER",
                "CH1-P001",
                "répondable",
            ),
        )
        con.commit()


# ============================================================
# 1. TESTS PHASE 1 (SANTÉ, PASSAGES, PAGINATION, STATS)
# ============================================================

def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_passage_inconnu(client):
    response = client.get("/passages/identifiant-inexistant-xyz")
    assert response.status_code == 404


def test_liste_passages_vide(client):
    response = client.get("/passages")
    assert response.status_code == 200
    assert response.json() == []


def test_pagination_invalide(client):
    response = client.get("/passages?limit=0")
    assert response.status_code == 422


def test_stats_initiales(client):
    response = client.get("/stats")
    assert response.status_code == 200
    assert response.json() == {"passages": 0, "questions": 0}


# ============================================================
# 2. TESTS PHASE 7 (/search, /answer, ABSTENTION, SÉCURITÉ)
# ============================================================

def test_search_and_answer_empty_corpus_returns_503(client):
    r_search = client.post("/search", json={"question": "Qu'est-ce que le TALN ?", "method": "tfidf"})
    assert r_search.status_code == 503

    r_answer = client.post("/answer", json={"question": "Qu'est-ce que le TALN ?", "method": "tfidf"})
    assert r_answer.status_code == 503


def test_search_validation_errors(client):
    _seed_sample_db()
    assert client.post("/search", json={"question": "   ", "method": "tfidf"}).status_code == 422
    assert client.post("/search", json={"question": "tokenisation", "k": 0, "method": "tfidf"}).status_code == 422
    assert client.post("/search", json={"question": "tokenisation", "method": "bm25_inconnu"}).status_code == 422


def test_search_and_filter_passages(client):
    _seed_sample_db()

    filtered = client.get("/passages", params={"chapitre": "2", "q": "tokenisation"})
    assert filtered.status_code == 200
    assert len(filtered.json()) == 1
    assert filtered.json()[0]["passage_id"] == "CH2-P007"

    res = client.post("/search", json={"question": "tokenisation en tokens", "k": 2, "method": "tfidf"})
    assert res.status_code == 200
    body = res.json()
    assert body["method"] == "tfidf"
    assert len(body["results"]) >= 1
    assert body["results"][0]["passage_id"] == "CH2-P007"


def test_answer_grounded_and_no_reference_leak(client):
    _seed_sample_db()

    res = client.post("/answer", json={"question": "Qu'est-ce que le langage naturel ?", "method": "tfidf"})
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "passage_retrouve"
    assert len(data["sources"]) >= 1
    assert data["sources"][0]["passage_id"] == "CH1-P001"
    assert "SECRET_REFERENCE_NE_PAS_DIVULGUER" not in data["message"]

    # Vérifier que la source existe bien dans SQLite et que la question a été journalisée
    with database.connect() as con:
        src_row = con.execute(
            "SELECT passage_id FROM passages WHERE passage_id = ?",
            (data["sources"][0]["passage_id"],),
        ).fetchone()
        hist_count = con.execute("SELECT COUNT(*) FROM historique").fetchone()[0]
    assert src_row is not None
    assert hist_count == 1


def test_answer_abstention_on_out_of_corpus(client):
    _seed_sample_db()

    res = client.post(
        "/answer",
        json={"question": "Comment remplacer une roue de voiture ?", "method": "tfidf"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "abstention"
    assert data["sources"] == []


def test_idempotent_double_import(client):
    """Vérifie qu'importer deux fois le CSV officiel ne crée aucun doublon."""
    import_data.run()
    stats_1 = client.get("/stats").json()

    import_data.run()
    stats_2 = client.get("/stats").json()

    assert stats_1["passages"] == 43
    assert stats_1["questions"] == 50
    assert stats_1 == stats_2


def test_frontend_api_client_error_handling(monkeypatch):
    """Vérifie que frontend/api_client.py lève APIError si FastAPI est indisponible."""
    import sys
    from pathlib import Path
    import pytest
    import requests

    frontend_dir = str(Path(__file__).resolve().parent.parent / "frontend")
    if frontend_dir not in sys.path:
        sys.path.insert(0, frontend_dir)

    import api_client

    def fake_request(*args, **kwargs):
        raise requests.exceptions.ConnectionError("Backend arrêté")

    monkeypatch.setattr(api_client.requests, "request", fake_request)

    with pytest.raises(api_client.APIError):
        api_client.health()
