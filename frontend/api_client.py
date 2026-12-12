"""Client HTTP isolé pour la communication exclusive Streamlit -> FastAPI."""

from __future__ import annotations

import os
import requests

API_URL = os.getenv("CAMPUS_API_URL", "http://127.0.0.1:8000")


class APIError(Exception):
    """Erreur levée lorsque le backend FastAPI est indisponible ou renvoie une erreur."""


def request_json(method: str, path: str, timeout: float = 15.0, **kwargs):
    """Exécute une requête HTTP JSON et encapsule les erreurs réseau/HTTP."""
    try:
        response = requests.request(
            method,
            f"{API_URL}{path}",
            timeout=timeout,
            **kwargs,
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.Timeout as exc:
        raise APIError("Délai d'attente dépassé lors de l'appel à l'API FastAPI.") from exc
    except requests.exceptions.ConnectionError as exc:
        raise APIError("API FastAPI indisponible. Vérifiez que le serveur backend est démarré.") from exc
    except requests.exceptions.HTTPError as exc:
        detail = ""
        try:
            detail = exc.response.json().get("detail", "")
        except Exception:
            detail = exc.response.text if exc.response is not None else ""
        raise APIError(f"Erreur API ({exc.response.status_code if exc.response else '?'}) : {detail}") from exc
    except requests.RequestException as exc:
        raise APIError(f"Erreur de communication avec l'API : {exc}") from exc


def health() -> dict:
    return request_json("GET", "/health", timeout=5.0)


def stats() -> dict:
    return request_json("GET", "/stats", timeout=5.0)


def passages(
    limit: int = 20,
    offset: int = 0,
    chapitre: str | None = None,
    q: str | None = None,
) -> list[dict]:
    params: dict[str, object] = {"limit": limit, "offset": offset}
    if chapitre and chapitre != "Tous":
        params["chapitre"] = chapitre
    if q and q.strip():
        params["q"] = q.strip()
    return request_json("GET", "/passages", params=params, timeout=10.0)


def search(question: str, method: str = "tfidf", k: int = 5) -> dict:
    return request_json(
        "POST",
        "/search",
        json={"question": question, "method": method, "k": k},
        timeout=30.0,
    )


def answer(question: str, method: str = "tfidf", k: int = 3) -> dict:
    return request_json(
        "POST",
        "/answer",
        json={"question": question, "method": method, "k": k},
        timeout=30.0,
    )
