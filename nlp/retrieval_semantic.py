"""Moteur de recherche sémantique par embeddings denses (Phase 5)."""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_SEMANTIC_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class SemanticRetriever:
    """Recherche de passages par similarité cosinus dans un espace d'embeddings."""

    def __init__(self, model_name: str = DEFAULT_SEMANTIC_MODEL):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.passages: list[dict] = []
        self.embeddings: np.ndarray | None = None

    def fit(self, passages, show_progress_bar: bool = False):
        """Encode les passages valides du corpus en vecteurs L2-normalisés."""
        self.passages = [
            p for p in passages
            if isinstance(p.get("texte_extrait"), str) and p["texte_extrait"].strip()
        ]
        if not self.passages:
            raise ValueError("Corpus vide : aucun passage valide.")

        texts = [p["texte_extrait"] for p in self.passages]
        self.embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
        )
        return self

    def index_memory_mb(self) -> float:
        """Retourne l'empreinte mémoire de la matrice d'embeddings en Mo."""
        if self.embeddings is None:
            return 0.0
        return round(float(self.embeddings.nbytes) / (1024 * 1024), 4)

    def search(self, question: str, k: int = 5) -> list[dict]:
        """Retourne les k passages les plus proches sémantiquement."""
        if self.embeddings is None:
            raise RuntimeError("Le moteur doit être initialisé avec fit()")

        if not isinstance(question, str) or not question.strip() or k <= 0:
            return []

        q = self.model.encode(
            [question],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )[0]

        scores = np.asarray(self.embeddings @ q)
        indices = np.argsort(scores)[::-1][:k]

        return [
            {**self.passages[i], "score": float(scores[i])}
            for i in indices
        ]
