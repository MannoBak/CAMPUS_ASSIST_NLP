"""Moteur de recherche lexicale TF-IDF (Phase 3)."""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from nlp.preprocess import normalize


class TfidfRetriever:
    """Recherche de passages par TF-IDF et similarité cosinus."""

    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 1,
        sublinear_tf: bool = False,
        stop_words: list[str] | None = None,
    ):
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.sublinear_tf = sublinear_tf
        self.stop_words = stop_words
        self.passages: list[dict] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.matrix = None

    def fit(self, passages):
        """Construit l'index TF-IDF uniquement à partir des passages autorisés."""
        self.passages = [
            p for p in passages
            if isinstance(p.get("texte_extrait"), str) and p["texte_extrait"].strip()
        ]
        texts = [normalize(p["texte_extrait"]) for p in self.passages]

        if not texts:
            raise ValueError("Corpus vide")

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            sublinear_tf=self.sublinear_tf,
            stop_words=self.stop_words,
        )
        self.matrix = self.vectorizer.fit_transform(texts)
        return self

    def search(self, question: str, k: int = 5) -> list[dict]:
        """Retourne les k passages les plus similaires (score cosinus > 0)."""
        if self.vectorizer is None or self.matrix is None:
            raise RuntimeError("Le moteur doit être entraîné avec fit()")

        if not isinstance(question, str) or not question.strip() or k <= 0:
            return []

        q = self.vectorizer.transform([normalize(question)])
        scores = cosine_similarity(q, self.matrix)[0]
        indices = scores.argsort()[::-1][:k]

        return [
            {**self.passages[i], "score": float(scores[i])}
            for i in indices
            if scores[i] > 0
        ]
