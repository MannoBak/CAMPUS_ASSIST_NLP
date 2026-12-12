"""Moteur de recherche hybride TF-IDF + Embeddings par fusion de rangs RRF (Phase 5)."""

from __future__ import annotations

from nlp.retrieval_semantic import DEFAULT_SEMANTIC_MODEL, SemanticRetriever
from nlp.retrieval_tfidf import TfidfRetriever


class HybridRetriever:
    """Combine recherche lexicale (TF-IDF) et sémantique via Reciprocal Rank Fusion."""

    def __init__(
        self,
        tfidf_retriever: TfidfRetriever | None = None,
        semantic_retriever: SemanticRetriever | None = None,
        rrf_k: int = 20,
        weight_tfidf: float = 0.45,
        weight_semantic: float = 0.55,
    ):
        self.tfidf = tfidf_retriever or TfidfRetriever(ngram_range=(1, 2), sublinear_tf=True)
        self.semantic = semantic_retriever
        self.semantic_model_name = DEFAULT_SEMANTIC_MODEL
        self.rrf_k = rrf_k
        self.weight_tfidf = weight_tfidf
        self.weight_semantic = weight_semantic
        self.passages_by_id: dict[str, dict] = {}

    def fit(self, passages, show_progress_bar: bool = False):
        """Indexe le corpus dans les deux moteurs (réutilise sémantique si déjà instancié)."""
        valid_passages = [
            p for p in passages
            if isinstance(p.get("texte_extrait"), str) and p["texte_extrait"].strip()
        ]
        if not valid_passages:
            raise ValueError("Corpus vide")

        self.passages_by_id = {p["passage_id"]: p for p in valid_passages}
        if self.tfidf.matrix is None:
            self.tfidf.fit(valid_passages)

        if self.semantic is None:
            self.semantic = SemanticRetriever(self.semantic_model_name)
        if self.semantic.embeddings is None:
            self.semantic.fit(valid_passages, show_progress_bar=show_progress_bar)
        return self

    def search(self, question: str, k: int = 5) -> list[dict]:
        """Fusionne les classements TF-IDF et sémantique et normalise le score RRF dans [0, 1]."""
        if self.tfidf.matrix is None or self.semantic is None or self.semantic.embeddings is None:
            raise RuntimeError("Le moteur hybride doit être initialisé avec fit()")

        if not isinstance(question, str) or not question.strip() or k <= 0:
            return []

        pool_k = max(k * 4, 15)
        tfidf_hits = self.tfidf.search(question, k=pool_k)
        sem_hits = self.semantic.search(question, k=pool_k)

        tfidf_ranks = {h["passage_id"]: (rank, h["score"]) for rank, h in enumerate(tfidf_hits, start=1)}
        sem_ranks = {h["passage_id"]: (rank, h["score"]) for rank, h in enumerate(sem_hits, start=1)}

        all_ids = set(tfidf_ranks.keys()) | set(sem_ranks.keys())
        max_theoretical = (self.weight_tfidf + self.weight_semantic) / (self.rrf_k + 1)

        fused = []
        for pid in all_ids:
            rrf_raw = 0.0
            t_score = 0.0
            s_score = 0.0
            if pid in tfidf_ranks:
                rank_t, t_score = tfidf_ranks[pid]
                rrf_raw += self.weight_tfidf / (self.rrf_k + rank_t)
            if pid in sem_ranks:
                rank_s, s_score = sem_ranks[pid]
                rrf_raw += self.weight_semantic / (self.rrf_k + rank_s)

            conf = 0.45 * min(t_score / 0.25, 1.0) + 0.55 * max(s_score, 0.0)
            fused.append({
                **self.passages_by_id[pid],
                "score": float(rrf_raw / max_theoretical),
                "confidence_score": float(round(conf, 4)),
                "tfidf_score": float(t_score),
                "semantic_score": float(s_score),
            })

        fused.sort(key=lambda item: item["score"], reverse=True)
        return fused[:k]
