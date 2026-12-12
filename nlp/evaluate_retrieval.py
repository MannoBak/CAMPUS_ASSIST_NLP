"""Métriques et protocole d'évaluation des moteurs de recherche (Phases 3 et 5)."""

from __future__ import annotations

from collections.abc import Iterable
from statistics import median
from time import perf_counter

from nlp.utils import normalize_repondabilite


def _to_id_set(relevant_ids: str | Iterable[str]) -> set[str]:
    """Accepte un identifiant unique (str) ou une collection d'identifiants."""
    if isinstance(relevant_ids, str):
        return {relevant_ids} if relevant_ids.strip() else set()
    return {str(pid) for pid in relevant_ids if str(pid).strip()}


def get_relevant_ids(example: dict) -> set[str]:
    """Récupère les passage_id pertinents associés à une question."""
    relevant_ids = example.get("passage_ids_pertinents")
    if relevant_ids is None:
        relevant_ids = example.get("passage_id")
    if relevant_ids is None:
        return set()
    return _to_id_set(relevant_ids)


def recall_at_k(ranked_ids: list[str], relevant_ids: str | Iterable[str], k: int) -> float:
    """Proportion de passages pertinents retrouvés dans les k premiers résultats."""
    rel = _to_id_set(relevant_ids)
    if not rel or k <= 0:
        return 0.0
    retrieved = set(ranked_ids[:k])
    return len(retrieved.intersection(rel)) / len(rel)


def reciprocal_rank(
    ranked_ids: list[str],
    relevant_ids: str | Iterable[str],
    k: int | None = None,
) -> float:
    """Réciproque du rang du premier passage pertinent (1/rang, sinon 0.0)."""
    rel = _to_id_set(relevant_ids)
    if not rel:
        return 0.0
    candidates = ranked_ids[:k] if k is not None else ranked_ids
    for rank, passage_id in enumerate(candidates, start=1):
        if passage_id in rel:
            return 1.0 / rank
    return 0.0


def reciprocal_rank_at_k(
    ranked_ids: list[str],
    relevant_ids: str | Iterable[str],
    k: int = 5,
) -> float:
    """Alias explicite pour MRR@k."""
    return reciprocal_rank(ranked_ids, relevant_ids, k=k)


def evaluate(retriever, examples: list[dict], k: int = 5) -> dict:
    """Évalue un moteur de recherche sur Recall@1/3/5, MRR@5 et latence médiane."""
    if not examples:
        raise ValueError("Jeu d'évaluation vide")

    recalls_1, recalls_3, recalls_5 = [], [], []
    reciprocal_ranks = []
    latencies = []
    errors = []
    non_answerable = []

    for example in examples:
        question = example["question"]
        status = normalize_repondabilite(example.get("repondabilite", "repondable"))
        is_answerable = status == "repondable"

        start = perf_counter()
        results = retriever.search(question, k=k)
        elapsed_ms = (perf_counter() - start) * 1000
        latencies.append(elapsed_ms)

        ranked_ids = [r["passage_id"] for r in results]
        scores = [round(float(r["score"]), 4) for r in results]

        if not is_answerable:
            non_answerable.append({
                "question_id": example.get("question_id"),
                "question": question,
                "meilleur_score": scores[0] if scores else 0.0,
                "passages_retrouves": ranked_ids,
            })
            continue

        relevant_ids = get_relevant_ids(example)
        if not relevant_ids:
            raise ValueError(f"Aucune référence pertinente pour : {question}")

        r1 = recall_at_k(ranked_ids, relevant_ids, 1)
        r3 = recall_at_k(ranked_ids, relevant_ids, 3)
        r5 = recall_at_k(ranked_ids, relevant_ids, 5)
        rr5 = reciprocal_rank(ranked_ids, relevant_ids, k=5)

        recalls_1.append(r1)
        recalls_3.append(r3)
        recalls_5.append(r5)
        reciprocal_ranks.append(rr5)

        if r5 < 1.0:
            errors.append({
                "question_id": example.get("question_id"),
                "question": question,
                "passages_attendus": sorted(relevant_ids),
                "passages_retrouves": ranked_ids,
                "scores": scores,
            })

    n_answerable = len(recalls_1)
    if n_answerable == 0:
        raise ValueError("Aucune question répondable dans le jeu d'évaluation")

    metrics = {
        "nombre_total_questions": len(examples),
        "nombre_questions_repondables": n_answerable,
        "nombre_questions_non_repondables": len(non_answerable),
        "Recall@1": sum(recalls_1) / n_answerable,
        "Recall@3": sum(recalls_3) / n_answerable,
        "Recall@5": sum(recalls_5) / n_answerable,
        "MRR@5": sum(reciprocal_ranks) / n_answerable,
        "latence_mediane_ms": median(latencies),
    }

    return {
        "metrics": metrics,
        "errors": errors[:10],
        "all_errors_count": len(errors),
        "non_answerable": non_answerable,
    }
