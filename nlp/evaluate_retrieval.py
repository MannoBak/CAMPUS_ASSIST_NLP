# def recall_at_k(ranked_ids, relevant_id, k):
#     return int(relevant_id in ranked_ids[:k])

# def reciprocal_rank(ranked_ids, relevant_id):
#     for rank, pid in enumerate(ranked_ids, start=1):
#         if pid == relevant_id:
#             return 1.0 / rank
#     return 0.0

# def evaluate(retriever, examples, k=5):
#     recalls, rrs = [], []
#     for ex in examples:
#         results = retriever.search(ex["question"], k=k)
#         ids = [r["passage_id"] for r in results]
#         recalls.append(recall_at_k(ids, ex["passage_id"], k))
#         rrs.append(reciprocal_rank(ids, ex["passage_id"]))
#         n = len(examples)
#         if n == 0:
#             raise ValueError("Jeu d'evaluation vide")
#     return {f"Recall@{k}": sum(recalls)/n, "MRR@k": sum(rrs)/n}


from time import perf_counter
from statistics import median


def get_relevant_ids(example):
    """
    Récupère les passages pertinents associés à une question.

    Compatible avec :
    - passage_id : une seule référence.
    - passage_ids_pertinents : plusieurs références.
    """

    relevant_ids = example.get("passage_ids_pertinents")

    if relevant_ids is None:
        relevant_ids = [example["passage_id"]]

    elif isinstance(relevant_ids, str):
        relevant_ids = [relevant_ids]

    return set(relevant_ids)


def recall_at_k(ranked_ids, relevant_ids, k):
    """
    Calcule la proportion des passages pertinents
    retrouvés dans les k premiers résultats.
    """

    relevant_ids = set(relevant_ids)

    if not relevant_ids:
        return 0.0

    retrieved_ids = set(ranked_ids[:k])

    return len(retrieved_ids.intersection(relevant_ids)) / len(relevant_ids)


def reciprocal_rank_at_k(ranked_ids, relevant_ids, k=5):
    """
    Calcule le rang réciproque du premier passage pertinent.
    """

    relevant_ids = set(relevant_ids)

    for rank, passage_id in enumerate(ranked_ids[:k], start=1):

        if passage_id in relevant_ids:
            return 1.0 / rank

    return 0.0


def evaluate(retriever, examples, k=5):
    """
    Évalue le moteur TF-IDF.

    Métriques :
    - Recall@1
    - Recall@3
    - Recall@5
    - MRR@5
    - Latence médiane

    Les questions non répondables sont analysées séparément.
    """

    if not examples:
        raise ValueError("Jeu d'évaluation vide")

    recalls_1 = []
    recalls_3 = []
    recalls_5 = []
    reciprocal_ranks = []
    latencies = []

    errors = []
    non_answerable = []

    for example in examples:

        question = example["question"]

        # Vérification de la répondabilité
        is_answerable = (
            example.get("repondabilite", "repondable")
            .strip()
            .lower() == "repondable"
        )

        # Mesure de la latence
        start = perf_counter()

        results = retriever.search(question, k=k)

        elapsed_ms = (perf_counter() - start) * 1000
        latencies.append(elapsed_ms)

        # Identifiants classés par le moteur
        ranked_ids = [
            result["passage_id"]
            for result in results
        ]

        scores = [
            round(float(result["score"]), 4)
            for result in results
        ]

        # Traitement des questions non répondables
        if not is_answerable:

            non_answerable.append({
                "question": question,
                "meilleur_score": scores[0] if scores else 0.0,
                "passages_retrouves": ranked_ids
            })

            continue

        # Récupération des références attendues
        relevant_ids = get_relevant_ids(example)

        if not relevant_ids:
            raise ValueError(
                f"Aucune référence pertinente pour : {question}"
            )

        # Calcul des métriques
        r1 = recall_at_k(ranked_ids, relevant_ids, 1)
        r3 = recall_at_k(ranked_ids, relevant_ids, 3)
        r5 = recall_at_k(ranked_ids, relevant_ids, 5)

        rr5 = reciprocal_rank_at_k(
            ranked_ids,
            relevant_ids,
            k=5
        )

        recalls_1.append(r1)
        recalls_3.append(r3)
        recalls_5.append(r5)
        reciprocal_ranks.append(rr5)

        # Une erreur si aucune référence n'est retrouvée
        # dans les cinq premiers résultats.
        if r5 == 0:

            errors.append({
                "question": question,
                "passages_attendus": sorted(relevant_ids),
                "passages_retrouves": ranked_ids,
                "scores": scores
            })

    # Les métriques de pertinence concernent uniquement
    # les questions répondables.
    n_answerable = len(recalls_1)

    if n_answerable == 0:
        raise ValueError(
            "Aucune question répondable dans le jeu d'évaluation"
        )

    metrics = {
        "nombre_total_questions": len(examples),
        "nombre_questions_repondables": n_answerable,
        "nombre_questions_non_repondables": len(non_answerable),

        "Recall@1": sum(recalls_1) / n_answerable,
        "Recall@3": sum(recalls_3) / n_answerable,
        "Recall@5": sum(recalls_5) / n_answerable,

        "MRR@5": sum(reciprocal_ranks) / n_answerable,

        "latence_mediane_ms": median(latencies)
    }

    return {
        "metrics": metrics,
        "errors": errors[:10],
        "non_answerable": non_answerable
    }
