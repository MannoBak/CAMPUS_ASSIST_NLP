
import json
import sqlite3
import statistics
import time

from pathlib import Path

from nlp.retrieval_tfidf import TfidfRetriever
from nlp.retrieval_semantic import SemanticRetriever


# ============================================================
# 1. CHEMINS DU PROJET
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = BASE_DIR / "database" / "campus_assist.db"
EVALUATION_PATH = BASE_DIR / "data" / "evaluation_retrieval.json"

K = 5
REPETITIONS = 5


# ============================================================
# 2. CHARGEMENT DES DONNÉES
# ============================================================

def load_passages():
    """Charge les passages depuis la base SQLite."""

    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Base de données introuvable : {DB_PATH}"
        )

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    try:
        rows = conn.execute(
            """
            SELECT passage_id, chapitre, texte_extrait, page_pdf, section
            FROM passages
            WHERE texte_extrait IS NOT NULL
              AND TRIM(texte_extrait) != ''
            """
        ).fetchall()

        return [dict(row) for row in rows]

    finally:
        conn.close()


def load_evaluation_questions():
    """Charge les questions de référence depuis le fichier JSON."""

    if not EVALUATION_PATH.exists():
        raise FileNotFoundError(
            f"Fichier d'évaluation introuvable : {EVALUATION_PATH}"
        )

    with open(EVALUATION_PATH, "r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list) or not questions:
        raise ValueError(
            "Le fichier JSON doit contenir une liste non vide de questions."
        )

    return questions


# ============================================================
# 3. CALCUL DES MÉTRIQUES
# ============================================================

def calculate_metrics(results):
    """
    Calcule Recall@1, Recall@3, Recall@5 et MRR@5.

    Les questions non répondables sont exclues.
    """

    answerable_results = [
        result for result in results
        if result["repondabilite"] == "repondable"
    ]

    if not answerable_results:
        return {
            "nombre_questions": 0,
            "recall@1": None,
            "recall@3": None,
            "recall@5": None,
            "mrr@5": None
        }

    recalls = {1: [], 3: [], 5: []}
    reciprocal_ranks = []

    for result in answerable_results:

        relevant_ids = set(result["passage_ids_pertinents"])
        retrieved_ids = result["retrieved_ids"]

        if not relevant_ids:
            continue

        for k in (1, 3, 5):
            top_k_ids = set(retrieved_ids[:k])

            recall = len(relevant_ids & top_k_ids) / len(relevant_ids)
            recalls[k].append(recall)

        reciprocal_rank = 0.0

        for rank, passage_id in enumerate(retrieved_ids[:5], start=1):
            if passage_id in relevant_ids:
                reciprocal_rank = 1 / rank
                break

        reciprocal_ranks.append(reciprocal_rank)

    def average(values):
        return statistics.mean(values) if values else None

    return {
        "nombre_questions": len(answerable_results),
        "recall@1": average(recalls[1]),
        "recall@3": average(recalls[3]),
        "recall@5": average(recalls[5]),
        "mrr@5": average(reciprocal_ranks)
    }


# ============================================================
# 4. ÉVALUATION D'UN MOTEUR
# ============================================================

def evaluate_retriever(name, retriever, questions):

    print(f"\nÉvaluation de {name}...")

    detailed_results = []
    latencies = []

    # Échauffement : la première recherche peut être plus lente.
    first_answerable = next(
        (
            q for q in questions
            if str(q.get("repondabilite") or "").lower() == "repondable"
        ),
        None
    )

    if first_answerable:
        retriever.search(first_answerable["question"], k=K)

    for question_data in questions:

        question = question_data["question"]

        relevant_ids = question_data.get(
            "passage_ids_pertinents", []
        )

        status = str(
            question_data.get("repondabilite") or "repondable"
        ).strip().lower()

        # Mesure de la latence sur plusieurs exécutions.
        search_results = []

        for _ in range(REPETITIONS):
            start = time.perf_counter()

            current_results = retriever.search(question, k=K)

            elapsed_ms = (time.perf_counter() - start) * 1000
            latencies.append(elapsed_ms)

            search_results = current_results

        retrieved_ids = [
            result.get("passage_id")
            for result in search_results
            if result.get("passage_id") is not None
        ]

        detailed_results.append({
            "question": question,
            "repondabilite": status,
            "passage_ids_pertinents": relevant_ids,
            "retrieved_ids": retrieved_ids
        })

    metrics = calculate_metrics(detailed_results)

    non_answerable_count = sum(
        1 for result in detailed_results
        if result["repondabilite"] != "repondable"
    )

    latency = statistics.median(latencies) if latencies else 0

    # Identification des erreurs de classement.
    errors = []

    for result in detailed_results:

        if result["repondabilite"] != "repondable":
            continue

        relevant_ids = set(result["passage_ids_pertinents"])
        retrieved_ids = result["retrieved_ids"]

        if not relevant_ids:
            continue

        found = relevant_ids.intersection(retrieved_ids[:K])

        if len(found) < len(relevant_ids):
            errors.append({
                "question": result["question"],
                "passages_attendus": list(relevant_ids),
                "passages_retrouves": retrieved_ids,
                "passages_manquants": list(relevant_ids - found)
            })

    return {
        "name": name,
        "metrics": metrics,
        "latence_mediane_ms": latency,
        "nombre_questions_non_repondables": non_answerable_count,
        "erreurs": errors,
        "details": detailed_results
    }


# ============================================================
# 5. AFFICHAGE DES RÉSULTATS
# ============================================================

def display_results(results):

    print("\n" + "=" * 65)
    print("             COMPARAISON DES MOTEURS DE RECHERCHE")
    print("=" * 65)

    headers = [
        "Métrique",
        "TF-IDF",
        "Sémantique"
    ]

    tfidf = results["TF-IDF"]
    semantic = results["SemanticRetriever"]

    rows = [
        (
            "Questions évaluées",
            tfidf["metrics"]["nombre_questions"],
            semantic["metrics"]["nombre_questions"]
        ),
        (
            "Recall@1",
            tfidf["metrics"]["recall@1"],
            semantic["metrics"]["recall@1"]
        ),
        (
            "Recall@3",
            tfidf["metrics"]["recall@3"],
            semantic["metrics"]["recall@3"]
        ),
        (
            "Recall@5",
            tfidf["metrics"]["recall@5"],
            semantic["metrics"]["recall@5"]
        ),
        (
            "MRR@5",
            tfidf["metrics"]["mrr@5"],
            semantic["metrics"]["mrr@5"]
        ),
        (
            "Latence médiane (ms)",
            tfidf["latence_mediane_ms"],
            semantic["latence_mediane_ms"]
        ),
        (
            "Temps d'indexation (ms)",
            tfidf["temps_indexation_ms"],
            semantic["temps_indexation_ms"]
        ),
    ]

    print(f"\n{headers[0]:<25} {headers[1]:<18} {headers[2]:<18}")
    print("-" * 65)

    for label, value1, value2 in rows:

        if isinstance(value1, float):
            value1 = f"{value1:.4f}"

        if isinstance(value2, float):
            value2 = f"{value2:.4f}"

        if value1 is None:
            value1 = "N/A"

        if value2 is None:
            value2 = "N/A"

        print(f"{label:<25} {str(value1):<18} {str(value2):<18}")

    print("\nQuestions non répondables :")
    print(
        f"TF-IDF : {tfidf['nombre_questions_non_repondables']}"
    )
    print(
        f"Sémantique : {semantic['nombre_questions_non_repondables']}"
    )

    print("\nErreurs de classement :")

    for name, result in results.items():

        print(f"\n{name} : {len(result['erreurs'])} erreur(s)")

        for error in result["erreurs"]:
            print(f"  Question : {error['question']}")
            print(f"  Attendu : {error['passages_attendus']}")
            print(f"  Retrouvé : {error['passages_retrouves']}")
            print(f"  Manquant : {error['passages_manquants']}")


# ============================================================
# 6. PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("Chargement des données...")

    passages = load_passages()
    questions = load_evaluation_questions()

    print(f"Nombre de passages : {len(passages)}")
    print(f"Nombre de questions : {len(questions)}")

    results = {}

    # --------------------------------------------------------
    # TF-IDF
    # --------------------------------------------------------

    print("\nInitialisation de TF-IDF...")

    tfidf = TfidfRetriever()

    start = time.perf_counter()
    tfidf.fit(passages)
    tfidf_indexing_time = (time.perf_counter() - start) * 1000

    print(f"Indexation TF-IDF : {tfidf_indexing_time:.2f} ms")

    results["TF-IDF"] = evaluate_retriever(
        "TF-IDF",
        tfidf,
        questions
    )

    results["TF-IDF"]["temps_indexation_ms"] = tfidf_indexing_time

    # --------------------------------------------------------
    # Recherche sémantique
    # --------------------------------------------------------

    print("\nInitialisation du moteur sémantique...")

    semantic = SemanticRetriever()

    start = time.perf_counter()
    semantic.fit(passages)
    semantic_indexing_time = (time.perf_counter() - start) * 1000

    print(
        f"Indexation sémantique : {semantic_indexing_time:.2f} ms"
    )

    results["SemanticRetriever"] = evaluate_retriever(
        "SemanticRetriever",
        semantic,
        questions
    )

    results["SemanticRetriever"]["temps_indexation_ms"] = (
        semantic_indexing_time
    )

    # --------------------------------------------------------
    # Affichage et sauvegarde
    # --------------------------------------------------------

    display_results(results)

    output_path = BASE_DIR / "data" / "comparaison_retrieval.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            ensure_ascii=False,
            indent=4
        )

    print(f"\nRésultats sauvegardés dans : {output_path}")


if __name__ == "__main__":
    main()
