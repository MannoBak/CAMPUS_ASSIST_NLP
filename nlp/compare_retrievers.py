"""Benchmark comparatif Phase 5 : TF-IDF, Embeddings sémantiques et Hybride RRF."""

from __future__ import annotations

import json
import sqlite3
import statistics
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nlp.retrieval_hybrid import HybridRetriever
from nlp.retrieval_semantic import DEFAULT_SEMANTIC_MODEL, SemanticRetriever
from nlp.retrieval_tfidf import TfidfRetriever
from nlp.utils import (
    DEFAULT_DB_PATH,
    ROOT_DIR,
    get_process_rss_mb,
    get_runtime_metadata,
    normalize_repondabilite,
)

EVALUATION_PATH = ROOT_DIR / "data" / "evaluation_retrieval.json"
OUTPUT_COMPAT_PATH = ROOT_DIR / "data" / "comparaison_retrieval.json"
OUTPUT_REPORT_PATH = ROOT_DIR / "reports" / "phase5_retrieval_comparison.json"
OUTPUT_FIG_PATH = ROOT_DIR / "reports" / "figures" / "phase5_retrieval_comparison.png"

K = 5
REPETITIONS = 3


def load_passages(db_path: Path = DEFAULT_DB_PATH) -> list[dict]:
    """Charge les passages valides depuis la base SQLite."""
    if not db_path.exists():
        raise FileNotFoundError(f"Base de données introuvable : {db_path}")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT passage_id, chapitre, texte_extrait, page_pdf, section
            FROM passages
            WHERE texte_extrait IS NOT NULL AND TRIM(texte_extrait) != ''
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def load_evaluation_questions(path: Path = EVALUATION_PATH) -> list[dict]:
    """Charge les questions d'évaluation structurées."""
    if not path.exists():
        raise FileNotFoundError(f"Fichier d'évaluation introuvable : {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list) or not data:
        raise ValueError("Le fichier JSON doit contenir une liste non vide.")
    return data


def calculate_metrics(results: list[dict]) -> dict:
    """Calcule Recall@1/3/5 et MRR@5 sur les questions répondables."""
    answerable = [r for r in results if r["repondabilite"] == "repondable"]
    if not answerable:
        return {
            "nombre_questions": 0,
            "recall@1": None,
            "recall@3": None,
            "recall@5": None,
            "mrr@5": None,
        }

    recalls = {1: [], 3: [], 5: []}
    reciprocal_ranks = []

    for r in answerable:
        relevant_ids = set(r["passage_ids_pertinents"])
        retrieved_ids = r["retrieved_ids"]
        if not relevant_ids:
            continue

        for k in (1, 3, 5):
            recalls[k].append(len(relevant_ids & set(retrieved_ids[:k])) / len(relevant_ids))

        rr = 0.0
        for rank, pid in enumerate(retrieved_ids[:5], start=1):
            if pid in relevant_ids:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

    avg = lambda vals: round(statistics.mean(vals), 4) if vals else None
    return {
        "nombre_questions": len(answerable),
        "recall@1": avg(recalls[1]),
        "recall@3": avg(recalls[3]),
        "recall@5": avg(recalls[5]),
        "mrr@5": avg(reciprocal_ranks),
    }


def evaluate_retriever(name: str, retriever, questions: list[dict]) -> dict:
    """Évalue un moteur sur tout le benchmark, puis par split et catégorie."""
    detailed = []
    latencies = []

    first_q = next((q for q in questions if normalize_repondabilite(q.get("repondabilite")) == "repondable"), None)
    if first_q:
        retriever.search(first_q["question"], k=K)

    for q_data in questions:
        question = q_data["question"]
        relevant_ids = q_data.get("passage_ids_pertinents", [])
        status = normalize_repondabilite(q_data.get("repondabilite", "repondable"))

        current = []
        for _ in range(REPETITIONS):
            t0 = time.perf_counter()
            current = retriever.search(question, k=K)
            latencies.append((time.perf_counter() - t0) * 1000)

        retrieved_ids = [r["passage_id"] for r in current]
        top_score = round(float(current[0]["score"]), 4) if current else 0.0

        detailed.append({
            "question": question,
            "repondabilite": status,
            "category": q_data.get("category", "unknown"),
            "split": q_data.get("split", "test"),
            "passage_ids_pertinents": relevant_ids,
            "retrieved_ids": retrieved_ids,
            "top_score": top_score,
            "scores": [round(float(r["score"]), 4) for r in current],
        })

    overall_metrics = calculate_metrics(detailed)
    test_only = [d for d in detailed if d["split"] == "test"]
    paraphrases_test = [d for d in test_only if d["category"] == "paraphrase"]

    errors = []
    for d in detailed:
        if d["repondabilite"] != "repondable":
            continue
        rel = set(d["passage_ids_pertinents"])
        found = rel.intersection(d["retrieved_ids"][:K])
        if len(found) < len(rel):
            errors.append({
                "question": d["question"],
                "category": d["category"],
                "split": d["split"],
                "passages_attendus": sorted(rel),
                "passages_retrouves": d["retrieved_ids"],
                "passages_manquants": sorted(rel - found),
                "scores": d["scores"],
            })

    # Statistiques de séparation des scores (répondable vs non répondable) sur val et test
    val_ans_scores = [d["top_score"] for d in detailed if d["split"] == "val" and d["repondabilite"] == "repondable"]
    val_non_scores = [d["top_score"] for d in detailed if d["split"] == "val" and d["repondabilite"] != "repondable"]
    test_ans_scores = [d["top_score"] for d in detailed if d["split"] == "test" and d["repondabilite"] == "repondable"]
    test_non_scores = [d["top_score"] for d in detailed if d["split"] == "test" and d["repondabilite"] != "repondable"]

    return {
        "name": name,
        "metrics": overall_metrics,
        "metrics_test": calculate_metrics(test_only),
        "metrics_test_paraphrases": calculate_metrics(paraphrases_test),
        "latence_mediane_ms": round(statistics.median(latencies), 3) if latencies else 0.0,
        "nombre_questions_non_repondables": sum(1 for d in detailed if d["repondabilite"] != "repondable"),
        "score_separation": {
            "val_answerable_min": min(val_ans_scores) if val_ans_scores else None,
            "val_answerable_median": round(statistics.median(val_ans_scores), 4) if val_ans_scores else None,
            "val_non_answerable_max": max(val_non_scores) if val_non_scores else None,
            "test_answerable_min": min(test_ans_scores) if test_ans_scores else None,
            "test_non_answerable_max": max(test_non_scores) if test_non_scores else None,
        },
        "erreurs": errors,
        "details": detailed,
    }


def save_comparison_plot(results: dict) -> None:
    """Trace le comparatif Recall@1/5, MRR@5 (test global vs paraphrases) et latence."""
    OUTPUT_FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    names = list(results.keys())
    r1 = [results[n]["metrics_test"]["recall@1"] or 0 for n in names]
    r5 = [results[n]["metrics_test"]["recall@5"] or 0 for n in names]
    mrr = [results[n]["metrics_test"]["mrr@5"] or 0 for n in names]
    para_r5 = [results[n]["metrics_test_paraphrases"]["recall@5"] or 0 for n in names]
    lat = [results[n]["latence_mediane_ms"] for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = range(len(names))
    w = 0.2

    axes[0].bar([i - 1.5 * w for i in x], r1, width=w, label="Recall@1 (test)", color="#17324D")
    axes[0].bar([i - 0.5 * w for i in x], r5, width=w, label="Recall@5 (test)", color="#286FA8")
    axes[0].bar([i + 0.5 * w for i in x], mrr, width=w, label="MRR@5 (test)", color="#2A9D8F")
    axes[0].bar([i + 1.5 * w for i in x], para_r5, width=w, label="Recall@5 (paraphrases)", color="#E76F51")
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(names, rotation=15, ha="right")
    axes[0].set_ylim(0, 1.08)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Qualité de recherche sur le jeu de test gelé")
    axes[0].legend(fontsize=8)

    axes[1].bar(names, lat, color=["#6C757D", "#286FA8", "#2A9D8F", "#E76F51"][:len(names)])
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels(names, rotation=15, ha="right")
    axes[1].set_ylabel("Latence médiane (ms)")
    axes[1].set_title("Coût d'inférence par requête (CPU)")

    plt.tight_layout()
    plt.savefig(OUTPUT_FIG_PATH, dpi=150)
    plt.close(fig)


def main():
    print("===== PHASE 5 : COMPARAISON TF-IDF, EMBEDDINGS & HYBRIDE =====")
    passages = load_passages()
    questions = load_evaluation_questions()
    print(f"Passages : {len(passages)} | Questions benchmark : {len(questions)}")

    rss_start = get_process_rss_mb()

    # 1. TF-IDF Unigrammes
    tfidf_uni = TfidfRetriever(ngram_range=(1, 1), sublinear_tf=False)
    t0 = time.perf_counter()
    tfidf_uni.fit(passages)
    t_uni = (time.perf_counter() - t0) * 1000

    # 2. TF-IDF Bigrammes + sublinear_tf
    tfidf_bi = TfidfRetriever(ngram_range=(1, 2), sublinear_tf=True)
    t0 = time.perf_counter()
    tfidf_bi.fit(passages)
    t_bi = (time.perf_counter() - t0) * 1000
    rss_after_tfidf = get_process_rss_mb()

    # 3. Embeddings sémantiques
    semantic = SemanticRetriever(model_name=DEFAULT_SEMANTIC_MODEL)
    t0 = time.perf_counter()
    semantic.fit(passages, show_progress_bar=False)
    t_sem = (time.perf_counter() - t0) * 1000
    rss_after_sem = get_process_rss_mb()

    # 4. Hybride RRF (réutilise les index entraînés)
    hybrid = HybridRetriever(tfidf_retriever=tfidf_bi, semantic_retriever=semantic)
    t0 = time.perf_counter()
    hybrid.fit(passages)
    t_hyb = (time.perf_counter() - t0) * 1000

    models = {
        "TF-IDF (1,1)": (tfidf_uni, t_uni, 0.0),
        "TF-IDF (1,2) sublinear": (tfidf_bi, t_bi, 0.0),
        "SemanticRetriever": (semantic, t_sem, semantic.index_memory_mb()),
        "Hybrid RRF": (hybrid, t_hyb, semantic.index_memory_mb()),
    }

    results = {}
    for label, (engine, idx_ms, emb_mb) in models.items():
        res = evaluate_retriever(label, engine, questions)
        res["temps_indexation_ms"] = round(idx_ms, 2)
        res["index_embeddings_mb"] = emb_mb
        results[label] = res

    print("\n--- TABLEAU COMPARATIF (JEU DE TEST GELÉ & PARAPHRASES H2) ---")
    header = f"{'Moteur':<24} {'R@1(test)':<10} {'R@5(test)':<10} {'MRR@5':<9} {'R@5(para)':<10} {'Lat(ms)':<9} {'Idx(ms)':<9}"
    print(header)
    print("-" * len(header))
    for label, res in results.items():
        mt = res["metrics_test"]
        mp = res["metrics_test_paraphrases"]
        print(
            f"{label:<24} {mt['recall@1']:<10.4f} {mt['recall@5']:<10.4f} "
            f"{mt['mrr@5']:<9.4f} {mp['recall@5']:<10.4f} "
            f"{res['latence_mediane_ms']:<9.2f} {res['temps_indexation_ms']:<9.2f}"
        )

    print("\n--- SÉPARATION DES SCORES (VAL -> CALIBRAGE ABSTENTION) ---")
    for label, res in results.items():
        print(f"{label:<24} : {res['score_separation']}")

    save_comparison_plot(results)

    # Sauvegarde rétrocompatible + rapport complet avec métadonnées
    compat_payload = {
        "TF-IDF": results["TF-IDF (1,2) sublinear"],
        "SemanticRetriever": results["SemanticRetriever"],
        "HybridRRF": results["Hybrid RRF"],
    }
    OUTPUT_COMPAT_PATH.write_text(
        json.dumps(compat_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    full_report = {
        "metadata": {
            **get_runtime_metadata(),
            "semantic_model": DEFAULT_SEMANTIC_MODEL,
            "semantic_model_license": "Apache-2.0",
            "rss_start_mb": rss_start,
            "rss_after_tfidf_mb": rss_after_tfidf,
            "rss_after_semantic_mb": rss_after_sem,
        },
        "results": results,
    }
    OUTPUT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_REPORT_PATH.write_text(
        json.dumps(full_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nSauvegardé : {OUTPUT_COMPAT_PATH}, {OUTPUT_REPORT_PATH}, {OUTPUT_FIG_PATH}")


if __name__ == "__main__":
    main()
