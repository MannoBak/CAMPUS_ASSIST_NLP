"""Évaluation TF-IDF et vérification de l'hypothèse H1 (unigrammes vs bigrammes)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from nlp.evaluate_retrieval import evaluate
from nlp.retrieval_tfidf import TfidfRetriever
from nlp.utils import DEFAULT_DB_PATH, ROOT_DIR, get_runtime_metadata

OUTPUT_REPORT = ROOT_DIR / "reports" / "phase3_tfidf_evaluation.json"


def charger_donnees(db_path: Path = DEFAULT_DB_PATH):
    """Charge les passages et questions depuis SQLite."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        passages = [
            dict(row)
            for row in conn.execute(
                "SELECT passage_id, texte_extrait, chapitre, page_pdf, section FROM passages"
            ).fetchall()
        ]
        questions = [
            dict(row)
            for row in conn.execute(
                "SELECT question_id, question, passage_id, repondabilite "
                "FROM questions WHERE question IS NOT NULL"
            ).fetchall()
        ]
    finally:
        conn.close()
    return passages, questions


def main():
    print("\n===== PHASE 3 : ÉVALUATION TF-IDF & ABLATION H1 =====")
    passages, questions = charger_donnees()
    print(f"Passages chargés : {len(passages)} | Questions chargées : {len(questions)}")

    configs = {
        "tfidf_unigram": {"ngram_range": (1, 1), "sublinear_tf": False},
        "tfidf_bigram": {"ngram_range": (1, 2), "sublinear_tf": False},
        "tfidf_bigram_sublinear": {"ngram_range": (1, 2), "sublinear_tf": True},
    }

    all_results = {}
    for label, params in configs.items():
        retriever = TfidfRetriever(**params).fit(passages)
        res = evaluate(retriever, questions, k=5)
        all_results[label] = res
        m = res["metrics"]
        print(
            f"\n[{label}] R@1={m['Recall@1']:.4f} | R@3={m['Recall@3']:.4f} | "
            f"R@5={m['Recall@5']:.4f} | MRR@5={m['MRR@5']:.4f} | "
            f"Latence={m['latence_mediane_ms']:.3f} ms | Erreurs@5={res['all_errors_count']}"
        )

    print("\n===== DIX PREMIÈRES ERREURS (tfidf_bigram) =====")
    for i, err in enumerate(all_results["tfidf_bigram"]["errors"], start=1):
        print(f"Erreur {i}: [{err.get('question_id')}] {err['question']}")
        print(f"  Attendu   : {err['passages_attendus']}")
        print(f"  Retrouvés : {err['passages_retrouves']} (scores={err['scores']})")

    print("\n===== QUESTIONS NON RÉPONDABLES (scores TF-IDF) =====")
    for item in all_results["tfidf_bigram"]["non_answerable"]:
        print(f"  [{item.get('question_id')}] max_score={item['meilleur_score']} | {item['question']}")

    payload = {"metadata": get_runtime_metadata(), "configs": all_results}
    OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_REPORT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRapport sauvegardé : {OUTPUT_REPORT}")


if __name__ == "__main__":
    main()
