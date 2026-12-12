"""Tests unitaires et de robustesse des modules NLP (Sections 14.1 et 14.2)."""

from __future__ import annotations

import pytest

from nlp.evaluate_retrieval import evaluate, recall_at_k, reciprocal_rank
from nlp.preprocess import normalize, preprocess_variant, tokenize
from nlp.qa_pipeline import GroundedAnswerEngine
from nlp.retrieval_tfidf import TfidfRetriever


def test_normalize():
    assert normalize("  RÉSEAU   Lent  ") == "réseau lent"


def test_tokenize():
    assert "tokenisation" in tokenize("La tokenisation est utile.")


def test_recall():
    assert recall_at_k(["P2", "P1"], "P1", 2) == 1
    assert recall_at_k(["P2", "P1"], "P1", 1) == 0


def test_rr():
    assert reciprocal_rank(["P2", "P1"], "P1") == 0.5


def test_preprocess_preserves_negation_in_safe_mode():
    phrase = "Le réseau n'est pas lent mais reste impossible."
    safe_tokens = preprocess_variant(phrase, "no_stopwords_safe")
    std_tokens = preprocess_variant(phrase, "no_stopwords_standard")
    assert "pas" in safe_tokens
    assert "impossible" in safe_tokens
    assert "pas" not in std_tokens


def test_tfidf_empty_corpus_raises():
    with pytest.raises(ValueError):
        TfidfRetriever().fit([])


def test_tfidf_empty_and_long_question():
    passages = [
        {
            "passage_id": "P1",
            "chapitre": "1",
            "section": "1.1",
            "page_pdf": "5",
            "texte_extrait": "La tokenisation découpe un texte en unités appelées tokens.",
        },
        {
            "passage_id": "P2",
            "chapitre": "1",
            "section": "1.2",
            "page_pdf": "6",
            "texte_extrait": "TF-IDF pondère les termes selon leur fréquence et leur rareté.",
        },
    ]
    retriever = TfidfRetriever().fit(passages)
    assert retriever.search("") == []
    assert retriever.search("   ") == []

    # Accents, apostrophes et question très longue
    hits = retriever.search("Qu'est-ce que l'opération de tokenisation " + "en TALN " * 40, k=2)
    assert len(hits) >= 1
    assert hits[0]["passage_id"] == "P1"


def test_evaluate_handles_accented_repondabilite():
    passages = [
        {"passage_id": "P1", "texte_extrait": "Le langage naturel est utilisé par les humains."},
        {"passage_id": "P2", "texte_extrait": "TF-IDF mesure l'importance des mots."},
    ]
    retriever = TfidfRetriever().fit(passages)
    examples = [
        {"question": "Qu'est-ce que le langage naturel ?", "passage_id": "P1", "repondabilite": "Répondable"},
        {"question": "Recette de crêpes ?", "passage_id": "P1", "repondabilite": "Non répondable"},
    ]
    res = evaluate(retriever, examples, k=2)
    assert res["metrics"]["nombre_questions_repondables"] == 1
    assert res["metrics"]["nombre_questions_non_repondables"] == 1
    assert res["metrics"]["Recall@1"] == 1.0


def test_evaluate_empty_examples_raises():
    passages = [{"passage_id": "P1", "texte_extrait": "Texte exemple."}]
    retriever = TfidfRetriever().fit(passages)
    with pytest.raises(ValueError):
        evaluate(retriever, [])


def test_grounded_answer_abstention_and_grounding():
    passages = [
        {
            "passage_id": "CH1-P001",
            "chapitre": "1",
            "section": "1.1.1",
            "page_pdf": "5",
            "texte_extrait": "Le langage naturel désigne l'ensemble des langues humaines.",
        }
    ]
    engine = GroundedAnswerEngine(passages, enable_semantic=False)

    ok = engine.answer("Qu'est-ce que le langage naturel ?", method="tfidf", threshold=0.10)
    assert ok["status"] == "passage_retrouve"
    assert ok["sources"][0]["passage_id"] == "CH1-P001"
    assert "reponse_reference" not in ok["sources"][0]

    abst = engine.answer("Comment réparer un moteur diesel ?", method="tfidf", threshold=0.15)
    assert abst["status"] == "abstention"
    assert abst["sources"] == []
