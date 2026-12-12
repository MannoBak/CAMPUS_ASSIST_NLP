"""Expériences de prétraitement NLP (Section 7.3 du cahier des charges)."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from nlp.preprocess import preprocess_variant, tokenize
from nlp.utils import DEFAULT_CSV_PATH, ROOT_DIR, get_runtime_metadata

OUTPUT_JSON = ROOT_DIR / "reports" / "phase2_preprocessing.json"
OUTPUT_FIG = ROOT_DIR / "reports" / "figures" / "phase2_lengths_vocab.png"


def load_corpus_texts() -> tuple[list[str], list[str]]:
    """Charge les questions et passages uniques depuis le CSV officiel."""
    df = pd.read_csv(DEFAULT_CSV_PATH, encoding="utf-8-sig", sep=";", dtype=str).fillna("")
    questions = df["question"].tolist()
    passages = df.drop_duplicates("passage_id")["texte_extrait"].tolist()
    return questions, passages


def analyze_variant(texts: list[str], variant: str) -> dict:
    """Calcule la taille du vocabulaire, le nombre de tokens et les hapax."""
    all_tokens: list[str] = []
    lengths: list[int] = []
    for txt in texts:
        toks = preprocess_variant(txt, variant=variant)
        all_tokens.extend(toks)
        lengths.append(len(toks))

    counts = Counter(all_tokens)
    hapax = sum(1 for freq in counts.values() if freq == 1)
    return {
        "variant": variant,
        "total_tokens": len(all_tokens),
        "vocab_size": len(counts),
        "hapax_count": hapax,
        "hapax_ratio": round(hapax / max(len(counts), 1), 4),
        "mean_tokens_per_doc": round(statistics.mean(lengths), 2),
        "median_tokens_per_doc": statistics.median(lengths),
        "min_tokens_per_doc": min(lengths),
        "max_tokens_per_doc": max(lengths),
        "top_15_terms": counts.most_common(15),
    }


def run_experiments() -> dict:
    """Exécute les analyses de Phase 2 et génère JSON + figure."""
    questions, passages = load_corpus_texts()
    combined = passages + questions

    variants = ["raw", "normalized", "no_stopwords_safe", "no_stopwords_standard"]
    corpus_stats = {v: analyze_variant(combined, v) for v in variants}
    question_stats = {v: analyze_variant(questions, v) for v in variants}
    passage_stats = {v: analyze_variant(passages, v) for v in variants}

    # Cas linguistiques et négations demandés en sections 7.2 et 7.3
    probe_phrases = [
        "l'attention",
        "n'est",
        "TF-IDF",
        "BERT",
        "3,14",
        "le mooré, le dioula et le fulfuldé",
        "possible ou impossible",
        "le réseau est lent",
        "le réseau n'est pas lent",
    ]
    probe_results = {
        phrase: {v: preprocess_variant(phrase, v) for v in variants}
        for phrase in probe_phrases
    }

    # Visualisation : longueurs & taille de vocabulaire
    OUTPUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    q_lens = [len(tokenize(q)) for q in questions]
    p_lens = [len(tokenize(p)) for p in passages]

    axes[0].hist(q_lens, bins=12, color="#286FA8", edgecolor="white")
    axes[0].set_title("Longueur des questions (tokens)")
    axes[0].set_xlabel("Nombre de tokens")
    axes[0].set_ylabel("Fréquence")

    axes[1].hist(p_lens, bins=12, color="#1F7A8C", edgecolor="white")
    axes[1].set_title("Longueur des passages (tokens)")
    axes[1].set_xlabel("Nombre de tokens")

    vocab_sizes = [corpus_stats[v]["vocab_size"] for v in variants]
    labels = ["Brut", "Normalisé", "Stopwords\nsûrs", "Stopwords\nstandard"]
    axes[2].bar(labels, vocab_sizes, color=["#6C757D", "#286FA8", "#2A9D8F", "#E76F51"])
    axes[2].set_title("Taille du vocabulaire |V|")
    axes[2].set_ylabel("Types distincts")

    plt.tight_layout()
    plt.savefig(OUTPUT_FIG, dpi=150)
    plt.close(fig)

    report = {
        "metadata": get_runtime_metadata(),
        "counts": {"questions": len(questions), "passages_uniques": len(passages)},
        "corpus_variants": corpus_stats,
        "questions_variants": question_stats,
        "passages_variants": passage_stats,
        "linguistic_probes": probe_results,
        "strategy_justification": (
            "Conservation de la variante 'normalized' (NFKC + minuscules + espaces) pour les modèles "
            "TF-IDF et la recherche lexicale, complétée par des bigrammes (1,2) afin de préserver les "
            "négations ('n est pas'), les expressions composées ('auto attention', 'tf idf') et les "
            "mots interrogatifs ('qu est ce', 'pourquoi'). Les stopwords standard suppriment 'ne', 'pas' "
            "et 'qui/que', inversant le sens des phrases négatives. Les Transformers reçoivent le texte "
            "brut normalisé en Unicode uniquement (sans suppression de casse ni stopwords)."
        ),
        "figure_path": str(OUTPUT_FIG),
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== PHASE 2 : ANALYSE DE PRÉTRAITEMENT ===")
    for v, st in corpus_stats.items():
        print(f"{v:<22} | tokens={st['total_tokens']:<5} | |V|={st['vocab_size']:<5} | hapax={st['hapax_count']}")
    print(f"Questions (tokens) : min={question_stats['normalized']['min_tokens_per_doc']}, "
          f"médiane={question_stats['normalized']['median_tokens_per_doc']}, "
          f"max={question_stats['normalized']['max_tokens_per_doc']}")
    print(f"Passages  (tokens) : min={passage_stats['normalized']['min_tokens_per_doc']}, "
          f"médiane={passage_stats['normalized']['median_tokens_per_doc']}, "
          f"max={passage_stats['normalized']['max_tokens_per_doc']}")
    print(f"Sauvegardé : {OUTPUT_JSON} et {OUTPUT_FIG}")
    return report


if __name__ == "__main__":
    run_experiments()
