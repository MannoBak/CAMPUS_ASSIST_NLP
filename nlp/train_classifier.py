"""Classification supervisée Phase 4 : comparaison multi-modèles et splits sans fuite."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from nlp.preprocess import normalize
from nlp.splits import create_frozen_splits, load_classification_dataframe
from nlp.utils import ROOT_DIR, get_runtime_metadata, set_global_seed

SEED = 42
ARTIFACT_PATH = ROOT_DIR / "artifacts" / "classifier.joblib"
REPORT_PATH = ROOT_DIR / "reports" / "phase4_classification.json"
FIG_PATH = ROOT_DIR / "reports" / "figures" / "phase4_confusion_matrices.png"


def make_candidate_pipelines(seed: int = SEED) -> dict[str, list[tuple[dict, Pipeline]]]:
    """Construit les grilles d'hyperparamètres légères (sélection sur validation uniquement)."""
    vec_kwargs = {"preprocessor": normalize, "ngram_range": (1, 2), "min_df": 1}

    return {
        "MultinomialNB": [
            (
                {"alpha": alpha},
                Pipeline([
                    ("tfidf", TfidfVectorizer(**vec_kwargs)),
                    ("clf", MultinomialNB(alpha=alpha)),
                ]),
            )
            for alpha in (0.1, 0.5, 1.0)
        ],
        "LogisticRegression": [
            (
                {"C": c},
                Pipeline([
                    ("tfidf", TfidfVectorizer(**vec_kwargs, sublinear_tf=True)),
                    ("clf", LogisticRegression(C=c, max_iter=1500, class_weight="balanced", random_state=seed)),
                ]),
            )
            for c in (0.5, 1.0, 2.0, 5.0)
        ],
        "LinearSVC": [
            (
                {"C": c},
                Pipeline([
                    ("tfidf", TfidfVectorizer(**vec_kwargs, sublinear_tf=True)),
                    ("clf", LinearSVC(C=c, class_weight="balanced", random_state=seed, max_iter=3000)),
                ]),
            )
            for c in (0.25, 0.5, 1.0, 2.0)
        ],
        "MLPClassifier": [
            (
                {"hidden_layer_sizes": hidden, "alpha": alpha},
                Pipeline([
                    ("tfidf", TfidfVectorizer(**vec_kwargs, sublinear_tf=True)),
                    (
                        "clf",
                        MLPClassifier(
                            hidden_layer_sizes=hidden,
                            alpha=alpha,
                            max_iter=600,
                            early_stopping=False,
                            random_state=seed,
                        ),
                    ),
                ]),
            )
            for hidden in ((32,), (64,))
            for alpha in (1e-3, 1e-2)
        ],
    }


def compute_metrics(y_true, y_pred, labels: list[str]) -> dict:
    """Calcule accuracy, précision/rappel/F1 macro, F1 pondéré et matrice de confusion."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "report_per_class": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
    }


def evaluate_on_split(df, split_dict: dict, target_col: str, labels: list[str]) -> dict:
    """Sélectionne les hyperparamètres sur validation uniquement puis évalue une fois sur test."""
    q_to_row = df.set_index("question_id")
    train_df = q_to_row.loc[split_dict["train_qids"]]
    val_df = q_to_row.loc[split_dict["val_qids"]]
    test_df = q_to_row.loc[split_dict["test_qids"]]

    candidates = make_candidate_pipelines(SEED)
    results = {}

    for model_name, configs in candidates.items():
        best_val_f1 = -1.0
        best_params = None
        best_val_metrics = None

        for params, pipe in configs:
            pipe.fit(train_df["question"], train_df[target_col])
            val_pred = pipe.predict(val_df["question"])
            val_f1 = float(f1_score(val_df[target_col], val_pred, average="macro", zero_division=0))
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_params = params
                best_val_metrics = compute_metrics(val_df[target_col], val_pred, labels)

        # Réentraînement sur train+val avec l'hyperparamètre choisi sur validation
        trainval_q = list(train_df["question"]) + list(val_df["question"])
        trainval_y = list(train_df[target_col]) + list(val_df[target_col])
        final_pipe = next(p for cfg, p in make_candidate_pipelines(SEED)[model_name] if cfg == best_params)
        final_pipe.fit(trainval_q, trainval_y)

        test_pred = final_pipe.predict(test_df["question"])
        test_metrics = compute_metrics(test_df[target_col], test_pred, labels)

        errors = [
            {
                "question_id": qid,
                "question": q,
                "true_label": yt,
                "pred_label": yp,
            }
            for qid, q, yt, yp in zip(test_df.index, test_df["question"], test_df[target_col], test_pred)
            if yt != yp
        ]

        results[model_name] = {
            "best_params_from_val": best_params,
            "val_metrics": best_val_metrics,
            "test_metrics": test_metrics,
            "test_errors": errors,
        }

    return results


def cross_validate_grouped(df, target_col: str, labels: list[str]) -> dict:
    """Validation croisée 5-folds groupée par passage_id (estimation moyenne ± écart-type)."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    X = df["question"].values
    y = df[target_col].values
    groups = df["passage_id"].values

    cv_scores: dict[str, list[float]] = {name: [] for name in make_candidate_pipelines(SEED)}
    cv_accs: dict[str, list[float]] = {name: [] for name in make_candidate_pipelines(SEED)}

    for tr_idx, te_idx in sgkf.split(X, y, groups):
        for model_name, configs in make_candidate_pipelines(SEED).items():
            # Configuration par défaut représentative (index 1 ou 0)
            _, pipe = configs[min(1, len(configs) - 1)]
            pipe.fit(X[tr_idx], y[tr_idx])
            preds = pipe.predict(X[te_idx])
            cv_scores[model_name].append(float(f1_score(y[te_idx], preds, average="macro", zero_division=0)))
            cv_accs[model_name].append(float(accuracy_score(y[te_idx], preds)))

    summary = {}
    for name in cv_scores:
        f1s = cv_scores[name]
        accs = cv_accs[name]
        summary[name] = {
            "cv_f1_macro_mean": round(statistics.mean(f1s), 4),
            "cv_f1_macro_std": round(statistics.stdev(f1s), 4),
            "cv_accuracy_mean": round(statistics.mean(accs), 4),
            "fold_f1_macros": [round(v, 4) for v in f1s],
        }
    return summary


def save_confusion_plots(grouped_results: dict, labels: list[str]) -> None:
    """Sauvegarde les matrices de confusion des 4 modèles sur le split groupé."""
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes_flat = axes.ravel()

    for ax, (name, res) in zip(axes_flat, grouped_results.items()):
        cm = np.array(res["test_metrics"]["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{name}\n(Macro-F1={res['test_metrics']['f1_macro']:.3f})")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Prédit")
        ax.set_ylabel("Réel")

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(FIG_PATH, dpi=150)
    plt.close(fig)


def main():
    set_global_seed(SEED)
    print("===== PHASE 4 : CLASSIFICATION SUPERVISÉE =====")

    df = load_classification_dataframe()
    splits = create_frozen_splits(df, target_col="type_grouped", seed=SEED, save=True)
    labels = sorted(df["type_grouped"].unique().tolist())
    print(f"Cible : type_grouped ({len(labels)} classes) | Classes : {splits['class_distribution']}")

    grouped_res = evaluate_on_split(df, splits["grouped_by_passage_id"], "type_grouped", labels)
    strat_res = evaluate_on_split(df, splits["stratified"], "type_grouped", labels)
    cv_res = cross_validate_grouped(df, "type_grouped", labels)

    # Analyse complémentaire sur difficulte (3 classes) en CV groupée
    diff_labels = sorted(df["difficulte_norm"].unique().tolist())
    diff_cv = cross_validate_grouped(df, "difficulte_norm", diff_labels)

    print("\n--- RÉSULTATS SUR SPLIT GROUPÉ PAR passage_id (SANS FUITE) ---")
    for name, res in grouped_res.items():
        tm = res["test_metrics"]
        vm = res["val_metrics"]
        cv = cv_res[name]
        print(
            f"{name:<20} | Val F1={vm['f1_macro']:.4f} | Test Acc={tm['accuracy']:.4f} | "
            f"Test Macro-F1={tm['f1_macro']:.4f} | 5-Fold GroupCV={cv['cv_f1_macro_mean']:.4f}±{cv['cv_f1_macro_std']:.4f}"
        )

    print("\n--- COMPARAISON AVEC SPLIT STRATIFIÉ ---")
    for name, res in strat_res.items():
        tm = res["test_metrics"]
        print(f"{name:<20} | Test Acc={tm['accuracy']:.4f} | Test Macro-F1={tm['f1_macro']:.4f}")

    # Sélection du meilleur modèle classique selon la CV groupée (et validation, jamais sur le test !)
    best_model_name = max(cv_res, key=lambda n: cv_res[n]["cv_f1_macro_mean"])
    best_params = grouped_res[best_model_name]["best_params_from_val"]
    best_pipe = next(
        p for cfg, p in make_candidate_pipelines(SEED)[best_model_name] if cfg == best_params
    )

    # Entraînement final sur train+val du split groupé (pour artefact déployable propre)
    q_to_row = df.set_index("question_id")
    tr_val_qids = splits["grouped_by_passage_id"]["train_qids"] + splits["grouped_by_passage_id"]["val_qids"]
    best_pipe.fit(q_to_row.loc[tr_val_qids]["question"], q_to_row.loc[tr_val_qids]["type_grouped"])

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dump(best_pipe, ARTIFACT_PATH)
    save_confusion_plots(grouped_res, labels)

    report = {
        "metadata": get_runtime_metadata(seed=SEED),
        "target_col": "type_grouped",
        "labels": labels,
        "type_mapping": splits["type_mapping"],
        "grouped_by_passage_id": grouped_res,
        "stratified": strat_res,
        "grouped_5fold_cv": cv_res,
        "secondary_target_difficulte_5fold_cv": diff_cv,
        "selected_best_model": {
            "model_name": best_model_name,
            "selection_criterion": "grouped_5fold_cv_f1_macro_then_val",
            "params": best_params,
            "artifact_path": str(ARTIFACT_PATH),
        },
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nModèle sauvegardé : {ARTIFACT_PATH}")
    print(f"Rapport sauvegardé : {REPORT_PATH} et {FIG_PATH}")


if __name__ == "__main__":
    main()
