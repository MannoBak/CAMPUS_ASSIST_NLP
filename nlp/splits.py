"""Préparation des cibles et séparations gelées sans fuite (Phases 4 et 6)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

from nlp.utils import DEFAULT_CSV_PATH, ROOT_DIR, strip_accents

SPLITS_PATH = ROOT_DIR / "data" / "classification_splits.json"

# Table de regroupement sémantique documentée (évite les classes singletons à 1 exemple)
TYPE_GROUP_MAPPING = {
    "definition": "definition",
    "explication": "explication",
    "cause et solution": "explication",
    "factuelle": "factuelle",
    "fait": "factuelle",
    "enumeration": "factuelle",
    "calcul": "calcul",
    "comparaison": "comparaison",
    "exemple": "exemple_application",
    "application": "exemple_application",
    "procedure": "exemple_application",
}

DIFFICULTE_MAPPING = {
    "facile": "facile",
    "moyen": "moyen",
    "moyenne": "moyen",
    "difficile": "difficile",
}


def normalize_key(value: str | None) -> str:
    return strip_accents(str(value or "").strip().lower())


def load_classification_dataframe(csv_path: Path = DEFAULT_CSV_PATH) -> pd.DataFrame:
    """Charge le CSV officiel et normalise les cibles sans modifier le fichier source."""
    df = pd.read_csv(csv_path, encoding="utf-8-sig", sep=";", dtype=str).fillna("")
    df = df[df["question"].str.strip().ne("")].copy()

    df["type_norm"] = df["type"].map(normalize_key)
    df["type_grouped"] = df["type_norm"].map(TYPE_GROUP_MAPPING)
    if df["type_grouped"].isna().any():
        unknown = df.loc[df["type_grouped"].isna(), "type"].unique().tolist()
        raise ValueError(f"Libellés de type non mappés : {unknown}")

    df["difficulte_norm"] = df["difficulte"].map(normalize_key).map(DIFFICULTE_MAPPING)
    if df["difficulte_norm"].isna().any():
        unknown = df.loc[df["difficulte_norm"].isna(), "difficulte"].unique().tolist()
        raise ValueError(f"Libellés de difficulte non mappés : {unknown}")

    return df.reset_index(drop=True)


def create_frozen_splits(
    df: pd.DataFrame,
    target_col: str = "type_grouped",
    seed: int = 42,
    save: bool = True,
) -> dict:
    """Construit deux séparations reproductibles : groupée par passage_id et stratifiée."""
    y = df[target_col].values
    groups = df["passage_id"].values
    n = len(df)

    # 1. Séparation groupée par passage_id (5 folds -> 1 test, 1 val, 3 train)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(sgkf.split(df["question"], y, groups))
    test_idx_grp = set(folds[0][1].tolist())
    val_idx_grp = set(folds[1][1].tolist())
    train_idx_grp = [i for i in range(n) if i not in test_idx_grp and i not in val_idx_grp]

    # Vérification absence de fuite de passage_id
    p_train = set(df.iloc[train_idx_grp]["passage_id"])
    p_val = set(df.iloc[sorted(val_idx_grp)]["passage_id"])
    p_test = set(df.iloc[sorted(test_idx_grp)]["passage_id"])
    assert p_train.isdisjoint(p_test), "Fuite passage_id entre train et test groupés"
    assert p_val.isdisjoint(p_test), "Fuite passage_id entre val et test groupés"

    # 2. Séparation stratifiée classique (64% train / 16% val / 20% test)
    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    trainval_idx, test_idx_strat = next(sss_test.split(df["question"], y))

    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    sub_tr, sub_va = next(sss_val.split(df.iloc[trainval_idx]["question"], y[trainval_idx]))
    train_idx_strat = trainval_idx[sub_tr].tolist()
    val_idx_strat = trainval_idx[sub_va].tolist()
    test_idx_strat_list = test_idx_strat.tolist()

    payload = {
        "target_col": target_col,
        "seed": seed,
        "total_rows": n,
        "type_mapping": TYPE_GROUP_MAPPING,
        "class_distribution": df[target_col].value_counts().to_dict(),
        "grouped_by_passage_id": {
            "train_qids": df.iloc[train_idx_grp]["question_id"].tolist(),
            "val_qids": df.iloc[sorted(val_idx_grp)]["question_id"].tolist(),
            "test_qids": df.iloc[sorted(test_idx_grp)]["question_id"].tolist(),
            "passage_overlap_train_test": len(p_train & p_test),
        },
        "stratified": {
            "train_qids": df.iloc[train_idx_strat]["question_id"].tolist(),
            "val_qids": df.iloc[val_idx_strat]["question_id"].tolist(),
            "test_qids": df.iloc[test_idx_strat_list]["question_id"].tolist(),
            "passage_overlap_train_test": len(
                set(df.iloc[train_idx_strat]["passage_id"])
                & set(df.iloc[test_idx_strat_list]["passage_id"])
            ),
        },
    }

    if save:
        SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)
        SPLITS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return payload


if __name__ == "__main__":
    dataframe = load_classification_dataframe()
    splits = create_frozen_splits(dataframe)
    print("Classes:", splits["class_distribution"])
    print(
        "Grouped sizes (train/val/test):",
        len(splits["grouped_by_passage_id"]["train_qids"]),
        len(splits["grouped_by_passage_id"]["val_qids"]),
        len(splits["grouped_by_passage_id"]["test_qids"]),
        "| passage overlap:",
        splits["grouped_by_passage_id"]["passage_overlap_train_test"],
    )
    print(
        "Stratified sizes (train/val/test):",
        len(splits["stratified"]["train_qids"]),
        len(splits["stratified"]["val_qids"]),
        len(splits["stratified"]["test_qids"]),
        "| passage overlap:",
        splits["stratified"]["passage_overlap_train_test"],
    )
