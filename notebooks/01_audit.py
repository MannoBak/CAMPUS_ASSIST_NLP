"""Audit méthodique du corpus CAMPUS-ASSIST NLP et génération du rapport."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from nlp.utils import (
    DEFAULT_CSV_PATH,
    ROOT_DIR,
    get_file_sha256,
    normalize_repondabilite,
    strip_accents,
)

REPORT_PATH = ROOT_DIR / "reports" / "audit_corpus.md"
REQUIRED = {"question_id", "question", "passage_id", "texte_extrait"}


def load_raw_csv(path: Path = DEFAULT_CSV_PATH) -> tuple[pd.DataFrame, str, str]:
    """Lit le CSV sans présupposer son encodage ni son séparateur."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        for sep in (",", ";", "\t"):
            try:
                candidate = pd.read_csv(path, encoding=encoding, sep=sep, dtype=str)
                if REQUIRED.issubset(candidate.columns):
                    return candidate, encoding, sep
            except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError):
                continue
    raise ValueError("Format CSV non reconnu : vérifier le fichier")


def normalize_label(value: str | None) -> str:
    """Normalise une étiquette textuelle (casse, espaces, diacritiques)."""
    return strip_accents(str(value or "").strip().lower())


def canonical_difficulte(value: str | None) -> str:
    """Normalise les variantes de genre grammatical pour difficulte."""
    norm = normalize_label(value)
    return "moyen" if norm == "moyenne" else norm


def run_audit() -> dict:
    """Exécute l'audit complet et génère reports/audit_corpus.md."""
    df, encoding, sep = load_raw_csv()
    status_col = "statut" if "statut" in df.columns else "status"

    # Vérification des incohérences sur texte_extrait et métadonnées par passage_id
    text_incoherences = df.groupby("passage_id")["texte_extrait"].nunique(dropna=False)
    meta_cols = [c for c in ("chapitre", "page_pdf", "section") if c in df.columns]
    meta_incoherences = {
        col: int((df.groupby("passage_id")[col].nunique(dropna=False) > 1).sum())
        for col in meta_cols
    }

    missing_pid = int(df["passage_id"].isna().sum() + (df["passage_id"].str.strip() == "").sum())
    dup_qid = int(df["question_id"].duplicated().sum())
    non_rep_rows = df[df["repondabilite"].map(normalize_repondabilite) == "non_repondable"]

    norm_repondabilite = df["repondabilite"].map(normalize_repondabilite).value_counts().to_dict()
    norm_type = df["type"].map(normalize_label).value_counts().to_dict()
    norm_diff = df["difficulte"].map(canonical_difficulte).value_counts().to_dict()

    q_char_len = df["question"].fillna("").str.len()
    p_char_len = df.drop_duplicates("passage_id")["texte_extrait"].fillna("").str.len()

    rejects_path = ROOT_DIR / "reports" / "lignes_rejetees.csv"
    n_rejects = 0
    if rejects_path.exists():
        n_rejects = len(pd.read_csv(rejects_path))

    lines = [
        "# Rapport d'Audit du Corpus — CAMPUS-ASSIST NLP",
        "",
        "## 1. Identification et intégrité du fichier source",
        f"- **Fichier** : `data/Dataset_CAMPUS_ASSIST.csv`",
        f"- **SHA-256** : `{get_file_sha256()}`",
        f"- **Encodage / Séparateur détectés** : `{encoding}` / `{repr(sep)}`",
        f"- **Nombre total de lignes** : **{len(df)}**",
        f"- **Colonnes ({len(df.columns)})** : {', '.join(f'`{c}`' for c in df.columns)}",
        "",
        "## 2. Contrôles de qualité et cohérence",
        f"- **Valeurs manquantes (NaN)** : {int(df.isna().sum().sum())} au total sur l'ensemble du CSV",
        f"- **Questions dupliquées (`question_id`)** : {dup_qid}",
        f"- **Questions sans `passage_id`** : {missing_pid}",
        f"- **Passages distincts (`passage_id`)** : **{df['passage_id'].nunique()}**",
        f"- **Incohérences `passage_id -> texte_extrait`** : {int((text_incoherences > 1).sum())}",
        f"- **Incohérences métadonnées par `passage_id`** : {meta_incoherences}",
        f"- **Lignes rejetées à l'import SQLite (`reports/lignes_rejetees.csv`)** : {n_rejects}",
        "",
        "## 3. Distributions brutes vs normalisées",
        "### Chapitres",
        *[f"- Chapitre `{k}` : {v}" for k, v in df["chapitre"].value_counts().items()],
        "",
        "### Répondabilité (brute → normalisée)",
        f"- **Brute** : `{df['repondabilite'].value_counts(dropna=False).to_dict()}`",
        f"- **Normalisée** : `{norm_repondabilite}`",
        f"- **Exemples non répondables identifiés** : {', '.join(non_rep_rows['question_id'].tolist())}",
        "",
        "### Type de question (brut → normalisé en minuscules/sans accents)",
        f"- **Brute ({df['type'].nunique()} libellés)** : `{df['type'].value_counts(dropna=False).to_dict()}`",
        f"- **Normalisée ({len(norm_type)} classes)** : `{norm_type}`",
        "",
        "### Difficulté (brute → normalisée)",
        f"- **Brute** : `{df['difficulte'].value_counts(dropna=False).to_dict()}`",
        f"- **Normalisée** : `{norm_diff}`",
        "",
        f"### Statut de validation (`{status_col}`)",
        f"- `{df[status_col].value_counts(dropna=False).to_dict()}`",
        "",
        "## 4. Statistiques de longueur (caractères)",
        f"- **Questions** : min={int(q_char_len.min())}, médiane={int(q_char_len.median())}, max={int(q_char_len.max())}",
        f"- **Passages uniques** : min={int(p_char_len.min())}, médiane={int(p_char_len.median())}, max={int(p_char_len.max())}",
        "",
        "## 5. Règles de nettoyage retenues (CSV original préservé)",
        "1. **Conservation intacte du CSV source** : aucune écriture sur `data/Dataset_CAMPUS_ASSIST.csv`.",
        "2. **Mapping de colonne** : la colonne source `status` est importée dans `questions.statut` lors de l'ETL SQLite (`backend/import_data.py`).",
        "3. **Normalisation des cibles en mémoire** : fusion des variantes de casse et d'accents (`Définition`/`définition`, `répondable`/`Répondable`/`repondable`, `Moyen`/`moyenne`).",
        "4. **Conservation des exemples négatifs** : les 2 questions `Non répondable` (`CH1-Q018`, `CH1-Q024`) sont conservées comme cas de test d'abstention (elles pointent vers un passage existant du cours dont l'information demandée est absente).",
        "5. **Gestion des classes rares de `type`** : `application` (1), `cause et solution` (1) et `procedure` (1) empêchant toute stratification brute, un regroupement sémantique documenté est appliqué uniquement dans le pipeline de classification.",
    ]

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Lecture valide : encoding='{encoding}', sep={repr(sep)}, shape={df.shape}")
    print(f"Passages distincts : {df['passage_id'].nunique()}, Rejets import : {n_rejects}")
    print(f"Rapport écrit : {REPORT_PATH}")

    return {
        "rows": len(df),
        "unique_passages": int(df["passage_id"].nunique()),
        "rejects": n_rejects,
        "report_path": str(REPORT_PATH),
    }


if __name__ == "__main__":
    run_audit()
