
# 4.2. Écrire un import contrôlé et répétable

import pandas as pd
from pathlib import Path

from backend.database import connect, initialize


# ============================================================
# 1. CONFIGURATION
# ============================================================

PATH = "data/Dataset_CAMPUS_ASSIST.csv"
REPORT_PATH = "reports/lignes_rejetees.csv"

REQUIRED = [
    "question_id",
    "question",
    "passage_id",
    "texte_extrait"
]

# Métadonnées permettant d'identifier un passage
PASSAGE_FIELDS = [
    "texte_extrait",
    "chapitre",
    "page_pdf",
    "section"
]


# ============================================================
# 2. LECTURE DU FICHIER CSV
# ============================================================

def read_source():
    """Lit le CSV avec plusieurs encodages et séparateurs."""

    for enc in ("utf-8-sig", "utf-8", "cp1252"):
        for sep in (";", ",", "\t"):
            try:
                df = pd.read_csv(
                    PATH,
                    dtype=str,
                    encoding=enc,
                    sep=sep
                )

                if set(REQUIRED).issubset(df.columns):
                    return df.fillna("")

            except (UnicodeDecodeError, pd.errors.ParserError):
                continue

    raise ValueError("Colonnes requises introuvables")


# ============================================================
# 3. VALIDATION DES DONNÉES
# ============================================================

def validate_data(df):

    rejects = []
    valid = []

    seen_questions = set()
    passages = {}

    for idx, row in df.iterrows():

        # Normalisation des champs
        data = row.to_dict()

        for field in PASSAGE_FIELDS:
            data[field] = str(data.get(field, "")).strip()

        qid = str(data["question_id"]).strip()
        pid = str(data["passage_id"]).strip()
        question = str(data["question"]).strip()

        data["question_id"] = qid
        data["passage_id"] = pid
        data["question"] = question

        reason = None

        # Vérification des champs obligatoires
        if not all((qid, pid, question, data["texte_extrait"])):
            reason = "Champs obligatoires manquants"

        # Détection des identifiants de questions dupliqués
        elif qid in seen_questions:
            reason = "question_id dupliquée dans le CSV"

        # Vérification du texte et des métadonnées du passage
        elif pid in passages and passages[pid] != tuple(
            data[field] for field in PASSAGE_FIELDS
        ):
            reason = (
                "Incohérence du texte ou des métadonnées "
                "pour un même passage_id"
            )

        if reason:
            rejects.append({
                "ligne_csv": idx + 2,
                "motif": reason
            })
            continue

        # Enregistrement de la première occurrence comme référence
        seen_questions.add(qid)

        passages[pid] = tuple(
            data[field] for field in PASSAGE_FIELDS
        )

        valid.append(data)

    return valid, rejects


# ============================================================
# 4. IMPORTATION ATOMIQUE DANS SQLITE
# ============================================================

def import_data(valid):

    con = connect()

    try:
        # Début explicite de la transaction
        con.execute("BEGIN")

        # Importation des passages
        for row in valid:

            con.execute(
                """
                INSERT INTO passages (
                    passage_id,
                    chapitre,
                    texte_extrait,
                    page_pdf,
                    section
                )
                VALUES (?, ?, ?, ?, ?)

                ON CONFLICT(passage_id) DO UPDATE SET
                    chapitre = excluded.chapitre,
                    texte_extrait = excluded.texte_extrait,
                    page_pdf = excluded.page_pdf,
                    section = excluded.section
                """,
                (
                    row["passage_id"],
                    row.get("chapitre", ""),
                    row["texte_extrait"],
                    row.get("page_pdf", ""),
                    row.get("section", "")
                )
            )

        # Importation des questions
        for row in valid:
            statut_val = (
                row.get("statut", "").strip()
                or row.get("status", "").strip()
            )
            con.execute(
                """
                INSERT INTO questions (
                    question_id,
                    question,
                    reponse_reference,
                    passage_id,
                    type,
                    difficulte,
                    repondabilite,
                    statut
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)

                ON CONFLICT(question_id) DO UPDATE SET
                    question = excluded.question,
                    reponse_reference = excluded.reponse_reference,
                    passage_id = excluded.passage_id,
                    type = excluded.type,
                    difficulte = excluded.difficulte,
                    repondabilite = excluded.repondabilite,
                    statut = excluded.statut
                """,
                (
                    row.get("question_id", ""),
                    row.get("question", ""),
                    row.get("reponse_reference", ""),
                    row.get("passage_id", ""),
                    row.get("type", ""),
                    row.get("difficulte", ""),
                    row.get("repondabilite", ""),
                    statut_val,
                )
            )

        # Validation définitive de la transaction
        con.commit()

    except Exception:
        # Annulation de toutes les modifications en cas d'erreur
        con.rollback()
        raise

    finally:
        con.close()


# ============================================================
# 5. GÉNÉRATION DU RAPPORT DES REJETS
# ============================================================

def save_rejects(rejects):

    Path(REPORT_PATH).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame(
        rejects,
        columns=["ligne_csv", "motif"]
    ).to_csv(
        REPORT_PATH,
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 6. EXÉCUTION PRINCIPALE
# ============================================================

def run():

    initialize()

    df = read_source()

    valid, rejects = validate_data(df)

    # Enregistrement du rapport de validation
    save_rejects(rejects)

    # Importation atomique
    import_data(valid)

    print("========== RAPPORT D'IMPORTATION ==========")
    print(f"Lignes CSV      : {len(df)}")
    print(f"Lignes valides  : {len(valid)}")
    print(f"Lignes rejetées : {len(rejects)}")
    print(f"Rapport         : {REPORT_PATH}")
    print("Importation terminée avec succès.")
    print("===========================================")


if __name__ == "__main__":
    run()
