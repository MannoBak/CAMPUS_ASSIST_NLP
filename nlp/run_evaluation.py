
import sqlite3
from pathlib import Path

from nlp.retrieval_tfidf import TfidfRetriever
from nlp.evaluate_retrieval import evaluate


# 1. Chemin vers la base de données
ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "database" / "campus_assist.db"


def charger_donnees():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    # Charger les passages
    passages = [
        dict(row)
        for row in conn.execute("""
            SELECT passage_id, texte_extrait, chapitre,
                   page_pdf, section
            FROM passages
        """).fetchall()
    ]

    # Charger les questions
    questions = [
        dict(row)
        for row in conn.execute("""
            SELECT question_id, question, passage_id,
                   repondabilite
            FROM questions
            WHERE question IS NOT NULL
        """).fetchall()
    ]

    conn.close()

    return passages, questions


def main():
    print("\n===== EVALUATION DU MOTEUR TF-IDF =====")

    # 2. Chargement des données
    passages, questions = charger_donnees()

    print(f"Passages chargés : {len(passages)}")
    print(f"Questions chargées : {len(questions)}")

    if not passages:
        raise ValueError("Aucun passage disponible.")

    if not questions:
        raise ValueError("Aucune question disponible.")

    # 3. Entraînement du moteur TF-IDF
    retriever = TfidfRetriever()
    retriever.fit(passages)

    print("\nMoteur TF-IDF entraîné.")

    # 4. Évaluation
    resultat = evaluate(retriever, questions)

    # 5. Affichage des métriques
    print("\n===== RESULTATS =====")

    for nom, valeur in resultat["metrics"].items():
        if isinstance(valeur, float):
            print(f"{nom} : {valeur:.4f}")
        else:
            print(f"{nom} : {valeur}")

    # 6. Affichage des erreurs
    print("\n===== DIX PREMIERES ERREURS =====")

    for i, erreur in enumerate(resultat["errors"], start=1):
        print(f"\nErreur {i}")
        print("Question :", erreur["question"])
        print("Passage attendu :", erreur.get("passage_id_attendu"))
        print("Passages retrouvés :", erreur.get("passages_retrouves"))

    # 7. Questions non répondables
    print("\n===== QUESTIONS NON REPONDABLES =====")

    for question in resultat["non_answerable"]:
        print("\nQuestion :", question["question"])
        print("Meilleur score :", question["meilleur_score"])


if __name__ == "__main__":
    main()
