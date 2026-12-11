
import sqlite3
from pathlib import Path

from nlp.retrieval_semantic import SemanticRetriever

ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "database" / "campus_assist.db"

def charger_passages():

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    passages = [
        dict(row)
        for row in conn.execute("""
            SELECT passage_id, texte_extrait, chapitre,
                   page_pdf, section
            FROM passages
        """).fetchall()
    ]

    conn.close()

    return passages

def main():

    print("Chargement des passages...")

    passages = charger_passages()

    print(f"Nombre de passages : {len(passages)}")

    print("\nInitialisation du moteur sémantique...")

    retriever = SemanticRetriever()

    retriever.fit(passages)

    print("\nMoteur sémantique prêt.")

    question = input("\nSaisir une question : ")

    results = retriever.search(question, k=5)

    print("\n===== RESULTATS DE RECHERCHE =====")

    for i, result in enumerate(results, start=1):

        print(f"\nRésultat {i}")
        print("ID :", result["passage_id"])
        print("Score :", round(result["score"], 4))
        print("Chapitre :", result.get("chapitre"))
        print("Texte :", result["texte_extrait"])

if __name__ == "__main__":
    main()
