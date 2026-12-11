
from sentence_transformers import SentenceTransformer
import numpy as np

class SemanticRetriever:

    def __init__(
        self,
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    ):
        """
        Initialise le modèle Sentence Transformer.
        """

        self.model = SentenceTransformer(model_name)

        self.passages = []
        self.embeddings = None

    def fit(self, passages):
        """
        Encode les passages du corpus sous forme de vecteurs.

        passages : liste de dictionnaires contenant
        passage_id et texte_extrait.
        """

        # Conserver uniquement les passages valides
        self.passages = [
            p for p in passages
            if isinstance(p.get("texte_extrait"), str)
            and p["texte_extrait"].strip()
        ]

        if not self.passages:
            raise ValueError("Corpus vide : aucun passage valide.")

        # Extraction des textes
        texts = [
            p["texte_extrait"]
            for p in self.passages
        ]

        # Encodage des passages
        self.embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True
        )

        return self

    def search(self, question, k=5):
        """
        Recherche les passages les plus pertinents
        par similarité sémantique.
        """

        # Vérifier que le moteur est entraîné
        if self.embeddings is None:
            raise RuntimeError(
                "Le moteur doit être initialisé avec fit()"
            )

        # Vérifier la question
        if not isinstance(question, str) or not question.strip():
            return []

        # Vérifier k
        if k <= 0:
            return []

        # Encoder la question
        q = self.model.encode(
            [question],
            normalize_embeddings=True,
            convert_to_numpy=True
        )[0]

        # Calcul de la similarité cosinus
        scores = np.asarray(self.embeddings @ q)

        # Classement décroissant
        indices = np.argsort(scores)[::-1][:k]

        # Construction des résultats
        results = []

        for i in indices:
            results.append({
                **self.passages[i],
                "score": float(scores[i])
            })

        return results