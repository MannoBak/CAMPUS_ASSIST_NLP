
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TfidfRetriever:

    def __init__(self):
        self.passages = []
        self.vectorizer = None
        self.matrix = None

    def fit(self, passages):
        """
        Construit la représentation TF-IDF du corpus.

        passages : liste de dictionnaires contenant
        passage_id et texte_extrait.
        """

        self.passages = list(passages)

        # Extraction des textes
        texts = [
            p["texte_extrait"]
            for p in self.passages
            if p.get("texte_extrait")
            and p["texte_extrait"].strip()
        ]

        if not texts:
            raise ValueError("Corpus vide")

        # Création du vectoriseur
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=1
        )

        # Transformation du corpus en matrice TF-IDF
        self.matrix = self.vectorizer.fit_transform(texts)

        return self

    def search(self, question, k=5):
        """
        Recherche les passages les plus pertinents
        par rapport à une question.
        """

        if self.vectorizer is None or self.matrix is None:
            raise RuntimeError("Le moteur doit être entraîné avec fit()")

        if not question or not question.strip():
            return []

        if k <= 0:
            return []

        # Transformation de la question
        q = self.vectorizer.transform([question])

        # Calcul de la similarité cosinus
        scores = cosine_similarity(q, self.matrix)[0]

        # Classement des passages
        indices = scores.argsort()[::-1][:k]

        # Construction des résultats
        results = []

        for i in indices:
            if scores[i] > 0:
                results.append({
                    **self.passages[i],
                    "score": float(scores[i])
                })

        return results
