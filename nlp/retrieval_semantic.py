from sentence_transformers import SentenceTransformer
import numpy as np

class SemanticRetriever:
    def __init__(self,model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        self.model = SentenceTransformer(model_name)
    
    def fit(self, passages):
        self.passages = list(passages)
        texts = [p["texte_extrait"] for p in self.passages]
        self.embeddings = self.model.encode(
        texts, normalize_embeddings=True, show_progress_bar=True)
        return self
    
    def search(self, question, k=5):
        if not question.strip():
            return []
        q = self.model.encode([question], normalize_embeddings=True)[0]
        scores = np.asarray(self.embeddings @ q)
        idx = np.argsort(scores)[::-1][:k]
        return [{**self.passages[i], "score": float(scores[i])}
        for i in idx]
        
    