import re
import unicodedata

def normalize(text : str) -> str:
    text = unicodedata.normalize("NFKC", str(text)) # Normalisation Unicode (NFKC)
    text = text.lower().strip() # Supprime les espaces en début et fin de chaîne
    text = re.sub(r"\s+", " ", text) # Remplace les espaces multiples par un seul espace
    return text

# Fonction de tokenization qui utilise une expression régulière pour extraire les mots, y compris les mots avec des apostrophes (ex : "l'école"). 
# Elle normalise également le texte avant la tokenization.
def tokenize(text : str) -> list[str]:
    return re.findall(r"\b[\wÀ-ß]+(?:['][\wÀ-ß]+)?\b", normalize(text)) 

if __name__ == "__main__":
    print(tokenize("Qu'est-ce que l'auto-attention ?"))
