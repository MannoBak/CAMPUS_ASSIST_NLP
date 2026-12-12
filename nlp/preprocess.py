"""Prétraitement NLP et variantes expérimentales (Phase 2)."""

from __future__ import annotations

import re
import unicodedata

# Liste standard (inclut volontairement des négations pour illustrer le risque en Phase 2)
FRENCH_STOPWORDS_STANDARD = {
    "a", "au", "aux", "avec", "ce", "ces", "cette", "cet", "d", "dans", "de",
    "des", "du", "elle", "en", "est", "et", "etre", "il", "ils", "je", "l",
    "la", "le", "les", "leur", "leurs", "lui", "ma", "mais", "me", "meme",
    "mes", "mon", "n", "ne", "nos", "notre", "nous", "on", "ou", "par", "pas",
    "pour", "qu", "que", "quel", "quelle", "quelles", "quels", "qui", "sa",
    "sans", "se", "ses", "son", "sont", "sur", "ta", "te", "tes", "ton",
    "tu", "un", "une", "vos", "votre", "vous", "y", "à", "être", "où",
}

# Mots à ne jamais supprimer en QA / pédagogie (négations + mots interrogatifs + intensité)
PROTECTED_TASK_TOKENS = {
    "ne", "pas", "non", "ni", "jamais", "aucun", "aucune", "rien", "sans",
    "impossible", "qui", "que", "quoi", "quel", "quelle", "quels", "quelles",
    "quand", "où", "comment", "pourquoi", "combien", "très", "plus", "moins",
}

FRENCH_STOPWORDS_SAFE = FRENCH_STOPWORDS_STANDARD - PROTECTED_TASK_TOKENS


def normalize(text: str) -> str:
    """Normalisation Unicode NFKC, mise en minuscules et compactage des espaces."""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def tokenize(text: str) -> list[str]:
    """Tokenisation lexicale conservant les mots accentués et apostrophes simples."""
    return re.findall(r"\b[\wÀ-ß]+(?:['’][\wÀ-ß]+)?\b", normalize(text))


def tokenize_raw(text: str) -> list[str]:
    """Découpage brut sur les espaces sans normalisation de casse."""
    return str(text).split()


def preprocess_variant(text: str, variant: str = "normalized") -> list[str]:
    """Applique l'une des variantes de prétraitement demandées en Phase 2."""
    if variant == "raw":
        return tokenize_raw(text)
    tokens = tokenize(text)
    if variant == "normalized":
        return tokens
    if variant == "no_stopwords_safe":
        return [t for t in tokens if t not in FRENCH_STOPWORDS_SAFE]
    if variant == "no_stopwords_standard":
        return [t for t in tokens if t not in FRENCH_STOPWORDS_STANDARD]
    raise ValueError(f"Variante inconnue : {variant}")


if __name__ == "__main__":
    sample = "Qu'est-ce que l'auto-attention ?"
    print("normalized:", tokenize(sample))
    print("no_stopwords_safe:", preprocess_variant(sample, "no_stopwords_safe"))
