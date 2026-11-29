from pathlib import Path
import pandas as pd

path = Path("data/Dataset_CAMPUS_ASSIST.csv")

required = {"question_id", "question", "passage_id", "texte_extrait"}
df = None

for encoding in ("utf-8-sig", "utf-8", "cp1252"):
    for sep in (",", ";", "\t"):
        try:
            candidate = pd.read_csv(path, encoding=encoding, sep=sep, dtype=str)
            if required.issubset(candidate.columns):
                df = candidate
                print(f"Lecture valide avec l'encodage '{encoding}' et le séparateur '{sep}'")
                break
        except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError):
            continue
    if df is not None:
        break

if df is None:
    raise ValueError("Format CSV non reconnu : vérifier le fichier")

print("Dimensions du DataFrame :", df.shape)
print("Colonnes :", df.columns.tolist())

# 3.3. Audit méthodique
print(df.head(5).to_string())
print(df.isna().sum().sort_values(ascending=False))
print("Questions dupliquées :", df.question_id.duplicated().sum())
print("Passages distincts :", df.passage_id.nunique())
print("Types :", df["type"].value_counts(dropna=False))
print("Répondabilité :", df["repondabilite"].value_counts(dropna=False))
print("Statuts :", df["status"].value_counts(dropna=False))

# Vérification des incohérences dans les passages
incoherences = (df.groupby("passage_id")["texte_extrait"].nunique(dropna=False))
print(incoherences[incoherences > 1])