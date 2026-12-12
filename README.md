# CAMPUS-ASSIST NLP

Assistant pédagogique intelligent et sourcé (Master 2 — Génie Informatique, option IA & Data Science).  
Le système retrouve les passages pertinents d'un corpus de cours annoté, répond de manière extractive avec références exactes (`passage_id`, `chapitre`, `section`, `page_pdf`, `score`) et **s'abstient** lorsque les preuves sont insuffisantes, sans jamais utiliser `reponse_reference` en production.

---

## 1. Architecture et périmètre scientifique

```text
+--------------------+      HTTP / JSON       +-------------------+      SQLite       +-------------------------+
| Frontend Streamlit | <--------------------> |   API FastAPI     | <-----------------> | database/campus_assist.db|
|  frontend/app.py   |   frontend/api_client  |  backend/main.py  |  backend/database   | (passages, questions,   |
+--------------------+                        +---------+---------+                     |  historique)            |
                                                        |                               +-------------------------+
                                                        v
                                              +-------------------+
                                              |   Pipeline NLP    |
                                              |  nlp/qa_pipeline  |
                                              | TF-IDF | Emb | RRF|
                                              +-------------------+
```

### Exigences respectées
- **Phase 1 (`F01–F06`)** : 3 pages (`Assistant`, `Corpus`, `À propos`), séparation stricte Frontend ↔ API ↔ SQLite, import idempotent sans doublons, gestion explicite des pannes API, mode `Phase 1` sans réponse fictive.
- **Phases avancées (`N01–N07`)** : top-k passages sourcés et scorés, métriques calculées (`Recall@k`, `MRR@5`, `Macro-F1`, latence, mémoire) sur jeux séparés sans fuite, abstention calibrée sur validation, non-divulgation de `reponse_reference`, analyse critique des erreurs et limites.

---

## 2. Arborescence du dépôt

```text
CAMPUS_ASSIST_NPL/
├── backend/
│   ├── database.py           # Schéma SQLite relationnel (passages, questions, historique)
│   ├── import_data.py        # Import CSV contrôlé, idempotent et atomique + rejets
│   └── main.py               # API FastAPI (/health, /passages, /stats, /search, /answer)
├── frontend/
│   ├── .streamlit/config.toml# Charte visuelle officielle
│   ├── api_client.py         # Client HTTP isolé avec gestion d'erreurs APIError
│   └── app.py                # Interface conversationnelle Streamlit (Phase 1 & NLP avancé)
├── nlp/
│   ├── utils.py              # Traçabilité (SHA-256 CSV, commit Git, matériel, seed, RSS)
│   ├── preprocess.py         # Normalisation NFKC, tokenisation et stopwords protégés
│   ├── analyze_preprocessing.py # Expériences Phase 2 (vocabulaire, négations, longueurs)
│   ├── retrieval_tfidf.py    # Recherche lexicale TF-IDF
│   ├── retrieval_semantic.py # Recherche dense (paraphrase-multilingual-MiniLM-L12-v2)
│   ├── retrieval_hybrid.py   # Fusion de rangs RRF + score de confiance calibré
│   ├── evaluate_retrieval.py # Recall@k, MRR@5, latence et gestion répondabilité
│   ├── run_evaluation.py     # Évaluation TF-IDF & ablation H1 (unigrammes vs bigrammes)
│   ├── compare_retrievers.py # Benchmark Phase 5 (TF-IDF vs Embeddings vs Hybride)
│   ├── splits.py             # Normalisation cibles & splits gelés groupés par passage_id
│   ├── train_classifier.py   # Phase 4 : NB, LogReg, LinearSVC, MLP + GroupCV
│   ├── train_transformer.py  # Phase 6 : CamemBERT fine-tuné & étude d'ablation A/B/C
│   └── qa_pipeline.py        # Phase 7 : réponse extractive sourcée & calibrage abstention
├── data/
│   ├── Dataset_CAMPUS_ASSIST.csv # Corpus source préservé (50 questions, 43 passages)
│   ├── evaluation_retrieval.json # Benchmark val/test (directes, paraphrases, hors corpus)
│   ├── classification_splits.json# Splits gelés reproductibles (Phase 4 & 6)
│   └── comparaison_retrieval.json# Résultats détaillés du comparatif Phase 5
├── notebooks/
│   └── 01_audit.py           # Audit complet et génération de reports/audit_corpus.md
├── reports/                  # Rapports JSON/Markdown, rejets CSV et figures matplotlib
├── tests/
│   ├── conftest.py           # Isolation SQLite temporaire (tmp_path + monkeypatch)
│   ├── test_api.py           # Tests API Phase 1 & Phase 7, idempotence, sécurité
│   └── test_nlp.py           # Tests unitaires NLP & robustesse
├── requirements.txt          # Dépendances figées (UTF-8)
└── README.md
```

### Pourquoi `database/*.db` et `artifacts/` ne sont pas versionnés dans Git ?
Conformément au `.gitignore`, la base SQLite locale (`database/*.db`) et les modèles sérialisés (`artifacts/`) sont exclus du dépôt Git pour :
1. **Reproductibilité** : la base est reconstruite de façon déterministe et idempotente depuis le CSV source via `python -m backend.database` puis `python -m backend.import_data`.
2. **Légèreté du dépôt** : éviter de stocker des fichiers binaires lourds (modèles `joblib`/PyTorch) ou des états locaux évolutifs (`historique` de démonstration) dans l'historique Git.

---

## 3. Prérequis et installation

- **Python testé** : `Python 3.12.3` (compatible `3.11+`)
- **Matériel utilisé pour les benchmarks** : CPU 4 cœurs, Windows 10 (aucun GPU requis).

```powershell
# 1. Créer et activer l'environnement virtuel (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Linux / macOS :
# source .venv/bin/activate

# 2. Installer les dépendances exactes
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## 4. Initialisation SQLite et import idempotent des données

```powershell
# Initialiser le schéma relationnel (passages, questions, historique)
python -m backend.database

# Importer le CSV (exécutable plusieurs fois sans créer de doublons)
python -m backend.import_data
python -m backend.import_data
```

- L'audit complet du jeu de données s'exécute via :
```powershell
python -m notebooks.01_audit
```
Il génère [reports/audit_corpus.md](reports/audit_corpus.md) (`50` lignes valides, `43` passages distincts, `0` rejet dans `reports/lignes_rejetees.csv`) sans altérer `data/Dataset_CAMPUS_ASSIST.csv`.

---

## 5. Démarrer l'application (API FastAPI + Interface Streamlit)

Ouvrir **deux terminaux** à la racine du dépôt (environnement `.venv` activé) :

**Terminal 1 — Backend FastAPI**
```powershell
uvicorn backend.main:app --reload
```
- Documentation OpenAPI interactive : `http://127.0.0.1:8000/docs`
- Contrôle de santé : `http://127.0.0.1:8000/health`

**Terminal 2 — Frontend Streamlit**
```powershell
streamlit run frontend/app.py
```
- L'interface permet de basculer entre **Mode `Phase 1`** (sans NLP actif) et **Mode `NLP avancé`** avec choix du moteur (`hybrid`, `tfidf`, `embeddings`), filtrage du corpus par chapitre/mot-clé, affichage des sources exactes et réinitialisation de conversation.

### Contrats API principaux
- `GET /health` → `{"status": "ok"}`
- `GET /passages?limit=20&offset=0&chapitre=...&q=...` → liste JSON des passages filtrés/paginés
- `GET /passages/{passage_id}` → détail du passage (ou `404`)
- `GET /stats` → `{"passages": 43, "questions": 50}`
- `POST /search` → `{"question": "...", "k": 5, "method": "tfidf|embeddings|hybrid"}`
- `POST /answer` → `{"status": "passage_retrouve|abstention", "message": "...", "method": "...", "threshold": ..., "sources": [...]}`

---

## 6. Reproduire les expériences NLP (Phases 2 à 7)

```powershell
# Phase 2 : Prétraitement, taille de vocabulaire, négations et longueurs
python -m nlp.analyze_preprocessing

# Phase 3 : Évaluation TF-IDF et ablation unigrammes vs bigrammes (H1)
python -m nlp.run_evaluation

# Phase 5 : Comparaison TF-IDF, Embeddings et Hybride RRF (H2)
python -m nlp.compare_retrievers

# Phase 4 : Splits gelés et classification NB / LogReg / LinearSVC / MLP
python -m nlp.splits
python -m nlp.train_classifier

# Phase 6 : Fine-tuning CamemBERT et étude d'ablation A/B/C (H3)
python -m nlp.train_transformer

# Phase 7 : Calibrage des seuils d'abstention sur validation et test (H4)
python -m nlp.qa_pipeline
```

---

## 7. Synthèse des résultats mesurés

| Phase / Expérience | Résultat principal mesuré (sans données inventées) |
| :--- | :--- |
| **Phase 2 (Prétraitement)** | Corpus normalisé : `5 553` tokens, `\|V\| = 1 511` (vs `2 201` brut). Médiane : `15.5` tokens/question, `96` tokens/passage. |
| **Phase 3 (TF-IDF — corpus complet)** | `(1,1)` : `R@1=0.8333, MRR@5=0.9028` → `(1,2) sublinear` : **`R@1=0.8958, MRR@5=0.9288`** (**H1 confirmée**). |
| **Phase 5 (Comparaison sur test gelé)** | `TF-IDF (1,2)` : `R@5=0.8684` (`0.7222` sur paraphrases, `9.0 ms`).<br>`MiniLM-L12-v2` : `R@5=0.8684` (**`0.8333` sur paraphrases**, `117.6 ms`, **H2 confirmée**).<br>`Hybride RRF` : **`R@5=0.9211, MRR@5=0.7842`** (`0.8333` sur paraphrases). |
| **Phase 4 (Classification 6 classes)** | `LinearSVC` sélectionné (`5-Fold GroupCV = 0.4800 ± 0.2081`, test gelé `Macro-F1 = 0.8000`, `Acc = 0.9000`). |
| **Phase 6 (Ablation A / B / C)** | `(A) TF-IDF+LinearSVC` (`0.8000` en `0.016 s`) > `(C0) CamemBERT figé` (`0.5667` en `6.16 s`) > `(B) Emb.+LogReg` (`0.5540` en `2.23 s`) ≈ `(C1) CamemBERT FT` (`0.5500 ± 0.1178` en `~70 s` CPU). **H3 infirmée** sur `N=50`. |
| **Phase 7 (Abstention calibrée)** | `Hybride` (`seuil=0.28`) : `100 %` couverture sur test répondable, `68.4 %` précision Top-1, **`100 %` abstention hors corpus (`0` faux positif)** (**H4 confirmée sur hors-corpus**). |

Le rapport complet (analyse d'erreurs sur 6 catégories, vérification H1–H4, limites et éthique) est disponible dans [reports/rapport_scientifique.md](reports/rapport_scientifique.md).

---

## 8. Tests automatisés

```powershell
pytest tests -v
```
- **22 tests automatisés** (base SQLite isolée via `tmp_path` + `monkeypatch`, zéro impact sur `database/campus_assist.db`) couvrant : santé API, pagination, 404/422/503, `/search`, `/answer`, abstention, absence de fuite de `reponse_reference`, idempotence du double import CSV, client HTTP et fonctions NLP unitaires.
