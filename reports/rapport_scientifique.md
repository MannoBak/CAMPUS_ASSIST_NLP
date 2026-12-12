# Rapport Scientifique — CAMPUS-ASSIST NLP (Master 2 IA & Data Science)

## 1. Protocole expérimental et traçabilité

- **Corpus** : `data/Dataset_CAMPUS_ASSIST.csv` (`50` questions annotées, `43` passages uniques sur les chapitres `1` et `2`, `0` valeur manquante, `0` rejet à l'import SQLite).
- **Empreinte SHA-256 du CSV** : `bc2376f12b8ea879b77043c3f0af415650d662a4759a898877e1556acd958626`
- **Environnement d'exécution** : Python `3.12.3`, Windows 10, CPU 4 cœurs (`CUDA = False`), PyTorch `2.15.0+cpu`, graine globale `42`.
- **Modèles préentraînés & licences** :
  - `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (Apache-2.0)
  - `camembert-base` (MIT)
- **Séparation sans fuite** :
  - *Recherche (Phases 3, 5, 7)* : indexation stricte sur les 43 passages ; benchmark structuré (`data/evaluation_retrieval.json`, 32 requêtes) séparé en jeu de validation (`10` requêtes pour calibrage des seuils) et jeu de test gelé (`22` requêtes : `10` directes/acronymes, `9` paraphrases lexicalement éloignées, `3` hors corpus).
  - *Classification supervisée (Phases 4 & 6)* : regroupement documenté de `type` en 6 classes (`definition`: 13, `explication`: 12, `factuelle`: 8, `calcul`: 7, `comparaison`: 5, `exemple_application`: 5) et séparation **groupée par `passage_id`** (`30` train / `10` val / `10` test, `0` chevauchement de `passage_id`), complétée par une validation croisée `StratifiedGroupKFold(n_splits=5)`.

---

## 2. Tableau expérimental global (Section 13.2)

### 2.1. Recherche documentaire (Jeu de test gelé : 19 répondables dont 9 paraphrases + 3 hors corpus)

| Moteur | Recall@1 (test) | Recall@3 (test) | Recall@5 (test) | MRR@5 (test) | Recall@5 (paraphrases) | Temps d'index (ms) | Latence médiane (ms) | Mémoire index / RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **TF-IDF (1,1)** | 0.6316 | **0.8684** | 0.8684 | 0.7544 | 0.7222 | 113.84 | **8.13** | ~0 Mo (creuse) / 462.5 Mo RSS |
| **TF-IDF (1,2) sublinear** | **0.6842** | 0.8158 | 0.8684 | 0.7588 | 0.7222 | **73.88** | 9.03 | ~0 Mo (creuse) / 462.5 Mo RSS |
| **Embeddings (`MiniLM-L12-v2`)** | 0.4737 | 0.7632 | 0.8684 | 0.6228 | **0.8333** | 26 418.37 | 117.61 | 0.063 Mo (matrice) / 899.8 Mo RSS |
| **Hybride RRF (TF-IDF + Emb.)** | **0.6842** | 0.8158 | **0.9211** | **0.7842** | **0.8333** | 0.14 (fusion) | 109.94 | 0.063 Mo (matrice) / 899.8 Mo RSS |

> Note : Sur l'ensemble des 48 questions répondables du corpus complet (Phase 3), `tfidf_bigram_sublinear` atteint `Recall@1 = 0.8958`, `Recall@5 = 0.9792`, `MRR@5 = 0.9288` (vs `Recall@1 = 0.8333` en unigrammes).

### 2.2. Classification supervisée du type de question (Phases 4 & 6, split groupé par `passage_id`)

| Modèle / Variante | Val Macro-F1 | Test Accuracy (gelé) | Test Macro-F1 (gelé) | 5-Fold GroupCV Macro-F1 | Coût entraînement (CPU) | Latence inférence |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MultinomialNB (TF-IDF)** | 0.3762 | **0.9000** | **0.8000** | 0.2298 ± 0.1119 | < 0.02 s | < 0.5 ms |
| **LogisticRegression (TF-IDF)** | 0.3762 | 0.8000 | 0.6889 | 0.4705 ± 0.2125 | < 0.02 s | < 0.5 ms |
| **LinearSVC (TF-IDF) [Sélectionné]** | 0.3762 | **0.9000** | **0.8000** | **0.4800 ± 0.2081** | **0.016 s** | **0.32 ms** |
| **MLPClassifier (TF-IDF)** | 0.3762 | 0.8000 | 0.7361 | 0.4098 ± 0.1973 | < 0.5 s | < 1 ms |
| **(B) Embeddings figés + LogReg** | 0.5111 | 0.7000 | 0.5540 | — | 2.23 s | 110.81 ms |
| **(C0) CamemBERT figé + LogReg** | 0.4833 | 0.7000 | 0.5667 | — | 6.16 s | 207.86 ms |
| **(C1) CamemBERT FT (`len=128`, 2 seeds)** | 0.3750–0.5667 | 0.6500 (moy.) | 0.5500 ± 0.1178 | — | 64.5–75.6 s | 153–161 ms |
| **(C2) CamemBERT FT (`len=32`)** | 0.5111 | 0.8000 | 0.6000 | — | 52.63 s | ~120 ms |

### 2.3. Réponse extractive sourcée et abstention calibrée (Phase 7, jeu de test gelé)

| Méthode | Seuil calibré (sur `val`) | Couverture (répondables) | Précision Top-1 (si répondu) | Taux d'abstention hors corpus (3/3) | Faux positifs hors corpus |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`tfidf`** | 0.14 | 0.4211 (8/19) | **1.0000** | 0.6667 (2/3) | 1 |
| **`embeddings`** | 0.32 | **1.0000** (19/19) | 0.4737 | **1.0000** (3/3) | **0** |
| **`hybrid`** | 0.28 (`confidence_score`) | **1.0000** (19/19) | 0.6842 | **1.0000** (3/3) | **0** |

---

## 3. Vérification des hypothèses de recherche (Section 15.1)

- **H1 (Bigrammes sur TF-IDF)** — **CONFIRMÉE** : passer de `(1,1)` à `(1,2)` améliore `Recall@1` de `+4.17 pts` sur le corpus complet (`0.8333` → `0.8750`, et `0.8958` avec `sublinear_tf=True`) et de `+5.26 pts` sur le test gelé (`0.6316` → `0.6842`), grâce à la capture d'expressions techniques (`langage naturel`, `prétraitement des textes`, `entités nommées`).
- **H2 (Embeddings multilingues sur les paraphrases)** — **CONFIRMÉE SUR PARAPHRASES, NUANCÉE GLOBALEMENT** : sur les 9 paraphrases lexicalement éloignées, `SemanticRetriever` obtient `Recall@5 = 0.8333` contre `0.7222` pour TF-IDF (`+11.11 pts`). En revanche, sur les acronymes et termes exacts (`TALN`), TF-IDF domine nettement. La fusion hybride RRF obtient le meilleur score global (`Recall@5 = 0.9211`, `MRR@5 = 0.7842`).
- **H3 (Fine-tuning Transformer vs LinearSVC)** — **INFIRMÉE SUR CE PETIT CORPUS** : sur `N=50` (`30` exemples d'entraînement), `TF-IDF + LinearSVC` (`Macro-F1 = 0.8000`, `16 ms`) surpasse `CamemBERT` fine-tuné (`0.5500 ± 0.1178`, `~70 s`) qui souffre de surparamétrage (`28.9M` paramètres entraînables sur `110.6M` au total) et de variance inter-graines.
- **H4 (Seuil d'abstention calibré)** — **CONFIRMÉE SUR HORS-CORPUS, LIMITES SUR PIÈGES LEXICAUX** : le calibrage sur `val` permet d'atteindre `100 %` d'abstention sur les questions hors domaine (`embeddings` et `hybrid`) tout en gardant `100 %` de couverture sur les questions répondables. En revanche, les questions pièges du domaine (`CH1-Q018` sur ALPAC, `CH1-Q024` sur une loi burkinabè précise) partagent le vocabulaire exact du cours et exigent une vérification NLI/extractive en aval.

---

## 4. Analyse qualitative des erreurs (Section 13.3 — 6 catégories)

1. **Paraphrases avec peu de mots communs** :
   - *Exemple* : `"Comment éviter qu'une même lettre accentuée encodée différemment crée deux entrées distinctes en mémoire ?"` → attendu `CH2-P014`.
   - *Cause* : TF-IDF échoue (`['CH2-P005', 'CH2-P003', 'CH1-P019']`) faute de recouvrement sur *Unicode* / *NFC* ; `SemanticRetriever` et `Hybrid RRF` résolvent la requête.
   - *Correction testable* : privilégier le moteur `hybrid` par défaut en production.
2. **Questions ambiguës ou multi-passages** :
   - *Exemple* : `"Comment transformer des phrases en vecteurs numériques pour comparer deux textes ?"` → attendu `['CH1-P006', 'CH1-P007']`.
   - *Cause* : `CH1-P007` (similarité cosinus) est retrouvé en rang 1, mais `CH1-P006` (bag-of-words) est manqué dans le top-5 car l'information est répartie sur deux extraits adjacents.
   - *Correction testable* : ajouter une expansion de fenêtre contextuelle (inclure le passage `P_i-1` / `P_i+1` d'une même section lors de la synthèse).
3. **Questions sans réponse dans le corpus (`hors_corpus` vs `piege_domaine`)** :
   - *Exemple* : `CH1-Q024` (`"Quelle loi burkinabè précise encadre la protection des données personnelles ?"` → `Non répondable`, score TF-IDF `0.1847`, sémantique `0.5688` sur `CH1-P021`).
   - *Cause* : recouvrement thématique exact (*protection des données personnelles*) alors que l'entité demandée (*nom de loi précis*) est absente du texte.
   - *Correction testable* : coupler le seuil de similarité à un classifieur NLI (*entailment* passage → réponse présente) ou un extracteur QA calculant un score de span nul.
4. **Références de page / bornes documentaires** :
   - *Exemple* : `CH2-P009` se termine par le numéro de page isolé `"9"`, et `CH2-P013` se termine par `"11"`.
   - *Cause* : extraction brute depuis un PDF multi-pages ayant conservé les pieds de page.
   - *Correction testable* : filtrer par expression régulière les numéros de page isolés en fin de passage avant indexation.
5. **Négations, sigles et termes spécialisés** :
   - *Exemple 1 (sigle)* : `"Que signifie TALN et quel est son équivalent anglais ?"` → attendu `CH1-P002`. `SemanticRetriever` échoue (top-3 : `CH2-P018`, `CH1-P018`, `CH1-P019`) car le sigle `TALN` est sous-représenté dans l'encodeur multilingue ; `TF-IDF` et `Hybrid RRF` réussissent.
   - *Exemple 2 (négation)* : en Phase 2, une liste standard de stopwords supprime `"pas"` dans `"le réseau n'est pas lent"`, inversant le sens. Notre pipeline conserve explicitement les négations (`PROTECTED_TASK_TOKENS`).
6. **Erreurs de normalisation, tokenisation ou découpage des documents** :
   - *Exemple* : `CH1-P015` commence en milieu de phrase (`"précédent, et la probabilité s'estime par comptage..."`) et `CH2-P012` est tronqué (`"Un tokeniseur appris surtout sur de l'anglais et du français découpe"`). De plus, `CH1-Q008` vise un tableau absent de l'extrait `CH1-P004` (TF-IDF échoue même sur le corpus complet).
   - *Correction testable* : ré-aligner le découpage sur des frontières de paragraphes/tableaux complètes lors d'une future ré-ingestion du PDF.

---

## 5. Éthique, intégrité et limites

- **Aucune hallucination ni fuite de référence** : en production, `reponse_reference` n'est jamais lue ni retournée ; toutes les réponses sont extractives et liées à un `passage_id` réel vérifié dans SQLite.
- **Limites de validité externe** : corpus de `43` passages et `50` questions (chapitres 1–2 uniquement) ; la variance inter-folds en classification (`±0.21`) et la petite taille du jeu d'abstention (`3` hors-corpus en test) imposent d'éviter toute généralisation hâtive.
- **Usage pédagogique** : l'assistant oriente l'étudiant vers les extraits exacts du cours et invite à consulter le support PDF original ou l'enseignant en cas d'abstention.
