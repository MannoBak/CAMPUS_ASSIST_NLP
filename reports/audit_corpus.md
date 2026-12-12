# Rapport d'Audit du Corpus — CAMPUS-ASSIST NLP

## 1. Identification et intégrité du fichier source
- **Fichier** : `data/Dataset_CAMPUS_ASSIST.csv`
- **SHA-256** : `bc2376f12b8ea879b77043c3f0af415650d662a4759a898877e1556acd958626`
- **Encodage / Séparateur détectés** : `utf-8-sig` / `';'`
- **Nombre total de lignes** : **50**
- **Colonnes (13)** : `chapitre`, `passage_id`, `page_pdf`, `section`, `texte_extrait`, `question_id`, `question`, `type`, `difficulte`, `repondabilite`, `reponse_id`, `reponse_reference`, `status`

## 2. Contrôles de qualité et cohérence
- **Valeurs manquantes (NaN)** : 0 au total sur l'ensemble du CSV
- **Questions dupliquées (`question_id`)** : 0
- **Questions sans `passage_id`** : 0
- **Passages distincts (`passage_id`)** : **43**
- **Incohérences `passage_id -> texte_extrait`** : 0
- **Incohérences métadonnées par `passage_id`** : {'chapitre': 0, 'page_pdf': 0, 'section': 0}
- **Lignes rejetées à l'import SQLite (`reports/lignes_rejetees.csv`)** : 0

## 3. Distributions brutes vs normalisées
### Chapitres
- Chapitre `1` : 25
- Chapitre `2` : 25

### Répondabilité (brute → normalisée)
- **Brute** : `{'répondable': 25, 'Répondable': 22, 'Non répondable': 2, 'repondable': 1}`
- **Normalisée** : `{'repondable': 48, 'non_repondable': 2}`
- **Exemples non répondables identifiés** : CH1-Q018, CH1-Q024

### Type de question (brut → normalisé en minuscules/sans accents)
- **Brute (15 libellés)** : `{'explication': 8, 'définition': 7, 'Définition': 6, 'calcul': 4, 'Exemple': 3, 'Comparaison': 3, 'Énumération': 3, 'Explication': 3, 'Calcul': 3, 'factuelle': 3, 'Fait': 2, 'comparaison': 2, 'Application': 1, 'Cause et solution': 1, 'procédure': 1}`
- **Normalisée (11 classes)** : `{'definition': 13, 'explication': 11, 'calcul': 7, 'comparaison': 5, 'exemple': 3, 'enumeration': 3, 'factuelle': 3, 'fait': 2, 'application': 1, 'cause et solution': 1, 'procedure': 1}`

### Difficulté (brute → normalisée)
- **Brute** : `{'Moyen': 14, 'moyenne': 14, 'Facile': 9, 'facile': 8, 'difficile': 3, 'Difficile': 2}`
- **Normalisée** : `{'moyen': 28, 'facile': 17, 'difficile': 5}`

### Statut de validation (`status`)
- `{'à valider': 26, 'valide': 24}`

## 4. Statistiques de longueur (caractères)
- **Questions** : min=30, médiane=92, max=157
- **Passages uniques** : min=218, médiane=638, max=1852

## 5. Règles de nettoyage retenues (CSV original préservé)
1. **Conservation intacte du CSV source** : aucune écriture sur `data/Dataset_CAMPUS_ASSIST.csv`.
2. **Mapping de colonne** : la colonne source `status` est importée dans `questions.statut` lors de l'ETL SQLite (`backend/import_data.py`).
3. **Normalisation des cibles en mémoire** : fusion des variantes de casse et d'accents (`Définition`/`définition`, `répondable`/`Répondable`/`repondable`, `Moyen`/`moyenne`).
4. **Conservation des exemples négatifs** : les 2 questions `Non répondable` (`CH1-Q018`, `CH1-Q024`) sont conservées comme cas de test d'abstention (elles pointent vers un passage existant du cours dont l'information demandée est absente).
5. **Gestion des classes rares de `type`** : `application` (1), `cause et solution` (1) et `procedure` (1) empêchant toute stratification brute, un regroupement sémantique documenté est appliqué uniquement dans le pipeline de classification.
