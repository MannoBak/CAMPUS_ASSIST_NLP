"""Phase 7 : Chaîne de réponse extractive sourcée et abstention calibrée."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

from nlp.preprocess import tokenize
from nlp.retrieval_tfidf import TfidfRetriever
from nlp.utils import DEFAULT_DB_PATH, ROOT_DIR, normalize_repondabilite

CALIBRATION_PATH = ROOT_DIR / "reports" / "phase7_calibration.json"

# Seuils initiaux conservateurs (remplacés automatiquement par phase7_calibration.json si présent)
DEFAULT_THRESHOLDS = {
    "tfidf": 0.12,
    "embeddings": 0.42,
    "hybrid": 0.35,
}


def load_calibrated_thresholds() -> dict[str, float]:
    """Charge les seuils calibrés sur validation s'ils existent."""
    thresholds = dict(DEFAULT_THRESHOLDS)
    if CALIBRATION_PATH.exists():
        try:
            data = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
            for method, val in data.get("recommended_thresholds", {}).items():
                if method in thresholds and isinstance(val, (int, float)):
                    thresholds[method] = float(val)
        except Exception:
            pass
    return thresholds


def split_sentences(text: str) -> list[str]:
    """Découpe prudemment un passage en phrases lisibles."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ0-9«(])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def extract_best_snippet(question: str, passage_text: str, max_sentences: int = 2) -> str:
    """Sélectionne les phrases les plus pertinentes du passage sans génération libre."""
    sentences = split_sentences(passage_text)
    if len(sentences) <= max_sentences:
        return passage_text.strip()

    q_tokens = set(tokenize(question))
    if not q_tokens:
        return " ".join(sentences[:max_sentences])

    scored = []
    for idx, sent in enumerate(sentences):
        s_tokens = set(tokenize(sent))
        overlap = len(q_tokens & s_tokens) / max(len(q_tokens), 1)
        # Léger bonus aux premières phrases (souvent définitoires) en cas d'égalité
        scored.append((overlap + (0.02 if idx == 0 else 0.0), idx, sent))

    top = sorted(scored, key=lambda x: x[0], reverse=True)[:max_sentences]
    top_ordered = sorted(top, key=lambda x: x[1])
    return " ".join(item[2] for item in top_ordered)


def load_passages_from_db(db_path: Path = DEFAULT_DB_PATH) -> list[dict]:
    """Charge uniquement la table passages (jamais reponse_reference)."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT passage_id, chapitre, texte_extrait, page_pdf, section
            FROM passages
            WHERE texte_extrait IS NOT NULL AND TRIM(texte_extrait) != ''
            ORDER BY passage_id
            """
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


class GroundedAnswerEngine:
    """Orchestre recherche (TF-IDF / Embeddings / Hybride), filtrage et abstention."""

    def __init__(self, passages: list[dict], enable_semantic: bool = True):
        if not passages:
            raise ValueError("Aucun passage disponible pour initialiser le moteur.")
        self.passages = passages
        self.thresholds = load_calibrated_thresholds()
        self.tfidf = TfidfRetriever(ngram_range=(1, 2), sublinear_tf=True).fit(passages)
        self._semantic = None
        self._hybrid = None
        self._semantic_enabled = enable_semantic

    def _get_semantic(self):
        if not self._semantic_enabled:
            raise RuntimeError("Moteur sémantique désactivé.")
        if self._semantic is None:
            from nlp.retrieval_semantic import DEFAULT_SEMANTIC_MODEL, SemanticRetriever

            self._semantic = SemanticRetriever(DEFAULT_SEMANTIC_MODEL).fit(self.passages)
        return self._semantic

    def _get_hybrid(self):
        if self._hybrid is None:
            from nlp.retrieval_hybrid import HybridRetriever

            sem = self._get_semantic()
            self._hybrid = HybridRetriever(
                tfidf_retriever=self.tfidf,
                semantic_retriever=sem,
            ).fit(self.passages)
        return self._hybrid

    def get_retriever(self, method: str):
        if method == "tfidf":
            return self.tfidf
        if method == "embeddings":
            return self._get_semantic()
        if method == "hybrid":
            return self._get_hybrid()
        raise ValueError(f"Méthode inconnue : {method}. Choix valides : tfidf, embeddings, hybrid.")

    def search(self, question: str, method: str = "tfidf", k: int = 5) -> list[dict]:
        """Retourne les k passages classés par le moteur choisi."""
        retriever = self.get_retriever(method)
        return retriever.search(question, k=k)

    def answer(
        self,
        question: str,
        method: str = "tfidf",
        k: int = 3,
        threshold: float | None = None,
    ) -> dict:
        """Produit une réponse extractive sourcée ou une abstention explicite."""
        if not isinstance(question, str) or not question.strip():
            return {
                "status": "abstention",
                "message": "Veuillez saisir une question non vide.",
                "method": method,
                "threshold": threshold if threshold is not None else self.thresholds.get(method, 0.15),
                "sources": [],
            }

        used_threshold = float(
            threshold if threshold is not None else self.thresholds.get(method, 0.15)
        )
        hits = self.search(question, method=method, k=k)
        top_confidence = (
            float(hits[0].get("confidence_score", hits[0]["score"])) if hits else 0.0
        )

        if not hits or top_confidence < used_threshold:
            return {
                "status": "abstention",
                "message": (
                    "Abstention : aucun passage du cours ne dépasse le seuil de confiance "
                    f"calibré ({used_threshold:.2f}) pour la méthode '{method}'. "
                    "Veuillez reformuler ou consulter directement le support de cours."
                ),
                "method": method,
                "threshold": used_threshold,
                "sources": [],
            }

        best = hits[0]
        snippet = extract_best_snippet(question, best["texte_extrait"], max_sentences=2)
        sources = [
            {
                "passage_id": h["passage_id"],
                "chapitre": h.get("chapitre"),
                "section": h.get("section"),
                "page_pdf": h.get("page_pdf"),
                "texte_extrait": h["texte_extrait"],
                "score": round(float(h.get("confidence_score", h["score"])), 4),
            }
            for h in hits
            if float(h.get("confidence_score", h["score"])) >= used_threshold * 0.75
            or h["passage_id"] == best["passage_id"]
        ]

        return {
            "status": "passage_retrouve",
            "message": (
                f"D'après le passage **{best['passage_id']}** "
                f"(Chapitre {best.get('chapitre') or '?'}, Section {best.get('section') or '?'}, "
                f"Page {best.get('page_pdf') or '?'}) :\n\n{snippet}"
            ),
            "method": method,
            "threshold": used_threshold,
            "sources": sources,
        }


def calibrate_and_evaluate_abstention(
    engine: GroundedAnswerEngine,
    eval_path: Path = ROOT_DIR / "data" / "evaluation_retrieval.json",
) -> dict:
    """Calibre les seuils sur split=='val' uniquement puis vérifie H4 sur split=='test'."""
    examples = json.loads(eval_path.read_text(encoding="utf-8"))
    val_set = [e for e in examples if e.get("split") == "val"]
    test_set = [e for e in examples if e.get("split") == "test"]

    recommended = {}
    val_details = {}
    test_eval = {}

    candidate_grids = {
        "tfidf": [round(0.08 + 0.01 * i, 2) for i in range(12)],
        "embeddings": [round(0.32 + 0.03 * i, 2) for i in range(11)],
        "hybrid": [round(0.28 + 0.03 * i, 2) for i in range(12)],
    }

    for method, grid in candidate_grids.items():
        # Pré-calcul des scores sur val
        val_records = []
        for ex in val_set:
            hits = engine.search(ex["question"], method=method, k=3)
            top_score = float(hits[0].get("confidence_score", hits[0]["score"])) if hits else 0.0
            top_pid = hits[0]["passage_id"] if hits else None
            is_ans = normalize_repondabilite(ex.get("repondabilite")) == "repondable"
            cat = ex.get("category", "")
            val_records.append((is_ans, cat, top_score, top_pid, set(ex.get("passage_ids_pertinents", []))))

        # Calibre le seuil sur la séparation répondables vs hors_corpus (les pièges lexicaux
        # du domaine étant analysés séparément car ils exigent une vérification NLI/extractive)
        best_thr = DEFAULT_THRESHOLDS[method]
        best_obj = -1.0
        for thr in grid:
            tp_ans = sum(1 for is_a, _, sc, pid, rel in val_records if is_a and sc >= thr and pid in rel)
            cov_ans = sum(1 for is_a, _, sc, _, _ in val_records if is_a and sc >= thr)
            n_ans = sum(1 for is_a, _, _, _, _ in val_records if is_a)
            tn_out = sum(1 for is_a, cat, sc, _, _ in val_records if not is_a and cat == "hors_corpus" and sc < thr)
            n_out = sum(1 for is_a, cat, _, _, _ in val_records if not is_a and cat == "hors_corpus")
            rec_ans = (0.6 * tp_ans + 0.4 * cov_ans) / max(n_ans, 1)
            spec_out = tn_out / max(n_out, 1)
            obj = 0.55 * rec_ans + 0.45 * spec_out
            if obj > best_obj:
                best_obj = obj
                best_thr = thr

        recommended[method] = best_thr
        val_details[method] = {"best_val_objective": round(best_obj, 4), "threshold": best_thr}

        # Évaluation finale unique sur split=='test'
        ans_total = ans_answered = ans_correct_top1 = 0
        non_total = non_abstained = non_false_positive = 0
        for ex in test_set:
            res = engine.answer(ex["question"], method=method, k=3, threshold=best_thr)
            is_ans = normalize_repondabilite(ex.get("repondabilite")) == "repondable"
            if is_ans:
                ans_total += 1
                if res["status"] == "passage_retrouve":
                    ans_answered += 1
                    if res["sources"] and res["sources"][0]["passage_id"] in set(ex.get("passage_ids_pertinents", [])):
                        ans_correct_top1 += 1
            else:
                non_total += 1
                if res["status"] == "abstention":
                    non_abstained += 1
                else:
                    non_false_positive += 1

        test_eval[method] = {
            "threshold": best_thr,
            "answerable_total": ans_total,
            "answerable_coverage": round(ans_answered / max(ans_total, 1), 4),
            "answerable_top1_precision_when_answered": round(ans_correct_top1 / max(ans_answered, 1), 4),
            "non_answerable_total": non_total,
            "non_answerable_abstention_rate": round(non_abstained / max(non_total, 1), 4),
            "false_positive_on_non_answerable": non_false_positive,
        }

    payload = {
        "recommended_thresholds": recommended,
        "validation_calibration": val_details,
        "test_abstention_evaluation": test_eval,
    }
    CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    CALIBRATION_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    passages = load_passages_from_db()
    eng = GroundedAnswerEngine(passages, enable_semantic=True)
    cal = calibrate_and_evaluate_abstention(eng)
    print("=== CALIBRAGE & ÉVALUATION ABSTENTION (PHASE 7 / H4) ===")
    print("Seuils recommandés (val):", cal["recommended_thresholds"])
    for m, stats in cal["test_abstention_evaluation"].items():
        print(f"[{m}] {stats}")
