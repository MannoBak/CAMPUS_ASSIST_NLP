"""API FastAPI pour CAMPUS-ASSIST NLP (Phase 1 + Phase 7 /search & /answer)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

import backend.database as database
from nlp.qa_pipeline import GroundedAnswerEngine

_ENGINE_CACHE: dict[tuple[str, int], GroundedAnswerEngine] = {}


class SearchRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question posée sur le cours")
    k: int = Field(5, ge=1, le=20, description="Nombre de passages à retourner")
    method: Literal["tfidf", "embeddings", "hybrid"] = Field(
        "tfidf",
        description="Moteur de recherche NLP actif",
    )

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("La question ne peut pas être vide.")
        return value.strip()


class AnswerRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question posée à l'assistant")
    method: Literal["tfidf", "embeddings", "hybrid"] = Field(
        "tfidf",
        description="Moteur de recherche NLP actif",
    )
    k: int = Field(3, ge=1, le=10, description="Nombre maximal de sources évaluées")

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("La question ne peut pas être vide.")
        return value.strip()


class PassageSource(BaseModel):
    passage_id: str
    chapitre: str | None = None
    section: str | None = None
    page_pdf: str | None = None
    texte_extrait: str
    score: float


class SearchResponse(BaseModel):
    method: str
    results: list[PassageSource]


class AnswerResponse(BaseModel):
    status: Literal["passage_retrouve", "abstention"]
    message: str
    method: str
    threshold: float
    sources: list[PassageSource]


def get_engine() -> GroundedAnswerEngine:
    """Construit ou réutilise le moteur NLP indexé sur la base SQLite active."""
    with database.connect() as con:
        rows = con.execute(
            """
            SELECT passage_id, chapitre, texte_extrait, page_pdf, section
            FROM passages
            WHERE texte_extrait IS NOT NULL AND TRIM(texte_extrait) != ''
            ORDER BY passage_id
            """
        ).fetchall()

    passages = [dict(r) for r in rows]
    if not passages:
        raise HTTPException(
            status_code=503,
            detail="Corpus vide : importez les passages avant de lancer une recherche NLP.",
        )

    cache_key = (str(database.DB), len(passages))
    engine = _ENGINE_CACHE.get(cache_key)
    if engine is None:
        engine = GroundedAnswerEngine(passages, enable_semantic=True)
        _ENGINE_CACHE[cache_key] = engine
    return engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialise la base SQLite au démarrage de l'application."""
    database.initialize()
    yield


app = FastAPI(
    title="Campus Assist NLP",
    version="2.0",
    description="API pédagogique sourcée : consultation SQLite, recherche TF-IDF/Embeddings/Hybride et réponse avec abstention.",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    with database.connect() as con:
        con.execute("SELECT 1").fetchone()
    return {"status": "ok"}


@app.get("/passages")
def list_passages(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    chapitre: str | None = Query(None, description="Filtrer par chapitre"),
    q: str | None = Query(None, description="Filtrer par mot-clé dans le texte ou l'identifiant"),
):
    conditions = []
    params: list[object] = []

    if chapitre and chapitre.strip():
        conditions.append("chapitre = ?")
        params.append(chapitre.strip())

    if q and q.strip():
        like = f"%{q.strip()}%"
        conditions.append("(texte_extrait LIKE ? OR passage_id LIKE ? OR section LIKE ?)")
        params.extend([like, like, like])

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = (
        f"SELECT passage_id, chapitre, texte_extrait, page_pdf, section "
        f"FROM passages {where_clause} ORDER BY passage_id LIMIT ? OFFSET ?"
    )
    params.extend([limit, offset])

    with database.connect() as con:
        rows = con.execute(sql, tuple(params)).fetchall()

    return [dict(r) for r in rows]


@app.get("/passages/{passage_id}")
def get_passage(passage_id: str):
    with database.connect() as con:
        row = con.execute(
            "SELECT * FROM passages WHERE passage_id = ?",
            (passage_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Passage inconnu")

    return dict(row)


@app.get("/stats")
def stats():
    with database.connect() as con:
        p = con.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
        q = con.execute("SELECT COUNT(*) FROM questions").fetchone()[0]
    return {"passages": p, "questions": q}


@app.post("/search", response_model=SearchResponse)
def search_passages(payload: SearchRequest):
    """Recherche les k passages les plus pertinents selon le moteur NLP choisi."""
    engine = get_engine()
    try:
        hits = engine.search(payload.question, method=payload.method, k=payload.k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    formatted = [
        PassageSource(
            passage_id=h["passage_id"],
            chapitre=h.get("chapitre"),
            section=h.get("section"),
            page_pdf=h.get("page_pdf"),
            texte_extrait=h["texte_extrait"],
            score=round(float(h.get("confidence_score", h["score"])), 4),
        )
        for h in hits
    ]
    return SearchResponse(method=payload.method, results=formatted)


@app.post("/answer", response_model=AnswerResponse)
def answer_question(payload: AnswerRequest):
    """Retourne une réponse extractive fondée sur les sources ou une abstention calibrée."""
    engine = get_engine()
    try:
        result = engine.answer(payload.question, method=payload.method, k=payload.k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    with database.connect() as con:
        con.execute(
            "INSERT INTO historique (question_saisie) VALUES (?)",
            (payload.question,),
        )
        con.commit()

    return AnswerResponse(**result)
