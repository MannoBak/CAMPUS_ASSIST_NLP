from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query
from backend.database import connect, initialize


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialise la base SQLite au démarrage de l'application."""
    initialize()
    yield


app = FastAPI(
    title="Campus Assist NLP",
    version="1.0",
    lifespan=lifespan,
)

@app.get("/health")
def health_check():
    with connect() as con:
        con.execute("SELECT 1").fetchone()
    return {"status": "ok"}

@app.get("/passages")
def list_passages(limit: int = Query(20, ge=1, le=100),
offset: int = Query(0, ge=0)):
    with connect() as con:
        rows = con.execute("""SELECT passage_id, chapitre, texte_extrait,
            page_pdf, section FROM passages ORDER BY passage_id
            LIMIT ? OFFSET ?""", (limit, offset)).fetchall()
        
    return [dict(r) for r in rows]

@app.get("/passages/{passage_id}")
def get_passage(passage_id: str):
    with connect() as con:
        row = con.execute("SELECT * FROM passages WHERE passage_id = ?",
        (passage_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Passage inconnu")
    
    return dict(row)

@app.get("/stats")
def stats():
    with connect() as con:
        p = con.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
        q = con.execute("SELECT COUNT(*) FROM questions").fetchone()[0]
    return {"passages": p, "questions": q}