from pathlib import Path
import sqlite3

DB=Path("database/campus_assist.db")

# Connexion à la base de données SQLite
def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn

# Initialisation
def initialize():
    with connect() as con:
        con.executescript("""
         CREATE TABLE IF NOT EXISTS passages (
             passage_id TEXT PRIMARY KEY, 
             chapitre TEXT,
             texte_extrait TEXT NOT NULL,
             page_pdf TEXT,
             section TEXT
            );
         
         CREATE TABLE IF NOT EXISTS questions (
             question_id TEXT PRIMARY KEY,
             question TEXT NOT NULL,
             reponse_reference TEXT,
             passage_id TEXT,
             type TEXT,
             difficulte TEXT,
             repondabilite TEXT,
             statut TEXT,
             FOREIGN KEY(passage_id) REFERENCES passages(passage_id)
            );
         
         CREATE TABLE IF NOT EXISTS historique (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question_saisie TEXT NOT NULL,
            date_saisie TEXT DEFAULT CURRENT_TIMESTAMP
            );                 
        """)
        
if __name__ == "__main__":
    initialize()