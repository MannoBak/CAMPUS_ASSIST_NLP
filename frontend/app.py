"""Interface conversationnelle Streamlit pour CAMPUS-ASSIST NLP (Section 18)."""

from __future__ import annotations

import streamlit as st

from api_client import APIError, answer, health, passages, stats

st.set_page_config(
    page_title="CAMPUS-ASSIST NLP",
    page_icon=":mortar_board:",
    layout="wide",
)

METHOD_LABELS = {
    "tfidf": "Recherche lexicale (TF-IDF)",
    "embeddings": "Recherche sémantique (Embeddings)",
    "hybrid": "Recherche hybride (TF-IDF + Embeddings RRF)",
}

WELCOME_MESSAGE = {
    "role": "assistant",
    "content": (
        "Bonjour ! Posez une question sur le cours de NLP. "
        "Je réponds uniquement à partir des passages indexés dans le corpus "
        "et m'abstiens si aucune source fiable n'est trouvée."
    ),
    "status": None,
    "method": None,
    "sources": [],
}


def init_session() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = [dict(WELCOME_MESSAGE)]


init_session()

# ============================================================
# BANDEAU PRINCIPAL & BARRE LATÉRALE
# ============================================================

st.title("CAMPUS-ASSIST NLP")
st.caption("Assistant pédagogique intelligent — Master 2 (Génie Informatique, option IA & Data Science)")

page = st.sidebar.radio("Navigation", ["Assistant", "Corpus", "À propos"])
phase = st.sidebar.selectbox("Mode de fonctionnement", ["NLP avancé", "Phase 1"])
method = st.sidebar.selectbox(
    "Moteur NLP actif",
    ["hybrid", "tfidf", "embeddings"],
    format_func=lambda m: METHOD_LABELS[m],
    disabled=(phase == "Phase 1"),
)

st.sidebar.divider()
st.sidebar.subheader("État du backend")
try:
    health_data = health()
    if health_data.get("status") == "ok":
        st.sidebar.success("API FastAPI disponible")
        try:
            st_data = stats()
            st.sidebar.caption(
                f"Corpus : {st_data.get('passages', 0)} passages | "
                f"{st_data.get('questions', 0)} questions"
            )
        except APIError:
            pass
    else:
        st.sidebar.warning("API joignable, état inattendu")
except APIError as exc:
    st.sidebar.error("API indisponible")
    st.sidebar.caption(str(exc))


# ============================================================
# PAGE 1 : ASSISTANT CONVERSATIONNEL
# ============================================================

if page == "Assistant":
    col_title, col_btn = st.columns([4, 1])
    with col_title:
        st.header("Poser une question")
        if phase == "Phase 1":
            st.info("Mode actif : Phase 1 (consultation uniquement — recherche NLP désactivée).")
        else:
            st.caption(f"Moteur actif : **{METHOD_LABELS[method]}**")
    with col_btn:
        st.write("")
        if st.button("Nouvelle conversation", use_container_width=True):
            st.session_state.messages = [dict(WELCOME_MESSAGE)]
            st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            status = msg.get("status")
            if status == "abstention":
                st.warning(msg["content"])
            else:
                st.write(msg["content"])

            if msg.get("method") and msg["role"] == "assistant":
                thr_txt = (
                    f" | Seuil calibré : {msg['threshold']:.2f}"
                    if msg.get("threshold") is not None
                    else ""
                )
                st.caption(f"Méthode : {METHOD_LABELS.get(msg['method'], msg['method'])}{thr_txt}")

            for src in msg.get("sources", []):
                score_val = src.get("score")
                score_txt = f" — score : {score_val:.4f}" if isinstance(score_val, (int, float)) else ""
                with st.expander(f"Source : {src.get('passage_id', '?')}{score_txt}"):
                    st.write(src.get("texte_extrait", ""))
                    st.caption(
                        f"Chapitre : {src.get('chapitre') or 'N/A'} | "
                        f"Section : {src.get('section') or 'N/A'} | "
                        f"Page PDF : {src.get('page_pdf') or 'N/A'}"
                    )

    question = st.chat_input("Posez votre question sur le cours de NLP...")
    if question is not None:
        if not question.strip():
            st.warning("Veuillez saisir une question non vide.")
        else:
            st.session_state.messages.append({
                "role": "user",
                "content": question.strip(),
                "status": None,
                "method": None,
                "sources": [],
            })

            if phase == "Phase 1":
                result = {
                    "content": "Recherche NLP non disponible en phase 1.",
                    "status": "phase_1",
                    "method": None,
                    "threshold": None,
                    "sources": [],
                }
            else:
                try:
                    data = answer(question.strip(), method=method, k=3)
                    result = {
                        "content": data.get("message", "Aucune réponse retournée."),
                        "status": data.get("status"),
                        "method": data.get("method", method),
                        "threshold": data.get("threshold"),
                        "sources": data.get("sources", []),
                    }
                except APIError as exc:
                    result = {
                        "content": f"Service indisponible : {exc}",
                        "status": "error",
                        "method": method,
                        "threshold": None,
                        "sources": [],
                    }

            st.session_state.messages.append({"role": "assistant", **result})
            st.rerun()


# ============================================================
# PAGE 2 : CORPUS
# ============================================================

elif page == "Corpus":
    st.header("Explorer le corpus")
    st.write("Passages exacts stockés dans SQLite et servis exclusivement via l'API FastAPI.")

    c1, c2, c3 = st.columns([1, 2, 1])
    with c1:
        chapitre = st.selectbox("Chapitre", ["Tous", "1", "2"])
    with c2:
        keyword = st.text_input("Filtrer par mot-clé, section ou ID", placeholder="Ex: tokenisation, BPE, CH1-P002")
    with c3:
        offset = st.number_input("Décalage", min_value=0, value=0, step=20)

    try:
        items = passages(limit=20, offset=int(offset), chapitre=chapitre, q=keyword)
        if not items:
            st.info("Aucun passage ne correspond à ces critères.")
        else:
            st.success(f"{len(items)} passage(s) affiché(s).")
            for item in items:
                with st.expander(f"{item['passage_id']} — Chapitre {item.get('chapitre') or '?'} (p. {item.get('page_pdf') or '?'})"):
                    st.write(item["texte_extrait"])
                    st.caption(
                        f"ID : {item['passage_id']} | "
                        f"Chapitre : {item.get('chapitre') or 'N/A'} | "
                        f"Section : {item.get('section') or 'N/A'} | "
                        f"Page PDF : {item.get('page_pdf') or 'N/A'}"
                    )
    except APIError as exc:
        st.error(f"Impossible de consulter le corpus : {exc}")


# ============================================================
# PAGE 3 : À PROPOS
# ============================================================

else:
    st.header("À propos de CAMPUS-ASSIST NLP")
    st.markdown(
        """
        **CAMPUS-ASSIST NLP** est un assistant pédagogique sourcé conçu dans le cadre du cours de
        Traitement Automatique du Langage Naturel (Master 2 / Fin de cycle Génie Informatique, option IA & Data Science).

        ### Architecture implémentée
        - **Frontend** : Streamlit (`frontend/app.py`) communiquant exclusivement par HTTP via `frontend/api_client.py`.
        - **Backend API** : FastAPI (`backend/main.py`) exposant `/health`, `/passages`, `/stats`, `POST /search` et `POST /answer`.
        - **Stockage** : SQLite relationnel (`passages`, `questions`, `historique`) reconstruit de façon idempotente depuis `data/Dataset_CAMPUS_ASSIST.csv`.
        - **Moteurs NLP** :
          1. **Recherche lexicale** : TF-IDF (unigrammes/bigrammes, pondération sous-linéaire).
          2. **Recherche sémantique** : `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
          3. **Recherche hybride** : fusion de rangs RRF (*Reciprocal Rank Fusion*) avec score de confiance calibré.
          4. **Classification de questions** : benchmark NB / LogReg / LinearSVC / MLP et fine-tuning `camembert-base`.
          5. **Réponse sûre** : extraction sourcée sans génération libre et abstention calibrée sur validation.

        ### Garanties d'intégrité et limites connues
        - Les réponses de référence (`reponse_reference`) ne sont **jamais** divulguées ni utilisées pour produire une réponse en production.
        - L'historique conversationnel de Streamlit est conservé uniquement en session navigateur.
        - Le corpus initial comporte 43 passages et 50 questions annotées (chapitres 1 et 2) : les scores doivent être interprétés en tenant compte de cette taille d'échantillon.
        - En cas d'abstention ou de doute, l'étudiant est invité à consulter le support de cours original ou l'enseignant.
        """
    )
