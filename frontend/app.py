
# frontend/app.py

import requests
import streamlit as st


# =====================================================
# CONFIGURATION
# =====================================================

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="CAMPUS-ASSIST NLP",
    page_icon="🎓",
    layout="wide"
)


# =====================================================
# FONCTION DE COMMUNICATION AVEC FASTAPI
# =====================================================

def fetch_api(path, params=None):
    """
    Effectue une requête GET vers l'API FastAPI.

    Retourne les données JSON si la requête réussit.
    Retourne None si l'API est indisponible ou si une
    erreur HTTP survient.
    """

    try:
        response = requests.get(
            f"{API_URL}{path}",
            params=params,
            timeout=5
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.ConnectionError:
        st.error(
            "Impossible de contacter le serveur FastAPI. "
            "Vérifiez que le backend est démarré."
        )

    except requests.exceptions.Timeout:
        st.error(
            "Le serveur met trop de temps à répondre. "
            "Veuillez réessayer."
        )

    except requests.exceptions.HTTPError as exc:
        st.error(f"Erreur HTTP : {exc}")

    except requests.exceptions.RequestException as exc:
        st.error(f"Erreur de communication : {exc}")

    return None


# =====================================================
# EN-TÊTE DE L'APPLICATION
# =====================================================

st.title("🎓 CAMPUS-ASSIST NLP")

st.caption(
    "Assistant pédagogique intelligent basé sur "
    "un corpus de cours annoté."
)

st.divider()


# =====================================================
# NAVIGATION
# =====================================================

page = st.sidebar.radio(
    "Navigation",
    [
        "Assistant",
        "Corpus",
        "À propos"
    ]
)


# =====================================================
# PAGE 1 : ASSISTANT
# =====================================================

if page == "Assistant":

    st.header("💬 Assistant pédagogique")

    st.write(
        "Posez une question concernant le contenu "
        "de votre cours."
    )

    with st.form("question_form"):

        question = st.text_input(
            "Votre question",
            placeholder="Exemple : Qu'est-ce que la tokenisation ?"
        )

        submitted = st.form_submit_button("Rechercher")

    if submitted:

        if not question.strip():

            st.warning("Veuillez saisir une question.")

        else:

            st.info(
                "Recherche NLP non disponible en phase 1."
            )

            st.caption(
                "Votre question a été saisie, "
                "mais aucun calcul de réponse n'est effectué."
            )


# =====================================================
# PAGE 2 : CORPUS
# =====================================================

elif page == "Corpus":

    st.header("📚 Exploration du corpus")

    st.write(
        "Consultez les extraits du cours enregistrés "
        "dans la base de données."
    )

    # Pagination
    offset = st.number_input(
        "Décalage des résultats",
        min_value=0,
        value=0,
        step=20
    )

    # Récupération des passages depuis l'API
    passages = fetch_api(
        "/passages",
        params={
            "limit": 20,
            "offset": int(offset)
        }
    )

    if passages is not None:

        if len(passages) == 0:

            st.info("Aucun passage disponible.")

        else:

            st.success(
                f"{len(passages)} passage(s) affiché(s)."
            )

            for passage in passages:

                with st.container(border=True):

                    st.subheader(
                        f"Passage : {passage['passage_id']}"
                    )

                    st.write(
                        passage["texte_extrait"]
                    )

                    st.caption(
                        f"Chapitre : {passage.get('chapitre') or 'Non renseigné'}"
                        f" | Section : {passage.get('section') or 'Non renseignée'}"
                        f" | Page PDF : {passage.get('page_pdf') or 'Non renseignée'}"
                    )


# =====================================================
# PAGE 3 : À PROPOS
# =====================================================

elif page == "À propos":

    st.header("ℹ️ À propos de CAMPUS-ASSIST NLP")

    st.write(
        """
        **CAMPUS-ASSIST NLP** est un projet d'assistant
        pédagogique qui vise à faciliter l'accès aux
        connaissances contenues dans les supports de cours.

        Le système doit permettre de retrouver les passages
        pertinents pour une question et, dans les phases
        avancées, de produire des réponses justifiées
        par les sources du cours.
        """
    )

    st.subheader("Objectifs du projet")

    st.markdown(
        """
        - Organiser et exploiter un corpus pédagogique annoté.
        - Développer une API avec FastAPI.
        - Construire un moteur de recherche documentaire.
        - Explorer les techniques de traitement automatique
          du langage naturel.
        - Produire des réponses fondées sur les sources.
        """
    )

    st.subheader("État d'avancement")

    st.info(
        "Phase 1 : base SQLite, API FastAPI et interface Streamlit."
    )

    st.caption(
        "Les fonctionnalités de recherche NLP seront intégrées "
        "dans les phases suivantes."
    )

    # Vérification de l'API
    st.subheader("État du backend")

    health = fetch_api("/health")

    if health is not None and health.get("status") == "ok":

        st.success("API FastAPI opérationnelle.")

    elif health is not None:

        st.warning("L'API répond, mais son état est inattendu.")
