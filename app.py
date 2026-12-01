"""Streamlit chat for the French electricity data."""
import asyncio
import urllib.request
from uuid import uuid4
# Affichage des réponses, des traces et des dashboards dans Streamlit.
import streamlit as st

from agent import run_agent
from viz import dashboard_path

# set_page_config doit rester la première commande Streamlit.
st.set_page_config(page_title="ÉCO₂mix France", page_icon="⚡")
st.title("ÉCO₂mix France")
st.caption("Données électriques définitives de RTE · 2022–2024")


def ollama_disponible():
    """Vérifie en une seconde que le serveur Ollama répond."""
    try:
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1)
        return True
    except OSError:
        return False


if not ollama_disponible():
    st.sidebar.warning("Ollama est indisponible. Les questions reconnues par les règles "
                       "fonctionnent, les autres échoueront. Lancer `ollama serve`.")

use_memory = st.sidebar.toggle("Mémoire conversationnelle", value=True)
st.sidebar.caption("L’historique reste affiché même quand la mémoire est désactivée.")
reset = st.sidebar.button("Nouvelle conversation")
# La liste conversation sert à réafficher le chat à chaque réexécution de Streamlit.
if "conversation" not in st.session_state or reset:
    st.session_state.conversation = []
# Un nouvel identifiant isole le contexte de l'agent quand on change de conversation ou de mode.
if reset or st.session_state.get("previous_memory") != use_memory:
    st.session_state.thread_id = uuid4().hex
st.session_state.previous_memory = use_memory

# Débuts des messages d'erreur renvoyés par agent.py et par le serveur MCP.
ERREURS = ("Ollama indisponible", "Échec", "Erreur de lecture")


def show_reply(answer, steps):
    if answer.startswith(ERREURS):
        st.error(answer)
    else:
        st.markdown(answer)
    if steps:
        with st.expander("Appels d’outils"):
            for step in steps:
                st.text(step["outil"])
                if step.get("paramètres"):
                    # Les paramètres réellement utilisés sont consultables au format JSON.
                    st.json(step["paramètres"], expanded=False)
                st.code(step["sortie"], language=None)
    for step in steps:
        if step["outil"] == "make_dashboard":
            path = dashboard_path(step["sortie"])
            if path:
                if path.is_file():
                    # L'iframe intègre le HTML Plotly interactif dans le message du chat.
                    st.iframe(path, height=680, alt="Tableau de bord ÉCO₂mix à deux graphiques")
                else:
                    st.error("Le fichier HTML de ce tableau de bord est introuvable.")


for question, answer, steps in st.session_state.conversation:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        show_reply(answer, steps)

if question := st.chat_input("Ex. Affiche le dashboard électrique de 2024"):
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Analyse en cours…"):
            # L’historique d’affichage n’entre jamais dans cet appel.
            try:
                answer, steps = asyncio.run(
                    run_agent(question, st.session_state.thread_id, use_memory=use_memory)
                )
            except Exception as error:
                answer, steps = f"Échec inattendu de l’agent : {error}", []
        show_reply(answer, steps)
    st.session_state.conversation.append((question, answer, steps))
