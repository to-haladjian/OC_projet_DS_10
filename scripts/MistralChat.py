# scripts/MistralChat.py (RAG version)
"""Streamlit UI for the SportSee NBA assistant.

The UI is a thin layer: retrieval + generation live in utils/rag_chain.py so
the exact same chain is exercised by the app and by scripts/evaluate_ragas.py.
"""
import logging
import sys
from pathlib import Path

import streamlit as st

# Allow `streamlit run scripts/MistralChat.py`: add the project root to sys.path
# so the `utils` package resolves (Streamlit puts the script's own dir first).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from utils.config import APP_TITLE, MISTRAL_API_KEY, MODEL_NAME, NAME, SEARCH_K
    from utils.rag_chain import RAGChain
except ImportError as e:
    st.error(f"Erreur d'importation: {e}. Vérifiez la structure de vos dossiers et les fichiers dans 'utils'.")
    st.stop()

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(module)s - %(message)s')

if not MISTRAL_API_KEY:
    st.error("Erreur : Clé API Mistral non trouvée (MISTRAL_API_KEY). Veuillez la définir dans le fichier .env.")
    st.stop()


@st.cache_resource  # keep the chain (and its FAISS index) loaded for the session
def get_rag_chain():
    try:
        chain = RAGChain(k=SEARCH_K)
        if chain.vector_store.index is None or not chain.vector_store.document_chunks:
            st.error("L'index vectoriel ou les chunks n'ont pas pu être chargés.")
            st.warning("Assurez-vous d'avoir exécuté 'python scripts/indexer.py' après avoir placé vos fichiers dans le dossier 'inputs'.")
            return None
        logging.info(f"RAG chain ready ({chain.vector_store.index.ntotal} vectors).")
        return chain
    except Exception as e:
        st.error(f"Erreur lors de l'initialisation de la chaîne RAG : {e}")
        logging.exception("RAG chain initialization failed")
        return None


rag_chain = get_rag_chain()

# --- Conversation history ---
if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "assistant",
        "content": f"Bonjour ! Je suis votre analyste IA pour la {NAME}. Posez-moi vos questions sur les équipes, "
                   "les joueurs ou les statistiques, et je vous répondrai en me basant sur les données les plus récentes."
    }]

# --- UI ---
st.title(APP_TITLE)
st.caption(f"Assistant virtuel pour {NAME} | Modèle: {MODEL_NAME}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if prompt := st.chat_input(f"Posez votre question sur la {NAME}..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    if rag_chain is None:
        st.error("Le service de recherche de connaissances n'est pas disponible. Impossible de traiter votre demande.")
        st.stop()

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.text("...")

        try:
            result = rag_chain.answer(prompt)
            response_content = result.answer.answer
            message_placeholder.write(response_content)

            # Structured-output extras: cited sources and grounding flag
            if result.answer.sources:
                st.caption("Sources : " + ", ".join(result.answer.sources))
            if not result.answer.grounded:
                st.warning("⚠️ Réponse non fondée sur la base de connaissances (contexte insuffisant).")
        except Exception as e:
            logging.exception("RAG chain failed")
            response_content = "Je suis désolé, une erreur technique m'empêche de répondre. Veuillez réessayer plus tard."
            message_placeholder.write(response_content)
            st.caption(f"Détail technique : {e}")

    st.session_state.messages.append({"role": "assistant", "content": response_content})

st.markdown("---")
st.caption("Powered by Mistral AI & Faiss | Data-driven NBA Insights")
