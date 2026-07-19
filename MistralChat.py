# MistralChat.py (RAG version)
import streamlit as st
import logging
from mistralai.client import Mistral

# --- Project imports ---
try:
    from utils.config import (
        MISTRAL_API_KEY, MODEL_NAME, SEARCH_K,
        APP_TITLE, NAME
    )
    from utils.vector_store import VectorStoreManager
except ImportError as e:
    st.error(f"Erreur d'importation: {e}. Vérifiez la structure de vos dossiers et les fichiers dans 'utils'.")
    st.stop()


# --- Logging setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(module)s - %(message)s')

# --- Mistral API client ---
api_key = MISTRAL_API_KEY
model = MODEL_NAME

if not api_key:
    st.error("Erreur : Clé API Mistral non trouvée (MISTRAL_API_KEY). Veuillez la définir dans le fichier .env.")
    st.stop()

try:
    client = Mistral(api_key=api_key)
    logging.info("Mistral client initialized.")
except Exception as e:
    st.error(f"Erreur lors de l'initialisation du client Mistral : {e}")
    logging.exception("Mistral client initialization failed")
    st.stop()

# --- Vector store loading (cached across reruns) ---
@st.cache_resource  # keep the manager in memory for the session
def get_vector_store_manager():
    logging.info("Loading the VectorStoreManager...")
    try:
        manager = VectorStoreManager()
        # The constructor only loads existing files; check it actually did.
        if manager.index is None or not manager.document_chunks:
            st.error("L'index vectoriel ou les chunks n'ont pas pu être chargés.")
            st.warning("Assurez-vous d'avoir exécuté 'python indexer.py' après avoir placé vos fichiers dans le dossier 'inputs'.")
            logging.error("FAISS index or chunks not found/loaded by VectorStoreManager.")
            return None
        logging.info(f"VectorStoreManager loaded ({manager.index.ntotal} vectors).")
        return manager
    except FileNotFoundError:
        st.error("Fichiers d'index ou de chunks non trouvés.")
        st.warning("Veuillez exécuter 'python indexer.py' pour créer la base de connaissances.")
        logging.error("FileNotFoundError while initializing VectorStoreManager.")
        return None
    except Exception as e:
        st.error(f"Erreur inattendue lors du chargement du VectorStoreManager: {e}")
        logging.exception("VectorStoreManager loading failed")
        return None

vector_store_manager = get_vector_store_manager()

# --- RAG system prompt ---
SYSTEM_PROMPT = f"""Tu es 'NBA Analyst AI', un assistant expert sur la ligue de basketball NBA.
Ta mission est de répondre aux questions des fans en animant le débat.

---
{{context_str}}
---

QUESTION DU FAN:
{{question}}

RÉPONSE DE L'ANALYSTE NBA:"""


# --- Conversation history ---
if "messages" not in st.session_state:
    # Initial greeting message
    st.session_state.messages = [{"role": "assistant", "content": f"Bonjour ! Je suis votre analyste IA pour la {NAME}. Posez-moi vos questions sur les équipes, les joueurs ou les statistiques, et je vous répondrai en me basant sur les données les plus récentes."}]

# --- Helpers ---

def generer_reponse(prompt_messages: list[dict]) -> str:
    """Send the (context-augmented) prompt to the Mistral chat API."""
    if not prompt_messages:
        logging.warning("Attempted to generate a response from an empty prompt.")
        return "Je ne peux pas traiter une demande vide."
    try:
        logging.info(f"Calling Mistral model '{model}' with {len(prompt_messages)} message(s).")
        response = client.chat.complete(
            model=model,
            messages=prompt_messages,
            temperature=0.1,  # low temperature: factual answers grounded in the context
        )
        if response.choices and len(response.choices) > 0:
            logging.info("Response received from the Mistral API.")
            return response.choices[0].message.content
        else:
            logging.warning("The API returned no valid choice.")
            return "Désolé, je n'ai pas pu générer de réponse valide pour le moment."
    except Exception as e:
        st.error(f"Erreur lors de l'appel à l'API Mistral: {e}")
        logging.exception("Mistral API error during chat.complete")
        return "Je suis désolé, une erreur technique m'empêche de répondre. Veuillez réessayer plus tard."

# --- Streamlit UI ---
st.title(APP_TITLE)
st.caption(f"Assistant virtuel pour {NAME} | Modèle: {model}")

# Render the conversation history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# User input box
if prompt := st.chat_input(f"Posez votre question sur la {NAME}..."):
    # 1. Store and display the user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    # === RAG logic ===

    # 2. Make sure the vector store is available
    if vector_store_manager is None:
        st.error("Le service de recherche de connaissances n'est pas disponible. Impossible de traiter votre demande.")
        logging.error("VectorStoreManager unavailable for search.")
        st.stop()

    # 3. Retrieve context from the vector store
    try:
        logging.info(f"Retrieving context for the question: '{prompt}' with k={SEARCH_K}")
        search_results = vector_store_manager.search(prompt, k=SEARCH_K)
        logging.info(f"{len(search_results)} chunks retrieved from the vector store.")
    except Exception as e:
        st.error(f"Une erreur est survenue lors de la recherche d'informations pertinentes: {e}")
        logging.exception(f"Error during vector_store_manager.search for query: {prompt}")
        search_results = []  # continue without context if retrieval fails

    # 4. Format the retrieved chunks for the LLM prompt
    context_str = "\n\n---\n\n".join([
        f"Source: {res['metadata'].get('source', 'Inconnue')} (Score: {res['score']:.1f}%)\nContenu: {res['text']}"
        for res in search_results
    ])

    if not search_results:
        context_str = "Aucune information pertinente trouvée dans la base de connaissances pour cette question."
        logging.warning(f"No context found for query: {prompt}")

    # 5. Build the final prompt from the RAG system prompt template
    final_prompt_for_llm = SYSTEM_PROMPT.format(context_str=context_str, question=prompt)

    # A single structured user message works well with Mistral models
    messages_for_api = [
        {"role": "user", "content": final_prompt_for_llm}
    ]

    # === End of RAG logic ===

    # 6. Generate and display the assistant answer
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        message_placeholder.text("...")  # simple typing indicator

        response_content = generer_reponse(messages_for_api)

        message_placeholder.write(response_content)

    # 7. Append the assistant answer to the history
    st.session_state.messages.append({"role": "assistant", "content": response_content})

# Footer
st.markdown("---")
st.caption("Powered by Mistral AI & Faiss | Data-driven NBA Insights")
