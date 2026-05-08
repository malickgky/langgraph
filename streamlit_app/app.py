"""
=======================================================================
PARTIE 2 – Interface Web Streamlit pour l'Agentic RAG Chatbot
=======================================================================
Lancement : streamlit run streamlit_app/app.py
=======================================================================
"""

import os
import sys
import time
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv

# Ajouter le répertoire parent au path Python
sys.path.insert(0, str(Path(__file__).parent.parent))
load_dotenv()

# ─────────────────────────────────────────────────
# CONFIGURATION DE LA PAGE
# ─────────────────────────────────────────────────

st.set_page_config(
    page_title="Agentic RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────
# CSS PERSONNALISÉ
# ─────────────────────────────────────────────────

st.markdown("""
<style>
    /* Thème principal */
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        text-align: center;
    }
    .main-header h1 { color: #e94560; margin: 0; font-size: 2.2rem; }
    .main-header p  { color: #a8b2d8; margin: 0.5rem 0 0; }

    /* Badges de métadonnées */
    .meta-badge {
        display: inline-block;
        background: #1e3a5f;
        color: #64b5f6;
        border: 1px solid #1565c0;
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 0.78rem;
        margin: 2px 4px;
    }
    .meta-badge.route   { background: #1b2838; color: #4caf50; border-color: #2e7d32; }
    .meta-badge.source  { background: #1a1a2e; color: #ff9800; border-color: #e65100; }
    .meta-badge.iter    { background: #2d1b33; color: #ce93d8; border-color: #7b1fa2; }

    /* Boîte de sources */
    .sources-box {
        background: #0d1117;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin-top: 0.5rem;
        font-size: 0.82rem;
        color: #8b949e;
    }

    /* Indicateur de statut */
    .status-indicator {
        display: flex;
        align-items: center;
        gap: 8px;
        padding: 8px 14px;
        background: #161b22;
        border-radius: 20px;
        font-size: 0.82rem;
    }
    .dot-green  { width: 8px; height: 8px; background: #3fb950; border-radius: 50%; }
    .dot-orange { width: 8px; height: 8px; background: #d29922; border-radius: 50%; }

    /* Boutons sidebar */
    .stButton > button {
        width: 100%;
        border-radius: 8px;
        border: 1px solid #30363d;
        background: #161b22;
        color: #c9d1d9;
        transition: all 0.2s;
    }
    .stButton > button:hover { background: #21262d; border-color: #58a6ff; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────
# INITIALISATION DU GRAPHE (mise en cache)
# ─────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_graph():
    """Charge le graphe RAG une seule fois (mis en cache par Streamlit)."""
    try:
        from part2_agentic_rag.graph import build_rag_graph
        return build_rag_graph(with_memory=True), None
    except Exception as e:
        return None, str(e)


# ─────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙ Configuration")

    # Statut du système
    api_key = os.getenv("OPENAI_API_KEY", "")
    if api_key and api_key != "your_openai_api_key_here":
        st.markdown(
            '<div class="status-indicator"><div class="dot-green"></div> API OpenAI connectée</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="status-indicator"><div class="dot-orange"></div> Clé API manquante</div>',
            unsafe_allow_html=True
        )
        st.warning("Ajoutez votre clé OpenAI dans le fichier `.env`")

    st.divider()

    # Paramètres
    st.markdown("### 🔧 Paramètres")

    max_iterations = st.slider(
        "Itérations max",
        min_value=1, max_value=5, value=3,
        help="Nombre maximum de tentatives de correction de la réponse"
    )

    show_metadata = st.toggle(
        "Afficher les métadonnées",
        value=True,
        help="Route utilisée, sources, nombre d'itérations"
    )

    st.divider()

    # Ingestion de documents
    st.markdown("### 📁 Documents")

    uploaded_files = st.file_uploader(
        "Ajouter des PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help="Vos PDFs seront indexés dans le vectorstore"
    )

    if uploaded_files:
        if st.button("📥 Indexer les documents"):
            with st.spinner("Indexation en cours…"):
                try:
                    import tempfile
                    from langchain_community.document_loaders import PyPDFLoader
                    from part2_agentic_rag.ingestion import create_vectorstore

                    all_docs = []
                    for file in uploaded_files:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                            tmp.write(file.read())
                            loader = PyPDFLoader(tmp.name)
                            all_docs.extend(loader.load())
                    
                    create_vectorstore(all_docs)
                    st.cache_resource.clear()  # Recharger le graphe
                    st.success(f"✅ {len(all_docs)} page(s) indexée(s) !")
                    st.rerun()
                except Exception as e:
                    st.error(f"Erreur : {e}")

    url_input = st.text_input(
        "Indexer une URL",
        placeholder="https://example.com/article",
        help="Indexe le contenu d'une page web"
    )

    if url_input and st.button("🌐 Indexer l'URL"):
        with st.spinner("Chargement de l'URL…"):
            try:
                from part2_agentic_rag.ingestion import load_from_urls, create_vectorstore
                docs = load_from_urls([url_input])
                if docs:
                    create_vectorstore(docs)
                    st.cache_resource.clear()
                    st.success(f"✅ {len(docs)} page(s) indexée(s) !")
                    st.rerun()
                else:
                    st.warning("Aucun contenu récupéré.")
            except Exception as e:
                st.error(f"Erreur : {e}")

    st.divider()

    # Actions
    st.markdown("### 🗑 Actions")
    if st.button("Effacer la conversation"):
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()

    if st.button("Exemples de questions"):
        st.session_state.show_examples = True
        st.rerun()

    st.divider()
    st.markdown(
        "<small style='color:#666'>LangGraph + Streamlit<br>Agentic RAG Demo</small>",
        unsafe_allow_html=True
    )


# ─────────────────────────────────────────────────
# EN-TÊTE PRINCIPAL
# ─────────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>🤖 Agentic RAG Chatbot</h1>
    <p>Propulsé par LangGraph · Routing intelligent · Auto-correction</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────
# INITIALISATION DE L'ÉTAT DE SESSION
# ─────────────────────────────────────────────────

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "thread_id" not in st.session_state:
    import uuid
    st.session_state.thread_id = str(uuid.uuid4())

if "show_examples" not in st.session_state:
    st.session_state.show_examples = False


# ─────────────────────────────────────────────────
# CHARGEMENT DU GRAPHE
# ─────────────────────────────────────────────────

with st.spinner("🔧 Initialisation du graphe RAG…"):
    graph, error = load_graph()

if error:
    st.error(f"❌ Erreur lors du chargement du graphe : {error}")
    st.info("Vérifiez votre clé API OpenAI dans le fichier `.env`")
    st.stop()


# ─────────────────────────────────────────────────
# EXEMPLES DE QUESTIONS
# ─────────────────────────────────────────────────

if st.session_state.show_examples:
    st.markdown("### 💡 Questions d'exemple")
    examples = [
        "Qu'est-ce que LangGraph et comment fonctionne-t-il ?",
        "Comment créer un vectorstore FAISS avec LangChain ?",
        "Quelle est la différence entre RAG classique et Agentic RAG ?",
        "Comment Streamlit gère-t-il l'état de session ?",
        "Explique le concept d'embeddings dans le NLP"
    ]

    cols = st.columns(2)
    for i, example in enumerate(examples):
        with cols[i % 2]:
            if st.button(f"💬 {example[:50]}…" if len(example) > 50 else f"💬 {example}", key=f"ex_{i}"):
                st.session_state.show_examples = False
                # Injecter la question comme si l'utilisateur l'avait tapée
                st.session_state.pending_question = example
                st.rerun()

    if st.button(" Fermer"):
        st.session_state.show_examples = False
        st.rerun()

    st.divider()


# ─────────────────────────────────────────────────
# AFFICHAGE DE L'HISTORIQUE DES MESSAGES
# ─────────────────────────────────────────────────

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # Afficher les métadonnées si disponibles
        if show_metadata and message["role"] == "assistant" and "meta" in message:
            meta = message["meta"]
            badges = ""
            if meta.get("route"):
                badges += f'<span class="meta-badge route">🔀 {meta["route"]}</span>'
            if meta.get("iterations"):
                badges += f'<span class="meta-badge iter">🔄 {meta["iterations"]} iter</span>'
            if meta.get("sources"):
                for src in meta["sources"][:3]:
                    badges += f'<span class="meta-badge source">📎 {src[:30]}</span>'

            if badges:
                st.markdown(f'<div style="margin-top:8px">{badges}</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────
# TRAITEMENT DE LA QUESTION EN ATTENTE (depuis exemples)
# ─────────────────────────────────────────────────

pending = st.session_state.pop("pending_question", None)


# ─────────────────────────────────────────────────
# ZONE DE SAISIE
# ─────────────────────────────────────────────────

user_input = st.chat_input("Posez votre question…") or pending

if user_input:
    # Afficher le message utilisateur
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Générer la réponse
    with st.chat_message("assistant"):
        status_placeholder = st.empty()
        response_placeholder = st.empty()

        try:
            # Indicateurs de progression
            steps = [
                "🔀 Analyse et routage de la question…",
                "📚 Recherche dans les documents…",
                "⚖ Évaluation de la pertinence…",
                "🤖 Génération de la réponse…",
                "✔ Vérification de la qualité…"
            ]

            from part2_agentic_rag.graph import ask

            with st.spinner(""):
                for step in steps[:2]:
                    status_placeholder.info(step)
                    time.sleep(0.3)

                result = ask(
                    graph=graph,
                    question=user_input,
                    thread_id=st.session_state.thread_id,
                    chat_history=st.session_state.chat_history,
                    max_iterations=max_iterations
                )

            status_placeholder.empty()

            answer = result["answer"]
            response_placeholder.markdown(answer)

            # Métadonnées
            if show_metadata:
                meta = {
                    "route":      result.get("route", ""),
                    "iterations": result.get("iterations", 0),
                    "sources":    result.get("sources", [])
                }

                badges = ""
                if meta["route"]:
                    badges += f'<span class="meta-badge route"> {meta["route"]}</span>'
                badges += f'<span class="meta-badge iter"> {meta["iterations"]} iter</span>'
                for src in meta["sources"][:3]:
                    badges += f'<span class="meta-badge source">📎 {src[:30]}</span>'

                if badges:
                    st.markdown(f'<div style="margin-top:8px">{badges}</div>', unsafe_allow_html=True)

            # Sauvegarder dans l'historique
            st.session_state.messages.append({
                "role":    "assistant",
                "content": answer,
                "meta":    {
                    "route":      result.get("route"),
                    "iterations": result.get("iterations"),
                    "sources":    result.get("sources", [])
                }
            })

            # Mettre à jour le contexte de conversation
            st.session_state.chat_history += [
                {"role": "user",      "content": user_input},
                {"role": "assistant", "content": answer}
            ]
            # Garder seulement les 10 derniers échanges
            st.session_state.chat_history = st.session_state.chat_history[-20:]

        except Exception as e:
            status_placeholder.empty()
            error_msg = f" Erreur : {str(e)}"
            response_placeholder.error(error_msg)
            st.session_state.messages.append({
                "role": "assistant", "content": error_msg
            })

            # Aide au débogage
            with st.expander("🔍 Détails de l'erreur"):
                import traceback
                st.code(traceback.format_exc())
