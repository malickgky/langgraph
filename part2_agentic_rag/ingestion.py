"""
=======================================================================
PARTIE 2 – Agentic RAG : Ingestion et création du Vectorstore
=======================================================================
Script pour charger des documents, les découper, et créer l'index FAISS.
Exécuter une seule fois avant de lancer le chatbot.
=======================================================================
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
    DirectoryLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

load_dotenv()

VECTORSTORE_PATH = os.getenv("VECTORSTORE_PATH", "./vectorstore")
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")


# ─────────────────────────────────────────────────
# CHARGEURS DE DOCUMENTS
# ─────────────────────────────────────────────────

def load_from_urls(urls: list[str]):
    """Charge des pages web."""
    print(f"🌐 Chargement de {len(urls)} URL(s)…")
    loader = WebBaseLoader(urls)
    return loader.load()


def load_from_pdfs(pdf_dir: str = "./docs"):
    """Charge tous les PDFs d'un répertoire."""
    print(f"📄 Chargement des PDFs depuis {pdf_dir}…")
    if not Path(pdf_dir).exists():
        print(f"   ⚠ Répertoire '{pdf_dir}' introuvable.")
        return []
    loader = DirectoryLoader(pdf_dir, glob="**/*.pdf", loader_cls=PyPDFLoader)
    return loader.load()


def load_from_texts(text_dir: str = "./docs"):
    """Charge tous les fichiers texte d'un répertoire."""
    print(f"📝 Chargement des fichiers texte depuis {text_dir}…")
    if not Path(text_dir).exists():
        return []
    loader = DirectoryLoader(text_dir, glob="**/*.txt", loader_cls=TextLoader)
    return loader.load()


# ─────────────────────────────────────────────────
# DÉCOUPAGE ET INDEXATION
# ─────────────────────────────────────────────────

def create_vectorstore(documents: list, save_path: str = VECTORSTORE_PATH):
    """
    Découpe les documents et crée l'index FAISS.
    
    Args:
        documents : Liste de LangChain Documents
        save_path : Répertoire de sauvegarde du vectorstore
    """
    if not documents:
        print("❌ Aucun document fourni.")
        return None

    print(f"\n✂ Découpage de {len(documents)} document(s)…")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", "!", "?", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    print(f"   → {len(chunks)} chunks créés")

    print("\n🔢 Création des embeddings et de l'index FAISS…")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # Sauvegarder sur disque
    Path(save_path).mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(save_path)
    print(f"✅ Vectorstore sauvegardé dans : {save_path}")

    return vectorstore


def load_vectorstore(path: str = VECTORSTORE_PATH) -> FAISS | None:
    """Charge un vectorstore FAISS existant."""
    if not Path(path).exists():
        print(f"⚠ Vectorstore introuvable : {path}")
        return None

    print(f"📂 Chargement du vectorstore depuis {path}…")
    vs = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
    print(f"✅ Vectorstore chargé.")
    return vs


def get_or_create_vectorstore(urls: list[str] = None) -> FAISS:
    """
    Charge le vectorstore existant ou en crée un nouveau.
    
    Si aucun vectorstore n'existe, utilise les URLs par défaut
    ou des documents de démonstration.
    """
    # Essayer de charger l'existant
    vs = load_vectorstore()
    if vs is not None:
        return vs

    # Créer un nouveau vectorstore
    print("\n📥 Création d'un nouveau vectorstore…")

    if urls:
        documents = load_from_urls(urls)
    else:
        # Documents de démonstration (textes intégrés)
        from langchain_core.documents import Document
        demo_docs = [
            Document(
                page_content="""LangGraph est un framework open-source développé par LangChain 
pour construire des applications d'agents LLM avec des graphes d'état.
Il permet de créer des workflows complexes avec des boucles, des branchements conditionnels,
et la persistance de l'état entre les étapes.
Les principaux concepts sont : StateGraph, Nodes (nœuds), Edges (arêtes), 
et le système de Checkpointing pour la mémoire persistante.""",
                metadata={"source": "demo", "topic": "LangGraph"}
            ),
            Document(
                page_content="""Le Retrieval-Augmented Generation (RAG) est une technique qui combine
la recherche d'information (retrieval) avec la génération de texte par un LLM.
L'Agentic RAG va plus loin en ajoutant une couche agentique qui évalue la pertinence
des documents récupérés, détecte les hallucinations, et reformule les questions si nécessaire.
Le workflow typique : Question → Routing → Retrieval → Grading → Generation → Quality Check.""",
                metadata={"source": "demo", "topic": "Agentic RAG"}
            ),
            Document(
                page_content="""LangChain est un framework Python pour développer des applications
basées sur des modèles de langage (LLM). Il fournit des abstractions pour :
- Les modèles de langage (LLMs et Chat Models)
- Les embeddings et vectorstores
- Les chaînes (chains) et agents
- Les outils (tools) et memory
LCEL (LangChain Expression Language) permet de composer des chaînes avec l'opérateur pipe (|).""",
                metadata={"source": "demo", "topic": "LangChain"}
            ),
            Document(
                page_content="""FAISS (Facebook AI Similarity Search) est une bibliothèque C++/Python
pour la recherche efficace de voisins proches dans des espaces vectoriels denses.
Dans le contexte RAG, FAISS sert de base de données vectorielle locale pour stocker
et rechercher les embeddings des documents. Il supporte plusieurs types d'index :
Flat (recherche exacte), IVF (approximatif et rapide), HNSW (graphe hiérarchique).""",
                metadata={"source": "demo", "topic": "FAISS"}
            ),
            Document(
                page_content="""Streamlit est un framework Python open-source pour créer des applications
web interactives dédiées au machine learning et à la data science.
Il permet de créer des interfaces utilisateur avec un minimum de code Python,
sans connaissance de HTML/CSS/JavaScript. Les composants principaux incluent :
st.chat_message, st.chat_input, st.sidebar, st.spinner, et la session_state.""",
                metadata={"source": "demo", "topic": "Streamlit"}
            )
        ]
        documents = demo_docs
        print(f"   → {len(documents)} documents de démonstration chargés")

    return create_vectorstore(documents)


# ─────────────────────────────────────────────────
# SCRIPT PRINCIPAL
# ─────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingestion de documents pour le RAG")
    parser.add_argument("--urls",  nargs="*", help="URLs à indexer")
    parser.add_argument("--pdfs",  type=str,  help="Répertoire de PDFs")
    parser.add_argument("--reset", action="store_true", help="Recréer le vectorstore")
    args = parser.parse_args()

    if args.reset and Path(VECTORSTORE_PATH).exists():
        import shutil
        shutil.rmtree(VECTORSTORE_PATH)
        print("🗑 Vectorstore supprimé.")

    documents = []

    if args.urls:
        documents += load_from_urls(args.urls)

    if args.pdfs:
        documents += load_from_pdfs(args.pdfs)
        documents += load_from_texts(args.pdfs)

    if not documents:
        print("ℹ Aucune source spécifiée, création avec documents de démo…")

    vs = get_or_create_vectorstore(args.urls)

    if vs:
        # Test rapide
        test_query = "Qu'est-ce que LangGraph ?"
        results = vs.similarity_search(test_query, k=2)
        print(f"\n🧪 Test de recherche : '{test_query}'")
        for i, doc in enumerate(results, 1):
            print(f"   [{i}] {doc.page_content[:100]}…")
