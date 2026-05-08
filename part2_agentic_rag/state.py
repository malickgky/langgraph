"""
=======================================================================
PARTIE 2 – Agentic RAG : Définition de l'État
=======================================================================
L'état global partagé par tous les nœuds du graphe RAG.
=======================================================================
"""

from typing import TypedDict, Annotated, List
import operator
from langchain_core.documents import Document


class RAGState(TypedDict):
    """État complet du pipeline Agentic RAG."""

    # ── Entrée utilisateur ──────────────────────────────────────────
    question: str                              # Question posée par l'utilisateur

    # ── Pipeline RAG ────────────────────────────────────────────────
    documents: List[Document]                  # Documents récupérés du vectorstore
    web_results: List[str]                     # Résultats de recherche web (fallback)
    generation: str                            # Réponse générée par le LLM

    # ── Scores & Décisions ──────────────────────────────────────────
    retrieval_score: str                       # "yes" | "no" – pertinence des docs
    hallucination_score: str                   # "yes" | "no" – réponse ancrée dans les docs
    answer_score: str                          # "yes" | "no" – réponse répond à la question

    # ── Historique de conversation ──────────────────────────────────
    chat_history: Annotated[list, operator.add]  # Messages précédents

    # ── Contrôle de flux ────────────────────────────────────────────
    route_decision: str                        # "vectorstore" | "web_search" | "llm_only"
    iterations: int                            # Compteur d'itérations (anti-boucle infinie)
    max_iterations: int                        # Limite d'itérations
