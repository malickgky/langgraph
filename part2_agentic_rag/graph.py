"""
=======================================================================
PARTIE 2 – Agentic RAG : Construction et compilation du Graphe
=======================================================================
Assemblage de tous les nœuds en un graphe LangGraph complet.
=======================================================================
"""

import os
from functools import partial
from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from part2_agentic_rag.state import RAGState
from part2_agentic_rag.nodes import (
    node_route_question,
    node_retrieve,
    node_grade_documents,
    node_web_search,
    node_generate,
    node_grade_generation,
    node_rewrite_question,
    route_after_routing,
    route_after_grading,
    route_after_generation,
)
from part2_agentic_rag.ingestion import get_or_create_vectorstore

load_dotenv()


# ═══════════════════════════════════════════════════════════════
# CONSTRUCTION DU GRAPHE
# ═══════════════════════════════════════════════════════════════

def build_rag_graph():
    """
    Construit et compile le graphe Agentic RAG.

    ⚠ Signature sans arguments personnalisés : requis par LangGraph Studio.
    LangGraph Studio n'accepte que RunnableConfig ou ServerRuntime comme
    paramètres de factory — tous les objets custom (FAISS, bool…) sont interdits.

    Architecture du graphe :

    START
      │
      ▼
    route_question ──────────────────────────────────┐
      │ (vectorstore)    │ (web_search)  │ (llm_only) │
      ▼                  ▼               ▼             │
    retrieve          web_search      generate ◄───────┘
      │                  │               │
      ▼                  │               ▼
    grade_documents      │           grade_generation
      │ (yes)            │               │
      ▼                  │     ┌─────────┼──────────────┐
    generate ◄───────────┘     │ (end)   │ (halluc)     │ (bad answer)
                               │         │               │
                              END     generate    rewrite_question
                                                         │
                                                      retrieve ──► grade ──► …
    """
    # ── Charger ou créer le vectorstore (toujours en interne) ──
    vectorstore = get_or_create_vectorstore()

    # ── Partial pour injecter le vectorstore dans le nœud retrieve ──
    retrieve_with_vs = partial(node_retrieve, vectorstore=vectorstore)

    # ── Initialiser le builder ──
    builder = StateGraph(RAGState)

    # ── Ajouter les nœuds ──
    builder.add_node("route_question",   node_route_question)
    builder.add_node("retrieve",         retrieve_with_vs)
    builder.add_node("grade_documents",  node_grade_documents)
    builder.add_node("web_search",       node_web_search)
    builder.add_node("generate",         node_generate)
    builder.add_node("grade_generation", node_grade_generation)
    builder.add_node("rewrite_question", node_rewrite_question)

    # ── Arêtes ──

    # Entrée → Routage
    builder.add_edge(START, "route_question")

    # Routage conditionnel initial
    builder.add_conditional_edges(
        "route_question",
        route_after_routing,
        {
            "retrieve":   "retrieve",
            "web_search": "web_search",
            "generate":   "generate"
        }
    )

    # Retrieval → Évaluation des documents
    builder.add_edge("retrieve", "grade_documents")

    # Évaluation des documents → Génération ou Web Search
    builder.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate":         "generate",
            "web_search":       "web_search",
            "rewrite_question": "rewrite_question"
        }
    )

    # Web Search → Génération (toujours)
    builder.add_edge("web_search", "generate")

    # Génération → Évaluation de la génération
    builder.add_edge("generate", "grade_generation")

    # Évaluation → Fin, Régénération, ou Reformulation
    builder.add_conditional_edges(
        "grade_generation",
        route_after_generation,
        {
            "__end__":          END,
            "generate":         "generate",
            "rewrite_question": "rewrite_question"
        }
    )

    # Reformulation → Retrieval (nouvelle tentative)
    builder.add_edge("rewrite_question", "retrieve")

    # ── Compiler avec mémoire persistante (toujours activée) ──
    memory = MemorySaver()
    graph = builder.compile(checkpointer=memory)

    print(" Graphe Agentic RAG compilé avec succès.")
    return graph


# ═══════════════════════════════════════════════════════════════
# UTILITAIRE : INVOQUER LE GRAPHE
# ═══════════════════════════════════════════════════════════════

def ask(
    graph,
    question: str,
    thread_id: str = "default",
    chat_history: list = None,
    max_iterations: int = 3
) -> dict:
    """
    Interface simplifiée pour interroger le graphe RAG.

    Returns:
        dict avec 'answer', 'route', 'iterations', 'sources'
    """
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "question":            question,
        "documents":           [],
        "web_results":         [],
        "generation":          "",
        "retrieval_score":     "",
        "hallucination_score": "",
        "answer_score":        "",
        "chat_history":        chat_history or [],
        "route_decision":      "",
        "iterations":          0,
        "max_iterations":      max_iterations
    }

    final_state = graph.invoke(initial_state, config=config)

    sources = list(set([
        doc.metadata.get("source", "inconnu")
        for doc in final_state.get("documents", [])
    ]))

    return {
        "answer":     final_state.get("generation", "Aucune réponse générée."),
        "route":      final_state.get("route_decision", ""),
        "iterations": final_state.get("iterations", 0),
        "sources":    sources
    }


# ═══════════════════════════════════════════════════════════════
# TEST EN LIGNE DE COMMANDE
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "═" * 60)
    print("  AGENTIC RAG – Test en ligne de commande")
    print("═" * 60)

    graph = build_rag_graph()

    # Visualiser la structure
    print("\n Structure du graphe :")
    print(graph.get_graph().draw_ascii())

    # Questions de test
    questions = [
        "Qu'est-ce que LangGraph et comment fonctionne-t-il ?",
        "Comment créer un vectorstore FAISS avec LangChain ?",
        "Quelle est la différence entre RAG classique et Agentic RAG ?"
    ]

    chat_history = []

    for q in questions:
        print(f"\n{'─' * 60}")
        print(f" {q}")
        print("─" * 60)

        result = ask(graph, q, chat_history=chat_history)

        print(f"\n💬 Réponse (via {result['route']}, {result['iterations']} itération(s)) :")
        print(result["answer"][:500])
        if result["sources"]:
            print(f"\n📎 Sources : {', '.join(result['sources'])}")

        # Mettre à jour l'historique
        chat_history += [
            {"role": "user",      "content": q},
            {"role": "assistant", "content": result["answer"]}
        ]