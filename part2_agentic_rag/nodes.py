"""
=======================================================================
PARTIE 2 – Agentic RAG : Nœuds du Graphe
=======================================================================
Chaque fonction = un nœud du graphe LangGraph.
=======================================================================
"""

import os
from typing import Literal
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.documents import Document

from part2_agentic_rag.state import RAGState
from part2_agentic_rag.chains import (
    router_chain,
    doc_grader_chain,
    rag_chain,
    hallucination_grader_chain,
    answer_grader_chain,
    rewrite_chain,
)

# ─────────────────────────────────────────────────
# OUTIL DE RECHERCHE WEB
# ─────────────────────────────────────────────────
web_search_tool = TavilySearchResults(max_results=3)


# ═══════════════════════════════════════════════════════════════
# NŒUDS DU GRAPHE
# ═══════════════════════════════════════════════════════════════

def node_route_question(state: RAGState) -> dict:
    """
    Nœud 1 : Routage de la question
    Détermine si on doit chercher dans le vectorstore, sur le web, ou répondre directement.
    """
    print(f"\n🔀 [ROUTAGE] Question : {state['question'][:80]}…")

    decision = router_chain.invoke({"question": state["question"]})
    route = decision.datasource

    print(f"   → Décision : {route}")
    return {
        "route_decision": route,
        "iterations": state.get("iterations", 0)
    }


def node_retrieve(state: RAGState, vectorstore) -> dict:
    """
    Nœud 2 : Récupération des documents depuis le vectorstore.
    Ce nœud est partiellement appliqué (partial) avec le vectorstore.
    """
    print(f"\n📚 [RETRIEVAL] Recherche dans le vectorstore…")

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )
    documents = retriever.invoke(state["question"])
    print(f"   → {len(documents)} document(s) récupéré(s)")

    return {"documents": documents}


def node_grade_documents(state: RAGState) -> dict:
    """
    Nœud 3 : Évaluation de la pertinence des documents récupérés.
    Filtre les documents non pertinents.
    """
    print(f"\n⚖ [GRADING] Évaluation de {len(state['documents'])} document(s)…")

    relevant_docs = []
    for i, doc in enumerate(state["documents"]):
        result = doc_grader_chain.invoke({
            "document": doc.page_content,
            "question": state["question"]
        })
        if result.binary_score == "yes":
            relevant_docs.append(doc)
            print(f"   ✅ Document {i+1} : pertinent")
        else:
            print(f"   ❌ Document {i+1} : non pertinent")

    retrieval_score = "yes" if len(relevant_docs) > 0 else "no"
    print(f"   → Score global : {retrieval_score} ({len(relevant_docs)} doc(s) pertinent(s))")

    return {
        "documents": relevant_docs,
        "retrieval_score": retrieval_score
    }


def node_web_search(state: RAGState) -> dict:
    """
    Nœud 4 : Recherche web via Tavily (fallback ou route directe).
    """
    print(f"\n🌐 [WEB SEARCH] Recherche web pour : {state['question'][:60]}…")

    try:
        results = web_search_tool.invoke({"query": state["question"]})
        web_results = [r["content"] for r in results if isinstance(r, dict)]

        # Convertir en Document pour uniformité
        web_docs = [
            Document(
                page_content=content,
                metadata={"source": "web_search", "url": r.get("url", "")}
            )
            for r, content in zip(results, web_results)
        ]
        print(f"   → {len(web_docs)} résultat(s) trouvé(s)")
        return {"documents": web_docs, "web_results": web_results}

    except Exception as e:
        print(f"   ⚠ Erreur recherche web : {e}")
        return {"documents": state.get("documents", []), "web_results": []}


def node_generate(state: RAGState) -> dict:
    """
    Nœud 5 : Génération de la réponse finale avec le LLM.
    """
    print(f"\n🤖 [GENERATION] Génération de la réponse…")

    # Formater le contexte
    docs = state.get("documents", [])
    context = "\n\n---\n\n".join(
        [f"Source {i+1} :\n{doc.page_content}" for i, doc in enumerate(docs)]
    ) if docs else "Aucun document de contexte disponible."

    # Formater l'historique
    chat_history = state.get("chat_history", [])
    history_text = "\n".join(
        [f"{msg['role'].upper()} : {msg['content']}" for msg in chat_history[-4:]]
    ) if chat_history else "Pas d'historique."

    generation = rag_chain.invoke({
        "context":      context,
        "chat_history": history_text,
        "question":     state["question"]
    })

    print(f"   → Réponse générée ({len(generation)} caractères)")
    return {
        "generation": generation,
        "iterations": state.get("iterations", 0) + 1
    }


def node_grade_generation(state: RAGState) -> dict:
    """
    Nœud 6 : Évaluation de la génération.
    Vérifie les hallucinations ET la pertinence de la réponse.
    """
    print(f"\n🔍 [QUALITY] Évaluation de la réponse générée…")

    docs = state.get("documents", [])
    docs_text = "\n".join([doc.page_content[:500] for doc in docs]) if docs else ""

    # Score hallucination
    if docs_text:
        halluc_result = hallucination_grader_chain.invoke({
            "documents":  docs_text,
            "generation": state["generation"]
        })
        hallucination_score = halluc_result.binary_score
    else:
        hallucination_score = "yes"  # Pas de docs = pas d'hallucination possible

    # Score réponse
    answer_result = answer_grader_chain.invoke({
        "question":   state["question"],
        "generation": state["generation"]
    })
    answer_score = answer_result.binary_score

    print(f"   → Ancrée dans les docs : {hallucination_score}")
    print(f"   → Répond à la question : {answer_score}")

    return {
        "hallucination_score": hallucination_score,
        "answer_score":        answer_score
    }


def node_rewrite_question(state: RAGState) -> dict:
    """
    Nœud 7 : Reformulation de la question pour améliorer la recherche.
    """
    print(f"\n✏ [REWRITE] Reformulation de la question…")

    new_question = rewrite_chain.invoke({"question": state["question"]})
    print(f"   Original  : {state['question']}")
    print(f"   Reformulé : {new_question}")

    return {"question": new_question}


# ═══════════════════════════════════════════════════════════════
# FONCTIONS DE ROUTAGE CONDITIONNEL
# ═══════════════════════════════════════════════════════════════

def route_after_routing(state: RAGState) -> Literal["retrieve", "web_search", "generate"]:
    """Routage après la décision initiale."""
    route = state.get("route_decision", "vectorstore")
    mapping = {
        "vectorstore": "retrieve",
        "web_search":  "web_search",
        "llm_only":    "generate"
    }
    return mapping.get(route, "retrieve")


def route_after_grading(state: RAGState) -> Literal["generate", "web_search", "rewrite_question"]:
    """Routage après l'évaluation des documents."""
    score = state.get("retrieval_score", "no")
    iterations = state.get("iterations", 0)
    max_iter = state.get("max_iterations", 3)

    if score == "yes":
        return "generate"
    elif iterations >= max_iter:
        # Anti-boucle infinie : générer quand même
        print("   ⚠ Limite d'itérations atteinte, génération forcée")
        return "generate"
    else:
        return "web_search"  # Fallback vers le web


def route_after_generation(state: RAGState) -> Literal["__end__", "rewrite_question", "generate"]:
    """Routage après la génération de la réponse."""
    halluc_score = state.get("hallucination_score", "yes")
    answer_score = state.get("answer_score", "yes")
    iterations   = state.get("iterations", 0)
    max_iter     = state.get("max_iterations", 3)

    if iterations >= max_iter:
        print("   ⚠ Limite d'itérations atteinte, fin forcée")
        return "__end__"

    if halluc_score == "no":
        # Hallucination détectée → régénérer
        print("   ⚠ Hallucination détectée → régénération")
        return "generate"
    elif answer_score == "no":
        # Réponse hors sujet → reformuler et réessayer
        print("   ⚠ Réponse hors sujet → reformulation")
        return "rewrite_question"
    else:
        return "__end__"
