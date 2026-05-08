"""
=======================================================================
PARTIE 1 – Concept 2 : Arêtes Conditionnelles (Conditional Edges)
=======================================================================
Ce fichier démontre le routage conditionnel dans LangGraph :
  - Arêtes conditionnelles (add_conditional_edges)
  - Fonction de routage (router function)
  - Boucles et cycles dans le graphe
=======================================================================
"""

import os
from dotenv import load_dotenv
from typing import TypedDict, Literal
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END

load_dotenv()

# ─────────────────────────────────────────────────
# 1. ÉTAT
# ─────────────────────────────────────────────────

class RouterState(TypedDict):
    question: str
    category: str          # "math" | "science" | "general"
    answer: str
    confidence: float
    needs_retry: bool
    iteration: int


# ─────────────────────────────────────────────────
# 2. NŒUDS
# ─────────────────────────────────────────────────

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)


def node_classifier(state: RouterState) -> dict:
    """Classifie la question pour la router vers le bon expert."""
    print(f"\n🔀 Classification de : '{state['question']}'")

    prompt = f"""Classifie cette question dans l'une des catégories suivantes : math, science, general
Question : {state['question']}
Réponds UNIQUEMENT avec un seul mot parmi : math, science, general"""

    response = llm.invoke([HumanMessage(content=prompt)])
    category = response.content.strip().lower()

    # Normalisation
    if category not in ["math", "science", "general"]:
        category = "general"

    print(f"   → Catégorie détectée : {category}")
    return {"category": category, "iteration": state.get("iteration", 0) + 1}


def node_math_expert(state: RouterState) -> dict:
    """Expert en mathématiques."""
    print("🔢 Expert Mathématiques en action…")
    response = llm.invoke([
        HumanMessage(content=f"Tu es un expert en mathématiques. Réponds à : {state['question']}")
    ])
    return {"answer": response.content, "confidence": 0.95, "needs_retry": False}


def node_science_expert(state: RouterState) -> dict:
    """Expert en sciences."""
    print("🔬 Expert Sciences en action…")
    response = llm.invoke([
        HumanMessage(content=f"Tu es un expert en sciences. Réponds à : {state['question']}")
    ])
    return {"answer": response.content, "confidence": 0.90, "needs_retry": False}


def node_general_expert(state: RouterState) -> dict:
    """Expert généraliste."""
    print("💬 Expert Général en action…")
    response = llm.invoke([
        HumanMessage(content=f"Réponds à cette question de manière claire et concise : {state['question']}")
    ])
    return {"answer": response.content, "confidence": 0.80, "needs_retry": False}


def node_quality_check(state: RouterState) -> dict:
    """Vérifie la qualité de la réponse."""
    print("✔ Vérification de la qualité…")

    # Simulation : si la réponse est trop courte et première itération, on retente
    if len(state["answer"]) < 50 and state["iteration"] < 2:
        print("   → Réponse trop courte, nouvelle tentative…")
        return {"needs_retry": True}

    print(f"   → Qualité OK (confiance : {state['confidence']:.0%})")
    return {"needs_retry": False}


# ─────────────────────────────────────────────────
# 3. FONCTIONS DE ROUTAGE (Router Functions)
# ─────────────────────────────────────────────────

def route_by_category(state: RouterState) -> Literal["math_expert", "science_expert", "general_expert"]:
    """Route vers l'expert approprié selon la catégorie."""
    routes = {
        "math":    "math_expert",
        "science": "science_expert",
        "general": "general_expert"
    }
    return routes.get(state["category"], "general_expert")


def route_quality(state: RouterState) -> Literal["classifier", "__end__"]:
    """Décide de retenter ou de terminer."""
    if state.get("needs_retry", False):
        return "classifier"   # Retour au début (boucle)
    return "__end__"           # Fin du graphe


# ─────────────────────────────────────────────────
# 4. CONSTRUCTION DU GRAPHE
# ─────────────────────────────────────────────────

def build_conditional_graph():
    builder = StateGraph(RouterState)

    # Nœuds
    builder.add_node("classifier",     node_classifier)
    builder.add_node("math_expert",    node_math_expert)
    builder.add_node("science_expert", node_science_expert)
    builder.add_node("general_expert", node_general_expert)
    builder.add_node("quality_check",  node_quality_check)

    # Arête d'entrée
    builder.add_edge(START, "classifier")

    # Arête conditionnelle : après classification, router vers le bon expert
    builder.add_conditional_edges(
        "classifier",
        route_by_category,
        {
            "math_expert":    "math_expert",
            "science_expert": "science_expert",
            "general_expert": "general_expert"
        }
    )

    # Tous les experts mènent au contrôle qualité
    builder.add_edge("math_expert",    "quality_check")
    builder.add_edge("science_expert", "quality_check")
    builder.add_edge("general_expert", "quality_check")

    # Arête conditionnelle : boucle ou fin selon la qualité
    builder.add_conditional_edges(
        "quality_check",
        route_quality,
        {
            "classifier": "classifier",  # Boucle
            "__end__":    END             # Terminer
        }
    )

    return builder.compile()


# ─────────────────────────────────────────────────
# 5. EXÉCUTION
# ─────────────────────────────────────────────────

if __name__ == "__main__":
    graph = build_conditional_graph()

    questions = [
        "Quelle est la dérivée de x² + 3x ?",
        "Comment fonctionne la photosynthèse ?",
        "Quelle est la capitale de la France ?"
    ]

    for question in questions:
        print("\n" + "═" * 60)
        print(f"❓ Question : {question}")
        print("═" * 60)

        result = graph.invoke({
            "question":    question,
            "category":    "",
            "answer":      "",
            "confidence":  0.0,
            "needs_retry": False,
            "iteration":   0
        })

        print(f"\n Réponse ({result['category']}) :")
        print(result["answer"][:300] + ("…" if len(result["answer"]) > 300 else ""))
