"""
=======================================================================
PARTIE 1 – Concept 1 : Graphe Simple avec LangGraph
=======================================================================
Ce fichier démontre les bases d'un graphe LangGraph :
  - Définir un État (TypedDict)
  - Créer des nœuds (fonctions Python)
  - Connecter les nœuds via des arêtes (edges)
  - Compiler et exécuter le graphe
=======================================================================
"""

import os
from dotenv import load_dotenv
from typing import TypedDict, Annotated
import operator

from langgraph.graph import StateGraph, START, END

load_dotenv()

# ─────────────────────────────────────────────────
# 1. DÉFINITION DE L'ÉTAT (State)
# ─────────────────────────────────────────────────
# L'état est partagé entre tous les nœuds du graphe.
# Annotated[list, operator.add] signifie que les listes sont concaténées
# au lieu d'être remplacées lors des mises à jour.

class GraphState(TypedDict):
    messages: Annotated[list[str], operator.add]
    current_step: str
    result: str


# ─────────────────────────────────────────────────
# 2. DÉFINITION DES NŒUDS (Nodes)
# ─────────────────────────────────────────────────
# Un nœud est simplement une fonction Python qui :
#   - reçoit l'état actuel en entrée
#   - retourne un dictionnaire de mises à jour de l'état

def node_accueil(state: GraphState) -> dict:
    """Nœud 1 : Message de bienvenue."""
    print("▶ Exécution du nœud : Accueil")
    return {
        "messages": ["🟢 Bienvenue dans le graphe LangGraph !"],
        "current_step": "accueil"
    }


def node_traitement(state: GraphState) -> dict:
    """Nœud 2 : Traitement des données."""
    print("▶ Exécution du nœud : Traitement")
    nb_messages = len(state["messages"])
    return {
        "messages": [f"🔄 Traitement en cours… ({nb_messages} message(s) reçu(s))"],
        "current_step": "traitement"
    }


def node_conclusion(state: GraphState) -> dict:
    """Nœud 3 : Conclusion du pipeline."""
    print("▶ Exécution du nœud : Conclusion")
    return {
        "messages": ["✅ Pipeline terminé avec succès !"],
        "current_step": "conclusion",
        "result": "SUCCESS"
    }


# ─────────────────────────────────────────────────
# 3. CONSTRUCTION DU GRAPHE
# ─────────────────────────────────────────────────

def build_simple_graph() -> StateGraph:
    """Construit et retourne le graphe compilé."""

    # Initialiser le graphe avec le schéma d'état
    builder = StateGraph(GraphState)

    # Ajouter les nœuds
    builder.add_node("accueil",     node_accueil)
    builder.add_node("traitement",  node_traitement)
    builder.add_node("conclusion",  node_conclusion)

    # Définir le flux (edges) : START → accueil → traitement → conclusion → END
    builder.add_edge(START,        "accueil")
    builder.add_edge("accueil",    "traitement")
    builder.add_edge("traitement", "conclusion")
    builder.add_edge("conclusion", END)

    # Compiler le graphe (validation + optimisation)
    return builder.compile()


# ─────────────────────────────────────────────────
# 4. EXÉCUTION
# ─────────────────────────────────────────────────

if __name__ == "__main__":
    graph = build_simple_graph()

    # Visualiser la structure (ASCII)
    print("\n══════════════════════════════════")
    print("   STRUCTURE DU GRAPHE")
    print("══════════════════════════════════")
    print(graph.get_graph().draw_ascii())

    # État initial
    initial_state: GraphState = {
        "messages": ["📨 Message initial de l'utilisateur"],
        "current_step": "début",
        "result": ""
    }

    print("\n══════════════════════════════════")
    print("   EXÉCUTION DU GRAPHE")
    print("══════════════════════════════════")

    # Invoquer le graphe
    final_state = graph.invoke(initial_state)

    print("\n══════════════════════════════════")
    print("   ÉTAT FINAL")
    print("══════════════════════════════════")
    for i, msg in enumerate(final_state["messages"], 1):
        print(f"  [{i}] {msg}")
    print(f"\n  Résultat : {final_state['result']}")
    print(f"  Étape    : {final_state['current_step']}")
