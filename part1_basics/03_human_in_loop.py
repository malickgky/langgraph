"""
=======================================================================
PARTIE 1 – Concept 3 : Human-in-the-Loop avec LangGraph
=======================================================================
Ce fichier démontre l'interruption du graphe pour approbation humaine :
  - Checkpointer (mémorisation de l'état)
  - interrupt_before (pause avant un nœud critique)
  - Resume (reprise après validation humaine)
=======================================================================
"""

import os
from dotenv import load_dotenv
from typing import TypedDict, Annotated
import operator

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.3)


# ─────────────────────────────────────────────────
# 1. ÉTAT
# ─────────────────────────────────────────────────

class ApprovalState(TypedDict):
    task: str
    plan: str
    approved: bool
    result: str
    feedback: str


# ─────────────────────────────────────────────────
# 2. NŒUDS
# ─────────────────────────────────────────────────

def node_plan_generator(state: ApprovalState) -> dict:
    """Génère un plan d'action pour la tâche."""
    print(f"\n📋 Génération du plan pour : {state['task']}")

    response = llm.invoke([
        HumanMessage(content=f"""Génère un plan d'action détaillé en 3 étapes pour cette tâche :
Tâche : {state['task']}

Format : liste numérotée, sois concis.""")
    ])

    print("Plan généré. En attente d'approbation humaine…")
    return {"plan": response.content}


def node_execute(state: ApprovalState) -> dict:
    """Exécute la tâche (uniquement si approuvée)."""
    if not state.get("approved", False):
        return {"result": "❌ Tâche annulée par l'utilisateur."}

    print("\n⚙ Exécution du plan approuvé…")
    response = llm.invoke([
        HumanMessage(content=f"""Exécute ce plan et fournis le résultat :
Tâche : {state['task']}
Plan  : {state['plan']}
Feedback humain : {state.get('feedback', 'Aucun')}""")
    ])
    return {"result": response.content}


def node_report(state: ApprovalState) -> dict:
    """Génère le rapport final."""
    print("\n📊 Rapport final généré.")
    return {}  # Pas de modification d'état, juste affichage


# ─────────────────────────────────────────────────
# 3. CONSTRUCTION DU GRAPHE avec Checkpointer
# ─────────────────────────────────────────────────

def build_hitl_graph():
    builder = StateGraph(ApprovalState)

    builder.add_node("plan_generator", node_plan_generator)
    builder.add_node("execute",        node_execute)
    builder.add_node("report",         node_report)

    builder.add_edge(START,            "plan_generator")
    builder.add_edge("plan_generator", "execute")
    builder.add_edge("execute",        "report")
    builder.add_edge("report",         END)

    # MemorySaver : garde l'état en mémoire pour permettre la reprise
    memory = MemorySaver()

    # interrupt_before="execute" : le graphe s'arrête AVANT d'exécuter
    return builder.compile(
        checkpointer=memory,
        interrupt_before=["execute"]
    )


# ─────────────────────────────────────────────────
# 4. EXÉCUTION INTERACTIVE
# ─────────────────────────────────────────────────

if __name__ == "__main__":
    graph = build_hitl_graph()

    # Identifiant de thread pour le checkpointer
    config = {"configurable": {"thread_id": "demo-hitl-001"}}

    task = "Créer un plan marketing pour le lancement d'une application mobile"

    print("═" * 60)
    print("  DÉMONSTRATION : Human-in-the-Loop")
    print("═" * 60)

    # ── Étape 1 : Lancer le graphe (s'arrête avant "execute") ──
    print("\n🚀 Lancement du graphe…")
    result = graph.invoke(
        {"task": task, "plan": "", "approved": False, "result": "", "feedback": ""},
        config=config
    )

    # Récupérer l'état courant (à l'interruption)
    current_state = graph.get_state(config)
    plan = current_state.values.get("plan", "")

    print("\n" + "─" * 60)
    print("📋 PLAN PROPOSÉ PAR L'IA :")
    print("─" * 60)
    print(plan)

    # ── Étape 2 : Demander l'approbation humaine ──
    print("\n" + "─" * 60)
    print("👤 DÉCISION HUMAINE REQUISE")
    print("─" * 60)
    approval_input = input("Approuvez-vous ce plan ? (oui/non) : ").strip().lower()
    approved = approval_input in ["oui", "o", "yes", "y"]

    feedback = ""
    if approved:
        feedback = input("Commentaires additionnels (optionnel) : ").strip()
    else:
        print("Plan refusé. Annulation de la tâche.")

    # ── Étape 3 : Mettre à jour l'état et reprendre ──
    graph.update_state(
        config,
        {"approved": approved, "feedback": feedback}
    )

    # Reprendre l'exécution depuis l'interruption
    print("\n▶ Reprise de l'exécution…")
    final = graph.invoke(None, config=config)

    print("\n" + "═" * 60)
    print("📊 RÉSULTAT FINAL")
    print("═" * 60)
    print(final.get("result", "Aucun résultat"))
