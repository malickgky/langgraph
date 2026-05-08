"""
=======================================================================
PARTIE 2 – Agentic RAG : Chaînes LangChain (LCEL)
=======================================================================
Toutes les chaînes utilisées par les nœuds du graphe.
=======================================================================
"""

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field

load_dotenv()

# ─────────────────────────────────────────────────
# MODÈLES
# ─────────────────────────────────────────────────

MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

llm         = ChatOpenAI(model=MODEL_NAME, temperature=0)
llm_creative = ChatOpenAI(model=MODEL_NAME, temperature=0.3)
embeddings  = OpenAIEmbeddings(model="text-embedding-3-small")


# ─────────────────────────────────────────────────
# SCHÉMAS PYDANTIC pour les sorties structurées
# ─────────────────────────────────────────────────

class RouteDecision(BaseModel):
    """Décision de routage de la question."""
    datasource: str = Field(
        description="Choisir parmi : 'vectorstore', 'web_search', 'llm_only'"
    )


class GradeDocuments(BaseModel):
    """Évaluation de la pertinence d'un document."""
    binary_score: str = Field(
        description="Document pertinent pour la question ? 'yes' ou 'no'"
    )


class GradeHallucination(BaseModel):
    """Évaluation de l'hallucination de la réponse."""
    binary_score: str = Field(
        description="La réponse est-elle fondée sur les documents ? 'yes' ou 'no'"
    )


class GradeAnswer(BaseModel):
    """Évaluation de la qualité de la réponse."""
    binary_score: str = Field(
        description="La réponse répond-elle à la question ? 'yes' ou 'no'"
    )


# ─────────────────────────────────────────────────
# 1. CHAÎNE DE ROUTAGE
# ─────────────────────────────────────────────────

router_prompt = ChatPromptTemplate.from_messages([
    ("system", """Tu es un expert en routage de questions vers les sources de données appropriées.
    
Règles :
- 'vectorstore' → La question porte sur des documents indexés (technique, documentation, articles)
- 'web_search'  → La question requiert des informations récentes ou factuelles d'actualité
- 'llm_only'    → Question générale, de conversation, ou mathématique simple

Réponds UNIQUEMENT avec le JSON structuré demandé."""),
    ("human", "Question : {question}")
])

router_chain = router_prompt | llm.with_structured_output(RouteDecision)


# ─────────────────────────────────────────────────
# 2. CHAÎNE D'ÉVALUATION DES DOCUMENTS
# ─────────────────────────────────────────────────

doc_grader_prompt = ChatPromptTemplate.from_messages([
    ("system", """Tu es un évaluateur de la pertinence des documents par rapport à une question.
    
Si le document contient des mots-clés ou des informations sémantiquement liées à la question, 
note-le comme pertinent ('yes'). Sinon, note-le comme non pertinent ('no').
Réponse stricte : 'yes' ou 'no'."""),
    ("human", "Document :\n{document}\n\nQuestion : {question}")
])

doc_grader_chain = doc_grader_prompt | llm.with_structured_output(GradeDocuments)


# ─────────────────────────────────────────────────
# 3. CHAÎNE DE GÉNÉRATION (RAG)
# ─────────────────────────────────────────────────

rag_prompt = ChatPromptTemplate.from_messages([
    ("system", """Tu es un assistant expert. Utilise le contexte fourni pour répondre à la question.
    
Instructions :
- Réponds en français de manière claire et structurée
- Cite les informations du contexte lorsque pertinent
- Si le contexte est insuffisant, dis-le honnêtement
- Tiens compte de l'historique de conversation si disponible

Contexte : {context}
Historique : {chat_history}"""),
    ("human", "{question}")
])

rag_chain = rag_prompt | llm_creative | StrOutputParser()


# ─────────────────────────────────────────────────
# 4. CHAÎNE DE DÉTECTION D'HALLUCINATION
# ─────────────────────────────────────────────────

hallucination_prompt = ChatPromptTemplate.from_messages([
    ("system", """Tu es un évaluateur chargé de détecter les hallucinations dans les réponses d'IA.
    
Évalue si la réponse est entièrement fondée sur les documents fournis.
- 'yes' : la réponse est bien ancrée dans les documents
- 'no'  : la réponse contient des informations non présentes dans les documents"""),
    ("human", "Documents :\n{documents}\n\nRéponse générée : {generation}")
])

hallucination_grader_chain = hallucination_prompt | llm.with_structured_output(GradeHallucination)


# ─────────────────────────────────────────────────
# 5. CHAÎNE D'ÉVALUATION DE LA RÉPONSE
# ─────────────────────────────────────────────────

answer_grader_prompt = ChatPromptTemplate.from_messages([
    ("system", """Tu es un évaluateur de la qualité des réponses.
    
Détermine si la réponse répond véritablement à la question posée.
- 'yes' : la réponse est pertinente et répond à la question
- 'no'  : la réponse ne répond pas correctement à la question"""),
    ("human", "Question : {question}\n\nRéponse : {generation}")
])

answer_grader_chain = answer_grader_prompt | llm.with_structured_output(GradeAnswer)


# ─────────────────────────────────────────────────
# 6. CHAÎNE DE REFORMULATION DE QUESTION
# ─────────────────────────────────────────────────

rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", """Tu es un expert en reformulation de questions pour améliorer la recherche sémantique.
    
Reformule la question pour la rendre plus précise et optimisée pour une recherche vectorielle.
Réponds UNIQUEMENT avec la question reformulée, sans explication."""),
    ("human", "Question originale : {question}")
])

rewrite_chain = rewrite_prompt | llm | StrOutputParser()
