# 🤖 LangGraph – Tutoriel Complet : Agentic RAG Chatbot

## Structure du Projet

```
langgraph_project/
│
├── .env                          # Variables d'environnement
├── requirements.txt              # Dépendances Python
├── langgraph.json                # Config LangGraph Studio
│
├── part1_basics/                 # Partie 1 : Concepts de base
│   ├── 01_simple_graph.py        # Graphe simple (nœuds, arêtes, état)
│   ├── 02_conditional_edges.py   # Routage conditionnel et boucles
│   └── 03_human_in_loop.py       # Human-in-the-Loop avec Checkpointer
│
├── part2_agentic_rag/            # Partie 2 : Agentic RAG
│   ├── state.py                  # Définition de l'état global
│   ├── chains.py                 # Chaînes LCEL (LangChain)
│   ├── nodes.py                  # Nœuds du graphe
│   ├── ingestion.py              # Chargement & indexation des documents
│   └── graph.py                  # Assemblage et compilation du graphe
│
└── streamlit_app/
    └── app.py                    # Interface web Streamlit
```

---

## ⚡ Installation Rapide

### 1. Prérequis
- Python 3.11+
- IntelliJ IDEA avec plugin Python **ou** PyCharm

### 2. Créer l'environnement virtuel

```bash
# Dans le répertoire du projet
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Configurer les clés API

Éditez le fichier `.env` :

```env
OPENAI_API_KEY=sk-proj-votre-clé-ici
TAVILY_API_KEY=votre-clé-tavily     # https://app.tavily.com (gratuit)
OPENAI_MODEL=gpt-4o-mini
VECTORSTORE_PATH=./vectorstore
```


---

## 🚀 Lancement

### Partie 1 – Concepts de Base

```bash
# Graphe simple
python part1_basics/01_simple_graph.py

# Arêtes conditionnelles
python part1_basics/02_conditional_edges.py

# Human-in-the-Loop (interactif)
python part1_basics/03_human_in_loop.py
```

### Partie 2 – Agentic RAG

#### Étape 1 : Indexer les documents (une seule fois)

```bash
# Avec des documents de démonstration
python part2_agentic_rag/ingestion.py

# Avec des URLs
python part2_agentic_rag/ingestion.py --urls 

# Avec des PDFs (placez-les dans ./docs/)
python part2_agentic_rag/ingestion.py --pdfs ./docs

# Réinitialiser et recréer
python part2_agentic_rag/ingestion.py --reset
```

#### Étape 2 : Tester le graphe en CLI

```bash
python part2_agentic_rag/graph.py
```

#### Étape 3 : Lancer l'interface Streamlit

```bash
streamlit run streamlit_app/app.py
```

Ouvrez votre navigateur sur : **http://localhost:8501**

#### Étape 4 : Tester avec LangGraph Studio

```bash
# Installer LangGraph CLI
pip install langgraph-cli

# Lancer LangGraph Studio (Docker requis)
langgraph dev
```

Ouvrez : **http://localhost:8123**

---

## 🏗 Architecture du Graphe Agentic RAG

```
START
  │
  ▼
┌─────────────────┐
│  route_question │ ← Routage : vectorstore / web_search / llm_only
└────────┬────────┘
         │
    ┌────┴─────────────────────────┐
    ▼           ▼                  ▼
┌──────────┐ ┌────────────┐ ┌──────────┐
│ retrieve │ │ web_search │ │ generate │
└────┬─────┘ └─────┬──────┘ └─────┬────┘
     │              │               │
     ▼              │               ▼
┌──────────────┐    │     ┌─────────────────┐
│grade_document│    │     │ grade_generation │
└──────┬───────┘    │     └────────┬────────┘
       │            │              │
    ┌──┴──┐         │    ┌─────────┼──────────┐
    │ yes │         │    │         │          │
    ▼     │         │    ▼         ▼          ▼
generate  │         └──► END   generate  rewrite_question
          │                               │
          ▼                               ▼
       web_search                      retrieve
```

---

## 📚 Concepts Clés LangGraph

| Concept | Description |
|---------|-------------|
| `StateGraph` | Graphe avec un état partagé entre les nœuds |
| `TypedDict` | Définit le schéma de l'état |
| `add_node()` | Ajoute un nœud (fonction Python) |
| `add_edge()` | Arête directe entre deux nœuds |
| `add_conditional_edges()` | Arête conditionnelle (routage) |
| `MemorySaver` | Persiste l'état en mémoire |
| `interrupt_before` | Pause pour intervention humaine |
| `compile()` | Valide et compile le graphe |
| `invoke()` | Exécute le graphe avec un état initial |
| `stream()` | Exécute avec streaming des événements |

---

## 🔧 Résolution des Problèmes

### ModuleNotFoundError
```bash
# Vérifier que le venv est activé
which python  # doit pointer vers venv/

# Ajouter le projet au PYTHONPATH
export PYTHONPATH=/chemin/vers/langgraph_project
```

### Erreur OpenAI API
```bash
# Vérifier la clé
echo $OPENAI_API_KEY
# Tester la connexion
python -c "from langchain_openai import ChatOpenAI; llm = ChatOpenAI(); print(llm.invoke('test'))"
```

### Vectorstore introuvable
```bash
# Recréer le vectorstore
python part2_agentic_rag/ingestion.py --reset
```
