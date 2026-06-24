# Polymer Literature Scholar

A question-answering system for scientific literature on polyhydroxyalkanoates (PHA) and biodegradable polymers, combining **GraphRAG** and **VectorRAG** in a single Streamlit interface.

## What it does

Given a question like *"What is the glass transition temperature of PHBV?"*, the system:

- **GraphRAG mode** — retrieves entity-relation triples from a knowledge graph built from the paper corpus, uses hybrid string + canonical matching with cross-encoder reranking, and generates a cited answer
- **VectorRAG mode** — embeds the query with Qwen3-Embedding-4B, retrieves the top-k semantically similar paper sections via pgvector, and generates a focused answer

## Repo structure

```
rag-polymer-lit-scholar/
├── app/
│   ├── app.py           # Streamlit UI (single file)
│   └── inference.py     # Unified retrieval + answer generation
├── retrieval/
│   ├── graph_matching.py  # String & canonical KG retrieval
│   ├── llm_utils.py       # GPT / Ollama answer construction
│   └── utils.py           # Shared helpers, GPT class, DB helpers
├── indexing/
│   ├── entity_extraction.py      # Extract KG triples from paper text
│   ├── canonicalize_entities.py  # Normalise entity names
│   ├── canonicalize_relations.py # Normalise relation labels
│   └── embed_corpus.py           # Generate & store section embeddings
├── backend/
│   ├── postgres/   # DB connection + ORM models
│   └── sett/       # Settings loader
├── settings.yaml.example
└── requirements.txt
```

## Setup

### 1. Prerequisites

- Python 3.10+
- PostgreSQL with [pgvector](https://github.com/pgvector/pgvector) extension
- OpenAI API key (or Ollama running locally for open-source models)

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure settings

```bash
cp settings.yaml.example settings.yaml
# edit settings.yaml with your DB credentials
```

Also create a `.env` file:

```
OPENAI_API_KEY=sk-...
OPENAI_ORGANIZATION=org-...   # optional
```

### 4. Populate the database (Phase 1 — run once)

Run the indexing scripts on your paper corpus in order:

```bash
# Step 1 — extract entity-relation triples from paper paragraphs
python indexing/entity_extraction.py

# Step 2 — canonicalise entity names
python indexing/canonicalize_entities.py

# Step 3 — canonicalise relation labels
python indexing/canonicalize_relations.py

# Step 4 — generate and store section embeddings for VectorRAG
python indexing/embed_corpus.py
```

Each script reads paper text from PostgreSQL and writes results back. See the script headers for configurable parameters (model, input table, etc.).

### 5. Run the app (Phase 2)

```bash
streamlit run app/app.py
```

Open `http://localhost:8501`, select Graph or Vector mode from the sidebar, confirm settings, and ask a question.

## Database schema (required tables)


| Table                                  | Used by                                  |
| -------------------------------------- | ---------------------------------------- |
| `papers`                               | Paper metadata (doi, title)              |
| `paper_texts`                          | Paragraph-level text chunks              |
| `knowledge_graph_entity_tuples`        | Extracted KG triples                     |
| `knowledge_graph_canonical_entities`   | Canonicalised entity mappings            |
| `knowledge_graph_canonical_embeddings` | Entity embeddings for canonical matching |
| `vector_rag_embeddings`                | Section-level embeddings for VectorRAG   |
| `rag_api_requests`                     | Query + response logging                 |
| `rag_query_log`                        | Session-level query logging + feedback   |


## Benchmark

113 question-answer pairs over PHA and biodegradable polymer literature are provided in `[benchmark/pha_benchmark_113_questions.csv](benchmark/pha_benchmark_113_questions.csv)`. Each row contains the source paper DOI, the paper section, the question, and the expected answer. Source paper texts are not included as they are subject to publisher copyright - use the DOI to retrieve them via your institution.

## Models used


| Component               | Model                                     |
| ----------------------- | ----------------------------------------- |
| Entity extraction       | GPT-4o-mini or Llama 3.1 70B (via Ollama) |
| Canonical matching      | all-MiniLM-L6-v2 (sentence-transformers)  |
| Cross-encoder reranking | cross-encoder/ms-marco-MiniLM-L-6-v2      |
| VectorRAG embeddings    | Qwen/Qwen3-Embedding-4B                   |
| Answer generation       | GPT-4o-mini (default) or Llama 3.1 70B    |


