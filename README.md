# E-commerce Knowledge Graph RAG

Hybrid Graph RAG application that translates natural-language questions into safe, read-only SQLite queries using **Neo4j AuraDB** (Knowledge Graph + Vector Search), **Sentence Transformers** (`all-MiniLM-L6-v2`), **Groq** (`openai/gpt-oss-20b`), **FastAPI**, and **React + Vite**.

## Architecture Overview

- **SQLite (`data/ecommerce.db`)**: Relational store with 15 e-commerce tables, sample data, and 20 foreign-key constraints executed in strict read-only mode (`?mode=ro` + SQL authorizer + AST/keyword validator).
- **Neo4j AuraDB (Unified Graph + Vector Store)**:
  - **Knowledge Graph**: `15` `:Table` nodes, `105` `:Column` nodes, `105` `[:HAS_COLUMN]` relationships, and `20` `[:REFERENCES]` foreign-key relationships.
  - **Schema Vector Storage (In-Node)**: `embedding` vectors (384 dimensions, `COSINE` similarity) are stored directly on the `15` `:Table` nodes and `105` `:Column` nodes, indexed via `table_embedding_idx` and `column_embedding_idx`.
- **Hybrid Graph RAG Retrieval (`retrieval/hybrid_retriever.py`)**:
  1. Embeds the user question with `sentence-transformers/all-MiniLM-L6-v2`.
  2. Queries Neo4j vector indexes (`table_embedding_idx` and `column_embedding_idx`) directly on `:Table` and `:Column` nodes.
  3. Traverses `[:HAS_COLUMN]` and `[:REFERENCES]` in Neo4j for shortest join paths, 1-hop neighbors, and 2-hop foreign-key parents.
- **NL2SQL & Safe Execution (`nl2sql/`, `sql_guard/`)**: Generates SQLite queries via Groq JSON mode, validates read-only `SELECT` safety, schema validity, JOIN keys, and row limits, executes safely, and synthesizes grounded answers.
- **React Dashboard (`frontend/`)**:
  - **Chat**: Answers with clickable numbered `[1], [2], ...` SQL source citations.
  - **Citations**: Response-specific SQL tables, columns, JOIN FKs, and separated retrieval context.
  - **Knowledge Graph**: Query-specific dynamic subgraph highlighting *Used in SQL*, *Semantic Match*, and *Neo4j Expanded* nodes, plus an optional **View Full Graph** view.

## Environment Variables (`.env`)

Configure a `.env` file in the project root (never commit `.env` to git):

```ini
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=openai/gpt-oss-20b
NEO4J_URI=neo4j+s://<instance-id>.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=your_auradb_password
NEO4J_DATABASE=neo4j
```

Optional settings (`api/config.py`): `CORS_ORIGINS`, `SQLITE_DB_PATH`, `SCHEMA_JSON_PATH`, `NEO4J_TABLE_VECTOR_INDEX`, `NEO4J_COLUMN_VECTOR_INDEX`, `EMBEDDING_MODEL`, `SQL_MAX_ROWS`, `SQL_TIMEOUT_SECONDS`, `RETRIEVAL_TOP_K`, `RETRIEVAL_MAX_TABLES`.

For the frontend (`frontend/.env`):

```ini
VITE_API_BASE_URL=http://127.0.0.1:8000
```

## Setup & Reproduction Commands

1. **Create virtual environment & install dependencies**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Initialize SQLite database, extract schema, and generate semantic YAML**:
   ```powershell
   python init_db.py
   python verify_db.py
   python extract_schema.py
   python generate_semantic_yaml.py
   python validate_semantic_yaml.py
   ```
3. **Migrate Knowledge Graph & build Neo4j vector embeddings**:
   ```powershell
   python migrate_to_neo4j.py
   python build_embeddings.py
   ```
4. **Run Backend & Frontend**:
   ```powershell
   python run_backend.py
   ```
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```
5. **Run Tests & Frontend Build**:
   ```powershell
   python -m unittest discover -s tests -v
   cd frontend; npm run build
   ```

