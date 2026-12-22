# E-commerce Hybrid Graph RAG Chatbot

An AI-powered conversational system that allows users to interact with e-commerce business data using natural language. It combines **Retrieval-Augmented Generation (RAG), Graph-based retrieval, Hybrid Search, and Natural Language to SQL (NL2SQL)** to generate context-aware and data-grounded responses.

The application uses LangChain for LLM integration, LangGraph for stateful workflow orchestration, Groq for language model inference, Neo4j AuraDB for graph-based knowledge representation, and PostgreSQL for business data and persistent application storage.

## Key Features

### 1. Hybrid Graph RAG
- Combines semantic/vector retrieval and graph-based retrieval.
- Uses Neo4j AuraDB to represent business entities and their relationships.
- Retrieves relevant contextual information to improve response accuracy.
- Combines structured business data with graph relationships.

### 2. Natural Language to SQL (NL2SQL)
- Converts natural-language questions into PostgreSQL queries.
- Allows users to ask questions about customers, products, orders, payments, inventory, and other e-commerce entities.
- Validates generated SQL before execution.
- Uses a dedicated read-only PostgreSQL role for query execution.
- Supports joins and relationship-aware queries.
- Prevents unauthorized database modifications and unsafe SQL operations.

### 3. LangChain Integration
- Uses reusable prompt templates.
- Integrates Groq through ChatGroq.
- Supports structured LLM outputs using Pydantic schemas.
- Organizes prompt construction and model interaction.

### 4. LangGraph Workflow Orchestration
- Implements a stateful RAG workflow using LangGraph.
- Organizes retrieval, SQL generation, query validation, execution, and answer generation into separate workflow nodes.
- Supports conditional routing and bounded retries.
- Uses PostgreSQL checkpointing to persist workflow state across application restarts.

### 5. Persistent Conversational Memory
- Maintains multiple independent conversations.
- Stores conversation history and assistant response metadata in PostgreSQL.
- Restores previous conversations after browser refresh.
- Supports creating, switching, and deleting conversations.
- Preserves conversation context across follow-up questions.
- Uses request identifiers for duplicate-request protection.

### 6. Session Management and Security
- Uses signed HttpOnly browser session cookies.
- Enforces server-side conversation ownership.
- Prevents cross-session access to conversations.
- Implements CSRF origin validation.
- Uses credentialed frontend API requests.
- Keeps database credentials and API secrets outside frontend code.

## Technology Stack

| Layer | Technologies |
|---|---|
| Frontend | React, Vite, JavaScript, CSS |
| Backend | Python, FastAPI |
| LLM Provider | Groq |
| LLM Integration | LangChain, ChatGroq |
| Workflow Orchestration | LangGraph |
| Structured Outputs | Pydantic |
| Graph Database | Neo4j AuraDB |
| Business Database | PostgreSQL |
| Vector Retrieval | Neo4j vector retrieval and existing embedding infrastructure |
| SQL Generation | NL2SQL |
| Deployment Preparation | Vercel, Render |

## System Architecture

```text
                  USER
                   |
                   v
           React + Vite Frontend
                   |
             HTTP API Requests
          (Credentialed Cookies)
                   |
                   v
             FastAPI Backend
                   |
                   v
          LangGraph RAG Workflow
                   |
       +-----------+------------+
       |           |            |
       v           v            v
  Hybrid RAG    NL2SQL       Conversation
  Retrieval     Generation   Management
       |           |            |
       v           v            v
    Neo4j       SQL Guard    PostgreSQL
  AuraDB           |        Application
       |           v         Persistence
       |       PostgreSQL
       |       Read-only DB
       |           |
       +-----------+
             |
             v
      Context Assembly
             |
             v
       Groq LLM via
         LangChain
             |
             v
      Grounded Response
             |
             v
       React Frontend
```

## Database Design

### PostgreSQL

PostgreSQL stores the e-commerce business data and application persistence.

The business database contains 15 tables:

- Customers
- Addresses
- Categories
- Suppliers
- Products
- Inventory
- Orders
- Order Items
- Payments
- Shipments
- Reviews
- Carts
- Cart Items
- Coupons
- Order Coupons

Additional application storage uses a separate `app` schema for sessions, conversation threads, and chat messages. LangGraph checkpoint storage is maintained separately.

### Neo4j AuraDB

Neo4j is used for graph-based knowledge representation and retrieval.

It stores business entities and their relationships, supporting relationship-aware context retrieval and graph-based question answering.

## Application Workflow

1. The user submits a natural-language question through the React frontend.
2. FastAPI receives the request and validates the session and conversation ownership.
3. LangGraph starts or resumes the corresponding conversation workflow.
4. The retrieval stage gathers relevant context from the existing graph and hybrid retrieval infrastructure.
5. The NL2SQL stage generates a PostgreSQL query when structured business data is required.
6. The SQL guard validates the query before read-only execution.
7. Retrieved graph context and database results are passed to the answer-generation stage.
8. Groq generates a context-aware response using LangChain.
9. The response, conversation history, and relevant metadata are persisted in PostgreSQL.
10. The frontend displays the answer and preserves the conversation for future interactions.

## Project Structure

```text
ecommerce-rag/
│
├── api/                    # FastAPI application and API services
├── core/                   # Shared application configuration
├── db/                     # PostgreSQL connections and schema handling
├── knowledge_graph/        # Knowledge graph construction and validation
├── langgraph_workflow/     # Stateful LangGraph workflow
├── nl2sql/                 # Natural-language SQL generation
├── persistence/            # Conversation and session persistence
├── retrieval/              # Hybrid and graph retrieval
├── semantic/               # Semantic schema definitions
├── sql_guard/              # SQL validation and safe execution
├── tests/                  # Unit and integration tests
├── data/                   # Local schema and source data
├── frontend/               # React + Vite application
├── migrate_sqlite_to_postgres.py
├── extract_schema.py
├── render.yaml
└── README.md
```

*Directory names above describe the major project components; the actual repository structure may contain additional modules.*

## Running Locally

### Prerequisites

- Python
- Node.js and npm
- PostgreSQL
- Neo4j AuraDB account or configured Neo4j instance
- Groq API key

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd ecommerce-rag
```

### 2. Configure backend environment

Create your local `.env` using the provided `.env.example`.

Configure the required PostgreSQL, Neo4j, Groq, session, and application settings.

Never commit actual credentials or API keys.

### 3. Install backend dependencies

```bash
python -m venv .venv
```

Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

### 4. Start the backend

```bash
python run_backend.py
```

The API documentation is available through FastAPI Swagger UI at:

```text
http://127.0.0.1:8000/docs
```

Use the configured backend port if it differs from the development default.

### 5. Configure and start frontend

```bash
cd frontend
npm install
```

Create the frontend environment file using `frontend/.env.example` and configure the backend API URL.

Start the development server:

```bash
npm run dev
```

## Testing

Run backend tests:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Build the frontend:

```bash
cd frontend
npm run build
```

Integration tests may require configured PostgreSQL, Neo4j, and Groq credentials.

## Deployment

The project includes deployment configuration for:

- **Frontend:** Vercel
- **Backend:** Render
- **Graph Database:** Neo4j AuraDB
- **Business and Application Database:** PostgreSQL

Production deployment requires configuring environment variables, database connections, allowed CORS origins, and secure cookie settings.

The deployment configuration is provided as preparation; actual production deployment must be completed and verified separately.

## Security Considerations

- Read-only database permissions for NL2SQL execution.
- SQL validation before query execution.
- Signed HttpOnly session cookies.
- Server-side conversation ownership validation.
- CSRF origin checks.
- Environment-based secret management.
- Persistent conversation isolation.

## Project Goal

The goal of this project is to build an intelligent e-commerce assistant that understands natural-language questions, retrieves relevant business knowledge, reasons over graph relationships, queries structured databases safely, and maintains persistent conversational context.

It demonstrates the integration of modern LLM applications, Graph RAG, hybrid retrieval, database querying, workflow orchestration, and secure full-stack development.

## License

Add an appropriate license before making the repository publicly available.
