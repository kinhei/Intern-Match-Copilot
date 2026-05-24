# Intern Match Copilot

Intern Match Copilot is a LangGraph-powered RAG application for comparing candidate documents against internship descriptions. It retrieves evidence from CVs, project notes, and job postings, ranks internship fit, audits whether claims are grounded, and returns practical application next steps through a Streamlit UI.

The project is designed as an AI engineering portfolio piece: it focuses on retrieval quality, structured LLM outputs, graph orchestration, evidence traceability, and testable fallback behavior.

## Demo

### Web Overview And Match Results

The Streamlit interface lets users upload candidate materials and internship descriptions, build a document index, rank roles, and inspect the evidence audit for the generated recommendation.

![Intern Match Copilot web overview and match results](docs/assets/demo-overview-results.png)

### Agent Workflow Trace

The agent trace exposes the supervised LangGraph route, including candidate retrieval, job requirement retrieval, role ranking, match analysis, evidence auditing, action generation, and response formatting.

![Intern Match Copilot agent workflow trace](docs/assets/demo-agent-workflow.png)

## Highlights

- **Multi-agent LangGraph workflow**: a supervisor routes requests through retrieval, ranking, match analysis, evidence auditing, revision, action generation, and response formatting.
- **Grounded RAG pipeline**: documents are loaded, chunked with metadata, embedded, stored in Chroma, and retrieved as source-backed evidence.
- **Evidence audit loop**: match claims are checked against retrieved chunks, unsupported claims can be revised, and confidence is shown in the UI.
- **Structured outputs**: Pydantic schemas validate match results, role rankings, audit results, and generated career actions.
- **Model flexibility**: OpenRouter or OpenAI-compatible embeddings can be used, with deterministic local fallbacks for testing.
- **Observable demo UI**: Streamlit shows role rankings, evidence confidence, agent traces, retrieved chunks, and the final answer.
- **Test coverage**: focused pytest coverage verifies retrieval, graph routing, schema validation, fallback behavior, response formatting, and UI helpers.

## Architecture

```text
User query
  -> Supervisor router
  -> Candidate evidence retriever
  -> Job requirement retriever
  -> Role ranking agent
  -> Match analysis agent
  -> Evidence auditor
  -> Claim revision agent when needed
  -> Action generator
  -> Response formatter
  -> Streamlit UI
```

Core modules:

```text
app/
  graph/      LangGraph state, supervisor routing, workflow nodes, response formatting
  models/     Pydantic schemas for structured LLM outputs
  rag/        Loading, splitting, embeddings, Chroma vector store, retrieval
  services/   LLM client configuration
  ui/         Streamlit application
tests/        Unit and graph behavior tests
```

## Quick Start

### 1. Create the environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. Configure models

For hosted LLM responses and higher-quality embeddings, set an OpenRouter key in `.env`:

```bash
LLM_PROVIDER=openrouter
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_CHAT_MODEL=openai/gpt-oss-120b

EMBEDDING_PROVIDER=openrouter
OPENROUTER_EMBEDDING_MODEL=nvidia/llama-nemotron-embed-vl-1b-v2:free
```

For no-cost local testing, use deterministic local embeddings:

```bash
EMBEDDING_PROVIDER=local_hash
```

Without a hosted chat key, the graph still runs with deterministic fallback logic so the workflow and tests remain usable.

### 3. Run the app

```bash
.venv/bin/streamlit run app/ui/streamlit_app.py
```

Open the Streamlit URL, upload a CV, project notes, and internship descriptions, then build the document index and run a match analysis.

### 4. Run tests

```bash
.venv/bin/python -m pytest -v
```

## Self-Deploy With Docker

Build and run locally:

```bash
docker build -t intern-match-copilot .
docker run --env-file .env -p 8501:8501 intern-match-copilot
```

Then open:

```text
http://localhost:8501
```

Deployment notes:

- Do not commit `.env`, `.streamlit/secrets.toml`, uploaded documents, or Chroma database files.
- Provide model credentials through the host platform's secret manager.
- Expose port `8501` for Streamlit.
- Persist `chroma_db/` only if you want indexes to survive container restarts; otherwise the app can rebuild indexes from uploaded files.

## Privacy

This repository intentionally excludes local raw documents, uploaded files, secrets, vector databases, virtual environments, caches, and generated system files. Users provide their own documents at runtime.

## Roadmap

- Add a repeatable evaluation harness for retrieval recall, grounded-claim precision, ranking quality, and latency.
- Add CI for tests and linting.
- Add richer requirement extraction and scoring rubrics for internship descriptions.
