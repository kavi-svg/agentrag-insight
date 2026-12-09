# AgentRAG Insight

A Django-based retrieval-augmented generation (RAG) app for asking questions about a document collection and receiving evidence-grounded answers.

## Features

- Ingests and chunks local `.txt` and `.md` documents.
- Stores documents, chunks, embeddings, and query logs in the database.
- Uses a Planner, Retriever, Analyst, and Validator pipeline with citations and groundedness checks.
- Works offline by default with hashing embeddings and extractive answers; no API key is required.

## Requirements

- Python 3.12 or newer
- Django 5.x
- NumPy

## Run locally (Windows PowerShell)

Run these commands from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install "Django>=5.0,<6.0" "numpy>=1.26"
python manage.py migrate
python manage.py ingest_docs .
python manage.py runserver
```

The sample `.txt` documents are in the repository root, so `ingest_docs .` loads them. Open http://127.0.0.1:8000/ in your browser.

## Ask a question

```powershell
python manage.py ask 'How does RAG reduce hallucinations?'
```

## API

- `POST /api/ask/` - ask a question
- `POST /api/ingest/` - add a document
- `GET /api/documents/` - list documents
- `GET /api/analytics/` - view query analytics
- `GET /api/health/` - check service status

## Tests

```powershell
python manage.py test
```

## Project layout

- `config/` - Django settings and URL configuration
- `insight/` - models, API views, document ingestion, retrieval, and agent pipeline
- `manage.py` - Django management commands
