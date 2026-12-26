# RAG agent on Databricks

**Problem:** policy answers are buried in documents, and a chatbot that guesses is worse than none.

A LangGraph agent searches the documents with Databricks AI Search (hybrid), cites the file it used, keeps conversation memory, masks emails and phone numbers, and is scored with MLflow.

```mermaid
flowchart LR
  A[Markdown docs] --> B[Delta table] --> C[AI Search index] --> D[Agent] --> E[Answer with citation]
  D --> F[MLflow traces and scorers]
```

## Run it
In a Databricks workspace, clone this repo as a Git folder and run `notebooks/01_ingest.py`, `02_agent.py`, then `03_evaluate.py`. Set the widgets to a catalog, schema and model endpoint you have access to.

Tests for the plain Python: `python -m unittest discover -s tests`

## Status
Unit tests and syntax are checked in CI. **The notebooks have not yet been run in a workspace,** so there are no quality scores to report.

## Limits
- Sample data is made up and tiny.
- PII masking is regex only. Memory is in-process and resets on restart.
- No model serving deployment or reranker yet.
- AI Search endpoints and model calls cost money: delete the endpoint when done.
