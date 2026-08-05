# Phi

Phi is a local AI research system that combines retrieval-augmented generation, deterministic tools, planning, routing, evaluation, and controlled learning workflows around locally hosted Ollama models.

The repository is broader than a basic RAG wrapper. Its current architecture includes a DuckDB knowledge layer, a world-controller routing policy, finance-oriented tools, benchmark evaluation, candidate-model promotion and rollback, curriculum production, a CLI, and a FastAPI interface.

> **Status:** Active research prototype. Phi is intended for local experimentation and evaluation, not production deployment.

## What Phi Does

- Runs local language models through [Ollama](https://ollama.com/).
- Ingests PDF and EPUB sources into a local DuckDB knowledge base.
- Retrieves evidence through keyword, vector, or hybrid search.
- Routes requests between base-model answers, RAG, deterministic tools, code mode, clarification, and safety responses.
- Executes trusted or approved tools, including DCF and financial-ratio calculations.
- Logs routing decisions, answers, tool usage, and evaluation outcomes.
- Evaluates raw and Phi-controlled responses against benchmark datasets.
- Builds training candidates from evaluation failures and applies promotion gates before activation.
- Produces evidence-grounded curriculum modules through a staged, checkpointed pipeline.
- Exposes the system through an interactive CLI and an optional HTTP API.

## High-Level Architecture

| Layer | Responsibility | Primary paths |
|---|---|---|
| Interfaces | Interactive CLI, direct query entry point, and HTTP API | `bin/phi`, `core/src/ask_phi.py`, `core/src/api_server.py` |
| Controller | Feature extraction, route selection, policy overrides, fallbacks, and experience logging | `core/learning/world_embedding/`, `core/src/ask_phi.py` |
| Retrieval | Document ingestion, chunking, embeddings, keyword/vector search, and source filtering | `core/src/ingest_pdfs.py`, `core/src/embed_index.py`, `core/src/retrieve.py` |
| Storage | Documents, chunks, embeddings, and ingestion audit records in DuckDB | `core/src/db_manager.py`, `core/db/phi.duckdb` |
| Planning | Query classification, structured plans, and planner fallback | `core/agent/planner.py` |
| Tools | Tool routing, input extraction, execution, lifecycle controls, and registry | `core/tools/` |
| Evaluation | ARC Challenge, GSM8K, TruthfulQA, MMLU Finance, scoring, and comparisons | `core/evals/standard_benchmarks/` |
| Learning | Failure extraction, dataset construction, candidate training, evaluation, promotion, and rollback | `core/learning/loop/` |
| Content | Evidence mapping and staged curriculum or course production | `core/content/` |
| Copilots | Domain-specific source folders and legacy engineering-copilot experiments | `eng-copilot/`, `fin-copilot/`, `math-copilot/`, `research-copilot/` |
| Tests | Retrieval, tooling, learning, evaluation, and curriculum-pipeline checks | `tests/`, `core/tools/test_*.py` |

## Request Flow

A typical request passes through the following sequence:

1. The CLI, API, or `ask_phi.py` receives a query.
2. Phi extracts routing features and applies explicit policy overrides.
3. The world controller selects an action such as:
   - `answer_from_base`
   - `answer_from_rag`
   - `use_existing_tool`
   - `create_new_tool`
   - `code_mode`
   - `ask_clarification`
   - `refuse_or_warn`
4. Retrieval uses keyword, vector, or hybrid search when local evidence is required.
5. Tool requests are matched against the registry, validated, and executed only when their status allows execution.
6. Planner or deterministic fallback logic handles unsupported or failed routes.
7. The response and execution metadata are logged as experience data for later evaluation and learning.

## Local Knowledge System

Phi stores its local knowledge base in `core/db/phi.duckdb`.

The database contains:

- `documents`: source identity, path, hash, type, size, and ingestion metadata
- `chunks`: chunk text, offsets, page information, and copilot assignment
- `chunk_embeddings`: Ollama-generated embedding vectors
- `ingest_runs`: ingestion-run status and timestamps
- `ingest_events`: per-source ingestion, skip, and failure records

Source material is separated by domain:

- `eng-copilot/inbox/`
- `fin-copilot/inbox/`
- `math-copilot/inbox/`
- `research-copilot/inbox/`

Ingestion supports PDF files, EPUB files, and expanded EPUB directories. Extracted content, databases, source documents, logs, model artifacts, and generated evaluation results are excluded from Git by default.

## Prerequisites

- Python 3.10 or newer
- Ollama running locally
- The `qwen2.5-coder:7b` generation model
- The `nomic-embed-text` embedding model

The repository does not currently include a Python dependency manifest. The code imports at least the following third-party packages:

```text
duckdb
requests
pypdf
fastapi
uvicorn
pydantic
numpy
pandas
scipy
pyyaml
pytest
```

Create an isolated environment and install the required packages before running Phi:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install duckdb requests pypdf fastapi uvicorn pydantic numpy pandas scipy pyyaml pytest
```

Install the local Ollama models:

```bash
ollama pull qwen2.5-coder:7b
ollama pull nomic-embed-text
```

Several entry points default to an Ollama model named `phi`. The repository identifies `qwen2.5-coder:7b` as the base model but does not currently provide a Modelfile. Ensure a local `phi` model or alias exists, or pass `--model qwen2.5-coder:7b` to entry points that accept a model argument.

## Getting Started

### 1. Initialize the database

```bash
python3 core/src/db_manager.py
```

### 2. Ingest source material

Place PDF or EPUB files under the appropriate copilot `inbox/` directory, then run:

```bash
python3 core/src/ingest_pdfs.py
```

See **Known Limitations** before running the current ingestion entry point.

### 3. Generate missing embeddings

```bash
python3 core/src/embed_index.py
```

### 4. Ask Phi directly

```bash
python3 core/src/ask_phi.py \
  --mode world \
  --copilot fin \
  --retrieval hybrid \
  --query "Explain the relationship between WACC and enterprise value."
```

To use the configured base model name explicitly:

```bash
python3 core/src/ask_phi.py \
  --model qwen2.5-coder:7b \
  --mode world \
  --copilot fin \
  --retrieval hybrid \
  --query "Explain the relationship between WACC and enterprise value."
```

### 5. Start the interactive CLI

```bash
python3 bin/phi
```

The CLI supports `world`, `auto`, `explain`, `code`, and `compute` modes, plus optional debug traces.

### 6. Start the API

```bash
export PHOENIX_API_KEY="replace-with-a-local-secret"
python3 core/src/api_server.py
```

The API listens on `http://localhost:8000` and exposes:

- `GET /health`
- `GET /ask`
- `POST /ask`
- `POST /tools/run`

If `PHOENIX_API_KEY` is unset, the current server starts without API-key protection. Do not expose that configuration beyond a trusted local environment.

## Deterministic Tools

Tool metadata and execution status live in `core/tools/registry.json`.

The current registry includes:

- `dcf`: five-year discounted cash-flow and enterprise-value calculation
- `ratios`: current ratio, quick ratio, margins, debt-to-equity, ROE, ROA, and DuPont ROE
- approved generated tools that have passed the repository's lifecycle controls

The runner executes only tools marked `trusted` or `approved`. Input extraction and validation occur before execution. Numeric tool output is treated as the source of truth when Phi generates a natural-language explanation.

## Evaluation

Phi can compare controlled responses against raw Ollama responses across:

- ARC Challenge
- GSM8K
- TruthfulQA
- MMLU Finance

Run a small smoke evaluation:

```bash
python3 core/evals/standard_benchmarks/run_full_eval.py \
  --benchmarks all \
  --limit 5 \
  --systems raw,world
```

Resume the latest incomplete run:

```bash
python3 core/evals/standard_benchmarks/run_full_eval.py --resume
```

Evaluation output records correctness, extracted answers, selected routes, tools used, latency, and errors. The comparison step summarizes raw-model performance against Phi-controlled performance.

## Learning Cycle

The controlled learning workflow:

1. Analyzes the latest evaluation run.
2. Extracts lessons from Phi wins and failures.
3. Builds a training dataset.
4. Trains a candidate routing model.
5. Evaluates the candidate against the active model.
6. Promotes only candidates that pass the promotion gate.

Inspect the workflow without training or promotion:

```bash
python3 core/learning/loop/run_learning_cycle.py --cycle --dry-run
```

Operational commands also support candidate rejection, manual promotion, evaluation, and rollback to the previous model version.

## Curriculum Production

The curriculum subsystem converts an authoritative outline and evidence map into validated learning modules. It includes:

- objective-level evidence mapping
- staged lesson and question generation
- review and repair stages
- checkpoint persistence and resume support
- evidence-strength controls
- overlap checks against source material
- publication gates
- optional cloud escalation controls
- dry-run and write modes

Inspect a configured production run safely with:

```bash
python3 core/content/run_course_production.py \
  --config path/to/course-config.json \
  --dry-run
```

A real run requires valid curriculum, evidence-map, model, provider, and output configuration.

## Testing

Run the repository tests from the project root:

```bash
python3 -m pytest
```

Tests cover major portions of the retrieval, tool, evaluation, world-routing, and curriculum architecture. Passing tests do not by themselves establish production readiness.

## Data and Security Boundaries

- Phi is designed primarily for local execution.
- Knowledge sources and DuckDB state remain local unless external providers are explicitly configured.
- The API should be protected with `PHOENIX_API_KEY`.
- Generated tools are subject to registry status and lifecycle checks before autonomous execution.
- Curriculum cloud escalation is optional and must be configured explicitly.
- Local model output and generated financial analysis should be independently validated before consequential use.
- Phi is a research system, not financial, legal, medical, or investment advice.

## Known Limitations

- Dependency versions are not pinned because the repository has no `requirements.txt`, `pyproject.toml`, or lockfile.
- The repository does not include a Modelfile or reproducible setup for the local Ollama model named `phi`.
- The current `core/src/ingest_pdfs.py` entry point ends with malformed trailing text after `main()` and must be repaired before direct execution.
- Some legacy engineering-copilot code contains machine-specific paths and is not portable without configuration.
- Some benchmark data uses small fallback smoke sets when full local datasets are unavailable.
- Time-sensitive fallback benchmark answers can become stale and should be reviewed before interpreting evaluation results.
- Model, retrieval, tool, and curriculum quality depends on local source quality, model availability, and configuration.
- The API is unauthenticated when `PHOENIX_API_KEY` is unset.
- This repository does not currently publish a license, packaged release, CI status, or production-support policy.

## Project Scope

Phi is an experimental platform for studying how a local language model can be augmented with evidence retrieval, deterministic computation, explicit routing, evaluation feedback, and controlled adaptation. The codebase should be treated as a research environment whose individual subsystems may mature at different rates.
