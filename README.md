# Agentic RAG on NVIDIA NIM

A self-correcting, multi-step **agentic RAG** assistant built on the NVIDIA inference
stack and orchestrated with **LangGraph**. Models are served by **NVIDIA NIM**
(via the free hosted endpoints on `build.nvidia.com`), retrieval uses a
**NeMo Retriever embedding** model + FAISS, safety is enforced with **NeMo
Guardrails**, and the whole thing is containerised with an eval suite and CI.

It is designed as a single portfolio + study artifact that touches almost every
domain on **both** NVIDIA exam blueprints:

- **NCA-GENL** — Generative AI with LLMs (Associate)
- **NCP-AAI** — Agentic AI (Professional)

> Runs end-to-end for **free** against the hosted NIM endpoints. No local GPU
> and no paid services are required.

---

## Why this is "agentic" and not just RAG

A plain RAG pipeline retrieves once and answers. This graph reasons about its own
retrieval and self-corrects — the recognisable Corrective-RAG (CRAG) pattern:

```mermaid
flowchart TD
    A[User question] --> G1{input guardrail}
    G1 -- blocked --> X[Safe refusal]
    G1 -- allowed --> R[retrieve]
    R --> GD[grade_documents]
    GD -- relevant docs --> GEN[generate]
    GD -- weak/irrelevant --> TQ[transform_query]
    TQ --> R
    GEN --> G2{output guardrail}
    G2 --> ANS[Answer + sources]
```

The `grade_documents` and `transform_query` nodes give the system a plan-act-reflect
loop with a retry budget — that is the agentic behaviour the NCP-AAI blueprint cares
about (reasoning, planning, self-correction), not just a linear chain.

---

## Demo

Asking a question runs the full agentic loop — retrieve, grade, generate — with
each node traced for latency:

```text
> How many days can I work remotely?
node=retrieve         duration_ms=883   n_docs=3
node=grade_documents  duration_ms=2425  kept=1
node=generate         duration_ms=908   chars=66

You can work remotely up to 3 days per week with manager approval.
sources: remote_work_policy.md
```

Note `grade_documents` retrieved 3 chunks but **kept only 1** as relevant before
generating — the Corrective-RAG grader filtering out irrelevant context, visible
in the trace. Ask something outside the corpus and the graph rewrites the query
and retries before conceding it lacks the answer.

![CLI trace showing retrieve, grade, and generate nodes](docs/screenshots/nvidiaRAG1.jpg)

---

## Results

The eval harness (`python -m eval.run_eval`) runs a labelled question set through
the agent and grades each answer with an LLM-as-judge:

```text
[1] PASS  How many days can I work remotely each week?
[2] PASS  What is the home-office stipend?
[3] PASS  How much annual leave do full-time employees get?
[4] PASS  When is a receipt required for expenses?
[5] PASS  What is the parental leave for the primary caregiver?

accuracy: 5/5 = 100%
avg latency: 3.9s
```

![Eval results: 5/5 pass, 3.9s average latency](docs/screenshots/nvidiaRAG2.jpg)

**Performance note.** Per-node timing shows `grade_documents` (~2s) dominates
latency because it makes one LLM call per retrieved document, sequentially.
Batching the documents into a single grading call or grading them in parallel is
the obvious next optimization and would roughly halve end-to-end latency.

---

## How it maps to the exam blueprints

| Component | File | NCA-GENL domain | NCP-AAI domain |
|---|---|---|---|
| NIM chat client (OpenAI-compatible) | `src/llm.py` | LLM integration & deployment | Knowledge integration & agent dev |
| NeMo Retriever embeddings + FAISS | `src/embeddings.py`, `src/ingest.py`, `src/retriever.py` | RAG, data preprocessing | Retrieval pipelines |
| LangGraph state machine | `src/graph.py` | — | Agent architecture & design, agent development |
| Document grading / query rewrite | `src/graph.py` | prompt engineering | Reasoning & planning |
| NeMo Guardrails | `src/guardrails.py`, `config/guardrails/` | alignment | Reliability guardrails |
| Tracing + token/latency logging | `src/observability.py` | experimentation | Observability |
| Eval harness (LLM-as-judge) | `eval/run_eval.py` | experiment design, evaluation | Evaluation & tuning |
| Docker + compose + CI | `Dockerfile`, `docker-compose.yml`, `.github/` | software development | Deployment & scaling |

---

## Prerequisites

1. Python 3.10+
2. A free NVIDIA API key: sign up at <https://build.nvidia.com>, generate a key
   (it looks like `nvapi-...`). The free tier ships with API credits — enough to
   build and demo this project.

## Quickstart

```bash
# 1. install
make setup                      # or: pip install -r requirements.txt

# 2. configure
cp .env.example .env            # then paste your nvapi-... key into .env

# 3. build the vector index from data/sample_docs
make ingest

# 4. ask questions
make run
# > What is the remote-work policy?

# optional: run the evaluation suite
make eval
```

Or with Docker:

```bash
docker compose build
docker compose run --rm app python -m src.ingest
docker compose run --rm app python -m src.app
```

## Project structure

```
agentic-rag-nim/
├── src/
│   ├── settings.py        # env-driven config (endpoints, model names, flags)
│   ├── llm.py             # ChatNVIDIA factory -> NIM
│   ├── embeddings.py      # NVIDIAEmbeddings factory -> NeMo Retriever
│   ├── ingest.py          # load docs -> split -> embed -> FAISS index
│   ├── retriever.py       # load FAISS index, expose retriever
│   ├── guardrails.py      # NeMo Guardrails wrapper (optional, flag-gated)
│   ├── graph.py           # LangGraph CRAG agent
│   ├── observability.py   # timing + token logging, optional tracing
│   └── app.py             # CLI entrypoint
├── config/guardrails/     # NeMo Guardrails config.yml + Colang rails
├── data/sample_docs/      # tiny sample knowledge base (swap for your own)
├── eval/                  # dataset.jsonl + run_eval.py
├── tests/                 # smoke tests (run offline in CI)
└── .github/workflows/     # lint + test pipeline
```

## Swapping models

Every model is a one-line change in `.env`. Browse the catalog at
`build.nvidia.com/models` and paste the model string. The code talks to the
OpenAI-compatible NIM endpoint, so switching providers is just a base-URL + key
change if you ever move off NVIDIA.

## Cost

Building and demoing this is **free** on the hosted NIM endpoints. You only pay
if you (a) take the actual certification exams, or (b) move this to a production
deployment that needs an NVIDIA AI Enterprise license — neither is required for a
portfolio piece.

## Stretch goals

- Add a web fallback node (tool use) when the local corpus can't answer.
- Add a second agent (a "critic") and turn this into a multi-agent graph.
- Self-host the NIM container instead of using hosted endpoints (free for dev).
- Add a Streamlit/Gradio UI and screenshots for the README.

## License

MIT
