# PaperCrew

A multi-agent Research Intelligence system built with CrewAI. Instead of
just retrieving and summarizing papers (the standard RAG-over-abstracts
demo), PaperCrew runs a crew of specialized agents that cross-check
claims, critique methodology, surface an under-explored research
direction, and read the publication trend for a query — all on a
curated arXiv corpus, using a fully local/open-source LLM (no paid API
key required).

## What it does

Given a query like *"efficiency tradeoffs in retrieval-augmented
generation"*, PaperCrew retrieves relevant papers from a fixed corpus,
then runs:

- **Scout Agent** — retrieval (Sentence-Transformers + FAISS)
- **Contradiction Agent** — flags genuine points of disagreement between papers
- **Methodology Critic Agent** — scores each paper against a fixed rubric
- **Research Gap Finder Agent** — proposes a candidate under-explored direction from cluster geometry
- **Trend Forecaster Agent** — reads whether the topic is rising/plateauing based on publication years

...and assembles the result into a single **Research Intelligence Brief**, shown in a Streamlit UI.

## Why it's different

Most "AI research paper" projects stop at semantic search +
summarization + clustering. PaperCrew adds a reasoning layer on top —
critique, contradiction detection, and gap-finding — using genuine
multi-agent orchestration (CrewAI) rather than a single-pass RAG chain.
See the roadmap notes for framing caveats (the gap-finder output is a
*candidate* direction, not a confirmed discovery; contradiction
detection is inherently a judgment call and should be spot-checked).

## Setup

```bash
# 1. Clone and install dependencies
pip install -r requirements.txt

# 2. Copy env template and add your free Hugging Face token
cp .env.example .env
# Get a free token at https://huggingface.co/settings/tokens
# and set HF_API_TOKEN in .env

# 3. Pull the corpus (adjust PAPERCREW_CORPUS_NAME in .env first if you want a different niche)
python -m src.ingestion.arxiv_fetcher

# 4. Build the FAISS index
python -m src.indexing.faiss_index

# 5. Run the app
streamlit run app/streamlit_app.py
```

## Deploying to Streamlit Community Cloud

No local model server is needed — the LLM layer is entirely calls to
Hugging Face's hosted Inference API, so the same code runs unchanged
locally and deployed.

1. Get a free Hugging Face account and access token: https://huggingface.co/settings/tokens
2. Build the FAISS index locally first (steps 3–4 above) and commit
   `data/raw/corpus.json`, `data/processed/embeddings.npy`, and
   `data/processed/faiss.index` to the repo — Streamlit Cloud won't run
   the ingestion step for you.
3. In the Streamlit Cloud app settings, add these under **Secrets**:
   ```toml
   HF_API_TOKEN = "hf_your_token_here"
   PAPERCREW_HF_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
   ```
4. Deploy `app/streamlit_app.py` as the entry point.

`streamlit_app.py` automatically mirrors these secrets into environment
variables at startup, so `src/utils/config.py` picks them up the same
way it would from a local `.env` file.

Note: Hugging Face's free Inference API can have a cold-start delay
(the model "waking up") on the first request after idling, and rate
limits are modest — fine for a demo/judge walkthrough, not for heavy
concurrent traffic.

## Running tests

```bash
pytest tests/test_agents.py
```

Tests are structural/contract checks (do agents return the right
shape?), not correctness checks on LLM judgment — see docstring in
`test_agents.py` for why.

## Project structure

```
papercrew/
├── data/                    # raw + processed corpus (gitignored)
├── src/
│   ├── ingestion/           # arXiv corpus pull
│   ├── indexing/            # embeddings + FAISS
│   ├── agents/              # the five agents + CrewAI orchestration
│   ├── analysis/            # clustering + trend math
│   ├── llm/                 # Ollama client wrapper
│   └── utils/               # schemas + config
├── app/                     # Streamlit UI
├── notebooks/                # exploration / EDA, not part of the pipeline
├── tests/
├── requirements.txt
└── .env.example
```

## Known limitations (by design, see roadmap)

- Corpus is deliberately small and single-niche (150–300 papers) rather
  than general-purpose search — this is a demo-quality decision, not a
  scaling limitation of the architecture.
- Gap Finder output should be read as "worth investigating," not "proven
  gap" — sparse regions between clusters sometimes mean the intersection
  genuinely isn't useful.
- Contradiction detection depends on LLM judgment over abstracts only
  (not full papers), so occasional false positives/negatives are
  expected — every flagged claim keeps its source paper attached for
  manual verification.