# FGTR: Fine-Grained Table Retrieval for Multi-Table Question Answering

FGTR constructs a compact, query-relevant **evidence sub-table** from a multi-table
relational database for a natural-language question, via a two-stage hierarchical
pipeline driven by an LLM:

1. **Schema Retrieval** — `question parsing → schema mapping (K-vote) → schema filling (join keys)`
   → the augmented set of query-relevant columns.
2. **Cell Retrieval** — `range parsing → cell mapping (ANN over unique cell values) → cell merge`
   → the rows/cells satisfying the question constraints.

Crucially, the two stages are **connected**: the columns predicted by Schema
Retrieval are what Cell Retrieval operates on (range parsing runs on the predicted
schema, not the gold schema).

## Project layout

```
FGTR/
├── configs/default.yaml        # all non-secret settings
├── fgtr/
│   ├── config.py               # config loader (+ env-only secrets)
│   ├── llm.py                  # OpenAI wrapper (key from env)
│   ├── schema_retrieval/       # question_parsing, schema_mapping, schema_filling, pipeline
│   ├── cell_retrieval/         # range_parsing, indexer, cell_mapping, cell_merge
│   ├── pipeline.py             # end-to-end schema → cell
│   └── eval/                   # schema / cell / end-to-end metrics
├── scripts/                    # CLI entrypoints
└── data/                       # datasets + built indexes (git-ignored)
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env            # then put your real OPENAI_API_KEY in .env
```

The API key is read **only** from the environment (`.env`); it is never stored in
code or committed.

## Data layout

Point `configs/default.yaml` at your data (git-ignored under `data/`):

```
data/bird/sqlite/<db_id>/<db_id>.sqlite   # one SQLite db per db_id
data/bird/questions.json                   # list of question items (see below)
```

Each **question item** is a JSON object:

```json
{
  "db_id": "california_schools",
  "question": "How many schools in Los Angeles ...?",
  "evidence": "optional hint",
  "tables": ["frpm", "schools"],
  "tablesstructure": { "frpm": {"County Name": "county", "...": "..."} },
  "real_columns": ["frpm.county name"]
}
```

## Usage

```bash
# Stage 1 only (writes predictions + prints R/P/F2/SR)
python scripts/run_schema_retrieval.py --dataset bird --limit 100

# Stage 2 over Stage-1 output
python scripts/run_cell_retrieval.py --dataset bird --input outputs/bird_schema.json

# Full pipeline: schema -> cell, with both evals
python scripts/run_end_to_end.py --dataset bird --limit 100
```

All knobs (K, theta, join-key mode, ANN type, top-k, model) live in
`configs/default.yaml`; override with `--config your.yaml`.

## Pipeline at a glance

```
question + multi-table schema
        │  fgtr/schema_retrieval/
        ▼
  question_parsing → schema_mapping (K-vote) → schema_filling (FK | ω)
        │  augmented_columns  ◀── predicted schema (S_aug)
        ▼  fgtr/cell_retrieval/
  range_parsing → cell_mapping (HNSW/exact) → cell_merge
        ▼
  evidence sub-table  →  fgtr/eval/ (R/P/F2/SR)
```
