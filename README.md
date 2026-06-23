# kg-enrich-rank

Two-stage knowledge graph pipeline: enrich a graph from unstructured text, then rank candidate links with path scoring and RotatE embeddings.

> **Note:** Legacy code remains in `part1_kg_enrichment/`, `part2_indication_selection/`, and `RotatE_Indication_Selection/` at the parent repository root. Use this package going forward.

## Repository layout

```
kg-enrich-rank/
├── src/kg/              # Shared schema, graph builder, validation
├── src/extraction/      # Stage 1: NER + relation extraction
├── src/ranking/         # Stage 2: path + RotatE ranking
├── data/                # Sample KG + text inputs (full DRKG parquet gitignored)
├── outputs/             # Example pipeline outputs
├── notebooks/           # End-to-end demo
└── design/              # Architecture and methodology docs
```

## Setup

```bash
cd kg-enrich-rank
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # set GEMINI_API_KEY for Stage 1
```

### Full DRKG tables (local only)

Large parquet files are not committed. Symlink or copy from the parent repo:

```bash
ln -s ../../data/tables data/tables
```

Required files: `drkg1.parquet`, `drkg2.parquet`, `xxx-000.parquet`.

For RotatE production inference, also symlink saved embeddings:

```bash
ln -s ../../data/embeddings data/embeddings
```

## Stage 1 — KG enrichment

Extracts biomedical entities and relations from scientific text via LLM-based NER and relation extraction, then validates triplets against a knowledge graph schema.

Runs sequentially: `ner` → `relation_extraction` → `validation`.

```bash
export PYTHONPATH=.
export GEMINI_API_KEY=your_key

python -m src.extraction.run_pipeline
```

Outputs:
- `_pipeline_state/ner_output.pkl`, `re_output.pkl` (gitignored)
- `outputs/extracted_triplets.csv`

## Stage 2 — Candidate ranking

Ranks biomedical disease indications for a novel compound using graph traversal and RotatE embedding scoring.

```bash
export PYTHONPATH=.

# Path + RotatE ranking for novel compound (XXX-000)
python -m src.ranking.stage2_pipeline

# RotatE validation / training pipeline
python -m src.ranking.rotate_scorer

# Path-based LOO evaluation
python -m src.ranking.evaluator
```

Outputs:
- `outputs/top10_indications_pathscore.csv`
- `outputs/top10_indications_rotate.csv`
- `outputs/explanation_example.md`

## End-to-end demo

Open `notebooks/00_end_to_end_demo.ipynb` for a walkthrough of both stages.

## Design docs

See `design/01_pipeline_design.md` and `design/02_methodology_and_results.md`.
