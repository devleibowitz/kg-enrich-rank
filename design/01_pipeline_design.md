# Pipeline Design

## Overview

The biomedical KG pipeline has two stages connected by a shared knowledge graph contract (`src/kg/schema.py`).

```mermaid
flowchart LR
    subgraph stage1 [Stage1_Extraction]
        Text[BiomedicalText] --> NER[NER_LLM]
        NER --> Resolve[EntityResolution]
        Resolve --> RE[RelationExtraction_LLM]
        RE --> Validate[SchemaValidation]
    end

    subgraph shared [Shared_KG_Layer]
        Schema[schema.py]
        GraphBuilder[graph_builder.py]
        Validation[validation.py]
    end

    subgraph stage2 [Stage2_Ranking]
        XXX000[NovelCompoundTriplets] --> PathScore[PathScorer]
        XXX000 --> RotatE[RotatEScorer]
        PathScore --> TopK[TopK_Indications]
        RotatE --> TopK
        TopK --> Explainer[PathExplainer]
    end

    Validate --> Triplets[extracted_triplets.csv]
    Triplets --> GraphBuilder
    GraphBuilder --> PathScore
    GraphBuilder --> RotatE
```

## Stage 1 — KG Enrichment

| Step | Module | Description |
|------|--------|-------------|
| 1–3 | `src/extraction/ner.py` | Load text, LLM NER, DRKG/HGNC entity resolution |
| 4–5 | `src/extraction/relation_extraction.py` | Surface-form substitution, LLM triplet extraction |
| 6–7 | `src/kg/validation.py` | Schema validation + ground-truth evaluation |

Orchestration: `src/extraction/run_pipeline.py` (strictly sequential due to pickle state dependencies).

### Data contract

All KG tables conform to columns defined in `src/kg/schema.py`:

`source_id`, `source_name`, `source_type`, `relation`, `target_id`, `target_name`, `target_type`, `edge_type`

## Stage 2 — Indication Selection

| Algorithm | Module | Approach |
|-----------|--------|----------|
| Path (A) | `src/ranking/path_scorer.py` | Weighted shortest-path traversal from pharmacodynamic gene targets |
| RotatE (B) | `src/ranking/rotate_scorer.py` | Out-of-KG drug projection + `treat` relation scoring |

Orchestration: `src/ranking/stage2_pipeline.py`

### Hard filters

- **Pharmacodynamic genes**: Compound→Gene edges with mechanistic relations
- **Hard excludes**: `contraindicate`, `side_effect` Compound→Disease edges removed from candidates

## Configuration

- Stage 1: `src/extraction/config.yaml`
- Stage 2: `src/ranking/config.yaml`

Paths are relative to the repository root (`biomedical-kg-pipeline/`).

## Artifact policy

| Tracked | Gitignored |
|---------|------------|
| `data/sample_kg.csv` | `data/tables/*.parquet` |
| `data/texts/*.txt` | `data/embeddings/` |
| `outputs/*` (samples) | `_pipeline_state/` |
