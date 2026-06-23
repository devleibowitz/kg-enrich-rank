# Methodology and Results

## Stage 1 — KG Enrichment

### Methodology

1. **NER**: Gemini extracts Compound/Gene/Disease entities with canonical names and surface forms.
2. **Resolution**: Exact DRKG lookup → HGNC API (genes) → flag unresolved nodes for review.
3. **Relation extraction**: Normalized text with bracketed entities; LLM extracts schema-constrained triplets.
4. **Validation**: Filter by allowed edge types; compare against hand-curated ground truth.

### Evaluation metrics (Dato-DXd case study)

Ground-truth files in `data/texts/` support per-step evaluation:

- Entity extraction precision/recall (surface forms)
- Entity typing accuracy
- Entity grouping/resolution accuracy
- Triplet extraction precision/recall

Run validation after a full Stage 1 pipeline execution:

```bash
python -m src.kg.validation
```

## Stage 2 — Indication Selection

### Algorithm A — Path scoring

- Traverse KG from pharmacodynamic gene targets (≤3 hops)
- Edge weights reflect mechanistic confidence (e.g. `target` > `association`)
- Disease score = Σ (1 / distance^α) across reachable genes

### Algorithm B — RotatE embeddings

- Train RotatE on DRKG (amnesia split holds out 50 drugs for validation)
- Project unseen drug embedding from mechanism triplets
- Score all `treat`-linked diseases via RotatE interaction function

### Validation results (amnesia benchmark)

RotatE validation metrics are produced by `python -m src.ranking.rotate_scorer` with `mode: validation` in config. Key metrics:

| Metric | Description |
|--------|-------------|
| MRR | Mean reciprocal rank of true indications |
| Top-k hit rate | Fraction of true indications ranked ≤ k |
| Macro MRR | Per-drug best-rank aggregation |

Path-based LOO metrics (Hits@5, Hits@10, MRR) are produced by `python -m src.ranking.evaluator`.

### Novel drug (XXX-000) results

Example top indications are saved to:

- `outputs/top10_indications_pathscore.csv`
- `outputs/top10_indications_rotate.csv`
- `outputs/explanation_example.md` (path-based mechanistic explanations)

## Presentation

> **TODO:** Export the original PowerPoint to `design/presentation.pdf` and commit.
> No source `.pptx` was found in the repository at migration time.
