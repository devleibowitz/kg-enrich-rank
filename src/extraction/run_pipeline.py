"""
Orchestration wrapper for the KG enrichment pipeline.

Runs ner → relation_extraction → validation sequentially because each stage
depends on intermediate state from the previous one.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.extraction import ner, relation_extraction
from src.kg import validation


STAGES = (
    ("ner", ner.run_pipeline, "Steps 1-3: NER and entity resolution"),
    ("relation_extraction", relation_extraction.run_pipeline, "Steps 4-5: Text substitution and relation extraction"),
    ("validation", validation.run_pipeline, "Steps 6-7: Schema and ground-truth validation"),
)


def run_pipeline(config_path: Path | None = None) -> int:
    print(
        "KG Enrichment Pipeline — orchestrated execution\n"
        "NOTE: Stages run sequentially (ner → relation_extraction → validation).\n",
        flush=True,
    )

    started_at = time.time()
    for stage_key, stage_fn, description in STAGES:
        print(f"\n{'='*72}", flush=True)
        print(f"Starting stage: {stage_key} — {description}", flush=True)
        print(f"{'='*72}\n", flush=True)
        try:
            stage_fn(config_path)
        except Exception as exc:
            elapsed = time.time() - started_at
            print(
                f"\nPipeline aborted after {elapsed:.1f}s — "
                f"stage '{stage_key}' ({description}) failed: {exc}",
                flush=True,
            )
            raise

    elapsed = time.time() - started_at
    print(f"\nPipeline completed successfully in {elapsed:.1f}s.", flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the full KG enrichment pipeline (ner → relation_extraction → validation)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config.yaml (forwarded to each stage script).",
    )
    args = parser.parse_args()
    raise SystemExit(run_pipeline(args.config))
