"""
KG Enrichment Pipeline — Steps 6 and 7.

Step 6 — Schema Validation
Step 7 — Ground Truth Validation
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd

from src.extraction._config import load_config, resolve_path
from src.kg.schema import TRIPLET_COLUMNS


def load_re_output(state_path: Path) -> dict:
    with open(state_path, "rb") as f:
        return pickle.load(f)


def load_gt_ner(filepath: Path) -> list:
    gt = []
    with open(filepath) as f:
        for line in f:
            parts = [p.strip() for p in line.strip().split("|")]
            if len(parts) == 2:
                gt.append({"name": parts[0].lower(), "entity_type": parts[1]})
    return gt


def load_gt_resolution(filepath: Path) -> dict:
    gt = {}
    with open(filepath) as f:
        for line in f:
            parts = [p.strip() for p in line.strip().split("|")]
            if len(parts) == 2:
                canonical = parts[0].lower()
                surfaces = {s.strip().lower() for s in parts[1].split(",")}
                gt[canonical] = surfaces
    return gt


def load_gt_triplets(filepath: Path) -> list:
    gt = []
    with open(filepath) as f:
        for line in f:
            parts = [p.strip() for p in line.strip().split("|")]
            if len(parts) == 5:
                gt.append({
                    "subject": parts[0].lower(),
                    "relation": parts[1].lower(),
                    "object_": parts[2].lower(),
                    "subject_type": parts[3],
                    "object_type": parts[4],
                })
    return gt


def run_step6_schema_validation(
    triplets: list,
    compound_gene_relations: list,
    compound_disease_relations: list,
) -> tuple[list, list, list]:
    allowed_relations = {
        ("Compound", "Gene"): compound_gene_relations,
        ("Compound", "Disease"): compound_disease_relations,
    }

    def validate_schema(triplets_to_validate):
        accepted, rejected, review_flagged = [], [], []

        for t in triplets_to_validate:
            t = dict(t)
            edge_type = (t["subject_type"], t["object_type"])
            allowed = allowed_relations.get(edge_type, [])

            if len(allowed) == 0:
                rejected.append({**t, "reason": f"invalid edge type: {edge_type}"})
                continue

            if t["relation"] not in allowed:
                rejected.append({**t, "reason": f"invalid relation '{t['relation']}' for {edge_type}"})
                continue

            if t.get("needs_review"):
                review_flagged.append(t)

            accepted.append(t)

        return accepted, rejected, review_flagged

    accepted, rejected, review_flagged = validate_schema(triplets)

    print(f"\n{'='*60}")
    print("STEP 6: SCHEMA VALIDATION")
    print(f"{'='*60}")
    print(f"Triplets before : {len(triplets)}")
    print(f"Accepted        : {len(accepted)}")
    print(f"Rejected        : {len(rejected)}")
    print(f"Flagged review  : {len(review_flagged)}")

    return accepted, rejected, review_flagged


def run_step7_ground_truth_validation(
    cfg: dict,
    base_dir: Path,
    ner_data: list,
    normalized_entities: list,
    accepted: list,
) -> None:
    texts_dir = resolve_path(base_dir, cfg["paths"]["texts_dir"])
    gt_files = cfg["paths"]["ground_truth"]
    gt_ner = load_gt_ner(texts_dir / gt_files["ner"])
    gt_resolution = load_gt_resolution(texts_dir / gt_files["kg_resolution"])
    gt_triplets = load_gt_triplets(texts_dir / gt_files["triplets"])

    extracted_surfaces = {
        s.lower().strip()
        for e in ner_data
        for s in e.get("surface_forms", [e["canonical_name"]])
    }
    gt_surfaces = {e["name"] for e in gt_ner}

    tp_extraction = extracted_surfaces & gt_surfaces
    fp_extraction = extracted_surfaces - gt_surfaces
    fn_extraction = gt_surfaces - extracted_surfaces

    print(f"\n{'='*60}")
    print("STEP 1: ENTITY EXTRACTION EVALUATION")
    print(f"{'='*60}")
    print(f"  Precision : {len(tp_extraction)}/{len(tp_extraction) + len(fp_extraction)}")
    print(f"  Recall    : {len(tp_extraction)}/{len(gt_surfaces)}")

    surface_to_type = {
        s.lower().strip(): e["entity_type"]
        for e in ner_data
        for s in e.get("surface_forms", [e["canonical_name"]])
    }
    gt_type_map = {e["name"]: e["entity_type"] for e in gt_ner}

    type_counts = {"Compound": [0, 0], "Gene": [0, 0], "Disease": [0, 0]}
    correct_types, total_tp = 0, 0

    for name in tp_extraction:
        gt_type = gt_type_map[name]
        extracted_type = surface_to_type.get(name)
        type_counts[gt_type][1] += 1
        total_tp += 1
        if extracted_type == gt_type:
            correct_types += 1
            type_counts[gt_type][0] += 1

    print(f"\n{'='*60}")
    print("STEP 2: ENTITY TYPING EVALUATION")
    print(f"{'='*60}")
    print(f"  Overall type accuracy : {correct_types}/{total_tp}")

    print(f"\n{'='*60}")
    print("STEP 5: RELATION EXTRACTION EVALUATION")
    print(f"{'='*60}")

    def triplet_key(t, subj_key="subject", obj_key="object_"):
        return (t[subj_key].lower(), t["relation"].lower(), t[obj_key].lower())

    gt_keys = {triplet_key(t) for t in gt_triplets}
    extracted_keys = {triplet_key(t) for t in accepted}

    tp_re = gt_keys & extracted_keys
    fp_re = extracted_keys - gt_keys
    fn_re = gt_keys - extracted_keys

    print(f"  Precision : {len(tp_re)}/{len(extracted_keys)}")
    print(f"  Recall    : {len(tp_re)}/{len(gt_keys)}")


def save_extracted_triplets(cfg: dict, base_dir: Path, accepted: list) -> Path:
    """Persist accepted triplets to outputs/extracted_triplets.csv."""
    output_path = resolve_path(base_dir, cfg["paths"]["outputs"]["extracted_triplets"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [c for c in TRIPLET_COLUMNS if c in (accepted[0] if accepted else {})]
    extra = ["review_reason"] if accepted and "review_reason" in accepted[0] else []
    df = pd.DataFrame(accepted)
    if not df.empty:
        df = df[[c for c in columns + extra if c in df.columns]]
    df.to_csv(output_path, index=False)
    print(f"\n✓ Saved extracted triplets to {output_path}")
    return output_path


def run_pipeline(config_path: Path | None = None) -> None:
    cfg, base_dir = load_config(config_path)
    re_state_path = resolve_path(base_dir, cfg["paths"]["pipeline_state"]["re_output"])
    re_state = load_re_output(re_state_path)

    ner_data = re_state["ner_data"]
    normalized_entities = re_state["normalized_entities"]
    triplets = re_state["triplets"]
    compound_gene_relations = re_state["compound_gene_relations"]
    compound_disease_relations = re_state["compound_disease_relations"]

    accepted, rejected, review_flagged = run_step6_schema_validation(
        triplets,
        compound_gene_relations,
        compound_disease_relations,
    )
    run_step7_ground_truth_validation(
        cfg,
        base_dir,
        ner_data,
        normalized_entities,
        accepted,
    )
    save_extracted_triplets(cfg, base_dir, accepted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run schema and ground-truth validation (Steps 6-7).")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config.yaml (default: config.yaml alongside this script).",
    )
    args = parser.parse_args()
    run_pipeline(args.config)
