"""
KG Enrichment Pipeline — Steps 4 and 5.

Step 4 — Text Substitution
Step 5 — Relation Extraction via LLM
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
from pathlib import Path

import google.generativeai as genai
import pandas as pd

from src.extraction._config import load_config, resolve_path


def configure_generative_model(cfg: dict) -> genai.GenerativeModel:
    api_key_env = cfg["api"]["gemini_api_key_env"]
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise EnvironmentError(
            f"Gemini API key not found. Set the {api_key_env} environment variable."
        )
    genai.configure(api_key=api_key)
    return genai.GenerativeModel(cfg["models"]["gemini_model"])


def load_ner_output(state_path: Path) -> dict:
    with open(state_path, "rb") as f:
        return pickle.load(f)


def run_step4_text_substitution(input_text: str, normalized_entities: list) -> tuple[str, list]:
    normalized_text = input_text
    substitutions = []

    all_replacements = []
    for e in normalized_entities:
        canonical = e["canonical_name"] if not e["is_new_node"] else e["canonical_name"].strip()
        for surface in e.get("surface_forms", [e["text"]]):
            all_replacements.append((surface, canonical))

    all_replacements.sort(key=lambda x: len(x[0]), reverse=True)

    for surface, canonical in all_replacements:
        pattern = re.compile(re.escape(surface), re.IGNORECASE)
        replacement = f"[{canonical}]"
        if pattern.search(normalized_text):
            normalized_text = pattern.sub(replacement, normalized_text)
            if surface.lower() != canonical.lower():
                substitutions.append({"from": surface, "to": canonical})

    print(f"\n{'='*60}")
    print("STEP 4: NORMALIZED TEXT")
    print(f"{'='*60}")
    print(normalized_text)
    print(f"\nSubstitutions made: {len(substitutions)}")
    for s in substitutions:
        print(f"  '{s['from']}' → '{s['to']}'")

    return normalized_text, substitutions


def run_step5_relation_extraction(
    drkg1: pd.DataFrame,
    normalized_entities: list,
    normalized_text: str,
    generative_model: genai.GenerativeModel,
) -> tuple[list, list, list]:
    compound_gene_relations = drkg1[
        (drkg1["source_type"] == "Compound")
        & (drkg1["target_type"] == "Gene")
    ]["relation"].unique()
    compound_disease_relations = drkg1[
        (drkg1["source_type"] == "Compound")
        & (drkg1["target_type"] == "Disease")
    ]["relation"].unique()

    entity_ctx = json.dumps([
        {
            "canonical_name": e["canonical_name"],
            "entity_type": e["entity_type"],
            "is_new_node": e["is_new_node"],
        }
        for e in normalized_entities
    ])

    rel_prompt = f"""You are a biomedical relation extraction expert.

Extract all supported relationships between the confirmed entities listed below.
Entities appear in the text wrapped in square brackets e.g. [ibuprofen], [pulmonary hypertension].
Only form triplets using entities from the confirmed list — do not introduce new entities.

ALLOWED RELATIONS BY ENTITY PAIR TYPE:
- Compound → Gene    : {compound_gene_relations}
- Compound → Disease : {compound_disease_relations}

EXTRACTION RULES:
1. Only extract relations between entity pair types listed above
2. Extract ALL relations supported by the text for each entity pair
3. A relation must be explicitly stated or clearly implied by the sentence
4. Use "other" only as a last resort when clearly stated but unmappable

CONFIDENCE SCORING:
- 0.9 : relation verb explicitly present in the sentence
- 0.7 : relation clearly implied by sentence structure
- 0.5 : fallback — relationship present but mechanism unclear

NEEDS REVIEW FLAG:
Set needs_review to true if ANY of the following apply:
- confidence < 0.5
- relation is "other" or "associated_with"
- is_new_node is true for either the source or target entity
Otherwise set needs_review to false.

OUTPUT FORMAT:
Return a valid JSON array only. No markdown. No explanation. No preamble.
Each object must have exactly these keys:
"subject", "relation", "object_", "subject_type", "object_type", "confidence", "needs_review"

CONFIRMED ENTITIES:
{entity_ctx}

TEXT:
{normalized_text}"""

    rel_raw = generative_model.generate_content(rel_prompt).text
    rel_json = re.sub(r"^```(?:json)?\s*|```\s*$", "", rel_raw.strip(), flags=re.M)
    triplets = json.loads(re.search(r"\[.*\]", rel_json, re.S).group())

    new_node_names = {e["canonical_name"].lower() for e in normalized_entities if e["is_new_node"]}
    fuzzy_node_names = {
        e["canonical_name"].lower()
        for e in normalized_entities
        if e["needs_review"] and not e["is_new_node"]
    }

    for t in triplets:
        reasons = []
        for role, name in [("subject", t["subject"]), ("object", t["object_"])]:
            if name.lower() in new_node_names:
                reasons.append(f"unresolved_entity:{role}")
            elif name.lower() in fuzzy_node_names:
                reasons.append(f"ambiguous_entity:{role}")

        if t.get("confidence", 1.0) < 0.7:
            reasons.append("low_confidence_relation")
        if t.get("relation") in ("other", "associated_with"):
            reasons.append("fallback_relation")

        if reasons:
            t["needs_review"] = True
            t["review_reason"] = " | ".join(reasons)
        else:
            t["needs_review"] = False
            t["review_reason"] = None

    print(f"\n{'='*60}")
    print("STEP 5: RAW RELATION EXTRACTION")
    print(f"{'='*60}")
    print(f"Total triplets extracted: {len(triplets)}\n")
    for t in triplets:
        review_str = f"[{t['review_reason']}]" if t["needs_review"] else ""
        print(
            f"  {t['subject']} | {t['relation']} | {t['object_']} | "
            f"conf: {t['confidence']} | review: {t['needs_review']} {review_str}"
        )

    return triplets, list(compound_gene_relations), list(compound_disease_relations)


def save_re_output(state_path: Path, state: dict) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with open(state_path, "wb") as f:
        pickle.dump(state, f)


def run_pipeline(config_path: Path | None = None) -> None:
    cfg, base_dir = load_config(config_path)
    ner_state_path = resolve_path(base_dir, cfg["paths"]["pipeline_state"]["ner_output"])
    ner_state = load_ner_output(ner_state_path)

    input_text = ner_state["input_text"]
    ner_data = ner_state["ner_data"]
    normalized_entities = ner_state["normalized_entities"]
    drkg1 = ner_state["drkg1"]

    normalized_text, substitutions = run_step4_text_substitution(input_text, normalized_entities)

    generative_model = configure_generative_model(cfg)
    triplets, compound_gene_relations, compound_disease_relations = run_step5_relation_extraction(
        drkg1,
        normalized_entities,
        normalized_text,
        generative_model,
    )

    state_path = resolve_path(base_dir, cfg["paths"]["pipeline_state"]["re_output"])
    save_re_output(
        state_path,
        {
            "input_text": input_text,
            "ner_data": ner_data,
            "normalized_entities": normalized_entities,
            "normalized_text": normalized_text,
            "substitutions": substitutions,
            "triplets": triplets,
            "compound_gene_relations": compound_gene_relations,
            "compound_disease_relations": compound_disease_relations,
        },
    )
    print(f"\nRE pipeline state saved to: {state_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run text substitution and relation extraction (Steps 4-5).")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config.yaml (default: config.yaml alongside this script).",
    )
    args = parser.parse_args()
    run_pipeline(args.config)
