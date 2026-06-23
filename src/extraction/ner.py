"""
KG Enrichment Pipeline — Steps 1, 2, and 3.

Step 1 — Raw Text Input
Step 2 — Named Entity Recognition via LLM
Step 3 — Normalization and KG Entity Resolution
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
import requests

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


def run_step1_raw_text_input(cfg: dict, base_dir: Path) -> str:
    texts_dir = resolve_path(base_dir, cfg["paths"]["texts_dir"])
    file_path = texts_dir / cfg["paths"]["input_text_file"]
    with open(file_path, encoding="utf-8") as f:
        input_text = f.read()
        print(input_text)
        print(f"Character count: {len(input_text)}")
        print(f"Word count: {len(input_text.split())}")
    return input_text


def run_step2_ner(input_text: str, generative_model: genai.GenerativeModel) -> tuple[list, list, dict]:
    ner_prompt = f"""You are a biomedical named entity recognition expert.

Extract all biomedical named entities from the text below.
Group all surface forms of the same real-world entity under a single canonical name.

ENTITY TYPES — classify each entity as exactly one of:
- Compound : drugs, antibody-drug conjugates, payloads, small molecules, chemical agents
- Gene     : genes, proteins, receptors, enzymes (treat as interchangeable)
- Disease  : specific named diseases or cancer subtypes only

CANONICAL NAME CONVENTIONS:
- Compound : use the INN (International Nonproprietary Name) if known,
             otherwise use the most common name in scientific literature
- Gene     : use the official HGNC gene symbol
             convert any protein name, enzyme description, or alias to its
             HGNC symbol before assigning as canonical name
- Disease  : use the full preferred clinical term
             expand any abbreviation to its full standard name

GROUPING RULES:
- Identify all surface forms under which the same real-world entity appears in the text
- Assign one canonical name per unique real-world entity
- Do not create separate entries for the same real-world entity
- Do not group a drug conjugate with its payload — these are distinct entities
  even if one is a chemical component of the other

REJECT any entity that belongs to the following categories:
- Biological processes or molecular events
- Organisms, species, or animal models
- Experimental or laboratory model types
- Cellular components, organelles, or anatomical structures
- Clinical outcome measures or statistical descriptors
- Generic or non-specific disease descriptors
- Functional descriptions of a compound rather than its name

OUTPUT FORMAT:
Return a valid JSON array only. No explanation, no markdown, no preamble.
Each object must have exactly three keys: canonical_name, entity_type, surface_forms.
surface_forms is a list of all forms under which this entity appears in the text.
If an entity appears under only one form, surface_forms contains just that one string.
[
  {{
    "canonical_name": "<single canonical name>",
    "entity_type":    "Compound|Gene|Disease",
    "surface_forms":  ["<form 1>", "<form 2>", ...]
  }},
  ...
]

TEXT:
{input_text}"""

    ner_raw = generative_model.generate_content(ner_prompt).text
    ner_json = re.sub(r"^```(?:json)?\s*|```\s*$", "", ner_raw.strip(), flags=re.M)
    ner_data = json.loads(re.search(r"\[.*\]", ner_json, re.S).group())

    entities = [
        {"text": e["canonical_name"], "entity_type": e["entity_type"]}
        for e in ner_data
    ]

    surface_to_canonical = {
        surface.lower().strip(): e["canonical_name"]
        for e in ner_data
        for surface in e["surface_forms"]
    }

    print("Entities:")
    for e in entities:
        print(f"  {e['text']} | {e['entity_type']}")

    print("\nSurface form map:")
    for surface, canonical in surface_to_canonical.items():
        print(f"  '{surface}' → '{canonical}'")

    print(ner_data)

    compounds = [e["text"] for e in entities if e["entity_type"] == "Compound"]
    genes = [e["text"] for e in entities if e["entity_type"] == "Gene"]
    diseases = [e["text"] for e in entities if e["entity_type"] == "Disease"]

    print("========== STEP 2: RAW NER OUTPUT ==========")
    print(f"\nTotal entities extracted: {len(entities)}\n")
    print(f"Compounds : {compounds}\n")
    print(f"Genes     : {genes}\n")
    print(f"Diseases  : {diseases}\n")

    return ner_data, entities, surface_to_canonical


def run_step3_normalization(
    ner_data: list,
    cfg: dict,
    base_dir: Path,
) -> tuple[pd.DataFrame, list]:
    tables_dir = resolve_path(base_dir, cfg["paths"]["tables_dir"])
    drkg_path = tables_dir / cfg["paths"]["drkg_table"]
    drkg1 = pd.read_parquet(drkg_path)
    print(drkg1.head())

    lookup = {}
    for _, r in drkg1.iterrows():
        lookup[r["source_name"].lower().strip()] = (r["source_name"], r["source_id"])
        lookup[r["target_name"].lower().strip()] = (r["target_name"], r["target_id"])

    def lookup_names(names):
        for name in names:
            key = name.lower().strip()
            if key in lookup:
                return lookup[key][0], lookup[key][1]
        return None, None

    hgnc_cfg = cfg["hgnc"]

    rows = []
    for e in ner_data:
        canonical_name = e["canonical_name"].strip()
        etype = e["entity_type"]
        surface_forms = e.get("surface_forms", [canonical_name])
        all_names = [canonical_name] + surface_forms
        canon_name, canon_id, is_new, needs_review = canonical_name, None, True, True

        found_name, found_id = lookup_names(all_names)
        if found_name:
            canon_name, canon_id, is_new, needs_review = found_name, found_id, False, False

        if is_new:
            if etype == "Gene":
                try:
                    docs = requests.get(
                        f"{hgnc_cfg['base_url']}{canonical_name}",
                        headers={"Accept": hgnc_cfg["accept_header"]},
                        timeout=hgnc_cfg["timeout"],
                    ).json()["response"]["docs"]
                    sym = docs[0]["symbol"] if docs else None
                    if sym:
                        found_name, found_id = lookup_names([sym])
                        if found_name:
                            canon_name, canon_id, is_new, needs_review = found_name, found_id, False, False
                except Exception:
                    pass

        rows.append({
            "text": canonical_name,
            "entity_type": etype,
            "surface_forms": surface_forms,
            "canon_name": canon_name,
            "canon_id": canon_id,
            "is_new": is_new,
            "needs_review": needs_review,
        })

    normalized_entities, seen = [], set()
    for row in rows:
        key = (row["canon_name"].lower(), row["entity_type"])
        if key not in seen:
            seen.add(key)
            normalized_entities.append({
                "text": row["text"],
                "entity_type": row["entity_type"],
                "surface_forms": row["surface_forms"],
                "canonical_name": row["canon_name"],
                "canonical_id": row["canon_id"],
                "is_new_node": row["is_new"],
                "needs_review": row["needs_review"],
            })

    print(f"\n{'='*60}")
    print("STEP 3: NORMALIZED ENTITIES")
    print(f"{'='*60}")
    print(f"Total unique entities: {len(normalized_entities)}\n")
    for e in normalized_entities:
        status = "new node" if e["is_new_node"] else f"ID: {e['canonical_id']}"
        print(f"  {e['canonical_name']} | {e['entity_type']} | {status}")

    return drkg1, normalized_entities


def save_ner_output(state_path: Path, state: dict) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    with open(state_path, "wb") as f:
        pickle.dump(state, f)


def run_pipeline(config_path: Path | None = None) -> None:
    cfg, base_dir = load_config(config_path)
    generative_model = configure_generative_model(cfg)

    input_text = run_step1_raw_text_input(cfg, base_dir)
    ner_data, entities, surface_to_canonical = run_step2_ner(input_text, generative_model)
    drkg1, normalized_entities = run_step3_normalization(ner_data, cfg, base_dir)

    state_path = resolve_path(base_dir, cfg["paths"]["pipeline_state"]["ner_output"])
    save_ner_output(
        state_path,
        {
            "input_text": input_text,
            "ner_data": ner_data,
            "entities": entities,
            "surface_to_canonical": surface_to_canonical,
            "normalized_entities": normalized_entities,
            "drkg1": drkg1,
        },
    )
    print(f"\nNER pipeline state saved to: {state_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run NER and entity resolution (Steps 1-3).")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config.yaml (default: config.yaml alongside this script).",
    )
    args = parser.parse_args()
    run_pipeline(args.config)
