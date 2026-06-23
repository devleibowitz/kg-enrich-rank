"""Shared KG dataframe contract used by extraction and ranking stages."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# biomedical-kg-pipeline/ (two levels above src/kg/)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

KG_COLUMNS = [
    "source_id",
    "source_name",
    "source_type",
    "relation",
    "target_id",
    "target_name",
    "target_type",
    "edge_type",
]

ENTITY_TYPES = frozenset({"Compound", "Gene", "Disease", "Pathway", "Symptom"})

TRIPLET_COLUMNS = [
    "subject",
    "relation",
    "object_",
    "subject_type",
    "object_type",
    "confidence",
    "needs_review",
]

ALLOWED_EDGE_TYPES = frozenset(
    {
        "Compound-Gene",
        "Compound-Disease",
        "Gene-Gene",
        "Gene-Pathway",
        "Gene-Disease",
        "Disease-Disease",
    }
)

PHARMACODYNAMIC_RELATIONS = frozenset(
    {
        "other",
        "inhibition",
        "antagonist",
        "activation",
        "blocker",
        "binding",
        "upregulation",
        "metabolism",
        "downregulation",
        "enzyme_activity",
        "transport",
        "target",
        "enzyme",
    }
)

HARD_EXCLUDE_RELATIONS = frozenset({"contraindicate", "side_effect"})


def resolve_project_path(relative_path: str | Path) -> Path:
    """Resolve a path relative to the repository root."""
    return (PROJECT_ROOT / relative_path).resolve()


def normalize_edge_types(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize edge_type column from colon to hyphen format."""
    out = df.copy()
    if "edge_type" in out.columns:
        out["edge_type"] = out["edge_type"].astype(str).str.replace(":", "-", regex=False)
    return out


def validate_kg_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and return a KG dataframe conforming to the shared contract."""
    missing = [col for col in KG_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"KG dataframe missing required columns: {missing}")
    return normalize_edge_types(df[KG_COLUMNS].copy())


def load_kg_table(path: str | Path) -> pd.DataFrame:
    """Load a KG table from parquet or CSV and validate schema."""
    path = Path(path)
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported KG file format: {path.suffix}")
    return validate_kg_schema(df)
