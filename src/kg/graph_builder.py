"""Load, filter, and build a biomedical knowledge graph from DRKG tables."""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import pandas as pd

from src.kg.schema import (
    ALLOWED_EDGE_TYPES,
    HARD_EXCLUDE_RELATIONS,
    PHARMACODYNAMIC_RELATIONS,
    PROJECT_ROOT,
    load_kg_table,
    normalize_edge_types,
)

KG_PATH = PROJECT_ROOT / "data" / "tables" / "drkg2.parquet"
XXX_000_PATH = PROJECT_ROOT / "data" / "tables" / "xxx-000.parquet"
SAMPLE_KG_PATH = PROJECT_ROOT / "data" / "sample_kg.csv"


def load_kg(path: str | Path = KG_PATH) -> pd.DataFrame:
    """Load KG from parquet or csv and normalize edge_type to hyphen format."""
    df = load_kg_table(path)
    print(f"✓ Loaded KG: {len(df):,} edges from {Path(path).name}")
    print(f"  source_types: {sorted(df['source_type'].unique())}")
    print(f"  target_types: {sorted(df['target_type'].unique())}")
    print(f"  edge_types:   {sorted(df['edge_type'].unique())}")
    return df


def filter_kg(kg_df: pd.DataFrame) -> pd.DataFrame:
    """Keep assignment edge types and drop all Symptom-adjacent rows."""
    before = len(kg_df)
    filtered = kg_df[(kg_df["source_type"] != "Symptom") & (kg_df["target_type"] != "Symptom")]

    print(f"✓ Filtered KG: {before:,} → {len(filtered):,} edges")
    return filtered


def build_graph(filtered_df: pd.DataFrame) -> nx.DiGraph:
    """Build a directed NetworkX graph with node and edge attributes."""
    graph = nx.DiGraph()

    for row in filtered_df.itertuples(index=False):
        for node_id, node_name, node_type in (
            (row.source_id, row.source_name, row.source_type),
            (row.target_id, row.target_name, row.target_type),
        ):
            if node_id not in graph:
                graph.add_node(node_id, name=node_name, type=node_type)

        graph.add_edge(
            row.source_id,
            row.target_id,
            relation=row.relation,
            edge_type=row.edge_type,
        )

    edge_type_counts = filtered_df["edge_type"].value_counts().to_dict()
    print(f"✓ Built graph: {graph.number_of_nodes():,} nodes | {graph.number_of_edges():,} edges")
    for edge_type, count in sorted(edge_type_counts.items()):
        print(f"  {edge_type}: {count:,}")
    return graph


def extract_ground_truth(filtered_df: pd.DataFrame) -> pd.DataFrame:
    """Extract therapeutic Compound-Disease pairs with gene-bridge constraints."""
    gt = filtered_df[filtered_df["edge_type"] == "Compound-Disease"].copy()
    print(f"  Step 1 Compound-Disease: {len(gt):,} rows")
    print(f"  Unique relations: {sorted(gt['relation'].unique())}")

    gt = gt[gt["relation"].str.contains("treat", case=False, na=False)]
    print(f"  Step 2 therapeutic only: {len(gt):,} rows")

    compounds_with_genes = set(
        filtered_df.loc[filtered_df["edge_type"] == "Compound-Gene", "source_id"]
    )
    gt = gt[gt["source_id"].isin(compounds_with_genes)].copy()
    print(f"  Step 3 compounds with Gene targets: {len(gt):,} rows")

    diseases_with_gene_links = set(
        filtered_df.loc[filtered_df["edge_type"] == "Gene-Disease", "target_id"]
    )
    gt = gt[gt["target_id"].isin(diseases_with_gene_links)].copy()
    print(f"  Step 4 diseases with Gene links: {len(gt):,} rows")

    gene_target_counts = (
        filtered_df.loc[filtered_df["edge_type"] == "Compound-Gene"]
        .groupby("source_id")["target_id"]
        .nunique()
    )
    gt = gt.rename(
        columns={
            "source_id": "compound_id",
            "source_name": "compound_name",
            "target_id": "disease_id",
            "target_name": "disease_name",
        }
    )
    gt["n_gene_targets"] = gt["compound_id"].map(gene_target_counts).fillna(0).astype(int)
    gt = gt[
        ["compound_id", "compound_name", "disease_id", "disease_name", "relation", "n_gene_targets"]
    ].reset_index(drop=True)

    n_compounds = gt["compound_id"].nunique()
    n_diseases = gt["disease_id"].nunique()
    print(f"✓ Ground truth: {len(gt):,} pairs | {n_compounds:,} compounds | {n_diseases:,} diseases")
    gt = gt.sample(n=min(30, len(gt)), random_state=42)
    print(f"  Selected subset: {len(gt):,} rows")
    return gt


def partition_xxx_000_triplets(xxx_000_df: pd.DataFrame) -> tuple[list[str], set[str]]:
    """Split XXX-000 triplets into pharmacodynamic gene targets and hard-exclude diseases."""
    relevant = normalize_edge_types(xxx_000_df)
    relevant = relevant[relevant["edge_type"].isin({"Compound-Gene", "Compound-Disease"})].copy()

    pd_genes = relevant[
        (relevant["edge_type"] == "Compound-Gene")
        & (relevant["relation"].isin(PHARMACODYNAMIC_RELATIONS))
    ]
    pd_targets = list(dict.fromkeys(pd_genes["target_id"].tolist()))

    hard_rows = relevant[
        (relevant["edge_type"] == "Compound-Disease")
        & (relevant["relation"].isin(HARD_EXCLUDE_RELATIONS))
    ]
    hard_excludes = set(hard_rows["target_id"])

    print(f"✓ Partitioned XXX-000 triplets: {len(pd_targets)} pharmacodynamic gene targets")
    print(f"  Preview genes: {pd_targets[:5]}")
    print(f"✓ Hard excludes: {len(hard_excludes)} diseases")
    print(f"  Preview excludes: {list(hard_excludes)[:5]}")
    return pd_targets, hard_excludes


def get_disease_node_ids(graph: nx.DiGraph) -> list[str]:
    """Return all disease node IDs present in the graph."""
    return [node for node, attrs in graph.nodes(data=True) if attrs.get("type") == "Disease"]


if __name__ == "__main__":
    kg = load_kg(KG_PATH)
    print(f"→ Raw KG summary: {len(kg):,} edges")

    filtered = filter_kg(kg)
    print(f"→ Filtered KG summary: {len(filtered):,} edges across {len(ALLOWED_EDGE_TYPES)} edge types")

    graph = build_graph(filtered)
    print(f"→ Graph summary: {graph.number_of_nodes():,} nodes, {graph.number_of_edges():,} edges")

    ground_truth = extract_ground_truth(filtered)
    print(
        f"→ Ground truth summary: {len(ground_truth):,} pairs, "
        f"{ground_truth['compound_id'].nunique():,} compounds"
    )
