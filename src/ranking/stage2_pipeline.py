"""Inference orchestrator for novel-compound indication selection."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from src.kg.graph_builder import KG_PATH, XXX_000_PATH, build_graph, filter_kg, get_disease_node_ids, load_kg, partition_xxx_000_triplets
from src.kg.schema import PROJECT_ROOT
from src.ranking.explainer import explain_top_indications
from src.ranking.path_scorer import score_diseases_path
from src.ranking.rotate_scorer import predict_novel_drug

RANKING_DIR = Path(__file__).resolve().parent


def load_config(config_path: Path | None = None) -> dict:
    config_file = config_path or (RANKING_DIR / "config.yaml")
    with open(config_file, encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_indication_pipeline(
    compound_triplets_df: pd.DataFrame,
    graph,
    drkg_df: pd.DataFrame,
    algorithm: str,
    top_k: int = 10,
    inference_cfg: dict | None = None,
) -> pd.DataFrame:
    """Run indication selection for path or RotatE scoring."""
    if algorithm in {"A", "a"}:
        algorithm = "path"
    elif algorithm in {"B", "b", "rotate"}:
        algorithm = "rotate"

    if algorithm not in {"path", "rotate"}:
        raise ValueError(f"Unknown algorithm: {algorithm}. Expected 'path' or 'rotate'.")

    xxx_000_df = compound_triplets_df.copy()
    if xxx_000_df["edge_type"].str.contains(":", na=False).any():
        xxx_000_df["edge_type"] = xxx_000_df["edge_type"].str.replace(":", "-", regex=False)

    pd_targets, hard_excludes = partition_xxx_000_triplets(xxx_000_df)
    print(f"→ Partitioned triplets: {len(pd_targets)} gene targets, {len(hard_excludes)} hard excludes")

    if algorithm == "path":
        scores = score_diseases_path(pd_targets, graph)
        print("→ Path scores computed")
    else:
        rotate_df = predict_novel_drug(
            xxx_000_df,
            drkg_df,
            mode="production",
            inference_cfg=inference_cfg or {},
        )
        if rotate_df.empty:
            return pd.DataFrame()
        rows = []
        for _, row in rotate_df.head(top_k).iterrows():
            rows.append(
                {
                    "rank": int(row["Rank"]),
                    "disease_id": row["Disease"],
                    "disease_name": row["Disease Name"],
                    "score": float(row["Score"]),
                    "algorithm": "rotate",
                }
            )
        results_df = pd.DataFrame(rows)
        print(f"✓ Pipeline complete (RotatE): top {len(results_df)} indications selected")
        return results_df

    before_exclude = len(scores)
    scores = {
        disease_id: score
        for disease_id, score in scores.items()
        if disease_id not in hard_excludes
    }
    removed = before_exclude - len(scores)
    print(f"✓ Removed {removed} contraindicated diseases from candidates")

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
    rows = []
    for rank, (disease_id, score) in enumerate(ranked, start=1):
        rows.append(
            {
                "rank": rank,
                "disease_id": disease_id,
                "disease_name": graph.nodes[disease_id].get("name", disease_id),
                "score": score,
                "algorithm": "path",
            }
        )

    results_df = pd.DataFrame(rows)
    print(f"✓ Pipeline complete (path): top {len(results_df)} indications selected")
    return results_df


def run_stage2_pipeline(config_path: Path | None = None) -> dict[str, pd.DataFrame]:
    """Run both path and RotatE indication pipelines and save outputs."""
    cfg = load_config(config_path)
    ranking_cfg = cfg.get("ranking", {})
    top_k = ranking_cfg.get("top_k", 10)
    output_dir = PROJECT_ROOT / cfg["paths"]["results_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    kg = load_kg(PROJECT_ROOT / cfg["paths"]["drkg_graph"])
    filtered = filter_kg(kg)
    graph = build_graph(filtered)

    xxx_000_df = pd.read_parquet(PROJECT_ROOT / cfg["paths"]["novel_drug"])
    if xxx_000_df["edge_type"].str.contains(":", na=False).any():
        xxx_000_df["edge_type"] = xxx_000_df["edge_type"].str.replace(":", "-", regex=False)

    pd_targets, _ = partition_xxx_000_triplets(xxx_000_df)

    print("\nRunning indication pipeline — path-based...")
    top_path = run_indication_pipeline(xxx_000_df, graph, filtered, algorithm="path", top_k=top_k)
    path_out = output_dir / "top10_indications_pathscore.csv"
    top_path.to_csv(path_out, index=False)
    print(f"✓ Saved {path_out}")

    explanation_md = explain_top_indications(top_path, pd_targets, graph)
    explanation_path = output_dir / "explanation_example.md"
    explanation_path.write_text(explanation_md, encoding="utf-8")
    print(f"✓ Saved {explanation_path}")

    print("\nRunning indication pipeline — RotatE...")
    top_rotate = run_indication_pipeline(
        xxx_000_df,
        graph,
        filtered,
        algorithm="rotate",
        top_k=top_k,
        inference_cfg=cfg.get("inference", {}),
    )
    rotate_out = output_dir / "top10_indications_rotate.csv"
    if not top_rotate.empty:
        top_rotate.to_csv(rotate_out, index=False)
        print(f"✓ Saved {rotate_out}")

    return {"path": top_path, "rotate": top_rotate}


if __name__ == "__main__":
    run_stage2_pipeline()
