"""Evaluation metrics, leave-one-out ranking, and permutation significance tests."""

from __future__ import annotations

import numpy as np
import networkx as nx
import pandas as pd
from scipy import stats
from tabulate import tabulate

from src.kg.graph_builder import KG_PATH, build_graph, extract_ground_truth, filter_kg, get_disease_node_ids, load_kg
from src.ranking.path_scorer import min_path_distances_to_diseases, score_diseases_path


def get_compound_gene_targets(compound_id: str, filtered_df: pd.DataFrame) -> list[str]:
    mask = (filtered_df["edge_type"] == "Compound-Gene") & (filtered_df["source_id"] == compound_id)
    return list(dict.fromkeys(filtered_df.loc[mask, "target_id"].tolist()))


def _rank_true_disease(scores: dict[str, float], true_disease_id: str) -> tuple[int, float, int]:
    total = len(scores)
    if total == 0:
        return 1, 0.0, 0

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    score_map = dict(scores)
    true_score = score_map.get(true_disease_id, 0.0)

    for rank, (disease_id, _) in enumerate(ranked, start=1):
        if disease_id == true_disease_id:
            return rank, true_score, total

    higher = sum(1 for value in scores.values() if value > true_score)
    return higher + 1, true_score, total


def leave_one_out_eval(
    ground_truth_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    graph: nx.DiGraph,
    max_hops: int = 3,
    alpha: float = 1.5,
) -> pd.DataFrame:
    """Evaluate path-based disease ranking for each ground-truth compound-disease pair."""
    results: list[dict] = []

    for position, (_, row) in enumerate(ground_truth_df.iterrows(), start=1):
        if position == 1 or position % 5 == 0:
            print(f"  → Evaluated {position}/{len(ground_truth_df)} pairs...")

        target_genes = get_compound_gene_targets(row["compound_id"], filtered_df)
        scores = score_diseases_path(target_genes, graph, max_hops=max_hops, alpha=alpha, quiet=True)
        rank, score, total = _rank_true_disease(scores, row["disease_id"])
        results.append(
            {
                "compound_id": row["compound_id"],
                "disease_id": row["disease_id"],
                "rank": rank,
                "score": score,
                "total_diseases_scored": total,
            }
        )

    results_df = pd.DataFrame(results)
    print(f"✓ {len(results_df):,} pairs evaluated (path algorithm)")
    return results_df


def compute_ranking_metrics(results_df: pd.DataFrame, graph: nx.DiGraph) -> dict:
    n_diseases = len(get_disease_node_ids(graph))
    hits_at_5 = (results_df["rank"] <= 5).mean()
    hits_at_10 = (results_df["rank"] <= 10).mean()
    reciprocal_ranks = results_df["rank"].apply(lambda rank: 1.0 / rank if rank <= 10 else 0.0)
    mrr = reciprocal_ranks.mean()
    coverage_rate = (results_df["total_diseases_scored"] / n_diseases).mean()

    metrics = {
        "algorithm": "path",
        "hits_at_5": hits_at_5,
        "hits_at_10": hits_at_10,
        "mrr": mrr,
        "coverage_rate": coverage_rate,
        "n_pairs": len(results_df),
    }
    print("✓ Ranking metrics (path algorithm):")
    print(f"  Hits@5:  {hits_at_5:.4f}")
    print(f"  Hits@10: {hits_at_10:.4f}")
    print(f"  MRR:     {mrr:.4f}")
    print(f"  Coverage Rate: {coverage_rate:.4f}")
    return metrics


def run_permutation_test(
    compound_id: str,
    true_disease_id: str,
    target_genes: list[str],
    graph: nx.DiGraph,
    n_permutations: int = 1000,
) -> dict:
    disease_ids = get_disease_node_ids(graph)
    rng = np.random.default_rng(abs(hash((compound_id, true_disease_id))) % (2**32))

    disease_distances = min_path_distances_to_diseases(target_genes, graph)
    true_score = disease_distances.get(true_disease_id, float("inf"))
    null_scores = [
        disease_distances.get(disease_id, float("inf"))
        for disease_id in rng.choice(disease_ids, size=n_permutations, replace=True)
    ]
    p_value = float(np.mean(np.array(null_scores) <= true_score))

    null_array = np.array(null_scores, dtype=float)
    ci_low, ci_high = np.percentile(null_array, [2.5, 97.5])
    return {
        "true_score": true_score,
        "null_mean": float(null_array.mean()),
        "null_std": float(null_array.std(ddof=0)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": p_value,
    }


def _sig_label(p_value: float) -> str:
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def build_significance_table(
    ground_truth_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    graph: nx.DiGraph,
    n_permutations: int = 1000,
) -> pd.DataFrame:
    rows: list[dict] = []
    true_scores: list[float] = []
    null_means: list[float] = []

    for position, (_, row) in enumerate(ground_truth_df.iterrows(), start=1):
        if position == 1 or position % 5 == 0:
            print(f"  → Permutation tests: {position}/{len(ground_truth_df)}...")

        target_genes = get_compound_gene_targets(row["compound_id"], filtered_df)
        result = run_permutation_test(
            compound_id=row["compound_id"],
            true_disease_id=row["disease_id"],
            target_genes=target_genes,
            graph=graph,
            n_permutations=n_permutations,
        )
        true_scores.append(result["true_score"])
        null_means.append(result["null_mean"])

        rows.append(
            {
                "compound_name": row["compound_name"],
                "disease_name": row["disease_name"],
                "true_dist": result["true_score"],
                "null_mean": result["null_mean"],
                "95%_CI": f"[{result['ci_low']:.3f}, {result['ci_high']:.3f}]",
                "p_value": result["p_value"],
                "sig": _sig_label(result["p_value"]),
            }
        )

    table_df = pd.DataFrame(rows)
    print(tabulate(table_df, headers=table_df.columns.tolist(), tablefmt="simple", showindex=False))

    if true_scores:
        wilcoxon = stats.wilcoxon(true_scores, null_means, alternative="less")
        print(f"✓ Wilcoxon aggregate p-value: {wilcoxon.pvalue:.3f} [{_sig_label(wilcoxon.pvalue)}]")
    return table_df


if __name__ == "__main__":
    kg = load_kg(KG_PATH)
    filtered = filter_kg(kg)
    graph = build_graph(filtered)
    ground_truth = extract_ground_truth(filtered)

    print("\n--- Leave-one-out evaluation: path algorithm ---")
    results = leave_one_out_eval(ground_truth, filtered, graph)
    compute_ranking_metrics(results, graph)
