"""Path-based explanations for top disease indications."""

from __future__ import annotations

import networkx as nx
import pandas as pd

from src.kg.graph_builder import KG_PATH, build_graph, filter_kg, load_kg


def _format_path(graph: nx.DiGraph, path: list[str]) -> str:
    parts: list[str] = []
    for index, node_id in enumerate(path):
        node_name = graph.nodes[node_id].get("name", node_id)
        if index == 0:
            parts.append(node_name)
            continue
        relation = graph[path[index - 1]][node_id].get("relation", "related")
        parts.append(f"→[{relation}]→ {node_name}")
    return " ".join(parts)


def explain_indication(
    disease_id: str,
    disease_name: str,
    pd_targets: list[str],
    graph: nx.DiGraph,
    top_n_paths: int = 3,
) -> dict:
    candidate_paths: list[tuple[int, str, str]] = []

    for gene in pd_targets:
        if gene not in graph:
            continue
        try:
            path = nx.shortest_path(graph, gene, disease_id)
        except nx.NetworkXNoPath:
            continue
        path_length = len(path) - 1
        candidate_paths.append((path_length, gene, _format_path(graph, path)))

    candidate_paths.sort(key=lambda item: item[0])
    selected = candidate_paths[:top_n_paths]

    return {
        "disease_id": disease_id,
        "disease_name": disease_name,
        "top_paths": [path_str for _, _, path_str in selected],
        "key_genes": [gene for _, gene, _ in selected],
        "path_lengths": [length for length, _, _ in selected],
    }


def explain_top_indications(
    top10_df: pd.DataFrame,
    pd_targets: list[str],
    graph: nx.DiGraph,
) -> str:
    """Return markdown explanations for each top indication."""
    lines = ["# Indication Explanations", ""]

    for _, row in top10_df.iterrows():
        explanation = explain_indication(
            disease_id=row["disease_id"],
            disease_name=row["disease_name"],
            pd_targets=pd_targets,
            graph=graph,
        )
        lines.append(f"## #{int(row['rank'])} {explanation['disease_name']} (score={row['score']:.4f})")
        if not explanation["top_paths"]:
            lines.append("No connecting paths found from pharmacodynamic gene targets.")
        else:
            for index, (path_str, hop_count) in enumerate(
                zip(explanation["top_paths"], explanation["path_lengths"]),
                start=1,
            ):
                lines.append(f"{index}. [{hop_count} hops] {path_str}")
            gene_names = [
                graph.nodes[gene_id].get("name", gene_id) for gene_id in explanation["key_genes"]
            ]
            lines.append(f"**Key genes:** {', '.join(gene_names)}")
        lines.append("")

    return "\n".join(lines)


if __name__ == "__main__":
    kg = load_kg(KG_PATH)
    filtered = filter_kg(kg)
    graph = build_graph(filtered)

    mock_top3 = pd.DataFrame(
        [
            {
                "rank": 1,
                "disease_id": "Disease::UMLS:C0024623",
                "disease_name": "malignant neoplasm of lung",
                "score": 0.91,
            },
        ]
    )
    mock_genes = ["Gene::7150", "Gene::1956", "Gene::2064"]
    print(explain_top_indications(mock_top3, mock_genes, graph))
