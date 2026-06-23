"""Algorithm A: path-based disease scoring over the knowledge graph."""

from __future__ import annotations

import networkx as nx

from src.kg.graph_builder import KG_PATH, build_graph, filter_kg, get_disease_node_ids, load_kg

EDGE_WEIGHTS = {
    ("Compound", "Gene", "target"): 1.0,
    ("Compound", "Gene", "inhibition"): 0.9,
    ("Compound", "Gene", "antagonist"): 0.9,
    ("Compound", "Gene", "blocker"): 0.9,
    ("Compound", "Gene", "activation"): 0.9,
    ("Compound", "Gene", "binding"): 0.8,
    ("Compound", "Gene", "downregulation"): 0.8,
    ("Compound", "Gene", "upregulation"): 0.8,
    ("Compound", "Gene", "enzyme_activity"): 0.3,
    ("Compound", "Gene", "enzyme"): 0.2,
    ("Compound", "Gene", "metabolism"): 0.2,
    ("Compound", "Gene", "transport"): 0.3,
    ("Compound", "Gene", "other"): 0.3,
    ("Gene", "Disease", "role_in_pathogenesis"): 0.9,
    ("Gene", "Disease", "improper_regulation"): 0.9,
    ("Gene", "Disease", "upregulation"): 0.7,
    ("Gene", "Disease", "downregulation"): 0.7,
    ("Gene", "Disease", "possible_therapeutic_effect"): 0.6,
    ("Gene", "Disease", "association"): 0.5,
    ("Gene", "Gene", "activation"): 0.8,
    ("Gene", "Gene", "inhibition"): 0.8,
    ("Gene", "Gene", "signaling_pathway"): 0.8,
    ("Gene", "Gene", "post_translation_modification"): 0.7,
    ("Gene", "Gene", "regulation"): 0.7,
    ("Gene", "Gene", "enhance"): 0.7,
    ("Gene", "Gene", "catalysis"): 0.6,
    ("Gene", "Gene", "reaction"): 0.6,
    ("Gene", "Gene", "production_by_cell_population"): 0.5,
    ("Gene", "Gene", "same_protein"): 0.5,
    ("Gene", "Gene", "interaction"): 0.4,
    ("Gene", "Gene", "association"): 0.4,
    ("Gene", "Gene", "colocalization"): 0.3,
    ("Gene", "Gene", "other"): 0.3,
    ("Gene", "Pathway", "participation"): 0.6,
    ("Disease", "Disease", "child"): 0.7,
    ("Disease", "Disease", "broad"): 0.6,
    ("Disease", "Disease", "qualifies"): 0.4,
    ("Disease", "Disease", "resemblence"): 0.4,
    ("Disease", "Disease", "other"): 0.3,
}

DEFAULT_EDGE_WEIGHT = 0.3


def _edge_relevance(graph: nx.DiGraph, source: str, target: str, edge_data: dict) -> float:
    source_type = graph.nodes[source].get("type", "")
    target_type = graph.nodes[target].get("type", "")
    relation = edge_data.get("relation", "")
    return EDGE_WEIGHTS.get((source_type, target_type, relation), DEFAULT_EDGE_WEIGHT)


def _edge_distance(graph: nx.DiGraph, source: str, target: str, edge_data: dict) -> float:
    return 1.0 / _edge_relevance(graph, source, target, edge_data)


def _ensure_edge_distances(graph: nx.DiGraph) -> None:
    if graph.graph.get("_edge_distances_precomputed"):
        return
    for source, target, edge_data in graph.edges(data=True):
        edge_data["distance"] = _edge_distance(graph, source, target, edge_data)
    graph.graph["_edge_distances_precomputed"] = True


def _get_gene_path_lengths(
    target_genes: list[str],
    graph: nx.DiGraph,
    max_hops: int = 3,
) -> dict[str, dict[str, float]]:
    cache: dict[tuple[str, ...], dict[str, dict[str, float]]] = graph.graph.setdefault(
        "_gene_path_lengths_cache", {}
    )
    cache_key = tuple(target_genes)
    if cache_key in cache:
        return cache[cache_key]

    _ensure_edge_distances(graph)
    lengths_by_gene: dict[str, dict[str, float]] = {}
    for gene in target_genes:
        if gene not in graph:
            continue
        lengths_by_gene[gene] = nx.single_source_dijkstra_path_length(
            graph,
            gene,
            cutoff=max_hops,
            weight="distance",
        )
    cache[cache_key] = lengths_by_gene
    return lengths_by_gene


def score_diseases_path(
    target_genes: list[str],
    graph: nx.DiGraph,
    max_hops: int = 3,
    alpha: float = 1.5,
    quiet: bool = False,
) -> dict[str, float]:
    lengths_by_gene = _get_gene_path_lengths(target_genes, graph, max_hops=max_hops)
    scores: dict[str, float] = {}
    genes_in_graph = len(lengths_by_gene)

    for lengths in lengths_by_gene.values():
        for node_id, length in lengths.items():
            if length == 0:
                continue
            if graph.nodes[node_id].get("type") != "Disease":
                continue
            scores[node_id] = scores.get(node_id, 0.0) + (1.0 / (length**alpha))

    if not quiet:
        top_preview = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:3]
        print(f"✓ Path scoring: {len(scores):,} diseases scored from {genes_in_graph} gene targets")
        print(f"  Top 3: {top_preview}")
    return scores


def min_path_distances_to_diseases(
    target_genes: list[str],
    graph: nx.DiGraph,
    max_hops: int = 3,
) -> dict[str, float]:
    lengths_by_gene = _get_gene_path_lengths(target_genes, graph, max_hops=max_hops)
    min_distances: dict[str, float] = {}
    for lengths in lengths_by_gene.values():
        for node_id, length in lengths.items():
            if length == 0:
                continue
            if graph.nodes[node_id].get("type") != "Disease":
                continue
            if length < min_distances.get(node_id, float("inf")):
                min_distances[node_id] = length
    return min_distances


if __name__ == "__main__":
    kg = load_kg(KG_PATH)
    filtered = filter_kg(kg)
    graph = build_graph(filtered)

    test_genes = ["Gene::7150", "Gene::1956", "Gene::2064", "Gene::5290", "Gene::2475"]
    scores = score_diseases_path(test_genes, graph)

    print("\nTop 10 diseases (Algorithm A):")
    for rank, (disease_id, score) in enumerate(
        sorted(scores.items(), key=lambda item: item[1], reverse=True)[:10],
        start=1,
    ):
        name = graph.nodes[disease_id].get("name", disease_id)
        print(f"  {rank:2d}. {name} ({disease_id}) — score={score:.6f}")

    _ = get_disease_node_ids(graph)
