"""
Concept-centered network extraction and comparison.

Implements the methodology from Medeuov et al. (2020) Section 2:
- Extract concept-centered (ego) subnetworks
- Compute vertex overlap between networks
- Compute link overlap (alter-alter edges only)
"""
import networkx as nx
from typing import Set, Tuple, Dict, Optional, List
import numpy as np
import pandas as pd
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src import config

logger = logging.getLogger(__name__)


def get_concept_centered_network(G: nx.Graph, concept: str) -> nx.Graph:
    """
    Extract concept-centered (ego) network for a given concept.
    
    Following paper definition:
    - Vertices: {concept} ∪ neighbors(concept)
    - Edges: all edges among these vertices (induced subgraph)
    
    Args:
        G: Full semantic network
        concept: Ego concept (center of the network)
    
    Returns:
        Induced subgraph containing ego + alters + all edges among them
    """
    if concept not in G:
        return nx.Graph()
    
    # Get alters (neighbors)
    alters = set(G.neighbors(concept))
    
    # Vertices = ego + alters
    nodes = {concept} | alters
    
    # Return induced subgraph
    return G.subgraph(nodes).copy()


def get_alters(G: nx.Graph, concept: str) -> Set[str]:
    """
    Get the alter set (neighbors) for a concept.
    
    Args:
        G: Network graph
        concept: Ego concept
    
    Returns:
        Set of neighboring concept strings
    """
    if concept not in G:
        return set()
    return set(G.neighbors(concept))


def get_alter_edges(G: nx.Graph, concept: str) -> Set[Tuple[str, str]]:
    """
    Get edges among alters only (excluding ego-incident edges).
    
    Paper specifies: "We prefer excluding the ego-incident links because
    keeping them induces a lower bound."
    
    Args:
        G: Network graph
        concept: Ego concept
    
    Returns:
        Set of edges (u, v) where both u and v are alters (not ego)
        Edges are stored as sorted tuples for undirected comparison
    """
    if concept not in G:
        return set()
    
    alters = get_alters(G, concept)
    alter_edges = set()
    
    for u in alters:
        for v in G.neighbors(u):
            # Both endpoints must be alters (not the ego)
            if v in alters and v != u:
                # Store as sorted tuple for undirected edge
                edge = tuple(sorted([u, v]))
                alter_edges.add(edge)
    
    return alter_edges


def compute_vertex_overlap(
    G1: nx.Graph,
    G2: nx.Graph,
    concept: str
) -> float:
    """
    Compute vertex overlap for a concept between two networks.
    
    Paper formula (Section 2):
    VertexOverlap(c) = |alters1 ∩ alters2| / min(|alters1|, |alters2|)
    
    Note: The formula excludes the ego from both sets (using alters, not full vertex sets).
    
    Args:
        G1: First network (e.g., EU)
        G2: Second network (e.g., PRIVATE)
        concept: Concept to compare
    
    Returns:
        Vertex overlap in [0, 1], or NaN if concept missing or no alters
    """
    # Check concept exists in both networks
    if concept not in G1 or concept not in G2:
        return np.nan
    
    # Get alter sets
    alters1 = get_alters(G1, concept)
    alters2 = get_alters(G2, concept)
    
    # Handle edge cases
    if len(alters1) == 0 or len(alters2) == 0:
        return np.nan
    
    # Compute overlap
    intersection = len(alters1 & alters2)
    min_size = min(len(alters1), len(alters2))
    
    return intersection / min_size if min_size > 0 else 0.0


def compute_link_overlap(
    G1: nx.Graph,
    G2: nx.Graph,
    concept: str
) -> float:
    """
    Compute link overlap (alter-alter edges only) for a concept.
    
    Paper formula (Section 2):
    LinkOverlap(c) = |E1_alt ∩ E2_alt| / min(|E1_alt|, |E2_alt|)
    
    Where E_alt are edges among alters only (excluding ego-incident edges).
    
    Args:
        G1: First network
        G2: Second network
        concept: Concept to compare
    
    Returns:
        Link overlap in [0, 1], or NaN if no alter-alter edges in either network
    """
    # Get alter-alter edges
    edges1 = get_alter_edges(G1, concept)
    edges2 = get_alter_edges(G2, concept)
    
    # Handle edge cases
    if len(edges1) == 0 or len(edges2) == 0:
        return np.nan
    
    # Compute overlap
    intersection = len(edges1 & edges2)
    min_size = min(len(edges1), len(edges2))
    
    return intersection / min_size if min_size > 0 else 0.0


def compute_overlaps_for_concept(
    G_ref: nx.Graph,
    G_focal: nx.Graph,
    concept: str
) -> Dict[str, float]:
    """
    Compute both vertex and link overlap for a single concept.
    
    Args:
        G_ref: Reference network (e.g., EU / "professional")
        G_focal: Focal network (e.g., PRIVATE / "local")
        concept: Concept to analyze
    
    Returns:
        Dictionary with 'vertex_overlap' and 'link_overlap' values
    """
    return {
        'vertex_overlap': compute_vertex_overlap(G_ref, G_focal, concept),
        'link_overlap': compute_link_overlap(G_ref, G_focal, concept)
    }


def compute_all_overlaps(
    G_ref: nx.Graph,
    G_focal: nx.Graph,
    concepts: Set[str]
) -> Dict[str, Dict[str, float]]:
    """
    Compute vertex and link overlaps for a set of concepts.
    
    Args:
        G_ref: Reference network (e.g., EU)
        G_focal: Focal network (e.g., PRIVATE)
        concepts: Set of concepts to analyze
    
    Returns:
        Dictionary mapping concept → {'vertex_overlap': float, 'link_overlap': float}
    """
    results = {}
    
    for concept in concepts:
        results[concept] = compute_overlaps_for_concept(G_ref, G_focal, concept)
    
    # Log summary
    valid_results = {
        c: r for c, r in results.items() 
        if not np.isnan(r['vertex_overlap']) and not np.isnan(r['link_overlap'])
    }
    
    logger.info(
        f"Computed overlaps for {len(concepts)} concepts, "
        f"{len(valid_results)} with valid values"
    )
    
    return results


def overlaps_to_dataframe(overlaps: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """
    Convert overlaps dictionary to DataFrame.
    
    Args:
        overlaps: Output from compute_all_overlaps()
    
    Returns:
        DataFrame with columns: concept, vertex_overlap, link_overlap
    """
    rows = []
    for concept, values in overlaps.items():
        rows.append({
            'concept': concept,
            'vertex_overlap': values['vertex_overlap'],
            'link_overlap': values['link_overlap']
        })
    
    df = pd.DataFrame(rows)
    return df.sort_values('vertex_overlap', ascending=False)


def get_shared_concepts(G1: nx.Graph, G2: nx.Graph) -> Set[str]:
    """
    Get concepts that exist in both networks.
    
    Args:
        G1: First network
        G2: Second network
    
    Returns:
        Set of shared concept strings
    """
    return set(G1.nodes()) & set(G2.nodes())


def export_concept_centered_network(
    G: nx.Graph,
    concept: str,
    output_dir: Path,
    network_name: str
) -> None:
    """
    Export a concept-centered network to files.
    
    Args:
        G: Full network
        concept: Ego concept
        output_dir: Directory to save files
        network_name: Name identifier (e.g., 'EU', 'PRIVATE')
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Get concept-centered network
    cc_network = get_concept_centered_network(G, concept)
    
    if cc_network.number_of_nodes() == 0:
        logger.warning(f"Concept '{concept}' not found in network")
        return
    
    # Export nodes
    nodes_data = []
    for node in cc_network.nodes():
        nodes_data.append({
            'concept': node,
            'is_ego': node == concept,
            'degree': cc_network.degree(node)
        })
    
    nodes_df = pd.DataFrame(nodes_data)
    nodes_df.to_csv(
        output_dir / f'{network_name}_nodes.csv',
        index=False,
        encoding='utf-8'
    )
    
    # Export edges
    edges_data = []
    for u, v, data in cc_network.edges(data=True):
        is_ego_edge = (u == concept or v == concept)
        edges_data.append({
            'source': u,
            'target': v,
            'weight': data.get('weight', 1),
            'is_ego_edge': is_ego_edge
        })
    
    edges_df = pd.DataFrame(edges_data)
    edges_df.to_csv(
        output_dir / f'{network_name}_edges.csv',
        index=False,
        encoding='utf-8'
    )
    
    logger.info(f"Exported concept-centered network for '{concept}' ({network_name})")


def analyze_concept_position(
    G_ref: nx.Graph,
    G_focal: nx.Graph,
    concept: str
) -> Dict:
    """
    Get detailed analysis of a concept's position in both networks.
    
    Args:
        G_ref: Reference network
        G_focal: Focal network
        concept: Concept to analyze
    
    Returns:
        Dictionary with detailed statistics
    """
    alters_ref = get_alters(G_ref, concept)
    alters_focal = get_alters(G_focal, concept)
    edges_ref = get_alter_edges(G_ref, concept)
    edges_focal = get_alter_edges(G_focal, concept)
    
    shared_alters = alters_ref & alters_focal
    unique_ref_alters = alters_ref - alters_focal
    unique_focal_alters = alters_focal - alters_ref
    
    shared_edges = edges_ref & edges_focal
    unique_ref_edges = edges_ref - edges_focal
    unique_focal_edges = edges_focal - edges_ref
    
    return {
        'concept': concept,
        'ref_alters': len(alters_ref),
        'focal_alters': len(alters_focal),
        'shared_alters': len(shared_alters),
        'unique_ref_alters': len(unique_ref_alters),
        'unique_focal_alters': len(unique_focal_alters),
        'ref_alter_edges': len(edges_ref),
        'focal_alter_edges': len(edges_focal),
        'shared_edges': len(shared_edges),
        'unique_ref_edges': len(unique_ref_edges),
        'unique_focal_edges': len(unique_focal_edges),
        'vertex_overlap': compute_vertex_overlap(G_ref, G_focal, concept),
        'link_overlap': compute_link_overlap(G_ref, G_focal, concept),
        'shared_alters_list': sorted(shared_alters),
        'unique_ref_alters_list': sorted(unique_ref_alters),
        'unique_focal_alters_list': sorted(unique_focal_alters)
    }


if __name__ == '__main__':
    # Test the concept-centered network functions
    logging.basicConfig(level=logging.INFO)
    
    print("Testing concept-centered network functions...")
    
    # Create sample networks
    G1 = nx.Graph()
    G1.add_edges_from([
        ('fairness(n)', 'bias(n)'),
        ('fairness(n)', 'algorithm(n)'),
        ('fairness(n)', 'decision(n)'),
        ('bias(n)', 'algorithm(n)'),
        ('bias(n)', 'discrimination(n)'),
        ('algorithm(n)', 'model(n)')
    ])
    
    G2 = nx.Graph()
    G2.add_edges_from([
        ('fairness(n)', 'bias(n)'),
        ('fairness(n)', 'algorithm(n)'),
        ('fairness(n)', 'equity(n)'),
        ('bias(n)', 'algorithm(n)'),
        ('algorithm(n)', 'system(n)')
    ])
    
    concept = 'fairness(n)'
    
    # Test overlap computation
    v_overlap = compute_vertex_overlap(G1, G2, concept)
    l_overlap = compute_link_overlap(G1, G2, concept)
    
    print(f"\nOverlaps for '{concept}':")
    print(f"  Vertex overlap: {v_overlap:.3f}")
    print(f"  Link overlap: {l_overlap:.3f}")
    
    # Detailed analysis
    analysis = analyze_concept_position(G1, G2, concept)
    print(f"\nDetailed analysis:")
    for key, value in analysis.items():
        if not key.endswith('_list'):
            print(f"  {key}: {value}")

