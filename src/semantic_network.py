"""
Semantic network construction from concept sequences.

Implements the methodology from Medeuov et al. (2020):
- Sliding window co-occurrence counting
- Thresholding (binarization) of co-occurrence matrix
- NetworkX graph construction
"""
import networkx as nx
from collections import defaultdict
from typing import List, Dict, Tuple, Set, Optional
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src import config

logger = logging.getLogger(__name__)


class SemanticNetworkBuilder:
    """
    Build semantic networks using sliding window co-occurrence.
    
    Paper methodology:
    - Count co-occurrences within a sliding window of size k (default 8)
    - Window resets at sentence boundaries
    - Threshold at τ (default 2): edge exists if count >= τ
    """
    
    def __init__(
        self,
        window_size: int = None,
        threshold: int = None
    ):
        """
        Initialize the builder.
        
        Args:
            window_size: Sliding window size for co-occurrence (default: config.WINDOW_SIZE)
            threshold: Minimum co-occurrence count for edge (default: config.THRESHOLD)
        """
        self.window_size = window_size or config.WINDOW_SIZE
        self.threshold = threshold or config.THRESHOLD
        
        logger.info(
            f"SemanticNetworkBuilder initialized: "
            f"window_size={self.window_size}, threshold={self.threshold}"
        )
    
    def count_cooccurrences(
        self,
        documents: List[List[List[str]]]
    ) -> Dict[Tuple[str, str], int]:
        """
        Count co-occurrences across all documents using sliding window.
        
        Paper rule: sliding window of size k, reset at sentence boundary.
        
        Args:
            documents: List of documents, each document is a list of sentences,
                      each sentence is a list of concept strings
        
        Returns:
            Dictionary mapping (concept1, concept2) to co-occurrence count
            Pairs are stored with concept1 < concept2 (lexicographic order)
        """
        cooccur = defaultdict(int)
        
        for doc in documents:
            for sentence in doc:
                n = len(sentence)
                
                # Sliding window within sentence
                for i in range(n):
                    concept_i = sentence[i]
                    
                    # Look ahead within window (up to window_size positions)
                    for j in range(i + 1, min(i + self.window_size + 1, n)):
                        concept_j = sentence[j]
                        
                        # Skip self-loops
                        if concept_i == concept_j:
                            continue
                        
                        # Store as sorted pair for undirected graph
                        pair = tuple(sorted([concept_i, concept_j]))
                        cooccur[pair] += 1
        
        logger.info(f"Counted {len(cooccur)} unique concept pairs")
        return dict(cooccur)
    
    def build_graph(
        self,
        cooccurrences: Dict[Tuple[str, str], int],
        threshold: int = None
    ) -> nx.Graph:
        """
        Build NetworkX graph from co-occurrence counts.
        
        Applies thresholding: edge exists if count >= threshold.
        
        Args:
            cooccurrences: Co-occurrence counts from count_cooccurrences()
            threshold: Override instance threshold (optional)
        
        Returns:
            NetworkX undirected graph with:
            - Nodes: concept strings
            - Edges: (u, v) with 'weight' attribute = original count
        """
        threshold = threshold if threshold is not None else self.threshold
        
        G = nx.Graph()
        
        for (c1, c2), count in cooccurrences.items():
            if count >= threshold:
                G.add_edge(c1, c2, weight=count)
        
        logger.info(
            f"Built graph: {G.number_of_nodes()} nodes, "
            f"{G.number_of_edges()} edges (threshold={threshold})"
        )
        return G
    
    def build_network_from_documents(
        self,
        documents: List[List[List[str]]]
    ) -> nx.Graph:
        """
        End-to-end: documents → co-occurrence → thresholded graph.
        
        Args:
            documents: Processed documents (concept sequences)
        
        Returns:
            Binary semantic network (threshold applied)
        """
        cooccur = self.count_cooccurrences(documents)
        return self.build_graph(cooccur)
    
    def build_network_from_texts(
        self,
        texts: List[str],
        extractor=None
    ) -> nx.Graph:
        """
        Build network directly from raw texts.
        
        Args:
            texts: List of document texts
            extractor: ConceptExtractor instance (creates new if None)
        
        Returns:
            Semantic network
        """
        from src.nlp_processor import ConceptExtractor, process_documents
        
        if extractor is None:
            extractor = ConceptExtractor()
        
        documents, _ = process_documents(texts, extractor)
        return self.build_network_from_documents(documents)


def aggregate_networks(networks: List[nx.Graph]) -> nx.Graph:
    """
    Aggregate multiple networks into one by summing edge weights.
    
    Used to combine institution-level networks into group networks.
    
    Args:
        networks: List of NetworkX graphs
    
    Returns:
        Combined graph with summed weights
    """
    combined = nx.Graph()
    
    for G in networks:
        for u, v, data in G.edges(data=True):
            weight = data.get('weight', 1)
            
            if combined.has_edge(u, v):
                combined[u][v]['weight'] += weight
            else:
                combined.add_edge(u, v, weight=weight)
    
    logger.info(
        f"Aggregated {len(networks)} networks: "
        f"{combined.number_of_nodes()} nodes, {combined.number_of_edges()} edges"
    )
    return combined


def threshold_network(G: nx.Graph, threshold: int) -> nx.Graph:
    """
    Apply threshold to an existing network.
    
    Args:
        G: Input graph with edge weights
        threshold: Minimum weight for edge to exist
    
    Returns:
        New graph with only edges meeting threshold
    """
    G_thresh = nx.Graph()
    
    for u, v, data in G.edges(data=True):
        if data.get('weight', 1) >= threshold:
            G_thresh.add_edge(u, v, **data)
    
    return G_thresh


def get_network_stats(G: nx.Graph) -> Dict:
    """
    Compute basic network statistics.
    
    Args:
        G: NetworkX graph
    
    Returns:
        Dictionary with statistics
    """
    stats = {
        'nodes': G.number_of_nodes(),
        'edges': G.number_of_edges(),
        'density': nx.density(G) if G.number_of_nodes() > 1 else 0,
        'avg_degree': sum(dict(G.degree()).values()) / max(G.number_of_nodes(), 1),
    }
    
    if G.number_of_nodes() > 0:
        degrees = dict(G.degree())
        max_degree_node = max(degrees, key=degrees.get)
        stats['max_degree'] = degrees[max_degree_node]
        stats['max_degree_node'] = max_degree_node
    
    # Connected components
    if G.number_of_nodes() > 0:
        components = list(nx.connected_components(G))
        stats['num_components'] = len(components)
        stats['largest_component_size'] = len(max(components, key=len))
    
    return stats


def export_network(
    G: nx.Graph,
    output_dir: Path,
    name: str = 'network'
) -> None:
    """
    Export network to multiple formats.
    
    Args:
        G: NetworkX graph
        output_dir: Directory to save files
        name: Base name for files
    """
    import pandas as pd
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Export nodes
    nodes_data = []
    for node in G.nodes():
        nodes_data.append({
            'concept': node,
            'degree': G.degree(node)
        })
    
    nodes_df = pd.DataFrame(nodes_data)
    nodes_df = nodes_df.sort_values('degree', ascending=False)
    nodes_df.to_csv(output_dir / 'nodes.csv', index=False, encoding='utf-8')
    
    # Export edges
    edges_data = []
    for u, v, data in G.edges(data=True):
        edges_data.append({
            'source': u,
            'target': v,
            'weight': data.get('weight', 1)
        })
    
    edges_df = pd.DataFrame(edges_data)
    edges_df = edges_df.sort_values('weight', ascending=False)
    edges_df.to_csv(output_dir / 'edges.csv', index=False, encoding='utf-8')
    
    # Export GraphML
    if config.EXPORT_GRAPHML:
        nx.write_graphml(G, output_dir / f'{name}.graphml')
    
    # Export GEXF
    if config.EXPORT_GEXF:
        nx.write_gexf(G, output_dir / f'{name}.gexf')
    
    logger.info(f"Exported network to {output_dir}")


def get_top_concepts_by_degree(
    G: nx.Graph,
    top_percent: float = None,
    min_degree: int = None
) -> Set[str]:
    """
    Get top concepts by degree centrality.
    
    Args:
        G: Network graph
        top_percent: Percentage of concepts to return (default: config.CENTRALITY_TOP_PERCENT)
        min_degree: Minimum degree threshold (default: config.MIN_CONCEPT_DEGREE)
    
    Returns:
        Set of concept strings
    """
    top_percent = top_percent if top_percent is not None else config.CENTRALITY_TOP_PERCENT
    min_degree = min_degree if min_degree is not None else config.MIN_CONCEPT_DEGREE
    
    # Get degrees
    degrees = dict(G.degree())
    
    # Filter by minimum degree
    filtered = {c: d for c, d in degrees.items() if d >= min_degree}
    
    if not filtered:
        return set()
    
    # Sort by degree
    sorted_concepts = sorted(filtered.items(), key=lambda x: x[1], reverse=True)
    
    # Get top percent
    n_top = max(1, int(len(sorted_concepts) * top_percent))
    top_concepts = {c for c, d in sorted_concepts[:n_top]}
    
    logger.info(
        f"Selected {len(top_concepts)} top concepts "
        f"(top {top_percent*100:.0f}% of {len(filtered)} concepts with degree >= {min_degree})"
    )
    
    return top_concepts


if __name__ == '__main__':
    # Test the network builder
    logging.basicConfig(level=logging.INFO)
    
    print("Testing SemanticNetworkBuilder...")
    
    # Create sample documents (already in concept format)
    sample_docs = [
        [  # Document 1
            ['fairness(n)', 'algorithm(n)', 'decision(n)', 'transparency(n)'],
            ['ai(n)', 'system(n)', 'ethical(a)', 'principle(n)'],
            ['accountability(n)', 'governance(n)', 'human(a)', 'right(n)']
        ],
        [  # Document 2
            ['fairness(n)', 'bias(n)', 'discrimination(n)', 'algorithm(n)'],
            ['transparency(n)', 'explainability(n)', 'ai(n)', 'model(n)'],
            ['privacy(n)', 'data(n)', 'protection(n)', 'regulation(n)']
        ]
    ]
    
    builder = SemanticNetworkBuilder(window_size=8, threshold=1)
    G = builder.build_network_from_documents(sample_docs)
    
    print(f"\nNetwork stats:")
    stats = get_network_stats(G)
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    print(f"\nTop concepts by degree:")
    top = get_top_concepts_by_degree(G, top_percent=0.3)
    for c in top:
        print(f"  {c}: degree {G.degree(c)}")

