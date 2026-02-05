"""
Visualization functions for semantic network analysis.

Implements:
- Figure 3: Scatter plot of vertex overlap vs link overlap
- Concept-centered network visualizations with union layout
"""
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Set, Optional, Tuple
import logging
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))
from src import config
from src.concept_centered import (
    get_concept_centered_network,
    get_alters,
    analyze_concept_position
)

logger = logging.getLogger(__name__)


def plot_overlap_scatter(
    overlaps: Dict[str, Dict[str, float]],
    output_path: Path,
    title: str = "Concept Overlaps: EU vs Private",
    highlight_concepts: List[str] = None,
    figsize: Tuple[int, int] = None,
    dpi: int = None
) -> None:
    """
    Create Figure 3: scatter plot of vertex overlap vs link overlap.
    
    Args:
        overlaps: Dictionary mapping concept → {'vertex_overlap', 'link_overlap'}
        output_path: Where to save the figure
        title: Plot title
        highlight_concepts: Concepts to highlight with different color
        figsize: Figure size (default from config)
        dpi: Figure DPI (default from config)
    """
    figsize = figsize or config.SCATTER_FIGSIZE
    dpi = dpi or config.SCATTER_DPI
    
    # Convert to DataFrame and filter NaN
    df = pd.DataFrame([
        {'concept': c, **v} for c, v in overlaps.items()
    ])
    df = df.dropna(subset=['vertex_overlap', 'link_overlap'])
    
    if len(df) == 0:
        logger.warning("No valid overlaps to plot!")
        return
    
    logger.info(f"Plotting {len(df)} concepts")
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Determine colors
    colors = []
    for concept in df['concept']:
        if highlight_concepts and concept in highlight_concepts:
            colors.append(config.COLOR_EGO)
        else:
            colors.append(config.COLOR_SHARED)
    
    # Scatter plot
    scatter = ax.scatter(
        df['vertex_overlap'],
        df['link_overlap'],
        c=colors,
        alpha=config.SCATTER_ALPHA,
        s=config.SCATTER_POINT_SIZE,
        edgecolors='black',
        linewidth=0.5
    )
    
    # Add labels for each concept
    for _, row in df.iterrows():
        ax.annotate(
            row['concept'],
            (row['vertex_overlap'], row['link_overlap']),
            fontsize=7,
            alpha=0.8,
            xytext=(4, 4),
            textcoords='offset points'
        )
    
    # Styling
    ax.set_xlabel('Vertex Overlap', fontsize=12)
    ax.set_ylabel('Link Overlap', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    
    # Add diagonal reference line
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.2, linewidth=1)
    
    # Add quadrant labels
    ax.text(0.25, 0.75, 'High Link\nLow Vertex', ha='center', va='center', 
            fontsize=9, alpha=0.5)
    ax.text(0.75, 0.75, 'High Both\n(Core Shared)', ha='center', va='center',
            fontsize=9, alpha=0.5)
    ax.text(0.25, 0.25, 'Low Both\n(Divergent)', ha='center', va='center',
            fontsize=9, alpha=0.5)
    ax.text(0.75, 0.25, 'High Vertex\nLow Link', ha='center', va='center',
            fontsize=9, alpha=0.5)
    
    plt.tight_layout()
    
    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Saved scatter plot to {output_path}")


def create_union_layout(
    G_ref: nx.Graph,
    G_focal: nx.Graph,
    concept: str
) -> Tuple[nx.Graph, Dict[str, Tuple[float, float]]]:
    """
    Create union graph and compute layout for concept visualization.
    
    Following paper methodology:
    1. Build union graph with higher weight on shared edges
    2. Compute Fruchterman-Reingold layout on union
    3. Return layout positions to use for both networks
    
    Args:
        G_ref: Reference network (EU)
        G_focal: Focal network (PRIVATE)
        concept: Ego concept to visualize
    
    Returns:
        Tuple of (union_graph, position_dict)
    """
    # Get concept-centered networks
    cc_ref = get_concept_centered_network(G_ref, concept)
    cc_focal = get_concept_centered_network(G_focal, concept)
    
    # Build union graph
    G_union = nx.Graph()
    
    # Add all nodes from both networks
    all_nodes = set(cc_ref.nodes()) | set(cc_focal.nodes())
    G_union.add_nodes_from(all_nodes)
    
    # Add edges with weights (shared=2, unique=1)
    for u, v in cc_ref.edges():
        if cc_focal.has_edge(u, v):
            G_union.add_edge(u, v, weight=2)  # Shared edge
        else:
            G_union.add_edge(u, v, weight=1)  # Ref-only edge
    
    for u, v in cc_focal.edges():
        if not G_union.has_edge(u, v):
            G_union.add_edge(u, v, weight=1)  # Focal-only edge
    
    # Compute layout using spring layout with edge weights
    # Higher weight = stronger attraction (shared edges pull nodes together)
    pos = nx.spring_layout(
        G_union,
        k=2.0,  # Optimal distance between nodes
        iterations=100,
        weight='weight',
        seed=42  # Reproducibility
    )
    
    return G_union, pos


def plot_concept_visualization(
    G_ref: nx.Graph,
    G_focal: nx.Graph,
    concept: str,
    output_path: Path,
    ref_name: str = "EU",
    focal_name: str = "Private",
    figsize: Tuple[int, int] = None,
    dpi: int = None
) -> None:
    """
    Create concept-centered network visualization with union layout.
    
    Following paper Figure visualizations:
    - Side-by-side comparison of ref and focal networks
    - Same node positions (computed on union graph)
    - Highlight shared vs unique nodes and edges
    
    Args:
        G_ref: Reference network
        G_focal: Focal network
        concept: Ego concept to visualize
        output_path: Where to save figure
        ref_name: Name for reference network (default: "EU")
        focal_name: Name for focal network (default: "Private")
        figsize: Figure size
        dpi: Figure DPI
    """
    figsize = figsize or config.CONCEPT_VIZ_FIGSIZE
    dpi = dpi or config.CONCEPT_VIZ_DPI
    
    # Get concept-centered networks
    cc_ref = get_concept_centered_network(G_ref, concept)
    cc_focal = get_concept_centered_network(G_focal, concept)
    
    if concept not in cc_ref.nodes() or concept not in cc_focal.nodes():
        logger.warning(f"Concept '{concept}' not found in both networks")
        return
    
    # Create union layout
    G_union, pos = create_union_layout(G_ref, G_focal, concept)
    
    # Get analysis for legend
    analysis = analyze_concept_position(G_ref, G_focal, concept)
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    
    def draw_network_subplot(ax, cc_network, other_network, title, 
                              color_unique, color_shared):
        """Draw a single network subplot."""
        
        # Identify shared vs unique elements
        shared_nodes = set(cc_network.nodes()) & set(other_network.nodes())
        unique_nodes = set(cc_network.nodes()) - shared_nodes
        
        shared_edges = [
            (u, v) for u, v in cc_network.edges() 
            if other_network.has_edge(u, v)
        ]
        unique_edges = [
            (u, v) for u, v in cc_network.edges() 
            if not other_network.has_edge(u, v)
        ]
        
        # Get positions only for nodes in this network
        network_pos = {n: pos[n] for n in cc_network.nodes() if n in pos}
        
        # Draw unique edges (thinner, lighter)
        if unique_edges:
            nx.draw_networkx_edges(
                cc_network, network_pos,
                edgelist=unique_edges,
                alpha=0.4,
                width=1.5,
                edge_color=color_unique,
                ax=ax
            )
        
        # Draw shared edges (thicker, darker)
        if shared_edges:
            nx.draw_networkx_edges(
                cc_network, network_pos,
                edgelist=shared_edges,
                alpha=0.7,
                width=3.0,
                edge_color=color_shared,
                ax=ax
            )
        
        # Draw unique nodes
        unique_nodes_filtered = [n for n in unique_nodes if n != concept]
        if unique_nodes_filtered:
            nx.draw_networkx_nodes(
                cc_network, network_pos,
                nodelist=unique_nodes_filtered,
                node_size=400,
                node_color=color_unique,
                alpha=0.6,
                ax=ax
            )
        
        # Draw shared nodes (except ego)
        shared_nodes_filtered = [n for n in shared_nodes if n != concept]
        if shared_nodes_filtered:
            nx.draw_networkx_nodes(
                cc_network, network_pos,
                nodelist=shared_nodes_filtered,
                node_size=600,
                node_color=color_shared,
                alpha=0.8,
                ax=ax
            )
        
        # Draw ego node (special highlight)
        if concept in cc_network.nodes():
            nx.draw_networkx_nodes(
                cc_network, network_pos,
                nodelist=[concept],
                node_size=1000,
                node_color=config.COLOR_EGO,
                alpha=0.9,
                ax=ax
            )
        
        # Draw labels
        nx.draw_networkx_labels(
            cc_network, network_pos,
            font_size=8,
            font_weight='bold',
            ax=ax
        )
        
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.axis('off')
    
    # Draw reference network
    draw_network_subplot(
        ax1, cc_ref, cc_focal,
        f"{ref_name} Network: {concept}",
        color_unique=config.COLOR_EU_UNIQUE,
        color_shared=config.COLOR_SHARED
    )
    
    # Draw focal network
    draw_network_subplot(
        ax2, cc_focal, cc_ref,
        f"{focal_name} Network: {concept}",
        color_unique=config.COLOR_PRIVATE_UNIQUE,
        color_shared=config.COLOR_SHARED
    )
    
    # Create legend
    legend_elements = [
        mpatches.Patch(color=config.COLOR_EGO, alpha=0.9, label='Ego concept'),
        mpatches.Patch(color=config.COLOR_SHARED, alpha=0.8, label='Shared'),
        mpatches.Patch(color=config.COLOR_EU_UNIQUE, alpha=0.6, 
                       label=f'{ref_name}-only'),
        mpatches.Patch(color=config.COLOR_PRIVATE_UNIQUE, alpha=0.6,
                       label=f'{focal_name}-only'),
    ]
    fig.legend(
        handles=legend_elements,
        loc='lower center',
        ncol=4,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.02)
    )
    
    # Add stats text
    stats_text = (
        f"Vertex Overlap: {analysis['vertex_overlap']:.2f}  |  "
        f"Link Overlap: {analysis['link_overlap']:.2f}  |  "
        f"Shared Alters: {analysis['shared_alters']}/{analysis['ref_alters']} ({ref_name}) "
        f"& {analysis['shared_alters']}/{analysis['focal_alters']} ({focal_name})"
    )
    fig.suptitle(stats_text, fontsize=10, y=0.98)
    
    plt.tight_layout(rect=[0, 0.08, 1, 0.96])
    
    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Saved concept visualization to {output_path}")


def select_interesting_concepts(
    overlaps: Dict[str, Dict[str, float]],
    n_concepts: int = 3
) -> List[str]:
    """
    Select interesting concepts from different regions of the scatter plot.
    
    Selects:
    1. High vertex + high link overlap (core shared)
    2. High vertex + low link overlap (different structure)
    3. Low-moderate (divergent usage)
    
    Args:
        overlaps: Overlap dictionary
        n_concepts: Number of concepts to select
    
    Returns:
        List of concept strings
    """
    # Convert to DataFrame
    df = pd.DataFrame([
        {'concept': c, **v} for c, v in overlaps.items()
    ])
    df = df.dropna(subset=['vertex_overlap', 'link_overlap'])
    
    if len(df) < n_concepts:
        return df['concept'].tolist()
    
    selected = []
    
    # 1. High-high: sort by sum of overlaps
    df['overlap_sum'] = df['vertex_overlap'] + df['link_overlap']
    high_high = df.nlargest(1, 'overlap_sum')['concept'].iloc[0]
    selected.append(high_high)
    df = df[df['concept'] != high_high]
    
    # 2. High vertex, low link: high vertex_overlap, low link_overlap
    df['vertex_minus_link'] = df['vertex_overlap'] - df['link_overlap']
    high_v_low_l = df.nlargest(1, 'vertex_minus_link')['concept'].iloc[0]
    selected.append(high_v_low_l)
    df = df[df['concept'] != high_v_low_l]
    
    # 3. Low-moderate: middle range or lower
    df['avg_overlap'] = (df['vertex_overlap'] + df['link_overlap']) / 2
    median_avg = df['avg_overlap'].median()
    moderate = df[df['avg_overlap'] <= median_avg].iloc[0]['concept'] if len(df) > 0 else df.iloc[0]['concept']
    selected.append(moderate)
    
    logger.info(f"Selected {len(selected)} interesting concepts: {selected}")
    return selected


if __name__ == '__main__':
    # Test visualization functions
    logging.basicConfig(level=logging.INFO)
    
    print("Testing visualization functions...")
    
    # Create sample overlaps
    sample_overlaps = {
        'fairness(n)': {'vertex_overlap': 0.8, 'link_overlap': 0.6},
        'bias(n)': {'vertex_overlap': 0.5, 'link_overlap': 0.7},
        'algorithm(n)': {'vertex_overlap': 0.9, 'link_overlap': 0.9},
        'privacy(n)': {'vertex_overlap': 0.3, 'link_overlap': 0.2},
        'transparency(n)': {'vertex_overlap': 0.7, 'link_overlap': 0.3},
        'accountability(n)': {'vertex_overlap': 0.4, 'link_overlap': 0.5},
    }
    
    # Test scatter plot
    test_output = Path('outputs/figures/test_scatter.png')
    plot_overlap_scatter(
        sample_overlaps,
        test_output,
        title="Test Scatter Plot"
    )
    print(f"Created test scatter plot: {test_output}")
    
    # Test concept selection
    selected = select_interesting_concepts(sample_overlaps, n_concepts=3)
    print(f"Selected interesting concepts: {selected}")

