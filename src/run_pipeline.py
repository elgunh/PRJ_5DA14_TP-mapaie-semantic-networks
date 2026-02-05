"""
Main pipeline for concept-centered semantic network analysis.

Author: Elgun Hasanov
INE: 213046868FC
Institution: Institut Polytechnique de Paris, M1 Data & AI
Course: PRJ_5DA14_TP Research Project
Supervisor: Tiphaine Viard

Orchestrates the full analysis:
1. Load MapAIE dataset (metadata + texts)
2. Extract concepts using NLP
3. Build semantic networks (per institution + groups)
4. Compute overlaps for Figure 3
5. Generate visualizations
6. Export all outputs

Usage:
    python -m src.run_pipeline [options]
    python -m src.run_pipeline --help
"""
import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional
from tqdm import tqdm

# Setup path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src import config
from src.data_loader import (
    load_dataset,
    load_manifestos_metadata,
    load_institutions_mapping,
    get_documents_by_group,
    get_documents_by_institution,
    get_dataset_stats,
    prepare_texts_from_urls
)
from src.nlp_processor import ConceptExtractor, process_documents
from src.semantic_network import (
    SemanticNetworkBuilder,
    aggregate_networks,
    export_network,
    get_network_stats,
    get_top_concepts_by_degree
)
from src.concept_centered import (
    compute_all_overlaps,
    overlaps_to_dataframe,
    get_shared_concepts,
    export_concept_centered_network,
    analyze_concept_position
)
from src.visualization import (
    plot_overlap_scatter,
    plot_concept_visualization,
    select_interesting_concepts
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('pipeline.log', encoding='utf-8')
    ]
)
logger = logging.getLogger(__name__)


def setup_directories():
    """Create output directories if they don't exist."""
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config.NETWORKS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.CONCEPT_CENTERED_DIR.mkdir(parents=True, exist_ok=True)
    config.TEXTS_DIR.mkdir(parents=True, exist_ok=True)


def step1_load_data(
    groups: List[str] = None,
    texts_dir: Path = None
) -> tuple:
    """
    Step 1: Load dataset with metadata and texts.
    
    Returns:
        Tuple of (full_dataset, docs_by_group, docs_by_institution)
    """
    logger.info("="*60)
    logger.info("STEP 1: Loading Dataset")
    logger.info("="*60)
    
    # Load full dataset
    df = load_dataset(
        include_status='included',
        groups=groups,
        texts_dir=texts_dir
    )
    
    # Show stats
    stats = get_dataset_stats(df)
    logger.info(f"Dataset statistics:")
    for key, value in stats.items():
        logger.info(f"  {key}: {value}")
    
    # Split by group and institution
    docs_by_group = get_documents_by_group(df)
    docs_by_institution = get_documents_by_institution(df)
    
    return df, docs_by_group, docs_by_institution


def step2_extract_concepts(
    df,
    docs_by_group: Dict,
    docs_by_institution: Dict
) -> tuple:
    """
    Step 2: Extract concepts from all texts.
    
    Returns:
        Tuple of (concepts_by_group, concepts_by_institution, extractor)
    """
    logger.info("="*60)
    logger.info("STEP 2: Extracting Concepts")
    logger.info("="*60)
    
    extractor = ConceptExtractor()
    
    # Process all texts at once for efficiency
    all_texts = df['text'].tolist()
    logger.info(f"Processing {len(all_texts)} documents...")
    
    all_concepts, _ = process_documents(all_texts, extractor, verbose=True)
    
    # Map concepts back to groups and institutions
    df['concepts'] = all_concepts
    
    concepts_by_group = {}
    for group, group_df in docs_by_group.items():
        group_indices = group_df.index
        concepts_by_group[group] = [
            all_concepts[i] for i in range(len(all_concepts)) 
            if df.iloc[i].name in group_indices
        ]
        logger.info(f"  {group}: {len(concepts_by_group[group])} documents")
    
    concepts_by_institution = {}
    for inst, inst_df in docs_by_institution.items():
        inst_indices = inst_df.index
        concepts_by_institution[inst] = [
            all_concepts[i] for i in range(len(all_concepts))
            if df.iloc[i].name in inst_indices
        ]
    
    return concepts_by_group, concepts_by_institution, extractor


def step3_build_networks(
    concepts_by_group: Dict,
    concepts_by_institution: Dict,
    window_size: int,
    threshold: int
) -> tuple:
    """
    Step 3: Build semantic networks.
    
    Returns:
        Tuple of (networks_by_group, networks_by_institution, builder)
    """
    logger.info("="*60)
    logger.info("STEP 3: Building Semantic Networks")
    logger.info("="*60)
    logger.info(f"Parameters: window_size={window_size}, threshold={threshold}")
    
    builder = SemanticNetworkBuilder(window_size=window_size, threshold=threshold)
    
    # Build group networks
    networks_by_group = {}
    for group, docs in concepts_by_group.items():
        if docs:
            logger.info(f"Building network for group: {group}")
            G = builder.build_network_from_documents(docs)
            networks_by_group[group] = G
            
            stats = get_network_stats(G)
            logger.info(f"  {group}: {stats['nodes']} nodes, {stats['edges']} edges")
    
    # Build institution networks
    networks_by_institution = {}
    for inst, docs in concepts_by_institution.items():
        if docs:
            G = builder.build_network_from_documents(docs)
            networks_by_institution[inst] = G
    
    logger.info(f"Built {len(networks_by_institution)} institution networks")
    
    return networks_by_group, networks_by_institution, builder


def step4_export_networks(
    networks_by_group: Dict,
    networks_by_institution: Dict
) -> None:
    """
    Step 4: Export all networks to files.
    """
    logger.info("="*60)
    logger.info("STEP 4: Exporting Networks")
    logger.info("="*60)
    
    # Export group networks
    for group, G in networks_by_group.items():
        output_dir = config.NETWORKS_DIR / f"{group}_group"
        export_network(G, output_dir, name=f"{group}_network")
        logger.info(f"Exported {group} group network to {output_dir}")
    
    # Export institution networks
    for inst, G in networks_by_institution.items():
        # Clean institution name for filename
        clean_name = "".join(c if c.isalnum() or c in '-_' else '_' for c in inst)
        clean_name = clean_name[:50]  # Limit length
        output_dir = config.NETWORKS_DIR / f"institution_{clean_name}"
        export_network(G, output_dir, name="network")
    
    logger.info(f"Exported {len(networks_by_institution)} institution networks")


def step5_compute_overlaps(
    networks_by_group: Dict,
    top_percent: float
) -> Dict:
    """
    Step 5: Compute vertex and link overlaps for Figure 3.
    
    Returns:
        Dictionary of overlaps
    """
    logger.info("="*60)
    logger.info("STEP 5: Computing Overlaps")
    logger.info("="*60)
    
    G_ref = networks_by_group.get(config.REFERENCE_GROUP)
    G_focal = networks_by_group.get(config.FOCAL_GROUP)
    
    if G_ref is None or G_focal is None:
        logger.error(
            f"Missing networks for comparison. "
            f"Reference ({config.REFERENCE_GROUP}): {G_ref is not None}, "
            f"Focal ({config.FOCAL_GROUP}): {G_focal is not None}"
        )
        return {}
    
    # Get top concepts from focal network
    top_concepts = get_top_concepts_by_degree(G_focal, top_percent=top_percent)
    logger.info(f"Selected {len(top_concepts)} top concepts from {config.FOCAL_GROUP} network")
    
    # Filter to shared concepts
    shared = get_shared_concepts(G_ref, G_focal)
    concepts_to_analyze = top_concepts & shared
    logger.info(f"Analyzing {len(concepts_to_analyze)} concepts (present in both networks)")
    
    # Compute overlaps
    overlaps = compute_all_overlaps(G_ref, G_focal, concepts_to_analyze)
    
    # Save to CSV
    overlaps_df = overlaps_to_dataframe(overlaps)
    overlaps_path = config.OUTPUT_DIR / 'overlaps.csv'
    overlaps_df.to_csv(overlaps_path, index=False, encoding='utf-8')
    logger.info(f"Saved overlaps to {overlaps_path}")
    
    return overlaps


def step6_generate_figures(
    overlaps: Dict,
    networks_by_group: Dict,
    selected_concepts: List[str] = None
) -> List[str]:
    """
    Step 6: Generate Figure 3 and concept visualizations.
    
    Returns:
        List of selected concepts
    """
    logger.info("="*60)
    logger.info("STEP 6: Generating Figures")
    logger.info("="*60)
    
    # Generate Figure 3 scatter plot
    figure3_path = config.FIGURES_DIR / 'figure3_overlap_scatter.png'
    plot_overlap_scatter(
        overlaps,
        figure3_path,
        title=f"Concept Overlaps: {config.REFERENCE_GROUP} vs {config.FOCAL_GROUP}"
    )
    logger.info(f"Generated Figure 3: {figure3_path}")
    
    # Select interesting concepts if not provided
    if selected_concepts is None:
        selected_concepts = select_interesting_concepts(overlaps, n_concepts=3)
    
    logger.info(f"Selected concepts for visualization: {selected_concepts}")
    
    # Generate concept visualizations for selected concepts
    G_ref = networks_by_group[config.REFERENCE_GROUP]
    G_focal = networks_by_group[config.FOCAL_GROUP]
    
    for concept in selected_concepts:
        # Clean concept name for filename
        clean_name = concept.replace('(', '_').replace(')', '')
        output_path = config.FIGURES_DIR / f'concept_{clean_name}_unionlayout.png'
        
        plot_concept_visualization(
            G_ref, G_focal, concept, output_path,
            ref_name=config.REFERENCE_GROUP,
            focal_name=config.FOCAL_GROUP
        )
    
    logger.info(f"Generated {len(selected_concepts)} concept visualizations")
    
    return selected_concepts


def step7_export_all_concept_networks(
    overlaps: Dict,
    networks_by_group: Dict
) -> int:
    """
    Step 7: Export concept-centered networks for ALL analyzed concepts.
    
    This exports:
    - Concept-centered (ego) networks for both EU and PRIVATE groups
    - analysis.json with detailed metrics for each concept
    
    Args:
        overlaps: Dictionary of overlaps from step 5
        networks_by_group: Dictionary of group networks
    
    Returns:
        Number of concepts exported
    """
    import json
    
    logger.info("="*60)
    logger.info("STEP 7: Exporting ALL Concept-Centered Networks")
    logger.info("="*60)
    
    G_ref = networks_by_group[config.REFERENCE_GROUP]
    G_focal = networks_by_group[config.FOCAL_GROUP]
    
    concepts_to_export = list(overlaps.keys())
    logger.info(f"Exporting concept-centered networks for {len(concepts_to_export)} concepts...")
    
    exported_count = 0
    
    for concept in tqdm(concepts_to_export, desc="Exporting concept networks"):
        # Clean concept name for directory
        clean_name = concept.replace('(', '_').replace(')', '')
        concept_dir = config.CONCEPT_CENTERED_DIR / clean_name
        
        # Export concept-centered networks for both groups
        export_concept_centered_network(G_ref, concept, concept_dir, config.REFERENCE_GROUP)
        export_concept_centered_network(G_focal, concept, concept_dir, config.FOCAL_GROUP)
        
        # Save detailed analysis
        analysis = analyze_concept_position(G_ref, G_focal, concept)
        analysis_path = concept_dir / 'analysis.json'
        
        # Convert sets to lists for JSON serialization
        analysis_json = {
            k: (list(v) if isinstance(v, (set, list)) else v) 
            for k, v in analysis.items()
        }
        
        with open(analysis_path, 'w', encoding='utf-8') as f:
            json.dump(analysis_json, f, indent=2, ensure_ascii=False)
        
        exported_count += 1
    
    logger.info(f"Exported concept-centered networks for {exported_count} concepts")
    logger.info(f"Output directory: {config.CONCEPT_CENTERED_DIR}")
    
    return exported_count


def run_pipeline(
    window_size: int = None,
    threshold: int = None,
    top_percent: float = None,
    texts_dir: Path = None,
    selected_concepts: List[str] = None,
    skip_download: bool = True
) -> None:
    """
    Run the full analysis pipeline.
    
    Args:
        window_size: Co-occurrence window size
        threshold: Edge threshold
        top_percent: Top percent of concepts for Figure 3
        texts_dir: Directory containing text files
        selected_concepts: Pre-selected concepts for visualization
        skip_download: Skip downloading documents if texts don't exist
    """
    # Use defaults from config
    window_size = window_size or config.WINDOW_SIZE
    threshold = threshold or config.THRESHOLD
    top_percent = top_percent or config.CENTRALITY_TOP_PERCENT
    texts_dir = texts_dir or config.TEXTS_DIR
    
    logger.info("="*60)
    logger.info("CONCEPT-CENTERED SEMANTIC NETWORK ANALYSIS")
    logger.info("="*60)
    logger.info(f"Window size: {window_size}")
    logger.info(f"Threshold: {threshold}")
    logger.info(f"Top percent: {top_percent}")
    logger.info(f"Reference group: {config.REFERENCE_GROUP}")
    logger.info(f"Focal group: {config.FOCAL_GROUP}")
    logger.info("")
    
    # Setup directories
    setup_directories()
    
    # Check if texts exist
    if not texts_dir.exists() or not list(texts_dir.glob('*.txt')):
        logger.warning(f"No text files found in {texts_dir}")
        
        if not skip_download:
            logger.info("Downloading documents...")
            meta = load_manifestos_metadata()
            meta = meta[meta['Status'] == 'included']
            prepare_texts_from_urls(meta, texts_dir, max_docs=50, verbose=True)
        else:
            logger.error(
                "Text files required but not found. "
                "Run with --download flag or provide texts manually."
            )
            return
    
    # Step 1: Load data
    groups_to_load = [config.REFERENCE_GROUP, config.FOCAL_GROUP]
    df, docs_by_group, docs_by_institution = step1_load_data(
        groups=groups_to_load,
        texts_dir=texts_dir
    )
    
    if len(df) == 0:
        logger.error("No documents loaded. Check data paths.")
        return
    
    # Step 2: Extract concepts
    concepts_by_group, concepts_by_institution, extractor = step2_extract_concepts(
        df, docs_by_group, docs_by_institution
    )
    
    # Step 3: Build networks
    networks_by_group, networks_by_institution, builder = step3_build_networks(
        concepts_by_group, concepts_by_institution, window_size, threshold
    )
    
    # Step 4: Export networks
    step4_export_networks(networks_by_group, networks_by_institution)
    
    # Step 5: Compute overlaps
    overlaps = step5_compute_overlaps(networks_by_group, top_percent)
    
    if not overlaps:
        logger.error("No overlaps computed. Check network construction.")
        return
    
    # Step 6: Generate figures
    selected = step6_generate_figures(overlaps, networks_by_group, selected_concepts)
    
    # Step 7: Export ALL concept-centered networks
    num_exported = step7_export_all_concept_networks(overlaps, networks_by_group)
    
    logger.info("="*60)
    logger.info("PIPELINE COMPLETE")
    logger.info("="*60)
    logger.info(f"Outputs saved to: {config.OUTPUT_DIR}")
    logger.info(f"Selected concepts for visualization: {selected}")
    logger.info(f"Exported {num_exported} concept-centered networks")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Concept-centered semantic network analysis pipeline"
    )
    
    parser.add_argument(
        '--window', type=int, default=config.WINDOW_SIZE,
        help=f'Co-occurrence window size (default: {config.WINDOW_SIZE})'
    )
    parser.add_argument(
        '--threshold', type=int, default=config.THRESHOLD,
        help=f'Edge threshold τ (default: {config.THRESHOLD})'
    )
    parser.add_argument(
        '--top-percent', type=float, default=config.CENTRALITY_TOP_PERCENT,
        help=f'Top percent of concepts for analysis (default: {config.CENTRALITY_TOP_PERCENT})'
    )
    parser.add_argument(
        '--texts-dir', type=Path, default=config.TEXTS_DIR,
        help=f'Directory containing text files (default: {config.TEXTS_DIR})'
    )
    parser.add_argument(
        '--concepts', nargs='+', default=None,
        help='Specific concepts to visualize (default: auto-select)'
    )
    parser.add_argument(
        '--download', action='store_true',
        help='Download documents if texts not found'
    )
    parser.add_argument(
        '--verbose', '-v', action='store_true',
        help='Verbose output'
    )
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    run_pipeline(
        window_size=args.window,
        threshold=args.threshold,
        top_percent=args.top_percent,
        texts_dir=args.texts_dir,
        selected_concepts=args.concepts,
        skip_download=not args.download
    )


if __name__ == '__main__':
    main()

