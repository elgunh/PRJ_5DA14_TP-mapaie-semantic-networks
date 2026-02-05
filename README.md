# Concept-Centered Semantic Network Analysis

**Author**: Elgun Hasanov  
**INE**: 213046868FC  
**Institution**: Institut Polytechnique de Paris, M1 Data & AI  
**Course**: PRJ_5DA14_TP Research Project  
**Supervisor**: Tiphaine Viard  

---

Implementation of **Medeuov et al. (2020)** *"Concept-centered comparison of semantic networks"* applied to the **MapAIE** AI ethics corpus.

This project compares semantic networks between **EU institutions** and **private companies** to analyze how ethical concepts are used differently across these actor groups.

## Project Overview

### Research Question
How do EU institutions and private companies differ in their use of AI ethics concepts? Which concepts are shared vs. divergent in their semantic structures?

### Method
Following the paper methodology:
1. **Text → Concepts**: Extract lemma+POS concepts (e.g., `fairness(n)`, `regulate(v)`)
2. **Co-occurrence Networks**: Build semantic networks using sliding window co-occurrence
3. **Concept-Centered Analysis**: Extract ego networks and compute overlap metrics
4. **Comparison**: Visualize vertex overlap vs. link overlap to identify shared/divergent concepts

## Installation

### Prerequisites
- Python 3.9+
- pip

### Setup

```bash
# Clone the repository
git clone <repository-url>
cd PRJ_5DA14_TP-mapaie-semantic-networks

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download spaCy English model
python -m spacy download en_core_web_sm
```

## Quick Start

### 1. Prepare Data
Download and extract texts from MapAIE URLs:

```bash
python scripts/prepare_data.py --max-docs 100
```

### 2. Generate Institution Mapping
Create the EU/PRIVATE classification:

```bash
python scripts/generate_institution_mapping.py
```

### 3. Run Full Pipeline

```bash
python -m src.run_pipeline --window 8 --threshold 2 --top-percent 0.15
```

### CLI Options

| Option | Default | Description |
|--------|---------|-------------|
| `--window` | 8 | Co-occurrence window size |
| `--threshold` | 2 | Edge threshold τ (count ≥ τ → edge exists) |
| `--top-percent` | 0.15 | Top % of concepts for Figure 3 |
| `--texts-dir` | `data/texts` | Directory with text files |
| `--concepts` | auto | Specific concepts to visualize |
| `--download` | false | Download documents if missing |

## Output Structure

```
outputs/
├── figures/
│   ├── figure3_overlap_scatter.png     # Main comparison scatter plot
│   └── concept_*_unionlayout.png       # Concept visualizations (×3)
├── networks/
│   ├── EU_group/                       # Aggregated EU network
│   │   ├── nodes.csv
│   │   ├── edges.csv
│   │   └── EU_network.graphml
│   ├── PRIVATE_group/                  # Aggregated PRIVATE network
│   └── institution_*/                  # Per-institution networks
├── concept_centered/
│   └── <concept>/                      # Per-concept analysis
│       ├── analysis.json               # Detailed overlap statistics
│       ├── EU_nodes.csv
│       ├── EU_edges.csv
│       ├── PRIVATE_nodes.csv
│       └── PRIVATE_edges.csv
├── overlaps.csv                        # All concept overlaps
└── SCHEMA.md                           # Output format documentation
```

## Methodology

### Concept Extraction
- **NLP Pipeline**: spaCy (en_core_web_sm)
- **POS Filter**: Keep only NOUN, VERB, ADJ
- **Concept ID**: `lemma(pos_letter)` e.g., `fairness(n)`, `regulate(v)`, `ethical(a)`
- **Trivial Verbs**: Removed (be, have, do, make, get, go, ...)

### Co-occurrence Network
- **Window Size**: 8 concepts (configurable)
- **Sentence Boundary**: Window resets at sentence boundaries
- **Threshold**: Edge exists if co-occurrence count ≥ τ (default: 2)

### Overlap Metrics (from paper)

**Vertex Overlap**:
```
VertexOverlap(c) = |alters_EU ∩ alters_PRIV| / min(|alters_EU|, |alters_PRIV|)
```

**Link Overlap** (alter-alter edges only):
```
LinkOverlap(c) = |E_EU_alt ∩ E_PRIV_alt| / min(|E_EU_alt|, |E_PRIV_alt|)
```

### Figure 3 Interpretation
- **High vertex + High link**: Core shared concepts (same neighbors, same structure)
- **High vertex + Low link**: Same neighbors but different connections
- **Low vertex + Low link**: Divergent usage across groups

## Project Structure

```
PRJ_5DA14_TP-mapaie-semantic-networks/
├── src/                           # Main implementation
│   ├── config.py                  # Configuration constants
│   ├── data_loader.py             # Data loading utilities
│   ├── nlp_processor.py           # NLP/concept extraction
│   ├── semantic_network.py        # Network construction
│   ├── concept_centered.py        # Overlap computation
│   ├── visualization.py           # Figure generation
│   └── run_pipeline.py            # Main CLI entry point
├── scripts/                       # Utility scripts
│   ├── prepare_data.py            # Download documents
│   └── generate_institution_mapping.py
├── data/                          # Input data
│   ├── all_manifestos.csv         # MapAIE document metadata
│   ├── institutions_groups.csv    # Institution → group mapping
│   └── texts/                     # Extracted document texts
├── outputs/                       # Generated outputs
├── resources/                     # Reference papers
├── requirements.txt               # Python dependencies
├── README.md                      # This file
└── REPORT.md                      # Analysis report
```

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| spacy | ≥3.0 | NLP processing |
| networkx | ≥2.6 | Graph construction |
| pandas | ≥1.3 | Data manipulation |
| matplotlib | ≥3.5 | Visualization |
| numpy | ≥1.21 | Numerical operations |
| tqdm | ≥4.62 | Progress bars |
| PyPDF2 | ≥2.0 | PDF text extraction |
| beautifulsoup4 | ≥4.9 | HTML parsing |
| requests | - | HTTP requests |

## References

- Medeuov, D., Roth, C., Puzyreva, K., & Basov, N. (2020). *Concept-centered comparison of semantic networks*. 
- MapAIE Dataset: AI Ethics policy documents corpus

## Author

**Elgun Hasanov**  
INE: 213046868FC  
Institut Polytechnique de Paris  
M1 Data & AI  
PRJ_5DA14_TP Research Project  
Supervisor: Tiphaine Viard

## License

Academic use only. See MapAIE dataset terms for data usage restrictions.

