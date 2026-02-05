"""
Configuration constants for semantic network analysis.
Based on Medeuov et al. (2020) "Concept-centered comparison of semantic networks"
"""
from pathlib import Path

# ============================================================================
# PROJECT PATHS
# ============================================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
OUTPUT_DIR = PROJECT_ROOT / 'outputs'

# Input files
MANIFESTOS_CSV = DATA_DIR / 'all_manifestos.csv'
INSTITUTIONS_GROUPS_FILE = DATA_DIR / 'institutions_groups.csv'
TEXTS_DIR = DATA_DIR / 'texts'

# Output directories
NETWORKS_DIR = OUTPUT_DIR / 'networks'
FIGURES_DIR = OUTPUT_DIR / 'figures'
CONCEPT_CENTERED_DIR = OUTPUT_DIR / 'concept_centered'

# ============================================================================
# NLP PROCESSING PARAMETERS
# ============================================================================

# Co-occurrence window size (number of concepts)
WINDOW_SIZE = 8

# Binarization threshold: edge exists if count >= THRESHOLD
THRESHOLD = 2

# Parts of speech to keep
ALLOWED_POS = {'NOUN', 'VERB', 'ADJ'}

# POS tag to letter mapping (for concept IDs)
POS_TO_LETTER = {
    'NOUN': 'n',
    'VERB': 'v', 
    'ADJ': 'a'
}

# Trivial verbs to remove (common/light verbs)
TRIVIAL_VERBS = {
    'be', 'have', 'do', 'make', 'get', 'go', 'come', 'take',
    'see', 'know', 'think', 'want', 'give', 'use', 'find', 'tell',
    'ask', 'work', 'seem', 'feel', 'try', 'leave', 'call', 'let',
    'put', 'keep', 'begin', 'show', 'hear', 'play', 'run', 'move',
    'live', 'believe', 'hold', 'bring', 'happen', 'write', 'provide',
    'sit', 'stand', 'lose', 'pay', 'meet', 'include', 'continue',
    'set', 'learn', 'change', 'lead', 'understand', 'watch', 'follow',
    'stop', 'create', 'speak', 'read', 'allow', 'add', 'spend', 'grow',
    'open', 'walk', 'win', 'offer', 'remember', 'love', 'consider',
    'appear', 'buy', 'wait', 'serve', 'die', 'send', 'expect', 'build',
    'stay', 'fall', 'cut', 'reach', 'kill', 'remain'
}

# Minimum token length to keep
MIN_TOKEN_LENGTH = 2

# ============================================================================
# GROUP DEFINITIONS
# ============================================================================

GROUP_EU = 'EU'
GROUP_PRIVATE = 'PRIVATE'
GROUP_OTHER = 'OTHER'

# Reference group (like "professional" in the paper)
REFERENCE_GROUP = GROUP_EU

# Focal group (like "local" in the paper)
FOCAL_GROUP = GROUP_PRIVATE

# ============================================================================
# ANALYSIS PARAMETERS
# ============================================================================

# Top percent of concepts by degree centrality for Figure 3
CENTRALITY_TOP_PERCENT = 0.15

# Minimum degree for a concept to be included in analysis
MIN_CONCEPT_DEGREE = 2

# ============================================================================
# SPACY CONFIGURATION
# ============================================================================

# spaCy model to use
SPACY_MODEL = 'en_core_web_sm'

# ============================================================================
# VISUALIZATION PARAMETERS
# ============================================================================

# Figure 3 scatter plot
SCATTER_FIGSIZE = (14, 10)
SCATTER_DPI = 300
SCATTER_ALPHA = 0.7
SCATTER_POINT_SIZE = 100

# Concept visualization
CONCEPT_VIZ_FIGSIZE = (16, 7)
CONCEPT_VIZ_DPI = 300

# Colors for visualizations
COLOR_SHARED = '#2E86AB'       # Blue for shared elements
COLOR_EU_UNIQUE = '#A23B72'    # Magenta for EU-unique
COLOR_PRIVATE_UNIQUE = '#F18F01' # Orange for PRIVATE-unique
COLOR_EGO = '#C73E1D'          # Red for ego node

# ============================================================================
# EXPORT FORMATS
# ============================================================================

# Whether to export GraphML files
EXPORT_GRAPHML = True

# Whether to export GEXF files (for Gephi)
EXPORT_GEXF = False

