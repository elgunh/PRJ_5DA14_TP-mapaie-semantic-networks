"""
Data loading utilities for MapAIE dataset.

Handles:
- Loading manifestos metadata CSV
- Loading institution group mappings
- Loading document texts
- Filtering and merging data
"""
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging
import sys

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from src import config

logger = logging.getLogger(__name__)


def load_institutions_mapping() -> pd.DataFrame:
    """
    Load institution → group mapping.
    
    Returns:
        DataFrame with columns: ['Institution', 'group', 'Sector', 'Country', 'doc_count']
    
    Raises:
        FileNotFoundError: If mapping file doesn't exist
    """
    mapping_path = config.INSTITUTIONS_GROUPS_FILE
    
    if not mapping_path.exists():
        raise FileNotFoundError(
            f"Institution mapping not found at {mapping_path}. "
            "Run 'python scripts/generate_institution_mapping.py' first."
        )
    
    df = pd.read_csv(mapping_path, encoding='utf-8')
    logger.info(f"Loaded {len(df)} institution mappings")
    return df


def load_manifestos_metadata() -> pd.DataFrame:
    """
    Load MapAIE manifestos metadata.
    
    Returns:
        DataFrame with document metadata including Institution, URL, Status, etc.
    
    Raises:
        FileNotFoundError: If manifestos CSV doesn't exist
    """
    csv_path = config.MANIFESTOS_CSV
    
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Manifestos CSV not found at {csv_path}. "
            "Ensure data/all_manifestos.csv exists."
        )
    
    df = pd.read_csv(csv_path, encoding='utf-8')
    
    # Standardize Status column
    df['Status'] = df['Status'].str.lower().str.strip()
    
    # Add row index as doc_id
    df['doc_id'] = df.index
    
    logger.info(f"Loaded {len(df)} manifesto records")
    return df


def load_document_text(doc_id: int, texts_dir: Optional[Path] = None) -> str:
    """
    Load text content for a document.
    
    Args:
        doc_id: Document ID (row index from manifestos CSV)
        texts_dir: Directory containing text files (default: config.TEXTS_DIR)
    
    Returns:
        Full text content as string, or empty string if not found
    """
    if texts_dir is None:
        texts_dir = config.TEXTS_DIR
    
    txt_path = texts_dir / f"{doc_id}.txt"
    
    if not txt_path.exists():
        return ""
    
    try:
        return txt_path.read_text(encoding='utf-8', errors='ignore')
    except Exception as e:
        logger.warning(f"Error reading {txt_path}: {e}")
        return ""


def load_dataset(
    include_status: str = 'included',
    groups: Optional[List[str]] = None,
    texts_dir: Optional[Path] = None
) -> pd.DataFrame:
    """
    Load full dataset: metadata + groups + texts.
    
    Args:
        include_status: Only include docs with this status (default: 'included')
        groups: Filter to specific groups (default: None = all groups)
        texts_dir: Directory containing text files
    
    Returns:
        DataFrame with columns including:
        - doc_id, Institution, URL, Status
        - group (EU/PRIVATE/OTHER)
        - text (document content)
    """
    # Load metadata
    metadata = load_manifestos_metadata()
    
    # Filter by status
    if include_status:
        metadata = metadata[metadata['Status'] == include_status.lower()].copy()
        logger.info(f"After status filter: {len(metadata)} documents")
    
    # Load institution mappings
    inst_mapping = load_institutions_mapping()
    
    # Merge with group labels
    df = metadata.merge(
        inst_mapping[['Institution', 'group']], 
        on='Institution', 
        how='left'
    )
    df['group'] = df['group'].fillna(config.GROUP_OTHER)
    
    # Filter by groups
    if groups:
        df = df[df['group'].isin(groups)].copy()
        logger.info(f"After group filter ({groups}): {len(df)} documents")
    
    # Load texts
    if texts_dir is None:
        texts_dir = config.TEXTS_DIR
    
    logger.info(f"Loading texts from {texts_dir}...")
    df['text'] = df['doc_id'].apply(lambda x: load_document_text(x, texts_dir))
    
    # Filter empty texts
    original_len = len(df)
    df = df[df['text'].str.len() > 100].reset_index(drop=True)  # Min 100 chars
    
    logger.info(
        f"Loaded {len(df)} documents with text "
        f"({original_len - len(df)} empty/short texts removed)"
    )
    
    return df


def get_documents_by_group(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Split dataset by group.
    
    Args:
        df: Full dataset DataFrame
    
    Returns:
        Dictionary mapping group name to DataFrame
    """
    return {
        group: df[df['group'] == group].copy()
        for group in df['group'].unique()
    }


def get_documents_by_institution(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Split dataset by institution.
    
    Args:
        df: Full dataset DataFrame
    
    Returns:
        Dictionary mapping institution name to DataFrame
    """
    return {
        inst: df[df['Institution'] == inst].copy()
        for inst in df['Institution'].unique()
    }


def get_texts_for_group(df: pd.DataFrame, group: str) -> List[str]:
    """Get all texts for a specific group."""
    return df[df['group'] == group]['text'].tolist()


def get_texts_for_institution(df: pd.DataFrame, institution: str) -> List[str]:
    """Get all texts for a specific institution."""
    return df[df['Institution'] == institution]['text'].tolist()


def get_dataset_stats(df: pd.DataFrame) -> Dict:
    """
    Get summary statistics for the dataset.
    
    Args:
        df: Dataset DataFrame
    
    Returns:
        Dictionary with statistics
    """
    stats = {
        'total_documents': len(df),
        'unique_institutions': df['Institution'].nunique(),
        'documents_by_group': df['group'].value_counts().to_dict(),
        'institutions_by_group': df.groupby('group')['Institution'].nunique().to_dict(),
        'total_text_chars': df['text'].str.len().sum(),
        'avg_text_length': df['text'].str.len().mean(),
    }
    return stats


def prepare_texts_from_urls(
    df: pd.DataFrame,
    output_dir: Path,
    max_docs: Optional[int] = None,
    verbose: bool = True
) -> int:
    """
    Download and extract texts from URLs in the dataset.
    
    This function downloads documents and extracts text, saving to text files.
    
    Args:
        df: Dataset with URL column
        output_dir: Directory to save text files
        max_docs: Maximum number of documents to process (None = all)
        verbose: Print progress
    
    Returns:
        Number of successfully processed documents
    """
    import requests
    from bs4 import BeautifulSoup
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Limit number of docs
    if max_docs:
        df = df.head(max_docs)
    
    success_count = 0
    user_agents = [
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'
    ]
    
    for idx, row in df.iterrows():
        doc_id = row['doc_id']
        url = row['URL']
        output_path = output_dir / f"{doc_id}.txt"
        
        # Skip if already exists
        if output_path.exists():
            success_count += 1
            continue
        
        try:
            # Download
            headers = {'User-Agent': user_agents[idx % len(user_agents)]}
            response = requests.get(url, headers=headers, timeout=30, verify=False)
            
            if response.status_code != 200:
                logger.warning(f"Failed to download {url}: {response.status_code}")
                continue
            
            # Extract text based on content type
            content_type = response.headers.get('content-type', '')
            
            if 'pdf' in content_type or url.endswith('.pdf'):
                # PDF - save raw and extract later
                from PyPDF2 import PdfReader
                import io
                
                reader = PdfReader(io.BytesIO(response.content))
                text = '\n'.join(page.extract_text() or '' for page in reader.pages)
            else:
                # HTML
                soup = BeautifulSoup(response.content, 'html.parser')
                
                # Remove script and style elements
                for script in soup(['script', 'style', 'nav', 'footer', 'header']):
                    script.decompose()
                
                text = soup.get_text(separator=' ', strip=True)
            
            # Save text
            if text and len(text) > 100:
                output_path.write_text(text, encoding='utf-8')
                success_count += 1
                if verbose:
                    print(f"[{success_count}] Processed {doc_id}: {row['Institution'][:30]}")
            
        except Exception as e:
            logger.warning(f"Error processing {url}: {e}")
            continue
    
    return success_count


if __name__ == '__main__':
    # Test loading
    logging.basicConfig(level=logging.INFO)
    
    print("Testing data loader...")
    
    # Test loading mappings
    try:
        mapping = load_institutions_mapping()
        print(f"Institutions by group:")
        print(mapping['group'].value_counts())
    except FileNotFoundError as e:
        print(f"Warning: {e}")
    
    # Test loading metadata
    try:
        meta = load_manifestos_metadata()
        print(f"\nTotal manifestos: {len(meta)}")
        print(f"Included: {(meta['Status'] == 'included').sum()}")
    except FileNotFoundError as e:
        print(f"Warning: {e}")

