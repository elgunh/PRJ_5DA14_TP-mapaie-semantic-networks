"""
Data preparation script for concept-centered semantic network analysis.

Downloads documents from MapAIE URLs and extracts text.
Can be run standalone or called from the main pipeline.

Usage:
    python scripts/prepare_data.py [--max-docs N] [--groups EU PRIVATE]
"""
import argparse
import pandas as pd
import requests
from pathlib import Path
from tqdm import tqdm
import logging
import sys
import io
import warnings

warnings.filterwarnings('ignore')

# Setup path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src import config

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# User agents for requests
USER_AGENTS = [
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0'
]


def extract_text_from_pdf(content: bytes) -> str:
    """Extract text from PDF content."""
    try:
        from PyPDF2 import PdfReader
        reader = PdfReader(io.BytesIO(content))
        text_parts = []
        for page in reader.pages:
            text = page.extract_text()
            if text:
                text_parts.append(text)
        return '\n'.join(text_parts)
    except Exception as e:
        logger.debug(f"PDF extraction failed: {e}")
        return ""


def extract_text_from_html(content: bytes) -> str:
    """Extract text from HTML content."""
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(content, 'html.parser')
        
        # Remove script, style, nav, footer elements
        for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'aside']):
            tag.decompose()
        
        # Get text
        text = soup.get_text(separator=' ', strip=True)
        
        # Clean up whitespace
        import re
        text = re.sub(r'\s+', ' ', text)
        
        return text
    except Exception as e:
        logger.debug(f"HTML extraction failed: {e}")
        return ""


def download_and_extract(url: str, timeout: int = 30) -> str:
    """Download document from URL and extract text."""
    try:
        # Select random user agent
        import random
        headers = {'User-Agent': random.choice(USER_AGENTS)}
        
        response = requests.get(url, headers=headers, timeout=timeout, verify=False)
        
        if response.status_code != 200:
            logger.debug(f"HTTP {response.status_code} for {url}")
            return ""
        
        content_type = response.headers.get('content-type', '').lower()
        
        # Determine type and extract
        if 'pdf' in content_type or url.lower().endswith('.pdf'):
            return extract_text_from_pdf(response.content)
        else:
            return extract_text_from_html(response.content)
            
    except requests.exceptions.Timeout:
        logger.debug(f"Timeout for {url}")
        return ""
    except Exception as e:
        logger.debug(f"Error downloading {url}: {e}")
        return ""


def prepare_data(
    max_docs: int = None,
    groups: list = None,
    output_dir: Path = None,
    min_text_length: int = 500
) -> int:
    """
    Prepare data by downloading documents and extracting text.
    
    Args:
        max_docs: Maximum documents to process (None = all)
        groups: Filter to specific groups (None = EU and PRIVATE)
        output_dir: Where to save text files
        min_text_length: Minimum text length to save
    
    Returns:
        Number of successfully processed documents
    """
    output_dir = output_dir or config.TEXTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    
    groups = groups or [config.GROUP_EU, config.GROUP_PRIVATE]
    
    # Load metadata
    logger.info("Loading metadata...")
    manifestos = pd.read_csv(config.MANIFESTOS_CSV, encoding='utf-8')
    manifestos['Status'] = manifestos['Status'].str.lower().str.strip()
    manifestos = manifestos[manifestos['Status'] == 'included'].copy()
    manifestos['doc_id'] = manifestos.index
    
    # Load institution mapping
    inst_mapping = pd.read_csv(config.INSTITUTIONS_GROUPS_FILE, encoding='utf-8')
    
    # Merge
    df = manifestos.merge(inst_mapping[['Institution', 'group']], on='Institution', how='left')
    df['group'] = df['group'].fillna(config.GROUP_OTHER)
    
    # Filter groups
    df = df[df['group'].isin(groups)]
    logger.info(f"Documents to process: {len(df)}")
    logger.info(f"By group: {df['group'].value_counts().to_dict()}")
    
    # Limit if specified
    if max_docs:
        df = df.head(max_docs)
        logger.info(f"Limited to {max_docs} documents")
    
    success_count = 0
    skip_count = 0
    fail_count = 0
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
        doc_id = row['doc_id']
        url = row['URL']
        output_path = output_dir / f"{doc_id}.txt"
        
        # Skip if already exists
        if output_path.exists():
            text = output_path.read_text(encoding='utf-8', errors='ignore')
            if len(text) >= min_text_length:
                success_count += 1
                skip_count += 1
                continue
        
        # Download and extract
        text = download_and_extract(url)
        
        if text and len(text) >= min_text_length:
            output_path.write_text(text, encoding='utf-8')
            success_count += 1
            logger.debug(f"Saved {doc_id}: {row['Institution'][:30]} ({len(text)} chars)")
        else:
            fail_count += 1
            logger.debug(f"Failed {doc_id}: {url[:50]}...")
    
    logger.info(f"\nResults:")
    logger.info(f"  Success: {success_count} ({skip_count} already existed)")
    logger.info(f"  Failed: {fail_count}")
    logger.info(f"  Output directory: {output_dir}")
    
    return success_count


def main():
    parser = argparse.ArgumentParser(description="Prepare data for semantic network analysis")
    parser.add_argument('--max-docs', type=int, default=None,
                        help='Maximum documents to process')
    parser.add_argument('--groups', nargs='+', default=['EU', 'PRIVATE'],
                        help='Groups to include')
    parser.add_argument('--output-dir', type=Path, default=config.TEXTS_DIR,
                        help='Output directory for text files')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Verbose output')
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    prepare_data(
        max_docs=args.max_docs,
        groups=args.groups,
        output_dir=args.output_dir
    )


if __name__ == '__main__':
    main()

