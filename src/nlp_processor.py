"""
NLP processing for concept extraction.

Implements the methodology from Medeuov et al. (2020):
- Tokenization and sentence splitting
- POS tagging and lemmatization
- Concept ID creation: lemma(pos_letter)
- Filtering: keep only NOUN, VERB, ADJ; remove trivial verbs
"""
import spacy
from typing import List, Generator, Tuple
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src import config

logger = logging.getLogger(__name__)


class ConceptExtractor:
    """
    Extract concepts from text using spaCy.
    
    Concepts are represented as "lemma(pos)" strings, e.g.:
    - fairness(n) for nouns
    - regulate(v) for verbs  
    - ethical(a) for adjectives
    """
    
    def __init__(self, model_name: str = None):
        """
        Initialize spaCy model.
        
        Args:
            model_name: spaCy model to load (default: config.SPACY_MODEL)
        """
        model_name = model_name or config.SPACY_MODEL
        
        try:
            self.nlp = spacy.load(model_name)
            logger.info(f"Loaded spaCy model: {model_name}")
        except OSError:
            logger.error(
                f"SpaCy model '{model_name}' not found. "
                f"Install with: python -m spacy download {model_name}"
            )
            raise
        
        # Increase max length for long documents
        self.nlp.max_length = 2_000_000
    
    def _is_valid_token(self, token) -> bool:
        """Check if a token should be included as a concept."""
        # Check POS
        if token.pos_ not in config.ALLOWED_POS:
            return False
        
        # Get lemma
        lemma = token.lemma_.lower().strip()
        
        # Check length
        if len(lemma) < config.MIN_TOKEN_LENGTH:
            return False
        
        # Check for empty or numeric
        if not lemma or lemma.isdigit():
            return False
        
        # Check for punctuation-only tokens
        if all(c in '.,;:!?-–—()[]{}"\'\\/|@#$%^&*+=<>' for c in lemma):
            return False
        
        # Check for URLs
        if lemma.startswith(('http', 'www', 'ftp')):
            return False
        
        # Check for trivial verbs
        if token.pos_ == 'VERB' and lemma in config.TRIVIAL_VERBS:
            return False
        
        return True
    
    def _token_to_concept(self, token) -> str:
        """Convert a spaCy token to a concept ID string."""
        lemma = token.lemma_.lower().strip()
        pos_letter = config.POS_TO_LETTER.get(token.pos_, token.pos_[0].lower())
        return f"{lemma}({pos_letter})"
    
    def extract_concepts_from_text(self, text: str) -> List[List[str]]:
        """
        Extract concept sequences from text.
        
        Paper methodology:
        - Process text sentence by sentence
        - Extract concepts (lemma + POS) from each sentence
        - Return list of sentences, each containing concept IDs
        
        Args:
            text: Input document text
        
        Returns:
            List of sentences, where each sentence is a list of concept strings
        """
        if not text or len(text.strip()) == 0:
            return []
        
        doc = self.nlp(text)
        sentences = []
        
        for sent in doc.sents:
            concepts = []
            for token in sent:
                if self._is_valid_token(token):
                    concept = self._token_to_concept(token)
                    concepts.append(concept)
            
            if concepts:  # Only include non-empty sentences
                sentences.append(concepts)
        
        return sentences
    
    def extract_concepts_batch(
        self, 
        texts: List[str],
        batch_size: int = 50
    ) -> List[List[List[str]]]:
        """
        Extract concepts from multiple texts efficiently.
        
        Uses spaCy's pipe for batch processing.
        
        Args:
            texts: List of document texts
            batch_size: Number of documents to process at once
        
        Returns:
            List of documents, where each document is a list of sentences,
            and each sentence is a list of concept strings
        """
        results = []
        
        for doc in self.nlp.pipe(texts, batch_size=batch_size):
            doc_concepts = []
            
            for sent in doc.sents:
                concepts = []
                for token in sent:
                    if self._is_valid_token(token):
                        concept = self._token_to_concept(token)
                        concepts.append(concept)
                
                if concepts:
                    doc_concepts.append(concepts)
            
            results.append(doc_concepts)
        
        return results
    
    def get_all_concepts(self, documents: List[List[List[str]]]) -> set:
        """
        Get set of all unique concepts across all documents.
        
        Args:
            documents: List of processed documents
        
        Returns:
            Set of unique concept strings
        """
        concepts = set()
        for doc in documents:
            for sentence in doc:
                concepts.update(sentence)
        return concepts
    
    def get_concept_frequencies(
        self, 
        documents: List[List[List[str]]]
    ) -> dict:
        """
        Count concept frequencies across all documents.
        
        Args:
            documents: List of processed documents
        
        Returns:
            Dictionary mapping concept to frequency count
        """
        from collections import Counter
        freq = Counter()
        
        for doc in documents:
            for sentence in doc:
                freq.update(sentence)
        
        return dict(freq)


def process_documents(
    texts: List[str],
    extractor: ConceptExtractor = None,
    verbose: bool = True
) -> Tuple[List[List[List[str]]], ConceptExtractor]:
    """
    Process a list of documents to extract concepts.
    
    Args:
        texts: List of document texts
        extractor: ConceptExtractor instance (creates new if None)
        verbose: Print progress information
    
    Returns:
        Tuple of (processed documents, extractor instance)
    """
    if extractor is None:
        extractor = ConceptExtractor()
    
    if verbose:
        logger.info(f"Processing {len(texts)} documents...")
    
    documents = []
    
    from tqdm import tqdm
    for text in tqdm(texts, disable=not verbose, desc="Extracting concepts"):
        doc_concepts = extractor.extract_concepts_from_text(text)
        documents.append(doc_concepts)
    
    if verbose:
        total_concepts = sum(
            len(concept) 
            for doc in documents 
            for sent in doc 
            for concept in [sent]
        )
        total_sentences = sum(len(doc) for doc in documents)
        unique_concepts = len(extractor.get_all_concepts(documents))
        
        logger.info(f"Processed {len(documents)} documents")
        logger.info(f"Total sentences: {total_sentences}")
        logger.info(f"Total concept tokens: {total_concepts}")
        logger.info(f"Unique concepts: {unique_concepts}")
    
    return documents, extractor


if __name__ == '__main__':
    # Test the concept extractor
    logging.basicConfig(level=logging.INFO)
    
    print("Testing ConceptExtractor...")
    
    extractor = ConceptExtractor()
    
    # Test text
    test_text = """
    Artificial intelligence systems must be developed with transparency and fairness.
    The ethical principles should guide algorithmic decision-making.
    Privacy and data protection are fundamental rights that must be respected.
    Accountability mechanisms ensure responsible AI deployment.
    """
    
    concepts = extractor.extract_concepts_from_text(test_text)
    
    print(f"\nExtracted {len(concepts)} sentences:")
    for i, sent in enumerate(concepts):
        print(f"  Sentence {i+1}: {sent}")
    
    # Get unique concepts
    all_concepts = extractor.get_all_concepts([concepts])
    print(f"\nUnique concepts ({len(all_concepts)}):")
    for c in sorted(all_concepts):
        print(f"  {c}")

