"""
Document corpus processing and indexing.

Builds retrieval-optimized index structures from document collections,
managing term statistics, document metadata, and inverted indices.
"""

import json
import pickle
from pathlib import Path
from typing import Dict, List, Any, Tuple
from collections import Counter, defaultdict
from tqdm import tqdm

from text_analyzer import analyze_text, get_term_frequency


class CorpusIndex:
    """
    Core indexing structure for document retrieval.
    
    Maintains:
    - Term-document matrix (inverted index)
    - Document term frequencies
    - Collection-level statistics
    - Document metadata storage
    """
    
    def __init__(self):
        """Initialize empty index structures."""
        # Inverted index: term -> list of (doc_id, term_freq) tuples
        self.term_index: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
        
        # Document vectors: doc_id -> {term: freq}
        self.doc_vectors: Dict[str, Dict[str, int]] = {}
        
        # Document metadata: doc_id -> metadata dict
        self.metadata: Dict[str, Dict[str, Any]] = {}
        
        # Collection statistics
        self.doc_count: int = 0
        self.total_tokens: int = 0
        self.avg_length: float = 0.0
        self.vocabulary: set = set()
        
        # Document lengths: doc_id -> token count
        self.lengths: Dict[str, int] = {}
        
        # Document frequency: term -> number of docs containing term
        self.df: Dict[str, int] = Counter()
        
    def add_document(self, doc_id: str, title: str, content: str, **extra_fields) -> None:
        """
        Process and add a document to the index.
        
        Args:
            doc_id: Unique document identifier
            title: Document title
            content: Document text content
            **extra_fields: Additional metadata fields
        """
        # Store metadata
        self.metadata[doc_id] = {
            'doc_id': doc_id,
            'title': title,
            'content': content,
            **extra_fields
        }
        
        # Tokenize and analyze
        tokens = analyze_text(content, remove_stops=True)
        
        # Calculate term frequencies
        term_freqs = get_term_frequency(tokens)
        self.doc_vectors[doc_id] = term_freqs
        
        # Update document length
        doc_length = len(tokens)
        self.lengths[doc_id] = doc_length
        self.total_tokens += doc_length
        
        # Update inverted index and document frequency
        for term, freq in term_freqs.items():
            self.term_index[term].append((doc_id, freq))
            self.df[term] += 1
            self.vocabulary.add(term)
        
        self.doc_count += 1
        
    def build_from_corpus(self, corpus_file: str, progress: bool = True) -> None:
        """
        Load and index documents from JSONL corpus file.
        
        Expected format: {"id": "...", "title": "...", "text": "..."}
        
        Args:
            corpus_file: Path to JSONL file
            progress: Show progress bar
        """
        corpus_path = Path(corpus_file)
        if not corpus_path.exists():
            raise FileNotFoundError(f"Corpus file not found: {corpus_file}")
        
        # Count lines for progress bar
        with open(corpus_file, 'r', encoding='utf-8') as f:
            total_docs = sum(1 for _ in f)
        
        # Process documents
        with open(corpus_file, 'r', encoding='utf-8') as f:
            lines = tqdm(f, total=total_docs, desc="Processing corpus") if progress else f
            
            for line in lines:
                if not line.strip():
                    continue
                    
                doc = json.loads(line)
                doc_id = doc.get('id')
                title = doc.get('title', '')
                text = doc.get('text', '')
                
                if not doc_id or not text:
                    continue
                
                self.add_document(doc_id, title, text)
        
        # Finalize statistics
        self._finalize_stats()
        
    def _finalize_stats(self) -> None:
        """Calculate final index statistics."""
        if self.doc_count > 0:
            self.avg_length = self.total_tokens / self.doc_count
        else:
            self.avg_length = 0.0
        
        # Sort postings lists by document ID for efficiency
        for term in self.term_index:
            self.term_index[term].sort(key=lambda x: x[0])
    
    def get_postings(self, term: str) -> List[Tuple[str, int]]:
        """
        Retrieve posting list for a term.
        
        Args:
            term: Query term
            
        Returns:
            List of (doc_id, term_frequency) tuples
        """
        return self.term_index.get(term, [])
    
    def get_document_metadata(self, doc_id: str) -> Dict[str, Any]:
        """
        Retrieve document metadata.
        
        Args:
            doc_id: Document identifier
            
        Returns:
            Metadata dictionary
        """
        return self.metadata.get(doc_id, {})
    
    def get_document_length(self, doc_id: str) -> int:
        """
        Get document length in tokens.
        
        Args:
            doc_id: Document identifier
            
        Returns:
            Token count
        """
        return self.lengths.get(doc_id, 0)
    
    def get_document_freq(self, term: str) -> int:
        """
        Get document frequency for a term.
        
        Args:
            term: Term to look up
            
        Returns:
            Number of documents containing term
        """
        return self.df.get(term, 0)
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get comprehensive index statistics.
        
        Returns:
            Statistics dictionary
        """
        return {
            'document_count': self.doc_count,
            'unique_terms': len(self.vocabulary),
            'total_tokens': self.total_tokens,
            'average_doc_length': round(self.avg_length, 2),
            'vocabulary_size': len(self.vocabulary),
        }
    
    def save_index(self, output_dir: str) -> None:
        """
        Persist index to disk.
        
        Saves multiple files:
        - term_index.pkl: Inverted index
        - doc_vectors.pkl: Document term vectors
        - metadata.json: Document metadata
        - statistics.json: Collection statistics
        
        Args:
            output_dir: Directory for index files
        """
        dir_path = Path(output_dir)
        dir_path.mkdir(parents=True, exist_ok=True)
        
        # Save inverted index (pickle for efficiency)
        with open(dir_path / 'term_index.pkl', 'wb') as f:
            pickle.dump(dict(self.term_index), f, protocol=pickle.HIGHEST_PROTOCOL)
        
        # Save document vectors
        with open(dir_path / 'doc_vectors.pkl', 'wb') as f:
            pickle.dump(self.doc_vectors, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        # Save metadata as JSON
        with open(dir_path / 'metadata.json', 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)
        
        # Save document lengths
        with open(dir_path / 'doc_lengths.json', 'w', encoding='utf-8') as f:
            json.dump(self.lengths, f, indent=2)
        
        # Save document frequencies
        with open(dir_path / 'doc_frequencies.json', 'w', encoding='utf-8') as f:
            json.dump(dict(self.df), f, ensure_ascii=False, indent=2)
        
        # Save statistics
        stats = self.get_statistics()
        with open(dir_path / 'statistics.json', 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2)
        
        print(f"✓ Index saved to {output_dir}")
        print(f"  Documents: {stats['document_count']}")
        print(f"  Vocabulary: {stats['unique_terms']}")
        
    def load_index(self, input_dir: str) -> None:
        """
        Load index from disk.
        
        Args:
            input_dir: Directory containing index files
        """
        dir_path = Path(input_dir)
        if not dir_path.exists():
            raise FileNotFoundError(f"Index directory not found: {input_dir}")
        
        # Load inverted index
        with open(dir_path / 'term_index.pkl', 'rb') as f:
            loaded = pickle.load(f)
            self.term_index = defaultdict(list, loaded)
        
        # Load document vectors
        with open(dir_path / 'doc_vectors.pkl', 'rb') as f:
            self.doc_vectors = pickle.load(f)
        
        # Load metadata
        with open(dir_path / 'metadata.json', 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)
        
        # Load document lengths
        with open(dir_path / 'doc_lengths.json', 'r', encoding='utf-8') as f:
            self.lengths = json.load(f)
        
        # Load document frequencies
        with open(dir_path / 'doc_frequencies.json', 'r', encoding='utf-8') as f:
            loaded_df = json.load(f)
            self.df = Counter(loaded_df)
        
        # Load statistics
        with open(dir_path / 'statistics.json', 'r', encoding='utf-8') as f:
            stats = json.load(f)
            self.doc_count = stats['document_count']
            self.total_tokens = stats['total_tokens']
            self.avg_length = stats['average_doc_length']
            self.vocabulary = set(self.term_index.keys())
        
        print(f"✓ Index loaded from {input_dir}")
        print(f"  Documents: {self.doc_count}")
        print(f"  Vocabulary: {len(self.vocabulary)}")


# Testing and demonstration
if __name__ == "__main__":
    # Create index
    index = CorpusIndex()
    
    print("Building index from ai_papers.jsonl...")
    index.build_from_corpus("ai_papers.jsonl")
    
    # Display statistics
    print("\nIndex Statistics:")
    stats = index.get_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Test term lookup
    print("\nTesting term lookup for 'learning':")
    postings = index.get_postings('learning')
    print(f"  Found in {len(postings)} documents")
    for doc_id, freq in postings[:3]:
        doc = index.get_document_metadata(doc_id)
        print(f"    {doc_id} ({doc.get('title', 'N/A')}): {freq} occurrences")
    
    # Save index
    print("\nSaving index...")
    index.save_index("retrieval_index")
    
    # Test reload
    print("\nTesting index reload...")
    new_index = CorpusIndex()
    new_index.load_index("retrieval_index")
    print("Reload successful!")
