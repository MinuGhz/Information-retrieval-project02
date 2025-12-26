"""
Unified search engine orchestration.

Provides a high-level interface for document retrieval
across multiple algorithms (TF-IDF, BM25+, Neural).
"""

from typing import List, Dict, Optional
from pathlib import Path

from corpus_processor import CorpusIndex
from tfidf_retriever import TFIDFRetriever
from bm25plus_retriever import BM25PlusRetriever

# Neural retrieval is optional - gracefully handle import failure
NEURAL_AVAILABLE = False
try:
    from neural_retriever import NeuralRetriever
    NEURAL_AVAILABLE = True
except Exception:
    pass  # Neural retrieval will not be available


class SearchEngine:
    """
    Unified retrieval interface supporting multiple algorithms.
    
    Supports:
    - TF-IDF (classical vector space model)
    - BM25+ (improved probabilistic ranking)
    - Neural (transformer-based semantic search)
    """
    
    def __init__(self):
        """Initialize search engine."""
        self.index: Optional[CorpusIndex] = None
        self.tfidf: Optional[TFIDFRetriever] = None
        self.bm25plus: Optional[BM25PlusRetriever] = None
        self.neural: Optional[NeuralRetriever] = None
        
        self.index_loaded = False
    
    def build_index(self, corpus_file: str, output_dir: str = "./retrieval_index") -> None:
        """
        Build index from corpus file.
        
        Args:
            corpus_file: Path to JSONL corpus
            output_dir: Where to save index
        """
        print("Building corpus index...")
        self.index = CorpusIndex()
        self.index.build_from_corpus(corpus_file, progress=True)
        
        print("\nSaving index...")
        self.index.save_index(output_dir)
        
        print("\nInitializing retrievers...")
        self._initialize_retrievers()
        
        self.index_loaded = True
        print("\n✓ Index built successfully")
    
    def load_index(self, index_dir: str = "./retrieval_index") -> None:
        """
        Load pre-built index from disk.
        
        Args:
            index_dir: Directory containing index files
        """
        print("Loading index...")
        self.index = CorpusIndex()
        self.index.load_index(index_dir)
        
        self._initialize_retrievers()
        
        # Try to load neural embeddings if available
        if NEURAL_AVAILABLE and self.neural:
            embeddings_path = Path(index_dir) / 'doc_embeddings.pkl'
            if embeddings_path.exists():
                print("Loading neural embeddings...")
                self.neural.load_embeddings(index_dir)
        
        self.index_loaded = True
        print("✓ Index loaded")
    
    def _initialize_retrievers(self) -> None:
        """Initialize all retrieval algorithms."""
        if not self.index:
            raise ValueError("Index must be loaded first")
        
        print("Initializing TF-IDF retriever...")
        self.tfidf = TFIDFRetriever(self.index)
        
        print("Initializing BM25+ retriever...")
        self.bm25plus = BM25PlusRetriever(self.index, k1=1.2, b=0.75, delta=0.5)
        
        if NEURAL_AVAILABLE:
            print("Initializing Neural retriever...")
            self.neural = NeuralRetriever(self.index)
        else:
            print("Neural retrieval not available (sentence-transformers not installed)")
            self.neural = None
    
    def search(self, query: str, algorithm: str = "bm25plus", topk: int = 10) -> List[Dict]:
        """
        Execute search with specified algorithm.
        
        Args:
            query: Search query
            algorithm: 'tfidf', 'bm25plus', or 'neural'
            topk: Number of results to return
            
        Returns:
            List of result dictionaries with metadata
        """
        if not self.index_loaded:
            raise ValueError("Index not loaded. Call load_index() or build_index() first")
        
        if algorithm == "tfidf":
            if not self.tfidf:
                raise ValueError("TF-IDF retriever not initialized")
            return self.tfidf.get_results_with_metadata(query, topk)
        
        elif algorithm == "bm25plus":
            if not self.bm25plus:
                raise ValueError("BM25+ retriever not initialized")
            return self.bm25plus.retrieve_with_details(query, topk)
        
        elif algorithm == "neural":
            if not self.neural:
                raise ValueError(
                    "Neural retrieval not available. "
                    "Install sentence-transformers: pip install sentence-transformers"
                )
            return self.neural.retrieve_with_metadata(query, topk)
        
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}. Use 'tfidf', 'bm25plus', or 'neural'")
    
    def compare_algorithms(self, query: str, topk: int = 5) -> Dict[str, List[Dict]]:
        """
        Compare results across all available algorithms.
        
        Args:
            query: Search query
            topk: Number of results per algorithm
            
        Returns:
            Dictionary mapping algorithm names to results
        """
        comparison = {}
        
        if self.tfidf:
            comparison['tfidf'] = self.search(query, 'tfidf', topk)
        
        if self.bm25plus:
            comparison['bm25plus'] = self.search(query, 'bm25plus', topk)
        
        if self.neural:
            try:
                comparison['neural'] = self.search(query, 'neural', topk)
            except Exception as e:
                print(f"Neural search failed: {e}")
        
        return comparison
    
    def get_index_statistics(self) -> Dict:
        """
        Get index statistics.
        
        Returns:
            Statistics dictionary
        """
        if not self.index:
            return {}
        
        return self.index.get_statistics()


# Testing and demonstration
if __name__ == "__main__":
    # Create search engine
    engine = SearchEngine()
    
    # Option 1: Build new index
    # engine.build_index("ai_papers.jsonl", "./retrieval_index")
    
    # Option 2: Load existing index
    engine.load_index("./retrieval_index")
    
    # Show statistics
    print("\nIndex Statistics:")
    stats = engine.get_index_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Test queries
    test_query = "deep learning neural networks"
    
    print(f"\n{'='*70}")
    print(f"Query: '{test_query}'")
    print(f"{'='*70}")
    
    # TF-IDF results
    print("\n--- TF-IDF Results ---")
    tfidf_results = engine.search(test_query, algorithm='tfidf', topk=5)
    for res in tfidf_results:
        print(f"{res.get('rank', res.get('position', '?'))}. [{res.get('score', res.get('relevance_score', 0)):.4f}] {res.get('title', '')}")
    
    # BM25+ results
    print("\n--- BM25+ Results ---")
    bm25_results = engine.search(test_query, algorithm='bm25plus', topk=5)
    for res in bm25_results:
        print(f"{res.get('rank', res.get('position', '?'))}. [{res.get('score', res.get('relevance_score', 0)):.4f}] {res.get('title', '')}")
    
    # Compare all algorithms
    print("\n--- Algorithm Comparison ---")
    comparison = engine.compare_algorithms(test_query, topk=3)
    for algo, results in comparison.items():
        print(f"\n{algo.upper()}:")
        for res in results:
            title = res.get('title', '')
            score = res.get('score', res.get('relevance_score', res.get('similarity', 0)))
            print(f"  - {title}: {score:.4f}")
