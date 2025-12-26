"""
TF-IDF retrieval implementation.

Classical vector space model using term frequency-inverse document frequency
for document ranking.
"""

import math
from typing import List, Dict, Tuple
from collections import defaultdict

from text_analyzer import analyze_text


class TFIDFRetriever:
    """
    TF-IDF (Term Frequency-Inverse Document Frequency) retrieval model.
    
    Implements the classical vector space model with cosine similarity
    for document ranking.
    """
    
    def __init__(self, index):
        """
        Initialize retriever with index.
        
        Args:
            index: CorpusIndex instance
        """
        self.index = index
        
        # Pre-compute IDF values for efficiency
        self.idf_cache: Dict[str, float] = {}
        self._compute_idf_cache()
        
        # Pre-compute document norms for cosine similarity
        self.doc_norms: Dict[str, float] = {}
        self._compute_document_norms()
    
    def _compute_idf_cache(self) -> None:
        """Pre-compute IDF values for all terms in vocabulary."""
        N = self.index.doc_count
        
        for term in self.index.vocabulary:
            df = self.index.get_document_freq(term)
            # IDF formula: log(N / df)
            # Add smoothing to avoid division by zero
            self.idf_cache[term] = math.log((N + 1) / (df + 1)) + 1.0
    
    def _compute_document_norms(self) -> None:
        """Pre-compute document vector norms for cosine normalization."""
        for doc_id, term_freqs in self.index.doc_vectors.items():
            norm = 0.0
            for term, tf in term_freqs.items():
                idf = self.idf_cache.get(term, 0.0)
                tfidf = tf * idf
                norm += tfidf ** 2
            
            self.doc_norms[doc_id] = math.sqrt(norm) if norm > 0 else 1.0
    
    def _compute_tf(self, term_freq: int, doc_length: int) -> float:
        """
        Compute normalized term frequency.
        
        Args:
            term_freq: Raw term frequency in document
            doc_length: Total tokens in document
            
        Returns:
            Normalized TF value
        """
        if doc_length == 0:
            return 0.0
        
        # Normalized term frequency
        return term_freq / doc_length
    
    def _compute_tfidf(self, term: str, doc_id: str) -> float:
        """
        Compute TF-IDF weight for term in document.
        
        Args:
            term: Query term
            doc_id: Document identifier
            
        Returns:
            TF-IDF weight
        """
        doc_vector = self.index.doc_vectors.get(doc_id, {})
        term_freq = doc_vector.get(term, 0)
        
        if term_freq == 0:
            return 0.0
        
        doc_length = self.index.get_document_length(doc_id)
        tf = self._compute_tf(term_freq, doc_length)
        idf = self.idf_cache.get(term, 0.0)
        
        return tf * idf
    
    def _score_document(self, query_terms: List[str], doc_id: str) -> float:
        """
        Calculate cosine similarity between query and document.
        
        Args:
            query_terms: Processed query terms
            doc_id: Document to score
            
        Returns:
            Cosine similarity score
        """
        # Compute query vector with TF-IDF
        query_vector = {}
        query_term_counts = defaultdict(int)
        
        for term in query_terms:
            query_term_counts[term] += 1
        
        query_norm = 0.0
        for term, count in query_term_counts.items():
            idf = self.idf_cache.get(term, 0.0)
            tfidf = count * idf
            query_vector[term] = tfidf
            query_norm += tfidf ** 2
        
        query_norm = math.sqrt(query_norm) if query_norm > 0 else 1.0
        
        # Compute dot product between query and document
        score = 0.0
        for term, query_weight in query_vector.items():
            doc_weight = self._compute_tfidf(term, doc_id)
            score += query_weight * doc_weight
        
        # Normalize by document and query norms (cosine similarity)
        doc_norm = self.doc_norms.get(doc_id, 1.0)
        
        if doc_norm > 0 and query_norm > 0:
            score = score / (doc_norm * query_norm)
        
        return score
    
    def retrieve(self, query: str, k: int = 10) -> List[Tuple[str, float]]:
        """
        Retrieve top-k documents for query using TF-IDF.
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of (doc_id, score) tuples sorted by relevance
        """
        # Analyze query
        query_terms = analyze_text(query, remove_stops=True)
        
        if not query_terms:
            return []
        
        # Get candidate documents (documents containing at least one query term)
        candidate_docs = set()
        for term in query_terms:
            postings = self.index.get_postings(term)
            for doc_id, _ in postings:
                candidate_docs.add(doc_id)
        
        # Score all candidate documents
        scored_docs = []
        for doc_id in candidate_docs:
            score = self._score_document(query_terms, doc_id)
            if score > 0:
                scored_docs.append((doc_id, score))
        
        # Sort by score descending
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        return scored_docs[:k]
    
    def get_results_with_metadata(self, query: str, k: int = 10) -> List[Dict]:
        """
        Retrieve documents with full metadata.
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of result dictionaries with metadata and scores
        """
        results = self.retrieve(query, k)
        
        output = []
        for rank, (doc_id, score) in enumerate(results, 1):
            metadata = self.index.get_document_metadata(doc_id)
            output.append({
                'rank': rank,
                'doc_id': doc_id,
                'score': round(score, 4),
                'title': metadata.get('title', ''),
                'content_preview': metadata.get('content', '')[:200] + '...'
            })
        
        return output


# Testing and demonstration
if __name__ == "__main__":
    from corpus_processor import CorpusIndex
    
    # Load index
    print("Loading index...")
    index = CorpusIndex()
    index.load_index("retrieval_index")
    
    # Create retriever
    retriever = TFIDFRetriever(index)
    
    # Test queries
    test_queries = [
        "deep learning neural networks",
        "transformer attention mechanism",
        "reinforcement learning",
        "شبکه های عصبی کانولوشنال"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        print("-" * 60)
        
        results = retriever.get_results_with_metadata(query, k=5)
        
        for result in results:
            print(f"{result['rank']}. [{result['score']:.4f}] {result['title']}")
            print(f"   {result['content_preview']}")
