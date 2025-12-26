"""
BM25+ retrieval implementation.

Enhanced BM25 algorithm with improved term saturation and
document length normalization for better ranking performance.
"""

import math
from typing import List, Dict, Tuple
from collections import defaultdict

from text_analyzer import analyze_text


class BM25PlusRetriever:
    """
    BM25+ retrieval model.
    
    Improved version of BM25 with:
    - Better handling of term frequency saturation
    - Enhanced document length normalization
    - Lower bound on term contribution (delta parameter)
    """
    
    def __init__(self, index, k1: float = 1.2, b: float = 0.75, delta: float = 0.5):
        """
        Initialize BM25+ retriever.
        
        Args:
            index: CorpusIndex instance
            k1: Term frequency saturation parameter (default: 1.2)
            b: Length normalization parameter (default: 0.75)
            delta: Lower bound for term contribution (default: 0.5)
        """
        self.index = index
        self.k1 = k1
        self.b = b
        self.delta = delta
        
        # Pre-compute IDF values
        self.idf_scores: Dict[str, float] = {}
        self._precompute_idf()
    
    def _precompute_idf(self) -> None:
        """Pre-calculate IDF scores for all terms."""
        N = self.index.doc_count
        
        for term in self.index.vocabulary:
            df = self.index.get_document_freq(term)
            
            # BM25 IDF formula
            # idf = log((N - df + 0.5) / (df + 0.5))
            numerator = N - df + 0.5
            denominator = df + 0.5
            
            # Ensure positive IDF
            if numerator > 0 and denominator > 0:
                idf = math.log(numerator / denominator)
            else:
                idf = 0.0
            
            self.idf_scores[term] = idf
    
    def _compute_term_score(self, term: str, doc_id: str) -> float:
        """
        Calculate BM25+ score for a single term in a document.
        
        Args:
            term: Query term
            doc_id: Document identifier
            
        Returns:
            BM25+ score contribution
        """
        # Get term frequency in document
        doc_vector = self.index.doc_vectors.get(doc_id, {})
        tf = doc_vector.get(term, 0)
        
        if tf == 0:
            return 0.0
        
        # Get document length and average length
        doc_len = self.index.get_document_length(doc_id)
        avg_len = self.index.avg_length
        
        # Get IDF
        idf = self.idf_scores.get(term, 0.0)
        
        # BM25+ formula
        # score = IDF × (tf × (k1 + 1) × (1 + delta)) / (tf + k1 × (1 - b + b × doc_len / avg_len))
        
        numerator = tf * (self.k1 + 1) * (1 + self.delta)
        
        if avg_len > 0:
            length_norm = 1 - self.b + self.b * (doc_len / avg_len)
        else:
            length_norm = 1.0
        
        denominator = tf + self.k1 * length_norm
        
        if denominator > 0:
            score = idf * (numerator / denominator)
        else:
            score = 0.0
        
        return score
    
    def _rank_document(self, query_terms: List[str], doc_id: str) -> float:
        """
        Compute total BM25+ score for document given query.
        
        Args:
            query_terms: List of query terms
            doc_id: Document to score
            
        Returns:
            Aggregate BM25+ score
        """
        total_score = 0.0
        
        # Sum scores for each query term
        for term in query_terms:
            term_score = self._compute_term_score(term, doc_id)
            total_score += term_score
        
        return total_score
    
    def retrieve(self, query: str, k: int = 10) -> List[Tuple[str, float]]:
        """
        Retrieve top-k documents using BM25+.
        
        Args:
            query: Search query string
            k: Number of results to return
            
        Returns:
            List of (doc_id, score) tuples sorted by relevance
        """
        # Process query
        query_terms = analyze_text(query, remove_stops=True)
        
        if not query_terms:
            return []
        
        # Identify candidate documents
        candidates = set()
        for term in query_terms:
            postings = self.index.get_postings(term)
            for doc_id, _ in postings:
                candidates.add(doc_id)
        
        # Score candidates
        rankings = []
        for doc_id in candidates:
            score = self._rank_document(query_terms, doc_id)
            if score > 0:
                rankings.append((doc_id, score))
        
        # Sort by score (descending)
        rankings.sort(key=lambda x: x[1], reverse=True)
        
        return rankings[:k]
    
    def retrieve_with_details(self, query: str, k: int = 10) -> List[Dict]:
        """
        Retrieve documents with complete metadata.
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of dictionaries with doc metadata and scores
        """
        results = self.retrieve(query, k)
        
        detailed_results = []
        for position, (doc_id, score) in enumerate(results, 1):
            meta = self.index.get_document_metadata(doc_id)
            
            detailed_results.append({
                'position': position,
                'document_id': doc_id,
                'relevance_score': round(score, 4),
                'title': meta.get('title', 'Untitled'),
                'snippet': meta.get('content', '')[:250] + '...',
                'doc_length': self.index.get_document_length(doc_id)
            })
        
        return detailed_results
    
    def explain_score(self, query: str, doc_id: str) -> Dict:
        """
        Explain BM25+ scoring for a document.
        
        Args:
            query: Search query
            doc_id: Document to explain
            
        Returns:
            Dictionary with scoring breakdown
        """
        query_terms = analyze_text(query, remove_stops=True)
        
        explanation = {
            'document_id': doc_id,
            'query_terms': query_terms,
            'total_score': 0.0,
            'term_scores': {}
        }
        
        for term in query_terms:
            score = self._compute_term_score(term, doc_id)
            explanation['term_scores'][term] = {
                'score': round(score, 4),
                'idf': round(self.idf_scores.get(term, 0.0), 4),
                'tf': self.index.doc_vectors.get(doc_id, {}).get(term, 0)
            }
            explanation['total_score'] += score
        
        explanation['total_score'] = round(explanation['total_score'], 4)
        
        return explanation


# Testing and demonstration
if __name__ == "__main__":
    from corpus_processor import CorpusIndex
    
    # Load index
    print("Loading corpus index...")
    corpus_idx = CorpusIndex()
    corpus_idx.load_index("retrieval_index")
    
    # Initialize BM25+ retriever
    bm25 = BM25PlusRetriever(corpus_idx, k1=1.2, b=0.75, delta=0.5)
    
    # Test searches
    queries = [
        "neural network optimization",
        "transformer language models",
        "بهینه سازی شبکه عصبی",
    ]
    
    for query_text in queries:
        print(f"\nQuery: '{query_text}'")
        print("=" * 70)
        
        results = bm25.retrieve_with_details(query_text, k=5)
        
        for res in results:
            print(f"\n{res['position']}. Score: {res['relevance_score']}")
            print(f"   {res['title']}")
            print(f"   {res['snippet']}")
        
        # Show explanation for top result
        if results:
            top_doc = results[0]['document_id']
            print(f"\n--- Score Explanation for Top Result ---")
            explanation = bm25.explain_score(query_text, top_doc)
            print(f"Total Score: {explanation['total_score']}")
            for term, details in explanation['term_scores'].items():
                print(f"  {term}: {details['score']} (IDF: {details['idf']}, TF: {details['tf']})")
