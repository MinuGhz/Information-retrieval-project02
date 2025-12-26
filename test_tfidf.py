"""
Tests for TF-IDF retrieval algorithm.
"""

import pytest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from corpus_processor import CorpusIndex
from tfidf_retriever import TFIDFRetriever


@pytest.fixture
def sample_index():
    """Create a sample index for testing."""
    index = CorpusIndex()
    
    # Add test documents
    index.add_document(
        "P1", 
        "Deep Learning Basics",
        "Deep learning uses neural networks with multiple layers to learn hierarchical representations from data."
    )
    index.add_document(
        "P2",
        "Convolutional Networks",
        "Convolutional neural networks excel at image recognition using convolution operations."
    )
    index.add_document(
        "P3",
        "Recurrent Networks",
        "Recurrent neural networks process sequential data using hidden states and memory."
    )
    index.add_document(
        "P4",
        "Transformer Models",
        "Transformer models use attention mechanisms for parallel processing of sequences."
    )
    
    index._finalize_stats()
    return index


def test_tfidf_initialization(sample_index):
    """Test TF-IDF retriever initialization."""
    retriever = TFIDFRetriever(sample_index)
    
    assert retriever.index == sample_index
    assert len(retriever.idf_cache) > 0
    assert len(retriever.doc_norms) == sample_index.doc_count


def test_idf_calculation(sample_index):
    """Test IDF values are computed correctly."""
    retriever = TFIDFRetriever(sample_index)
    
    # Terms appearing in all docs should have lower IDF
    # Terms appearing in few docs should have higher IDF
    
    # Check that IDF cache is populated
    assert len(retriever.idf_cache) > 0
    
    # All IDF values should be positive
    for term, idf in retriever.idf_cache.items():
        assert idf >= 0


def test_basic_retrieval(sample_index):
    """Test basic retrieval functionality."""
    retriever = TFIDFRetriever(sample_index)
    
    query = "neural networks"
    results = retriever.retrieve(query, k=5)
    
    # Should return results
    assert len(results) > 0
    
    # Results should be tuples of (doc_id, score)
    assert isinstance(results[0], tuple)
    assert len(results[0]) == 2
    
    # Scores should be descending
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)


def test_query_with_no_matches(sample_index):
    """Test query with no matching documents."""
    retriever = TFIDFRetriever(sample_index)
    
    query = "quantum computing blockchain"
    results = retriever.retrieve(query, k=5)
    
    # May return empty or low-scoring results
    # Empty is acceptable
    assert isinstance(results, list)


def test_topk_parameter(sample_index):
    """Test that topk parameter limits results."""
    retriever = TFIDFRetriever(sample_index)
    
    query = "neural"
    
    results_3 = retriever.retrieve(query, k=3)
    results_2 = retriever.retrieve(query, k=2)
    
    assert len(results_3) <= 3
    assert len(results_2) <= 2


def test_results_with_metadata(sample_index):
    """Test retrieval with metadata included."""
    retriever = TFIDFRetriever(sample_index)
    
    query = "deep learning"
    results = retriever.get_results_with_metadata(query, k=3)
    
    assert len(results) > 0
    
    # Check result structure
    first_result = results[0]
    assert 'rank' in first_result
    assert 'doc_id' in first_result
    assert 'score' in first_result
    assert 'title' in first_result
    assert 'content_preview' in first_result


def test_score_normalization(sample_index):
    """Test that scores are properly normalized."""
    retriever = TFIDFRetriever(sample_index)
    
    query = "networks data"
    results = retriever.retrieve(query, k=10)
    
    # Scores should be between 0 and 1 for cosine similarity
    for doc_id, score in results:
        assert 0 <= score <= 1.0


def test_empty_query(sample_index):
    """Test handling of empty query."""
    retriever = TFIDFRetriever(sample_index)
    
    results = retriever.retrieve("", k=5)
    
    # Should handle gracefully
    assert isinstance(results, list)


def test_persian_query(sample_index):
    """Test retrieval with Persian query."""
    # Add Persian document
    sample_index.add_document(
        "P5",
        "شبکه های عصبی",
        "شبکه های عصبی عمیق برای یادگیری نمایش های سلسله مراتبی استفاده می شوند."
    )
    sample_index._finalize_stats()
    
    retriever = TFIDFRetriever(sample_index)
    
    query = "شبکه های عصبی"
    results = retriever.retrieve(query, k=5)
    
    # Should return results
    assert len(results) > 0


if __name__ == "__main__":
    pytest.main([__file__, '-v'])
