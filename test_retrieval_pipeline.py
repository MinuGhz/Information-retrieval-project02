"""
Tests for end-to-end retrieval pipeline.
"""

import pytest
import tempfile
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from retrieval_engine import SearchEngine


@pytest.fixture
def temp_corpus():
    """Create temporary corpus file."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False, encoding='utf-8') as f:
        corpus_path = f.name
        
        documents = [
            {
                "id": "AI1",
                "title": "Introduction to Neural Networks",
                "text": "Neural networks are computational models inspired by biological neurons. They consist of interconnected layers that process information through weighted connections."
            },
            {
                "id": "AI2", 
                "title": "Deep Learning Fundamentals",
                "text": "Deep learning uses multi-layer neural networks to learn hierarchical representations. Backpropagation enables training through gradient descent optimization."
            },
            {
                "id": "AI3",
                "title": "Convolutional Neural Networks",
                "text": "CNNs use convolution operations to process grid-like data such as images. Pooling layers reduce spatial dimensions while preserving important features."
            },
            {
                "id": "AI4",
                "title": "Transformer Architecture",
                "text": "Transformers use self-attention mechanisms to process sequences in parallel. Multi-head attention allows capturing different types of relationships."
            },
            {
                "id": "AI5",
                "title": "Reinforcement Learning",
                "text": "Reinforcement learning agents learn optimal policies through trial and error interaction with environments. Q-learning and policy gradients are common approaches."
            }
        ]
        
        for doc in documents:
            f.write(json.dumps(doc, ensure_ascii=False) + '\n')
    
    yield corpus_path
    
    # Cleanup
    Path(corpus_path).unlink()


def test_engine_initialization():
    """Test search engine initialization."""
    engine = SearchEngine()
    
    assert engine.index is None
    assert not engine.index_loaded


def test_build_index(temp_corpus):
    """Test building index from corpus."""
    with tempfile.TemporaryDirectory() as tmpdir:
        engine = SearchEngine()
        engine.build_index(temp_corpus, tmpdir)
        
        assert engine.index_loaded
        assert engine.index is not None
        assert engine.index.doc_count == 5


def test_load_index(temp_corpus):
    """Test loading pre-built index."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # First build an index
        engine1 = SearchEngine()
        engine1.build_index(temp_corpus, tmpdir)
        
        # Then load it in new engine
        engine2 = SearchEngine()
        engine2.load_index(tmpdir)
        
        assert engine2.index_loaded
        assert engine2.index.doc_count == 5


def test_tfidf_search(temp_corpus):
    """Test TF-IDF search."""
    with tempfile.TemporaryDirectory() as tmpdir:
        engine = SearchEngine()
        engine.build_index(temp_corpus, tmpdir)
        
        results = engine.search("neural networks", algorithm="tfidf", topk=3)
        
        assert len(results) > 0
        assert len(results) <= 3
        
        # Check result structure
        assert 'rank' in results[0] or 'position' in results[0]
        assert 'score' in results[0] or 'relevance_score' in results[0]


def test_bm25plus_search(temp_corpus):
    """Test BM25+ search."""
    with tempfile.TemporaryDirectory() as tmpdir:
        engine = SearchEngine()
        engine.build_index(temp_corpus, tmpdir)
        
        results = engine.search("deep learning networks", algorithm="bm25plus", topk=3)
        
        assert len(results) > 0
        assert len(results) <= 3


def test_algorithm_comparison(temp_corpus):
    """Test comparing results across algorithms."""
    with tempfile.TemporaryDirectory() as tmpdir:
        engine = SearchEngine()
        engine.build_index(temp_corpus, tmpdir)
        
        comparison = engine.compare_algorithms("neural networks", topk=3)
        
        # Should have at least tfidf and bm25plus
        assert 'tfidf' in comparison
        assert 'bm25plus' in comparison
        
        # Each should have results
        assert len(comparison['tfidf']) > 0
        assert len(comparison['bm25plus']) > 0


def test_get_statistics(temp_corpus):
    """Test retrieving index statistics."""
    with tempfile.TemporaryDirectory() as tmpdir:
        engine = SearchEngine()
        engine.build_index(temp_corpus, tmpdir)
        
        stats = engine.get_index_statistics()
        
        assert 'document_count' in stats
        assert stats['document_count'] == 5
        assert 'unique_terms' in stats or 'vocabulary_size' in stats


def test_search_with_different_topk(temp_corpus):
    """Test search with different topk values."""
    with tempfile.TemporaryDirectory() as tmpdir:
        engine = SearchEngine()
        engine.build_index(temp_corpus, tmpdir)
        
        results_1 = engine.search("learning", algorithm="bm25plus", topk=1)
        results_3 = engine.search("learning", algorithm="bm25plus", topk=3)
        results_10 = engine.search("learning", algorithm="bm25plus", topk=10)
        
        assert len(results_1) <= 1
        assert len(results_3) <= 3
        assert len(results_10) <= 10


def test_relevance_ranking(temp_corpus):
    """Test that results are ranked by relevance."""
    with tempfile.TemporaryDirectory() as tmpdir:
        engine = SearchEngine()
        engine.build_index(temp_corpus, tmpdir)
        
        # Query specifically about neural networks
        results = engine.search("neural networks architecture", algorithm="bm25plus", topk=5)
        
        # Extract scores
        scores = []
        for res in results:
            score = res.get('score', res.get('relevance_score', res.get('similarity', 0)))
            scores.append(score)
        
        # Verify descending order
        assert scores == sorted(scores, reverse=True)


def test_search_without_loading_index():
    """Test that search fails gracefully without loaded index."""
    engine = SearchEngine()
    
    with pytest.raises(ValueError):
        engine.search("test query")


def test_multilingual_search(temp_corpus):
    """Test search works with different languages."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Add Persian document to corpus
        with open(temp_corpus, 'a', encoding='utf-8') as f:
            persian_doc = {
                "id": "AI6",
                "title": "یادگیری ماشین",
                "text": "یادگیری ماشین شاخه ای از هوش مصنوعی است که به سیستم ها اجازه می دهد از داده ها یاد بگیرند."
            }
            f.write(json.dumps(persian_doc, ensure_ascii=False) + '\n')
        
        engine = SearchEngine()
        engine.build_index(temp_corpus, tmpdir)
        
        # English query
        results_en = engine.search("machine learning", algorithm="bm25plus", topk=3)
        assert len(results_en) > 0
        
        # Persian query
        results_fa = engine.search("یادگیری ماشین", algorithm="bm25plus", topk=3)
        assert len(results_fa) > 0


if __name__ == "__main__":
    pytest.main([__file__, '-v'])
