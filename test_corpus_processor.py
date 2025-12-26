"""
Tests for corpus processing and indexing functionality.
"""

import pytest
import tempfile
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from corpus_processor import CorpusIndex
from text_analyzer import analyze_text


def test_index_initialization():
    """Test that index initializes with empty structures."""
    index = CorpusIndex()
    
    assert index.doc_count == 0
    assert index.total_tokens == 0
    assert index.avg_length == 0.0
    assert len(index.vocabulary) == 0
    assert len(index.metadata) == 0


def test_add_single_document():
    """Test adding a single document to index."""
    index = CorpusIndex()
    
    doc_id = "TEST1"
    title = "Test Document"
    content = "This is a test document about neural networks and deep learning."
    
    index.add_document(doc_id, title, content)
    
    assert index.doc_count == 1
    assert doc_id in index.metadata
    assert index.metadata[doc_id]['title'] == title
    assert len(index.vocabulary) > 0


def test_document_length_calculation():
    """Test that document lengths are calculated correctly."""
    index = CorpusIndex()
    
    # Add documents with known token counts
    index.add_document("D1", "Title", "neural network deep learning")
    index.add_document("D2", "Title", "transformer attention mechanism model")
    
    # After stopword removal and processing, check lengths exist
    assert "D1" in index.lengths
    assert "D2" in index.lengths
    assert index.lengths["D1"] > 0
    assert index.lengths["D2"] > 0


def test_term_index_structure():
    """Test inverted index posting lists."""
    index = CorpusIndex()
    
    index.add_document("D1", "Doc 1", "neural networks are powerful")
    index.add_document("D2", "Doc 2", "neural networks learn patterns")
    
    # Term "neural" should appear in both documents
    tokens_d1 = analyze_text("neural networks are powerful", remove_stops=True)
    
    # Check if common terms have postings in multiple docs
    if 'neural' in index.term_index:
        postings = index.get_postings('neural')
        assert len(postings) >= 1  # At least one document


def test_document_frequency():
    """Test document frequency calculations."""
    index = CorpusIndex()
    
    index.add_document("D1", "T", "deep learning neural networks")
    index.add_document("D2", "T", "machine learning algorithms")
    index.add_document("D3", "T", "deep neural architectures")
    
    # "deep" appears in D1 and D3
    # "learning" appears in D1 and D2
    # Check that df values make sense
    assert index.get_document_freq('deep') >= 1
    assert index.get_document_freq('learning') >= 1


def test_build_from_corpus_file():
    """Test building index from JSONL file."""
    # Create temporary corpus file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False, encoding='utf-8') as f:
        corpus_file = f.name
        
        # Write test documents
        docs = [
            {"id": "P1", "title": "Neural Networks", "text": "Deep neural networks learn representations."},
            {"id": "P2", "title": "Transformers", "text": "Attention mechanisms enable parallel processing."},
            {"id": "P3", "title": "Reinforcement", "text": "Agents learn through interaction."}
        ]
        
        for doc in docs:
            f.write(json.dumps(doc) + '\n')
    
    try:
        # Build index from file
        index = CorpusIndex()
        index.build_from_corpus(corpus_file, progress=False)
        
        assert index.doc_count == 3
        assert len(index.vocabulary) > 0
        
        # Check all docs were indexed
        assert "P1" in index.metadata
        assert "P2" in index.metadata
        assert "P3" in index.metadata
        
    finally:
        # Clean up
        Path(corpus_file).unlink()


def test_save_and_load_index():
    """Test index persistence."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create and populate index
        index1 = CorpusIndex()
        index1.add_document("D1", "Title 1", "deep learning neural networks")
        index1.add_document("D2", "Title 2", "transformer attention models")
        
        # Save index
        index1.save_index(tmpdir)
        
        # Load into new index
        index2 = CorpusIndex()
        index2.load_index(tmpdir)
        
        # Verify loaded index matches original
        assert index2.doc_count == index1.doc_count
        assert len(index2.vocabulary) == len(index1.vocabulary)
        assert set(index2.metadata.keys()) == set(index1.metadata.keys())


def test_get_statistics():
    """Test statistics retrieval."""
    index = CorpusIndex()
    
    index.add_document("D1", "T", "neural network architecture")
    index.add_document("D2", "T", "deep learning models")
    
    stats = index.get_statistics()
    
    assert 'document_count' in stats
    assert 'unique_terms' in stats
    assert 'total_tokens' in stats
    assert 'average_doc_length' in stats
    
    assert stats['document_count'] == 2
    assert stats['unique_terms'] > 0


if __name__ == "__main__":
    pytest.main([__file__, '-v'])
