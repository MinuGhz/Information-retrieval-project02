"""
Neural embedding-based retrieval.

Dense retrieval using transformer-based sentence embeddings
for semantic similarity search.
"""

import pickle
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


class NeuralRetriever:
    """
    Transformer-based dense retrieval using semantic embeddings.
    
    Uses sentence-transformers to encode documents and queries
    into dense vector representations, then finds similar documents
    via cosine similarity.
    """
    
    def __init__(self, index, model_name: str = 'all-MiniLM-L6-v2'):
        """
        Initialize neural retriever.
        
        Args:
            index: CorpusIndex instance
            model_name: Sentence-transformers model identifier
        """
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "sentence-transformers not installed. "
                "Install with: pip install sentence-transformers"
            )
        
        self.index = index
        self.model_name = model_name
        
        print(f"Loading transformer model: {model_name}...")
        self.encoder = SentenceTransformer(model_name)
        
        # Document embeddings cache
        self.doc_embeddings: Dict[str, np.ndarray] = {}
        self.embeddings_computed = False
    
    def _encode_documents(self, batch_size: int = 32, show_progress: bool = True) -> None:
        """
        Encode all documents in the corpus.
        
        Args:
            batch_size: Encoding batch size
            show_progress: Show progress indicator
        """
        print(f"Encoding {self.index.doc_count} documents...")
        
        # Prepare document texts
        doc_ids = []
        doc_texts = []
        
        for doc_id, metadata in self.index.metadata.items():
            doc_ids.append(doc_id)
            # Use title + content for better representations
            title = metadata.get('title', '')
            content = metadata.get('content', '')
            combined_text = f"{title}. {content}"
            doc_texts.append(combined_text)
        
        # Encode in batches
        embeddings = self.encoder.encode(
            doc_texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True
        )
        
        # Store embeddings
        for doc_id, embedding in zip(doc_ids, embeddings):
            self.doc_embeddings[doc_id] = embedding
        
        self.embeddings_computed = True
        print(f"✓ Encoded {len(self.doc_embeddings)} documents")
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        Compute cosine similarity between two vectors.
        
        Args:
            vec1: First vector
            vec2: Second vector
            
        Returns:
            Cosine similarity score
        """
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def retrieve(self, query: str, k: int = 10) -> List[Tuple[str, float]]:
        """
        Retrieve documents using semantic similarity.
        
        Args:
            query: Search query
            k: Number of results to return
            
        Returns:
            List of (doc_id, similarity_score) tuples
        """
        # Ensure documents are encoded
        if not self.embeddings_computed:
            self._encode_documents()
        
        # Encode query
        query_embedding = self.encoder.encode(
            query,
            convert_to_numpy=True
        )
        
        # Compute similarities
        similarities = []
        for doc_id, doc_embedding in self.doc_embeddings.items():
            similarity = self._cosine_similarity(query_embedding, doc_embedding)
            similarities.append((doc_id, float(similarity)))
        
        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:k]
    
    def retrieve_with_metadata(self, query: str, k: int = 10) -> List[Dict]:
        """
        Retrieve documents with full metadata.
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of result dictionaries
        """
        results = self.retrieve(query, k)
        
        output = []
        for rank, (doc_id, score) in enumerate(results, 1):
            metadata = self.index.get_document_metadata(doc_id)
            
            output.append({
                'rank': rank,
                'doc_id': doc_id,
                'similarity': round(score, 4),
                'title': metadata.get('title', ''),
                'preview': metadata.get('content', '')[:200] + '...'
            })
        
        return output
    
    def save_embeddings(self, output_dir: str) -> None:
        """
        Save computed embeddings to disk.
        
        Args:
            output_dir: Directory to save embeddings
        """
        if not self.embeddings_computed:
            raise ValueError("No embeddings to save. Run encoding first.")
        
        dir_path = Path(output_dir)
        dir_path.mkdir(parents=True, exist_ok=True)
        
        # Save embeddings
        embeddings_file = dir_path / 'doc_embeddings.pkl'
        with open(embeddings_file, 'wb') as f:
            pickle.dump(self.doc_embeddings, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        # Save metadata
        meta_file = dir_path / 'embeddings_meta.pkl'
        metadata = {
            'model_name': self.model_name,
            'embedding_dim': len(next(iter(self.doc_embeddings.values()))),
            'num_documents': len(self.doc_embeddings)
        }
        with open(meta_file, 'wb') as f:
            pickle.dump(metadata, f)
        
        print(f"✓ Embeddings saved to {output_dir}")
    
    def load_embeddings(self, input_dir: str) -> None:
        """
        Load pre-computed embeddings from disk.
        
        Args:
            input_dir: Directory containing embeddings
        """
        dir_path = Path(input_dir)
        
        # Load embeddings
        embeddings_file = dir_path / 'doc_embeddings.pkl'
        with open(embeddings_file, 'rb') as f:
            self.doc_embeddings = pickle.load(f)
        
        # Load metadata
        meta_file = dir_path / 'embeddings_meta.pkl'
        with open(meta_file, 'rb') as f:
            metadata = pickle.load(f)
        
        # Verify model compatibility
        if metadata['model_name'] != self.model_name:
            print(f"Warning: Loaded embeddings from {metadata['model_name']}, "
                  f"but using {self.model_name}")
        
        self.embeddings_computed = True
        print(f"✓ Loaded embeddings for {len(self.doc_embeddings)} documents")


# Testing and demonstration
if __name__ == "__main__":
    from corpus_processor import CorpusIndex
    
    if not TRANSFORMERS_AVAILABLE:
        print("sentence-transformers not available. Install with:")
        print("  pip install sentence-transformers")
        exit(1)
    
    # Load index
    print("Loading index...")
    idx = CorpusIndex()
    idx.load_index("retrieval_index")
    
    # Create neural retriever
    neural = NeuralRetriever(idx, model_name='all-MiniLM-L6-v2')
    
    # Encode documents
    neural._encode_documents(batch_size=16)
    
    # Save embeddings
    neural.save_embeddings("retrieval_index")
    
    # Test queries
    test_queries = [
        "what are convolutional neural networks",
        "explain transformers and attention",
        "مدل های زبان بزرگ"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        print("-" * 70)
        
        results = neural.retrieve_with_metadata(query, k=5)
        
        for result in results:
            print(f"{result['rank']}. [{result['similarity']:.4f}] {result['title']}")
