# AI Knowledge Retrieval System - Architecture

## System Overview

The AI Knowledge Retrieval System is a modular information retrieval platform designed for academic research papers in artificial intelligence and machine learning. It implements multiple retrieval algorithms and provides a unified interface for semantic search.

## Core Components

### 1. Text Analysis (`text_analyzer.py`)

**Purpose**: NLP preprocessing pipeline for both English and Persian text

**Key Functions**:
- `detect_language()`: Automatic language detection
- `normalize_persian()`: Character normalization for Persian text
- `tokenize_english()`: English tokenization with stopword removal
- `tokenize_persian()`: Persian-aware tokenization
- `analyze_text()`: Main preprocessing pipeline with caching

**Design Decisions**:
- LRU cache for performance optimization
- Separate tokenization logic for each language
- Extended stopword lists for academic content

### 2. Corpus Processing (`corpus_processor.py`)

**Purpose**: Document indexing and storage

**Key Classes**:
- `CorpusIndex`: Main index structure

**Data Structures**:
- `term_index`: Dict[str, List[Tuple[str, int]]] - Inverted index with posting lists
- `doc_vectors`: Dict[str, Dict[str, int]] - Document term frequency vectors
- `metadata`: Dict[str, Dict[str, Any]] - Document metadata storage
- `df`: Counter - Document frequency tracking

**Features**:
- Efficient JSONL corpus loading
- Incremental document addition
- Persistent index storage (pickle + JSON)
- Collection-level statistics

### 3. TF-IDF Retrieval (`tfidf_retriever.py`)

**Purpose**: Classical vector space model implementation

**Algorithm**:
```
score(d, q) = Σ (tf(t,d) × idf(t)) × (tf(t,q) × idf(t))
              normalized by cosine similarity
```

**Optimizations**:
- Pre-computed IDF cache
- Pre-computed document norms
- Candidate document filtering

**Complexity**:
- Indexing: O(N × M) where N = docs, M = avg doc length
- Query: O(V × C) where V = query terms, C = candidate docs

### 4. BM25+ Retrieval (`bm25plus_retriever.py`)

**Purpose**: Improved probabilistic ranking model

**Algorithm**:
```
score(d, q) = Σ idf(t) × (k₁ + 1) × tf(t,d) × (1 + δ) 
                        / (tf(t,d) + k₁ × (1 - b + b × |d| / avgdl))
```

**Parameters**:
- k1 = 1.2 (term frequency saturation)
- b = 0.75 (length normalization)
- δ = 0.5 (lower bound for term contribution)

**Improvements over Standard BM25**:
- Delta parameter prevents zero scores
- Better handling of long documents
- Optimized for research papers

### 5. Neural Retrieval (`neural_retriever.py`)

**Purpose**: Transformer-based semantic search

**Model**: sentence-transformers/all-MiniLM-L6-v2
- Embedding dimension: 384
- Context length: 256 tokens
- Multilingual support

**Features**:
- Batch encoding for efficiency
- Persistent embedding storage
- Cosine similarity ranking
- Late interaction architecture

**Complexity**:
- Encoding: O(N × T) where T = transformer forward pass
- Query: O(N) for similarity computation

### 6. Retrieval Engine (`retrieval_engine.py`)

**Purpose**: Unified orchestration layer

**Features**:
- Algorithm abstraction
- Index lifecycle management
- Multi-algorithm comparison
- Consistent result formatting

**Workflow**:
1. Load/build corpus index
2. Initialize retrieval algorithms
3. Route queries to selected algorithm
4. Format and return results

### 7. Command-Line Interface (`main.py`)

**Purpose**: User-friendly CLI using Click

**Commands**:
- `build`: Index construction
- `query`: Single-algorithm search
- `compare`: Multi-algorithm comparison
- `stats`: Index statistics

## Data Flow

```
Corpus JSONL → CorpusIndex → Retrieval Algorithms → Results
                    ↓
              Persistent Storage
```

### Indexing Pipeline

1. **Load**: Read JSONL corpus
2. **Process**: For each document:
   - Tokenize and normalize
   - Extract term frequencies
   - Update inverted index
   - Update document frequencies
3. **Finalize**: Compute collection statistics
4. **Persist**: Save to disk

### Query Pipeline

1. **Preprocess**: Tokenize query
2. **Retrieve**: Algorithm-specific retrieval
   - TF-IDF: Cosine similarity computation
   - BM25+: Probabilistic scoring
   - Neural: Embedding similarity
3. **Rank**: Sort by relevance score
4. **Format**: Add metadata and return

## Storage Format

### Index Directory Structure
```
retrieval_index/
├── term_index.pkl           # Inverted index (pickle)
├── doc_vectors.pkl          # Document vectors (pickle)
├── metadata.json            # Document metadata (JSON)
├── doc_lengths.json         # Document lengths (JSON)
├── doc_frequencies.json     # Term document frequencies (JSON)
├── statistics.json          # Collection statistics (JSON)
└── doc_embeddings.pkl       # Neural embeddings (pickle, optional)
```

## Performance Characteristics

### Index Size
- Small corpus (100 docs): ~1-5 MB
- Medium corpus (10K docs): ~50-500 MB
- Large corpus (1M docs): ~5-50 GB

### Query Latency
- TF-IDF: 10-50ms (small corpus)
- BM25+: 10-50ms (small corpus)
- Neural: 50-200ms (includes encoding)

### Memory Requirements
- Base index: ~2-10x corpus size
- Neural embeddings: ~4 bytes × embedding_dim × num_docs

## Extension Points

### Adding New Retrieval Algorithms

1. Create new retriever class:
```python
class CustomRetriever:
    def __init__(self, index):
        self.index = index
    
    def retrieve(self, query: str, k: int = 10) -> List[Tuple[str, float]]:
        # Implementation
        pass
```

2. Register in `retrieval_engine.py`:
```python
def search(self, query, algorithm="custom", topk=10):
    if algorithm == "custom":
        return CustomRetriever(self.index).retrieve(query, topk)
```

3. Update CLI in `main.py`

### Adding New Preprocessing

Extend `text_analyzer.py`:
```python
def advanced_preprocess(text: str) -> List[str]:
    # Custom preprocessing logic
    pass
```

## Testing Strategy

### Unit Tests
- `test_corpus_processor.py`: Index construction
- `test_tfidf.py`: TF-IDF algorithm
- `test_retrieval_pipeline.py`: End-to-end workflows

### Test Coverage
- Core functionality: 80%+
- Edge cases: Empty queries, missing docs
- Multilingual: English and Persian

## Design Principles

1. **Modularity**: Each component has single responsibility
2. **Extensibility**: Easy to add new algorithms
3. **Performance**: Pre-computation and caching
4. **Persistence**: Stateless operations with disk storage
5. **Usability**: Clear CLI and comprehensive documentation

## Trade-offs

### Accuracy vs Speed
- TF-IDF: Fast but keyword-focused
- BM25+: Balanced performance
- Neural: Best semantic understanding but slower

### Storage vs Compute
- Pre-computed embeddings: Fast queries, large storage
- On-demand encoding: Slower queries, minimal storage

### Flexibility vs Complexity
- Multiple algorithms: More options but more code
- Unified interface: Simpler usage but abstraction overhead

---

**Version**: 1.0  
**Last Updated**: December 2024
