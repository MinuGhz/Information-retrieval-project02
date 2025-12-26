# AI Knowledge Retrieval System

An advanced semantic search engine for artificial intelligence and machine learning research papers, supporting TF-IDF, BM25+, and neural embedding-based retrieval methods.

## 🧠 Overview

This system is designed to efficiently retrieve relevant AI/ML research papers and technical articles using state-of-the-art information retrieval techniques. Perfect for researchers, students, and practitioners who need to quickly find relevant literature in the rapidly evolving field of artificial intelligence.

### Core Capabilities

- **Multi-Algorithm Support**: TF-IDF, BM25+, and transformer-based dense retrieval
- **Semantic Understanding**: Neural embeddings capture conceptual relationships
- **Dual Language Processing**: Supports both English and Persian technical content
- **Research-Oriented**: Optimized for academic papers and technical documentation
- **Interactive CLI**: User-friendly command-line interface with rich output formatting
- **Evaluation Framework**: Built-in metrics for retrieval quality assessment

## 🔧 System Requirements

### Prerequisites

- Python 3.11 or newer
- 8GB RAM minimum (16GB recommended for dense retrieval)
- pip or conda package manager

### Installation Steps

1. Download or clone this repository
2. Navigate to project root:
```bash
cd information_retrieval_P2
```

3. Install required packages:
```bash
pip install -r dependencies.txt
```

## 🚀 Getting Started

### Step 1: Index Your Corpus

Build the retrieval index from your document collection:

```bash
python main.py build --corpus ai_papers.jsonl --output-dir ./retrieval_index
```

This creates optimized index structures in the `retrieval_index/` directory.

### Step 2: Execute Searches

**Using TF-IDF (classical information retrieval):**

```bash
python main.py query --text "deep neural network architectures" --algorithm tfidf --results 10
```

**Using BM25+ (improved probabilistic model):**

```bash
python main.py query --text "transformer attention mechanism" --algorithm bm25plus --results 10
```

**Using Neural Embeddings (semantic search):**

```bash
python main.py query --text "generative adversarial networks" --algorithm neural --results 10
```

**Persian language search:**

```bash
python main.py query --text "یادگیری عمیق و شبکه های عصبی" --algorithm bm25plus --results 5
```

## 📂 Project Architecture

```
ai_knowledge_retrieval/
├── README.md                    # This documentation
├── dependencies.txt             # Python package requirements
├── ai_papers.jsonl             # Sample AI/ML document corpus
├── corpus_processor.py         # Document ingestion and processing
├── text_analyzer.py            # NLP preprocessing pipeline
├── tfidf_retriever.py          # TF-IDF implementation
├── bm25plus_retriever.py       # Enhanced BM25+ algorithm
├── neural_retriever.py         # Transformer-based semantic search
├── retrieval_engine.py         # Unified search orchestration layer
├── main.py                     # Command-line interface
├── evaluation/                 # Testing and evaluation modules
│   ├── test_corpus_processor.py
│   ├── test_tfidf.py
│   └── test_retrieval_pipeline.py
└── retrieval_index/            # Generated index files (created after build)
```

## 🧮 Retrieval Algorithms

### TF-IDF (Term Frequency-Inverse Document Frequency)

Classic vector space model scoring documents by term importance.

**Formula:**

```
score(d, q) = Σ (tf(t,d) × idf(t)) × (tf(t,q) × idf(t))
```

Where:
- **tf(t,d)**: Term frequency of t in document d (normalized by document length)
- **idf(t)**: log(N / df(t)) where N is total documents and df(t) is document frequency
- Cosine normalization applied for fair comparison across documents

**Best for:** Keyword-based searches, exact term matching

### BM25+ (Best Match 25 Plus)

Improved probabilistic ranking function with better handling of long documents and term saturation.

**Formula:**

```
score(d, q) = Σ idf(t) × (k₁ + 1) × tf(t,d) × (1 + δ) / (tf(t,d) + k₁ × (1 - b + b × |d| / avgdl))
```

Parameters:
- **k₁** = 1.2 (term frequency saturation, default optimized for research papers)
- **b** = 0.75 (length normalization strength)
- **δ** = 0.5 (lower bound for term contribution, prevents zero scores)
- **idf(t)**: Inverse document frequency with BM25-specific formula
- **|d|**: Document length in tokens
- **avgdl**: Average document length across corpus

**Best for:** Balanced retrieval with good handling of document length variation

### Neural Embeddings (Dense Retrieval)

Transformer-based semantic encoding using sentence-transformers.

**Architecture:**
- Pre-trained model: `all-MiniLM-L6-v2` (384-dimensional embeddings)
- Documents and queries encoded into dense vector space
- Similarity measured via cosine distance
- Captures semantic meaning beyond keyword matching

**Best for:** Conceptual searches, handling synonyms and paraphrases

## 🔤 Text Preprocessing Pipeline

### English Text Processing

1. Unicode normalization (NFKC)
2. Lowercase transformation
3. Tokenization via regex word boundaries
4. Stopword filtering (extended list for academic text)
5. Punctuation and special character removal
6. Optional: Porter stemming (configurable)

### Persian Text Processing

1. Character normalization:
   - Arabic ك/ي → Persian ک/ی
   - Standardize hamza variants
   - Remove diacritics and kashida
2. Persian-aware tokenization
3. Persian stopword removal (comprehensive academic list)
4. Number normalization (Arabic to Persian digits)
5. Optional: Persian stemming with PersianStemmer

## 🧪 Testing Suite

Run all tests with pytest:

```bash
pytest evaluation/ -v --tb=short
```

Run specific test modules:

```bash
pytest evaluation/test_tfidf.py -v
pytest evaluation/test_corpus_processor.py -v
pytest evaluation/test_retrieval_pipeline.py::test_ranking_quality -v
```

Generate coverage report:

```bash
pytest evaluation/ --cov=. --cov-report=html
```

## 📊 Evaluation Metrics

The system implements standard IR evaluation measures:

- **Precision@K**: Fraction of relevant results in top K
- **Recall@K**: Fraction of all relevant docs retrieved in top K  
- **F1@K**: Harmonic mean of precision and recall
- **MRR (Mean Reciprocal Rank)**: Average of reciprocal ranks of first relevant result
- **NDCG@K (Normalized Discounted Cumulative Gain)**: Graded relevance evaluation

Example evaluation code:

```python
from retrieval_engine import SearchEngine
from evaluation.metrics import compute_metrics

engine = SearchEngine()
engine.load_index('./retrieval_index')

# Define ground truth relevance
ground_truth = {
    "neural network optimization": {"P1", "P5", "P12", "P18"}
}

results = engine.search("neural network optimization", algorithm="bm25plus", topk=10)
metrics = compute_metrics(results, ground_truth["neural network optimization"])
print(f"Precision@10: {metrics['precision']:.3f}")
print(f"Recall@10: {metrics['recall']:.3f}")
print(f"NDCG@10: {metrics['ndcg']:.3f}")
```

## 🔧 Customization and Extension

### Adding New Retrieval Algorithms

Create a new retrieval class following this pattern:

```python
# custom_algorithm.py
from typing import List, Dict, Tuple
from text_analyzer import analyze_text

class CustomRetriever:
    """Your custom retrieval implementation."""
    
    def __init__(self, index_data):
        self.index = index_data
        
    def retrieve(self, query: str, k: int = 10) -> List[Tuple[str, float]]:
        """
        Execute retrieval for given query.
        
        Args:
            query: User query string
            k: Number of results to return
            
        Returns:
            List of (doc_id, score) tuples sorted by relevance
        """
        tokens = analyze_text(query)
        # Your scoring logic here
        scored_docs = self._score_documents(tokens)
        return sorted(scored_docs.items(), key=lambda x: x[1], reverse=True)[:k]
```

Register in `retrieval_engine.py`:

```python
from custom_algorithm import CustomRetriever

class SearchEngine:
    def search(self, query: str, algorithm: str = "tfidf", topk: int = 10):
        if algorithm == "custom":
            retriever = CustomRetriever(self.index)
            return retriever.retrieve(query, topk)
        # ... existing algorithms
```

Update CLI in `main.py`:

```python
@click.option('--algorithm', type=click.Choice(['tfidf', 'bm25plus', 'neural', 'custom']))
```

## 📈 Performance Optimization Tips

1. **Index Caching**: Keep frequently used indexes in memory
2. **Batch Processing**: Process multiple queries together for neural retrieval
3. **Approximate Nearest Neighbors**: Use FAISS or Annoy for large-scale dense retrieval
4. **Inverted Index Compression**: Implement delta encoding for posting lists
5. **Query Caching**: Cache results for popular queries
6. **Parallel Processing**: Use multiprocessing for indexing large corpora

## 🎯 Future Roadmap

- [ ] Query expansion using word embeddings and synonyms
- [ ] Cross-encoder re-ranking for improved precision
- [ ] Multi-field search (title, abstract, full text weighted differently)
- [ ] Learning to Rank with gradient boosted trees
- [ ] Hybrid retrieval combining sparse and dense methods
- [ ] REST API with FastAPI for service deployment
- [ ] Web interface for interactive exploration
- [ ] Real-time indexing for continuous corpus updates
- [ ] Multi-modal retrieval (text + figures/tables)
- [ ] Citation graph integration for relevance boosting

## 💡 Example Queries

### English Queries

```bash
python main.py query --text "convolutional neural networks image classification" --results 8
python main.py query --text "BERT transformer language models" --results 5
python main.py query --text "reinforcement learning policy gradient" --results 10
python main.py query --text "generative adversarial networks training stability" --results 7
```

### Persian Queries

```bash
python main.py query --text "شبکه های عصبی کانولوشنال" --results 5
python main.py query --text "یادگیری تقویتی و یادگیری عمیق" --results 8
python main.py query --text "پردازش زبان طبیعی" --results 10
python main.py query --text "شبکه های مولد متخاصم" --results 6
```

## 🤝 Contributing

This is an academic research project. Contributions are welcome:

1. Implement advanced NLP preprocessing techniques
2. Add new ranking algorithms (e.g., DPR, ColBERT)
3. Improve multilingual support
4. Optimize index storage and retrieval speed
5. Enhance test coverage and add benchmarks

## 📄 License

Academic research project for Information Retrieval coursework.

## 🙏 Acknowledgments

- Robertson & Zaragoza for BM25 formulation
- Sentence-Transformers library by UKPLab
- NLTK and spaCy for NLP preprocessing
- Hugging Face for transformer models
- Information Retrieval course materials and research papers

---

**Project**: AI Knowledge Retrieval System  
**Course**: Advanced Information Retrieval  
**Python**: 3.11+  
**Last Updated**: December 2024
