"""
Command-line interface for AI Knowledge Retrieval System.

Provides user-friendly commands for indexing and searching.
"""

import click
import sys
from pathlib import Path
from retrieval_engine import SearchEngine


@click.group()
@click.version_option(version='1.0.0', prog_name='AI Knowledge Retrieval')
def cli():
    """
    AI Knowledge Retrieval System
    
    Advanced semantic search for AI/ML research papers.
    Supports TF-IDF, BM25+, and neural embedding-based retrieval.
    """
    pass


@cli.command()
@click.option('--corpus', required=True, help='Path to JSONL corpus file')
@click.option('--output-dir', default='./retrieval_index', help='Index output directory')
def build(corpus: str, output_dir: str):
    """Build retrieval index from corpus."""
    
    # Verify corpus exists
    if not Path(corpus).exists():
        click.echo(f"❌ Error: Corpus file not found: {corpus}", err=True)
        sys.exit(1)
    
    click.echo(f"Building index from: {corpus}")
    click.echo(f"Output directory: {output_dir}")
    click.echo()
    
    # Build index
    try:
        engine = SearchEngine()
        engine.build_index(corpus, output_dir)
        
        click.echo()
        click.echo("✓ Index built successfully!")
        
        # Show stats
        stats = engine.get_index_statistics()
        click.echo("\nIndex Statistics:")
        for key, value in stats.items():
            click.echo(f"  {key}: {value}")
        
    except Exception as e:
        click.echo(f"❌ Error building index: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option('--text', required=True, help='Search query text')
@click.option('--algorithm', 
              type=click.Choice(['tfidf', 'bm25plus', 'neural'], case_sensitive=False),
              default='bm25plus',
              help='Retrieval algorithm to use')
@click.option('--results', default=10, help='Number of results to return')
@click.option('--index-dir', default='./retrieval_index', help='Index directory')
def query(text: str, algorithm: str, results: int, index_dir: str):
    """Execute search query."""
    
    # Verify index exists
    if not Path(index_dir).exists():
        click.echo(f"❌ Error: Index directory not found: {index_dir}", err=True)
        click.echo(f"   Run 'python main.py build --corpus <file>' first", err=True)
        sys.exit(1)
    
    click.echo(f"Query: {text}")
    click.echo(f"Algorithm: {algorithm.upper()}")
    click.echo(f"Retrieving top {results} results...")
    click.echo("=" * 80)
    click.echo()
    
    # Load index and search
    try:
        engine = SearchEngine()
        engine.load_index(index_dir)
        
        click.echo()
        search_results = engine.search(text, algorithm=algorithm, topk=results)
        
        if not search_results:
            click.echo("No results found.")
            return
        
        # Display results
        for result in search_results:
            rank = result.get('rank', result.get('position', '?'))
            score_key = 'score' if 'score' in result else 'relevance_score' if 'relevance_score' in result else 'similarity'
            score = result.get(score_key, 0.0)
            title = result.get('title', 'Untitled')
            
            click.echo(f"{rank}. [{score:.4f}] {title}")
            
            # Show preview if available
            preview_key = 'content_preview' if 'content_preview' in result else 'snippet' if 'snippet' in result else 'preview'
            preview = result.get(preview_key, '')
            if preview:
                click.echo(f"   {preview[:150]}...")
            
            click.echo()
        
    except Exception as e:
        click.echo(f"❌ Error during search: {e}", err=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)


@cli.command()
@click.option('--text', required=True, help='Search query text')
@click.option('--results', default=5, help='Number of results per algorithm')
@click.option('--index-dir', default='./retrieval_index', help='Index directory')
def compare(text: str, results: int, index_dir: str):
    """Compare results across all algorithms."""
    
    if not Path(index_dir).exists():
        click.echo(f"❌ Error: Index directory not found: {index_dir}", err=True)
        sys.exit(1)
    
    click.echo(f"Query: {text}")
    click.echo(f"Comparing top {results} results across algorithms")
    click.echo("=" * 80)
    
    try:
        engine = SearchEngine()
        engine.load_index(index_dir)
        
        click.echo()
        comparison = engine.compare_algorithms(text, topk=results)
        
        for algo_name, algo_results in comparison.items():
            click.echo(f"\n--- {algo_name.upper()} ---")
            
            for result in algo_results:
                rank = result.get('rank', result.get('position', '?'))
                score_key = 'score' if 'score' in result else 'relevance_score' if 'relevance_score' in result else 'similarity'
                score = result.get(score_key, 0.0)
                title = result.get('title', 'Untitled')
                
                click.echo(f"  {rank}. [{score:.4f}] {title}")
        
    except Exception as e:
        click.echo(f"❌ Error: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.option('--index-dir', default='./retrieval_index', help='Index directory')
def stats(index_dir: str):
    """Display index statistics."""
    
    if not Path(index_dir).exists():
        click.echo(f"❌ Error: Index directory not found: {index_dir}", err=True)
        sys.exit(1)
    
    try:
        engine = SearchEngine()
        engine.load_index(index_dir)
        
        statistics = engine.get_index_statistics()
        
        click.echo("\nIndex Statistics")
        click.echo("=" * 50)
        for key, value in statistics.items():
            click.echo(f"{key:.<40} {value}")
        
    except Exception as e:
        click.echo(f"❌ Error: {e}", err=True)
        sys.exit(1)


if __name__ == '__main__':
    cli()
