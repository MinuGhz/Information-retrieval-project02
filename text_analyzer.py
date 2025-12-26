"""
Text analysis and preprocessing module for AI/ML corpus.

Provides advanced NLP preprocessing including tokenization, normalization,
stopword removal, and language detection for English and Persian text.
"""

import re
import string
from typing import List, Set, Optional
from functools import lru_cache


# English stopwords - Extended for academic/technical text
ENGLISH_STOPWORDS = {
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from',
    'has', 'he', 'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the',
    'to', 'was', 'will', 'with', 'this', 'these', 'those', 'their',
    'them', 'they', 'we', 'been', 'being', 'have', 'had', 'having',
    'do', 'does', 'did', 'doing', 'would', 'should', 'could', 'ought',
    'i', 'you', 'he', 'she', 'it', 'we', 'they', 'what', 'which', 'who',
    'when', 'where', 'why', 'how', 'all', 'each', 'every', 'both', 'few',
    'more', 'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only',
    'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will',
    'just', 'don', 'should', 'now', 'also', 'may', 'might', 'must',
    'our', 'your', 'her', 'his', 'my', 'me', 'him', 'us', 'etc', 'ie', 'eg'
}

# Persian stopwords - Extended for technical content
PERSIAN_STOPWORDS = {
    'و', 'در', 'به', 'از', 'که', 'می', 'این', 'است', 'را', 'با', 'برای',
    'آن', 'یک', 'خود', 'تا', 'کرد', 'بر', 'هم', 'کند', 'نیز', 'دارد', 'شود',
    'شد', 'خواهد', 'ها', 'های', 'شده', 'باشد', 'دیگر', 'مورد', 'همه', 'کنند',
    'بود', 'گفت', 'نیست', 'بین', 'پیش', 'پس', 'اگر', 'همان', 'چه', 'چند',
    'یا', 'اما', 'البته', 'یعنی', 'حتی', 'فقط', 'هر', 'کل', 'روی', 'زیر',
    'بعد', 'قبل', 'اینکه', 'آنها', 'ما', 'شما', 'او', 'وی', 'آنچه', 'کمتر',
    'بیشتر', 'چون', 'زیرا', 'مثل', 'مانند', 'تمام', 'تنها', 'بسیار', 'خیلی'
}


def detect_language(text: str) -> str:
    """
    Detect if text is primarily Persian or English.
    
    Args:
        text: Input text
        
    Returns:
        'persian' or 'english'
    """
    # Count Persian characters (Unicode range)
    persian_chars = len(re.findall(r'[\u0600-\u06FF]', text))
    # Count English letters
    english_chars = len(re.findall(r'[a-zA-Z]', text))
    
    return 'persian' if persian_chars > english_chars else 'english'


def normalize_persian(text: str) -> str:
    """
    Normalize Persian text.
    
    - Convert Arabic characters to Persian
    - Remove diacritics
    - Normalize different forms of characters
    
    Args:
        text: Persian text
        
    Returns:
        Normalized text
    """
    # Arabic to Persian conversion
    replacements = {
        'ك': 'ک',  # Arabic kaf to Persian kaf
        'ي': 'ی',  # Arabic yeh to Persian yeh
        'ى': 'ی',  # Arabic alef maksura to Persian yeh
        'ؤ': 'و',  # Hamza on waw to waw
        'ئ': 'ی',  # Hamza on yeh to yeh
        'إ': 'ا',  # Hamza below alef to alef
        'أ': 'ا',  # Hamza above alef to alef
        'ة': 'ه',  # Arabic teh marbuta to Persian heh
    }
    
    for arabic, persian in replacements.items():
        text = text.replace(arabic, persian)
    
    # Remove diacritics (harakat, tanwin)
    diacritics = [
        '\u064B',  # Fathatan
        '\u064C',  # Dammatan
        '\u064D',  # Kasratan
        '\u064E',  # Fatha
        '\u064F',  # Damma
        '\u0650',  # Kasra
        '\u0651',  # Shadda
        '\u0652',  # Sukun
    ]
    
    for diacritic in diacritics:
        text = text.replace(diacritic, '')
    
    # Remove kashida (tatweel)
    text = text.replace('\u0640', '')
    
    return text


def tokenize_english(text: str) -> List[str]:
    """
    Tokenize English text.
    
    Args:
        text: English text
        
    Returns:
        List of tokens
    """
    # Lowercase
    text = text.lower()
    
    # Keep alphanumeric and split on word boundaries
    tokens = re.findall(r'\b\w+\b', text)
    
    # Filter out single characters and purely numeric tokens
    tokens = [
        token for token in tokens 
        if len(token) > 1 and not token.isdigit()
    ]
    
    return tokens


def tokenize_persian(text: str) -> List[str]:
    """
    Tokenize Persian text.
    
    Args:
        text: Persian text
        
    Returns:
        List of tokens
    """
    # Normalize first
    text = normalize_persian(text)
    
    # Split on whitespace and punctuation
    # Keep Persian letters, numbers, and specific characters
    tokens = re.findall(r'[\u0600-\u06FF\w]+', text)
    
    # Filter out very short tokens and pure numbers
    tokens = [
        token for token in tokens 
        if len(token) > 1 and not token.isdigit()
    ]
    
    return tokens


def remove_stopwords(tokens: List[str], language: str) -> List[str]:
    """
    Remove stopwords from token list.
    
    Args:
        tokens: List of tokens
        language: 'english' or 'persian'
        
    Returns:
        Filtered tokens
    """
    if language == 'persian':
        return [token for token in tokens if token not in PERSIAN_STOPWORDS]
    else:
        return [token for token in tokens if token not in ENGLISH_STOPWORDS]


@lru_cache(maxsize=10000)
def analyze_text(text: str, remove_stops: bool = True, min_token_length: int = 2) -> List[str]:
    """
    Main text analysis pipeline.
    
    Detects language, tokenizes, and optionally removes stopwords.
    Results are cached for performance.
    
    Args:
        text: Input text
        remove_stops: Whether to remove stopwords
        min_token_length: Minimum token length to keep
        
    Returns:
        List of processed tokens
    """
    if not text or not isinstance(text, str):
        return []
    
    # Detect language
    language = detect_language(text)
    
    # Tokenize based on language
    if language == 'persian':
        tokens = tokenize_persian(text)
    else:
        tokens = tokenize_english(text)
    
    # Remove stopwords if requested
    if remove_stops:
        tokens = remove_stopwords(tokens, language)
    
    # Filter by minimum length
    tokens = [t for t in tokens if len(t) >= min_token_length]
    
    return tokens


def get_term_frequency(tokens: List[str]) -> dict:
    """
    Calculate term frequencies from token list.
    
    Args:
        tokens: List of tokens
        
    Returns:
        Dictionary mapping terms to frequencies
    """
    freq = {}
    for token in tokens:
        freq[token] = freq.get(token, 0) + 1
    return freq


def compute_vocabulary(documents: List[str]) -> Set[str]:
    """
    Extract unique vocabulary from document collection.
    
    Args:
        documents: List of document texts
        
    Returns:
        Set of unique terms
    """
    vocab = set()
    for doc in documents:
        tokens = analyze_text(doc, remove_stops=True)
        vocab.update(tokens)
    return vocab


# Testing and demonstration
if __name__ == "__main__":
    # Test English processing
    english_text = "Deep learning networks learn hierarchical representations from data."
    print("English text:", english_text)
    english_tokens = analyze_text(english_text)
    print("Tokens:", english_tokens)
    print()
    
    # Test Persian processing
    persian_text = "شبکه های یادگیری عمیق نمایش های سلسله مراتبی را از داده ها یاد می گیرند."
    print("Persian text:", persian_text)
    persian_tokens = analyze_text(persian_text)
    print("Tokens:", persian_tokens)
    print()
    
    # Test term frequency
    print("Term frequencies:", get_term_frequency(english_tokens))
