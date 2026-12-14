import string

from nltk.stem import PorterStemmer

from lib.search_utils import load_movies, load_stopwords

stemmer = PorterStemmer()

PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)

def _normalize(text: str) -> str:
    return text.lower().translate(PUNCTUATION_TABLE)

STOPWORDS = {_normalize(word) for word in load_stopwords()}

def tokenize_text(text: str) -> list[str]:
    return [
        stemmer.stem(token)
        for token in _normalize(text).split()
        if token not in STOPWORDS
    ]

def search_movies(query: str) -> list[dict]:
    query_tokens = tokenize_text(query)
    results = []

    for movie in load_movies():
        title_tokens = tokenize_text(movie["title"])
        if any(
            q in t
            for q in query_tokens
            for t in title_tokens
        ):
            results.append(movie)

    return results[:5]