import os
import pickle
import string
import math
from collections import Counter

from lib.constants import BM25_K1, BM25_B, CACHE_DIR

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

def tokenize_term(term: str) -> str:
    tokens = tokenize_text(term)
    if len(tokens) != 1:
        raise ValueError(f"Expected exactly one token, got {len(tokens)} for {term!r}")
    return tokens[0]

def search_movies(query: str) -> list[dict]:
    try:
        idx = InvertedIndex()
        idx.load()
    except FileNotFoundError:
        print("Error: index not found. Run the 'build' command first.")
        return []

    results = []
    seen = set()
    for token in tokenize_text(query):
        for doc_id in idx.get_documents(token):
            if doc_id in seen:
                continue
            seen.add(doc_id)
            results.append(idx.docmap[doc_id])
            if len(results) >= 5:
                return results
    return results
    
class InvertedIndex:
    def __init__(self):
        self.index = {}
        self.docmap = {}
        self.term_frequencies = {}
        self.doc_lengths = {}
        self.doc_lengths_path = os.path.join(CACHE_DIR, "doc_lengths.pkl")

    def __add_document(self, doc_id, text):
        tokens = tokenize_text(text)
        counts = self.term_frequencies.setdefault(doc_id, Counter())
        for token in tokens:
            if token not in self.index:
                self.index[token] = set()
            self.index[token].add(doc_id)
            counts[token] += 1
        self.doc_lengths[doc_id] = len(tokens)

    def get_documents(self, term):
        doc_ids = self.index.get(term, set())
        return sorted(doc_ids)

    def __get_avg_doc_length(self) -> float:
        if not self.doc_lengths:
            return 0.0
        return sum(self.doc_lengths.values()) / len(self.doc_lengths)

    def get_bm25_idf(self, term: str) -> float:
        n = len(self.docmap)
        df = len(self.get_documents(term))
        return math.log((n - df + 0.5) / (df + 0.5) + 1)

    def get_tf(self, doc_id, term):
        counts = self.term_frequencies.get(doc_id)
        if counts is None:
            return 0
        return counts.get(term, 0)

    def get_bm25_tf(self, doc_id, term, k1=BM25_K1, b=BM25_B):
        tf = self.get_tf(doc_id, term)
        if tf == 0:
            return 0.0
        avg_dl = self.__get_avg_doc_length()
        dl = self.doc_lengths.get(doc_id, 0)
        length_norm = 1 - b + b * (dl / avg_dl) if avg_dl > 0 else 1.0
        return (tf * (k1 + 1)) / (tf + k1 * length_norm)

    def bm25(self, doc_id, term, k1=BM25_K1, b=BM25_B) -> float:
        return self.get_bm25_tf(doc_id, term, k1, b) * self.get_bm25_idf(term)

    def bm25_search(self, query: str, limit: int = 5, k1=BM25_K1, b=BM25_B):
        tokens = tokenize_text(query)
        scores = {}
        for doc_id in self.docmap:
            total = 0.0
            for token in tokens:
                total += self.bm25(doc_id, token, k1, b)
            scores[doc_id] = total

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [(doc_id, score) for doc_id, score in ranked if score > 0][:limit]

    def build(self):
        movies = load_movies()
        for m in movies:
            movie_id = m["id"]
            self.__add_document(movie_id, f"{m['title']} {m['description']}")
            self.docmap[movie_id] = m

    def save(self):
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(os.path.join(CACHE_DIR, "index.pkl"), "wb") as f:
            pickle.dump(self.index, f)
        with open(os.path.join(CACHE_DIR, "docmap.pkl"), "wb") as f:
            pickle.dump(self.docmap, f)
        with open(os.path.join(CACHE_DIR, "term_frequencies.pkl"), "wb") as f:
            pickle.dump(self.term_frequencies, f)
        with open(self.doc_lengths_path, "wb") as f:
            pickle.dump(self.doc_lengths, f)

    def load(self):
        paths = [
            os.path.join(CACHE_DIR, "index.pkl"),
            os.path.join(CACHE_DIR, "docmap.pkl"),
            os.path.join(CACHE_DIR, "term_frequencies.pkl"),
            self.doc_lengths_path,
        ]
        if not all(os.path.exists(p) for p in paths):
            raise FileNotFoundError(
                "Cache files not found or incomplete; run 'build' first."
            )
        with open(paths[0], "rb") as f:
            self.index = pickle.load(f)
        with open(paths[1], "rb") as f:
            self.docmap = pickle.load(f)
        with open(paths[2], "rb") as f:
            self.term_frequencies = pickle.load(f)
        with open(paths[3], "rb") as f:
            self.doc_lengths = pickle.load(f)

def build_command():
    idx = InvertedIndex()
    idx.build()
    idx.save()
    print(f"Index built and saved ({len(idx.index)} tokens, {len(idx.docmap)} documents).")

def tf_command(doc_id: int, term: str) -> None:
    idx = InvertedIndex()
    try:
        idx.load()
    except FileNotFoundError:
        print("Error: index not found. Run the 'build' command first.")
        return
    token = tokenize_term(term)
    print(idx.get_tf(doc_id, token))

def idf_command(term: str) -> float:
    idx = InvertedIndex()
    idx.load()
    token = tokenize_term(term)
    total_doc_count = len(idx.docmap)
    term_match_doc_count = len(idx.get_documents(token))
    return math.log((total_doc_count + 1) / (term_match_doc_count +1))

def bm25_idf_command(term: str) -> float:
    idx = InvertedIndex()
    idx.load()
    token = tokenize_term(term)
    return idx.get_bm25_idf(token)

def bm25_tf_command(doc_id: int, term: str, k1: float = BM25_K1, b: float = BM25_B) -> float:
    idx = InvertedIndex()
    try:
        idx.load()
    except FileNotFoundError:
        print("Error: index not found. Run the 'build' command first.")
        return 0.0
    token = tokenize_term(term)
    return idx.get_bm25_tf(doc_id, token, k1, b)

def tfidf_command(doc_id: int, term: str) -> float:
    idx = InvertedIndex()
    idx.load()
    token = tokenize_term(term)
    tf = idx.get_tf(doc_id, token)
    total_doc_count = len(idx.docmap)
    term_match_doc_count = len(idx.get_documents(token))
    idf = math.log((total_doc_count + 1) / (term_match_doc_count + 1))
    return tf * idf
