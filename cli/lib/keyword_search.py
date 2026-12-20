import os
import pickle
import string
import math
from collections import Counter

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

    def __add_document(self, doc_id, text):
        tokens = tokenize_text(text)
        counts = self.term_frequencies.setdefault(doc_id, Counter())
        for token in tokens:
            if token not in self.index:
                self.index[token] = set()
            self.index[token].add(doc_id)
            counts[token] += 1

    def get_documents(self, term):
        doc_ids = self.index.get(term, set())
        return sorted(doc_ids)

    def get_tf(self, doc_id, term):
        counts = self.term_frequencies.get(doc_id)
        if counts is None:
            return 0
        return counts.get(term, 0)

    def build(self):
        movies = load_movies()
        for m in movies:
            movie_id = m["id"]
            self.__add_document(movie_id, f"{m['title']} {m['description']}")
            self.docmap[movie_id] = m

    def save(self):
        os.makedirs("cache", exist_ok=True)
        with open("cache/index.pkl", "wb") as f:
            pickle.dump(self.index, f)
        with open("cache/docmap.pkl", "wb") as f:
            pickle.dump(self.docmap, f)
        with open("cache/term_frequencies.pkl", "wb") as f:
            pickle.dump(self.term_frequencies, f)

    def load(self):
        paths = ["cache/index.pkl", "cache/docmap.pkl", "cache/term_frequencies.pkl"]
        if not all(os.path.exists(p) for p in paths):
            raise FileNotFoundError("Cache files not found; build the index first.")
        with open(paths[0], "rb") as f:
            self.index = pickle.load(f)
        with open (paths[1], "rb") as f:
            self.docmap = pickle.load(f)
        with open(paths[2], "rb") as f:
            self.term_frequencies = pickle.load(f)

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

def tfidf_command(doc_id: int, term: str) -> float:
    idx = InvertedIndex()
    idx.load()
    token = tokenize_term(term)
    tf = idx.get_tf(doc_id, token)
    total_doc_count = len(idx.docmap)
    term_match_doc_count = len(idx.get_documents(token))
    idf = math.log((total_doc_count + 1) / (term_match_doc_count + 1))
    return tf * idf
