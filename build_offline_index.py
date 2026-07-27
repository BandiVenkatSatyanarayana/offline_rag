import os
import re
import json
import math
import pickle
from collections import Counter, defaultdict

import numpy as np

from scipy.sparse import hstack

from sklearn.feature_extraction.text import TfidfVectorizer


CHUNKS_FILE = "data/chunks.json"
INDEX_FOLDER = "offline_index"

WORD_VECTORIZER_FILE = "offline_index/word_vectorizer.pkl"
CHAR_VECTORIZER_FILE = "offline_index/char_vectorizer.pkl"
TFIDF_MATRIX_FILE = "offline_index/tfidf_matrix.pkl"
BM25_INDEX_FILE = "offline_index/bm25_index.pkl"
CHUNKS_INDEX_FILE = "offline_index/chunks_index.json"


def tokenize(text):
    return re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )


class SimpleBM25:
    def __init__(self, documents, k1=1.5, b=0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b

        self.tokenized_docs = [
            tokenize(doc)
            for doc in documents
        ]

        self.doc_lengths = [
            len(doc)
            for doc in self.tokenized_docs
        ]

        self.avg_doc_length = (
            sum(self.doc_lengths) / len(self.doc_lengths)
            if self.doc_lengths
            else 0
        )

        self.doc_freq = defaultdict(int)
        self.term_freqs = []

        for doc_tokens in self.tokenized_docs:
            term_freq = Counter(doc_tokens)
            self.term_freqs.append(term_freq)

            for term in term_freq:
                self.doc_freq[term] += 1

        self.total_docs = len(documents)

    def idf(self, term):
        df = self.doc_freq.get(term, 0)

        return math.log(
            1 + (
                self.total_docs - df + 0.5
            ) / (
                df + 0.5
            )
        )

    def score(self, query, doc_index):
        query_terms = tokenize(query)

        score = 0.0

        doc_length = self.doc_lengths[doc_index]

        term_freq = self.term_freqs[doc_index]

        for term in query_terms:
            if term not in term_freq:
                continue

            freq = term_freq[term]

            numerator = freq * (self.k1 + 1)

            denominator = freq + self.k1 * (
                1 - self.b + self.b * doc_length / self.avg_doc_length
            )

            score += self.idf(term) * numerator / denominator

        return score

    def get_scores(self, query):
        return [
            self.score(query, index)
            for index in range(self.total_docs)
        ]


def main():
    if not os.path.exists(CHUNKS_FILE):
        print("ERROR:", CHUNKS_FILE, "not found")
        print("First run: python 03_chunk_text.py")
        return

    os.makedirs(INDEX_FOLDER, exist_ok=True)

    with open(
        CHUNKS_FILE,
        "r",
        encoding="utf-8"
    ) as file:
        chunks_data = json.load(file)

    documents = [
        item["text"]
        for item in chunks_data
    ]

    print("Chunks loaded:", len(documents))

    print("Building word TF-IDF vectorizer...")

    word_vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        max_features=10000
    )

    word_matrix = word_vectorizer.fit_transform(documents)

    print("Word TF-IDF shape:", word_matrix.shape)

    print("Building character TF-IDF vectorizer...")

    char_vectorizer = TfidfVectorizer(
        lowercase=True,
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=5000
    )

    char_matrix = char_vectorizer.fit_transform(documents)

    print("Char TF-IDF shape:", char_matrix.shape)

    print("Combining word + char embeddings...")

    combined_matrix = hstack(
        [
            word_matrix,
            char_matrix
        ]
    ).tocsr()

    print("Combined matrix shape:", combined_matrix.shape)

    print("Building BM25 index...")

    bm25_index = SimpleBM25(documents)

    with open(
        WORD_VECTORIZER_FILE,
        "wb"
    ) as file:
        pickle.dump(word_vectorizer, file)

    with open(
        CHAR_VECTORIZER_FILE,
        "wb"
    ) as file:
        pickle.dump(char_vectorizer, file)

    with open(
        TFIDF_MATRIX_FILE,
        "wb"
    ) as file:
        pickle.dump(combined_matrix, file)

    with open(
        BM25_INDEX_FILE,
        "wb"
    ) as file:
        pickle.dump(bm25_index, file)

    with open(
        CHUNKS_INDEX_FILE,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            chunks_data,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nOFFLINE INDEX CREATED SUCCESSFULLY")
    print("Index folder:", INDEX_FOLDER)
    print("Total chunks indexed:", len(documents))
    print("Embedding type: custom TF-IDF word + character")
    print("Keyword index: BM25")


if __name__ == "__main__":
    main()