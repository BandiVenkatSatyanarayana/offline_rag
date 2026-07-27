import os
import re
import json
import pickle
import math
from collections import Counter, defaultdict

import numpy as np
from scipy.sparse import hstack
from sklearn.metrics.pairwise import cosine_similarity


WORD_VECTORIZER_FILE = "offline_index/word_vectorizer.pkl"
CHAR_VECTORIZER_FILE = "offline_index/char_vectorizer.pkl"
TFIDF_MATRIX_FILE = "offline_index/tfidf_matrix.pkl"
CHUNKS_INDEX_FILE = "offline_index/chunks_index.json"


QUESTION_WORDS = {
    "what", "when", "where", "who", "why", "how",
    "is", "are", "was", "were",
    "the", "a", "an", "in", "on", "of", "to", "for",
    "about", "from", "with", "and"
}


CATEGORY_EXPANSIONS = {
    "sports": [
        "sports", "cricket", "match", "team",
        "player", "tournament", "score"
    ],
    "business": [
        "business", "market", "stock", "shares",
        "sensex", "nifty", "economy", "price"
    ],
    "politics": [
        "politics", "government", "minister",
        "election", "party", "parliament"
    ],
    "weather": [
        "weather", "rain", "temperature",
        "monsoon", "forecast"
    ],
    "education": [
        "education", "students", "school",
        "college", "exam", "university"
    ],
    "bengaluru": [
        "bengaluru", "bangalore", "karnataka", "city"
    ]
}


def simple_tokenize(text):
    tokens = re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower()
    )

    return tokens


def split_sentences(text):
    sentences = re.split(
        r"(?<=[.!?])\s+|\n+",
        text
    )

    cleaned_sentences = []

    for sentence in sentences:
        sentence = sentence.strip()

        if len(sentence) >= 25:
            cleaned_sentences.append(sentence)

    return cleaned_sentences


def normalize_scores(scores):
    if not scores:
        return []

    minimum = min(scores)
    maximum = max(scores)

    if maximum == minimum:
        return [0.0 for _ in scores]

    normalized = []

    for score in scores:
        value = (score - minimum) / (maximum - minimum)
        normalized.append(value)

    return normalized


class SimpleBM25:
    def __init__(self, documents, k1=1.5, b=0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b

        self.tokenized_docs = []

        for document in documents:
            self.tokenized_docs.append(
                simple_tokenize(document)
            )

        self.doc_lengths = []

        for document_tokens in self.tokenized_docs:
            self.doc_lengths.append(
                len(document_tokens)
            )

        if self.doc_lengths:
            self.avg_doc_length = sum(self.doc_lengths) / len(self.doc_lengths)
        else:
            self.avg_doc_length = 0

        self.total_docs = len(documents)

        self.term_freqs = []
        self.doc_freq = defaultdict(int)

        for document_tokens in self.tokenized_docs:
            term_frequency = Counter(document_tokens)
            self.term_freqs.append(term_frequency)

            for term in term_frequency:
                self.doc_freq[term] += 1

    def idf(self, term):
        df = self.doc_freq.get(term, 0)

        value = math.log(
            1 + ((self.total_docs - df + 0.5) / (df + 0.5))
        )

        return value

    def score_document(self, query, doc_index):
        query_terms = simple_tokenize(query)

        score = 0.0

        doc_length = self.doc_lengths[doc_index]

        term_frequency = self.term_freqs[doc_index]

        if self.avg_doc_length == 0:
            return 0.0

        for term in query_terms:
            if term not in term_frequency:
                continue

            freq = term_frequency[term]

            numerator = freq * (self.k1 + 1)

            denominator = freq + self.k1 * (
                1 - self.b + self.b * doc_length / self.avg_doc_length
            )

            score += self.idf(term) * numerator / denominator

        return score

    def get_scores(self, query):
        scores = []

        for index in range(self.total_docs):
            scores.append(
                self.score_document(query, index)
            )

        return scores


class AdvancedOfflineRAG:
    def __init__(self):
        self.load_index()

    def load_index(self):
        required_files = [
            WORD_VECTORIZER_FILE,
            CHAR_VECTORIZER_FILE,
            TFIDF_MATRIX_FILE,
            CHUNKS_INDEX_FILE
        ]

        for file_path in required_files:
            if not os.path.exists(file_path):
                raise FileNotFoundError(
                    f"{file_path} not found. First run: python 04_build_offline_index.py"
                )

        with open(
            WORD_VECTORIZER_FILE,
            "rb"
        ) as file:
            self.word_vectorizer = pickle.load(file)

        with open(
            CHAR_VECTORIZER_FILE,
            "rb"
        ) as file:
            self.char_vectorizer = pickle.load(file)

        with open(
            TFIDF_MATRIX_FILE,
            "rb"
        ) as file:
            self.tfidf_matrix = pickle.load(file)

        with open(
            CHUNKS_INDEX_FILE,
            "r",
            encoding="utf-8"
        ) as file:
            self.chunks_data = json.load(file)

        self.documents = []

        for item in self.chunks_data:
            if isinstance(item, dict):
                self.documents.append(
                    item.get("text", "")
                )
            else:
                self.documents.append(
                    str(item)
                )

        self.bm25_index = SimpleBM25(self.documents)

        print("Advanced Offline RAG loaded successfully")
        print("Total chunks:", len(self.documents))

    def enhance_query(self, query):
        query = query.strip()

        tokens = simple_tokenize(query)

        important_tokens = []

        for token in tokens:
            if token not in QUESTION_WORDS:
                important_tokens.append(token)

        enhanced_queries = []

        enhanced_queries.append(query)

        if important_tokens:
            enhanced_queries.append(
                " ".join(important_tokens)
            )

        for token in important_tokens:
            if token in CATEGORY_EXPANSIONS:
                expanded_query = " ".join(
                    CATEGORY_EXPANSIONS[token]
                )

                enhanced_queries.append(expanded_query)

        unique_queries = []

        for enhanced_query in enhanced_queries:
            enhanced_query = enhanced_query.strip()

            if enhanced_query and enhanced_query not in unique_queries:
                unique_queries.append(enhanced_query)

        return unique_queries

    def get_query_vector(self, query):
        word_query_vector = self.word_vectorizer.transform(
            [query]
        )

        char_query_vector = self.char_vectorizer.transform(
            [query]
        )

        combined_query_vector = hstack(
            [
                word_query_vector,
                char_query_vector
            ]
        ).tocsr()

        return combined_query_vector

    def tfidf_retrieval(self, query):
        query_vector = self.get_query_vector(query)

        scores = cosine_similarity(
            self.tfidf_matrix,
            query_vector
        ).flatten()

        return scores.tolist()

    def bm25_retrieval(self, query):
        scores = self.bm25_index.get_scores(query)

        return scores

    def hybrid_retrieval(self, query, top_k=8):
        enhanced_queries = self.enhance_query(query)

        final_scores = np.zeros(
            len(self.documents)
        )

        for enhanced_query in enhanced_queries:
            tfidf_scores = self.tfidf_retrieval(
                enhanced_query
            )

            bm25_scores = self.bm25_retrieval(
                enhanced_query
            )

            tfidf_scores = normalize_scores(
                tfidf_scores
            )

            bm25_scores = normalize_scores(
                bm25_scores
            )

            combined_scores = []

            for tfidf_score, bm25_score in zip(
                tfidf_scores,
                bm25_scores
            ):
                hybrid_score = (
                    0.65 * tfidf_score
                    +
                    0.35 * bm25_score
                )

                combined_scores.append(hybrid_score)

            final_scores = np.maximum(
                final_scores,
                np.array(combined_scores)
            )

        ranked_indices = np.argsort(
            final_scores
        )[::-1]

        results = []

        for index in ranked_indices:
            score = float(final_scores[index])

            if score <= 0:
                continue

            chunk_data = self.chunks_data[index]

            if isinstance(chunk_data, dict):
                chunk_id = chunk_data.get("chunk_id", index + 1)
                page = chunk_data.get("page", "unknown")
                text = chunk_data.get("text", "")
            else:
                chunk_id = index + 1
                page = "unknown"
                text = str(chunk_data)

            results.append(
                {
                    "chunk_id": chunk_id,
                    "page": page,
                    "text": text,
                    "score": score
                }
            )

            if len(results) >= top_k:
                break

        return results

    def compress_context(self, query, retrieved_chunks, max_sentences=8):
        query_terms = set(
            simple_tokenize(query)
        )

        sentence_items = []

        for chunk in retrieved_chunks:
            sentences = split_sentences(
                chunk["text"]
            )

            for sentence in sentences:
                sentence_terms = set(
                    simple_tokenize(sentence)
                )

                overlap = len(
                    query_terms.intersection(sentence_terms)
                )

                sentence_score = overlap + chunk["score"]

                if overlap > 0:
                    sentence_items.append(
                        {
                            "sentence": sentence,
                            "score": sentence_score,
                            "chunk_id": chunk["chunk_id"],
                            "page": chunk["page"]
                        }
                    )

        if not sentence_items:
            fallback_parts = []

            for chunk in retrieved_chunks[:3]:
                fallback_parts.append(
                    f"[Page {chunk['page']} | Chunk {chunk['chunk_id']}]\n"
                    f"{chunk['text'][:700]}"
                )

            return "\n\n".join(fallback_parts)

        sentence_items = sorted(
            sentence_items,
            key=lambda x: x["score"],
            reverse=True
        )

        selected_sentences = sentence_items[:max_sentences]

        context_parts = []

        for item in selected_sentences:
            context_parts.append(
                f"[Page {item['page']} | Chunk {item['chunk_id']}]\n"
                f"{item['sentence']}"
            )

        return "\n\n".join(context_parts)

    def grounding_gate(self, retrieved_chunks, minimum_score=0.08):
        if not retrieved_chunks:
            return {
                "passed": False,
                "reason": "No relevant chunks were retrieved."
            }

        best_score = retrieved_chunks[0]["score"]

        if best_score < minimum_score:
            return {
                "passed": False,
                "reason": "Retrieved evidence is too weak."
            }

        return {
            "passed": True,
            "reason": "Relevant evidence found."
        }

    def confidence_score(self, retrieved_chunks):
        if not retrieved_chunks:
            return 0.0

        scores = []

        for chunk in retrieved_chunks:
            scores.append(
                chunk["score"]
            )

        best_score = max(scores)

        top_scores = scores[:3]

        average_top_score = sum(top_scores) / len(top_scores)

        confidence = (
            0.7 * best_score
            +
            0.3 * average_top_score
        )

        confidence = min(
            confidence * 100,
            100
        )

        return round(confidence, 2)

    def generate_extractive_answer(self, compressed_context):
        if not compressed_context.strip():
            return "I could not find relevant information in the newspaper PDF."

        answer = (
            "Based on the retrieved newspaper content, these are the most relevant parts:\n\n"
            + compressed_context
        )

        return answer

    def hallucination_check(self, answer, compressed_context):
        if not answer.strip():
            return {
                "status": "warning",
                "message": "Empty answer."
            }

        if not compressed_context.strip():
            return {
                "status": "warning",
                "message": "No context was used."
            }

        return {
            "status": "safe",
            "message": "This is an extractive answer based only on retrieved newspaper text."
        }

    def ask(self, query, top_k=8):
        retrieved_chunks = self.hybrid_retrieval(
            query,
            top_k=top_k
        )

        gate = self.grounding_gate(
            retrieved_chunks
        )

        confidence = self.confidence_score(
            retrieved_chunks
        )

        if not gate["passed"]:
            return {
                "query": query,
                "answer": "I could not find strong evidence in the newspaper PDF.",
                "confidence": confidence,
                "grounding_gate": gate,
                "sources": retrieved_chunks,
                "compressed_context": "",
                "hallucination_check": {
                    "status": "safe",
                    "message": "No answer generated because evidence was weak."
                }
            }

        compressed_context = self.compress_context(
            query,
            retrieved_chunks
        )

        answer = self.generate_extractive_answer(
            compressed_context
        )

        hallucination = self.hallucination_check(
            answer,
            compressed_context
        )

        return {
            "query": query,
            "answer": answer,
            "confidence": confidence,
            "grounding_gate": gate,
            "sources": retrieved_chunks,
            "compressed_context": compressed_context,
            "hallucination_check": hallucination
        }


def main():
    rag = AdvancedOfflineRAG()

    print("\nADVANCED OFFLINE RAG READY")
    print("No HuggingFace. No Ollama. No LLM download.")
    print("Type exit to stop.")

    while True:
        query = input("\nAsk question: ")

        if query.lower() == "exit":
            break

        result = rag.ask(query)

        print("\n" + "=" * 80)
        print("ANSWER")
        print("=" * 80)
        print(result["answer"])

        print("\n" + "=" * 80)
        print("CONFIDENCE")
        print("=" * 80)
        print(str(result["confidence"]) + "%")

        print("\n" + "=" * 80)
        print("GROUNDING GATE")
        print("=" * 80)
        print(result["grounding_gate"])

        print("\n" + "=" * 80)
        print("HALLUCINATION CHECK")
        print("=" * 80)
        print(result["hallucination_check"])

        print("\n" + "=" * 80)
        print("SOURCES")
        print("=" * 80)

        for source in result["sources"]:
            print(
                f"Page {source['page']} | Chunk {source['chunk_id']} | Score {source['score']:.4f}"
            )


if __name__ == "__main__":
    main()