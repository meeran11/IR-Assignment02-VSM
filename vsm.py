import argparse
import json
import math
import os
import re
import sys

import spacy

nlp = spacy.load("en_core_web_sm")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
INDEXES_DIR = os.path.join(BASE_DIR, "indexes")
SPEECHES_DIR = os.path.join(DATA_DIR, "speeches")
ALPHA = 0.0


def ensure_indexes_dir():
    os.makedirs(INDEXES_DIR, exist_ok=True)


def save_json(filename, data):
    path = os.path.join(INDEXES_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def load_json(filename):
    path = os.path.join(INDEXES_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_stopwords():
    path = os.path.join(DATA_DIR, "stopwords.txt")
    stopwords = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            stopwords.add(line.strip().lower())
    return stopwords


def case_folding(text):
    return text.lower()


def tokenize(text):
    return re.findall(r"\b[a-z0-9]+\b", text)


def remove_stopwords(tokens, stopwords):
    return [t for t in tokens if t not in stopwords]


def lemmatize(tokens):
    doc = nlp(" ".join(tokens))
    return [token.lemma_ for token in doc if token.lemma_.strip()]


def preprocess_pipeline(text, stopwords):
    text = case_folding(text)
    tokens = tokenize(text)
    tokens = remove_stopwords(tokens, stopwords)
    return lemmatize(tokens)


def sort_files_by_number(files):
    def extract_number(filename):
        match = re.search(r"\d+", filename)
        return int(match.group()) if match else 0

    return sorted(files, key=extract_number)


def list_speech_files():
    files = os.listdir(SPEECHES_DIR)
    return sort_files_by_number(files)


def build_positional_index(save=True):
    stopwords = load_stopwords()
    positional_index = {}
    files = list_speech_files()

    for doc_id, fname in enumerate(files):
        path = os.path.join(SPEECHES_DIR, fname)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()

        tokens = preprocess_pipeline(text, stopwords)
        for position, term in enumerate(tokens):
            if term not in positional_index:
                positional_index[term] = {}
            if str(doc_id) not in positional_index[term]:
                positional_index[term][str(doc_id)] = []
            positional_index[term][str(doc_id)].append(position)

    for term, posting in positional_index.items():
        for doc_id, positions in posting.items():
            positional_index[term][doc_id] = sorted(positions)
        positional_index[term] = dict(sorted(posting.items(), key=lambda x: int(x[0])))

    positional_index = dict(sorted(positional_index.items()))
    if save:
        save_json("positional_index.json", positional_index)
    return positional_index


def build_inverted_index(save=True):
    stopwords = load_stopwords()
    inverted_index = {}
    files = list_speech_files()

    for doc_id, fname in enumerate(files):
        path = os.path.join(SPEECHES_DIR, fname)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()

        tokens = preprocess_pipeline(text, stopwords)
        unique_tokens = set(tokens)

        for term in unique_tokens:
            inverted_index.setdefault(term, []).append(str(doc_id))

    for term in inverted_index:
        inverted_index[term] = sorted(inverted_index[term], key=int)

    inverted_index = dict(sorted(inverted_index.items()))
    if save:
        save_json("inverted_index.json", inverted_index)
    return inverted_index


def compute_df(save=True):
    inverted_index = load_json("inverted_index.json")
    df = {term: len(postings) for term, postings in inverted_index.items()}
    if save:
        save_json("df.json", df)
    return df


def compute_idf(total_docs=None, save=True):
    df = load_json("df.json")
    if total_docs is None:
        total_docs = len(list_speech_files())

    idf = {}
    for term, df_val in df.items():
        if df_val <= 0:
            idf[term] = 0.0
        else:
            idf[term] = math.log(total_docs / df_val)

    if save:
        save_json("idf.json", idf)
    return idf


def compute_tf(save=True):
    positional_index = load_json("positional_index.json")
    tf = {}

    for term, postings in positional_index.items():
        for doc_id, positions in postings.items():
            tf.setdefault(doc_id, {})[term] = len(positions)

    tf = dict(sorted(tf.items(), key=lambda x: int(x[0])))
    if save:
        save_json("tf.json", tf)
    return tf


def compute_tfidf(save=True):
    tf = load_json("tf.json")
    idf = load_json("idf.json")
    tfidf = {}

    for doc_id, term_counts in tf.items():
        tfidf_doc = {}
        for term, count in term_counts.items():
            if term in idf:
                tfidf_doc[term] = count * idf[term]
        tfidf[doc_id] = tfidf_doc

    tfidf = dict(sorted(tfidf.items(), key=lambda x: int(x[0])))
    if save:
        save_json("tfidf.json", tfidf)
    return tfidf


def create_vocabulary(save=True):
    stopwords = load_stopwords()
    vocab = set()

    for fname in list_speech_files():
        path = os.path.join(SPEECHES_DIR, fname)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        lemmas = preprocess_pipeline(text, stopwords)
        vocab.update(lemmas)

    vocab_list = sorted(vocab)
    if save:
        save_json("vocabulary.json", vocab_list)
    return vocab_list


def build_all_indexes():
    ensure_indexes_dir()
    print("Building positional index...")
    build_positional_index()
    print("Building inverted index...")
    build_inverted_index()
    print("Computing document frequencies...")
    compute_df()
    print("Computing inverse document frequencies...")
    compute_idf()
    print("Computing term frequencies...")
    compute_tf()
    print("Computing TF-IDF...")
    compute_tfidf()
    print("Creating vocabulary list...")
    create_vocabulary()
    print("All indexes generated in:", INDEXES_DIR)


def load_all_indexes():
    tfidf = load_json("tfidf.json")
    idf = load_json("idf.json")
    inverted_idx = load_json("inverted_index.json")

    # Normalize doc IDs to strings for consistency with TF-IDF keys
    normalized_inverted = {}
    for term, postings in inverted_idx.items():
        normalized_inverted[term] = sorted([str(doc_id) for doc_id in postings], key=int)
    inverted_idx = normalized_inverted

    files = list_speech_files()
    doc_names = {str(i): fname for i, fname in enumerate(files)}
    return tfidf, idf, inverted_idx, doc_names


def build_query_vector(query_terms, idf):
    query_tf = {}
    for term in query_terms:
        query_tf[term] = query_tf.get(term, 0) + 1

    query_vector = {}
    for term, count in query_tf.items():
        if term in idf:
            query_vector[term] = count * idf[term]
    return query_vector


def cosine_similarity(query_vector, doc_vec):
    dot_product = sum(query_vector[term] * doc_vec.get(term, 0) for term in query_vector)
    if dot_product == 0.0:
        return 0.0

    norm_q = math.sqrt(sum(value * value for value in query_vector.values()))
    norm_d = math.sqrt(sum(value * value for value in doc_vec.values()))
    if norm_q == 0.0 or norm_d == 0.0:
        return 0.0
    return dot_product / (norm_q * norm_d)


def get_candidate_docs(query_terms, inverted_idx):
    candidates = set()
    for term in query_terms:
        if term in inverted_idx:
            candidates.update(str(doc_id) for doc_id in inverted_idx[term])
    return candidates


def retrieve(raw_query, tfidf, idf, inverted_idx, doc_names, alpha=ALPHA, topk=None):
    stopwords = load_stopwords()
    query_terms = preprocess_pipeline(raw_query, stopwords)
    if len(query_terms) == 0:
        return []

    query_vec = build_query_vector(query_terms, idf)
    if len(query_vec) == 0:
        return []

    candidates = get_candidate_docs(query_terms, inverted_idx)
    if len(candidates) == 0:
        return []

    scores = []
    for doc_id in candidates:
        doc_vec = tfidf.get(doc_id, {})
        score = cosine_similarity(query_vec, doc_vec)
        if score >= alpha:
            filename = doc_names.get(doc_id, f"doc_{doc_id}")
            scores.append((doc_id, filename, score))

    scores.sort(key=lambda x: (-x[2], int(x[0])))
    if topk is not None:
        scores = scores[:topk]
    return scores


def print_results(query, results):
    print("  Query : " + query)
    if not results:
        print("  No documents retrieved.\n")
        return

    print("  Rank   Score      Doc ID   Filename")
    print("  " + "-" * 56)
    for rank, (_, filename, score) in enumerate(results, start=1):
        print(f"  {rank:<6} {score:<10.6f} {results[rank-1][0]:<8} {filename}")
    print()


def process_queries_file(path, tfidf, idf, inverted_idx, doc_names, alpha, topk):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            query = line.strip()
            if not query:
                continue
            results = retrieve(query, tfidf, idf, inverted_idx, doc_names, alpha=alpha, topk=topk)
            print_results(query, results)


def main():
    parser = argparse.ArgumentParser(description="VSM all-in-one indexer and query processor")
    parser.add_argument("--build", action="store_true", help="Build all index files from speech corpus")
    parser.add_argument("--query", type=str, help="Run a single query")
    parser.add_argument("--query-file", type=str, help="Run queries from a text file, one per line")
    parser.add_argument("--alpha", type=float, default=ALPHA, help="Cosine similarity threshold for retrieval")
    parser.add_argument("--topk", type=int, default=None, help="Return top-k documents")
    args = parser.parse_args()

    ensure_indexes_dir()

    if args.build:
        build_all_indexes()

    tfidf, idf, inverted_idx, doc_names = load_all_indexes()
    print("Loaded indexes from", INDEXES_DIR)
    print("Corpus size :", len(doc_names), "documents")
    print("Vocabulary  :", len(idf), "terms")
    print("Alpha (threshold):", args.alpha)

    if args.query:
        results = retrieve(args.query, tfidf, idf, inverted_idx, doc_names, alpha=args.alpha, topk=args.topk)
        print_results(args.query, results)
        return

    if args.query_file:
        process_queries_file(args.query_file, tfidf, idf, inverted_idx, doc_names, args.alpha, args.topk)
        return

    print("   Type 'exit' to stop.")
    while True:
        raw_query = input("  Enter query: ").strip()
        if raw_query.lower() == "exit":
            print("Exiting...")
            break
        if raw_query == "":
            continue
        results = retrieve(raw_query, tfidf, idf, inverted_idx, doc_names, alpha=args.alpha, topk=args.topk)
        print_results(raw_query, results)


if __name__ == "__main__":
    main()
