# src/content_model.py

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def build_tfidf(texts):
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(texts)
    return vectorizer, tfidf_matrix


def content_recommend(asin_idx, tfidf_matrix, top_k=5):
    cosine_sim = cosine_similarity(
        tfidf_matrix[asin_idx],
        tfidf_matrix
    ).flatten()

    similar_indices = cosine_sim.argsort()[-top_k-1:-1][::-1]

    return similar_indices
