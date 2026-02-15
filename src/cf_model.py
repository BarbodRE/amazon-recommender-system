# src/cf_model.py

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def compute_item_similarity(interaction_matrix):
    return cosine_similarity(interaction_matrix.T)


def cf_recommend(item_idx, similarity_matrix, top_k=5):
    scores = similarity_matrix[item_idx]
    top_indices = np.argsort(scores)[-top_k-1:-1][::-1]
    return top_indices
