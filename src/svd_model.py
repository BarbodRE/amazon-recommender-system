# src/svd_model.py

from sklearn.decomposition import TruncatedSVD
import numpy as np

def train_svd(interaction_matrix, n_components=50):
    svd = TruncatedSVD(n_components=n_components)
    item_embeddings = svd.fit_transform(interaction_matrix.T)
    return svd, item_embeddings


def svd_recommend(item_idx, item_embeddings, top_k=5):
    item_vector = item_embeddings[item_idx]
    scores = item_embeddings @ item_vector
    top_indices = np.argsort(scores)[-top_k-1:-1][::-1]
    return top_indices
