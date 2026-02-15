# src/hybrid_model.py

import numpy as np

def hybrid_scores(scores_a, scores_b, alpha=0.8):
    return alpha * scores_a + (1 - alpha) * scores_b
