# src/evaluation.py

def precision_recall_at_k(recommended, relevant, k):
    recommended = recommended[:k]
    hit = len(set(recommended) & set(relevant))

    precision = hit / k
    recall = hit / len(relevant) if relevant else 0

    return precision, recall
