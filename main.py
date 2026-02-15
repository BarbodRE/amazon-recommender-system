# main.py

from src.content_model import build_tfidf
from src.cf_model import compute_item_similarity
from src.svd_model import train_svd
from src.evaluation import precision_recall_at_k

print("Project structure is ready.")
