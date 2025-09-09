from sentence_transformers import SentenceTransformer
import os

MODEL_NAME = os.getenv("EMBEDDING_MODEL", "sentence-transformers/paraphrase-MiniLM-L6-v2")
model = SentenceTransformer(MODEL_NAME)
