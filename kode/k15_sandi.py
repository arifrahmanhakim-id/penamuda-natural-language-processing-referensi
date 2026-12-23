"""Menyandikan ulasan SmSA dan menyimpannya. Dijalankan dalam proses
terpisah karena PyTorch dan FAISS dapat bentrok di macOS."""
import numpy as np
from sentence_transformers import SentenceTransformer
from data_smsa import latih, uji

m = SentenceTransformer("sentence-transformers/"
                        "paraphrase-multilingual-MiniLM-L12-v2")
f = lambda t: m.encode(t.tolist(), normalize_embeddings=True,
                       batch_size=64).astype("float32")
np.savez("emb_smsa.npz", X=f(latih.teks), Q=f(uji.teks))
