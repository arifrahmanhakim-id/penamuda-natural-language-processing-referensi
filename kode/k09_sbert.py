from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

NAMA = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
model = SentenceTransformer(NAMA)
acuan = "Makanannya enak sekali"
pembanding = ["Hidangannya sangat lezat",
              "Makanannya tidak enak",
              "Harga saham naik tajam"]

E = model.encode([acuan] + pembanding, normalize_embeddings=True)
print("Dimensi embedding:", E.shape[1])
tfidf = TfidfVectorizer().fit([acuan] + pembanding)
T = tfidf.transform([acuan] + pembanding)
for i, kal in enumerate(pembanding, start=1):
    print(f"{kal:<26} embedding={E[0] @ E[i]:.3f}  "
          f"tfidf={cosine_similarity(T[0], T[i])[0, 0]:.3f}")
