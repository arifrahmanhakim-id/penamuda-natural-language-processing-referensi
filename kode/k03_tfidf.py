from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
np.set_printoptions(precision=3, suppress=True)

dokumen = ["kucing makan ikan",
           "anjing makan daging",
           "kucing dan anjing bermain"]
vektorisasi = TfidfVectorizer()            # idf terhaluskan + normalisasi L2
X = vektorisasi.fit_transform(dokumen)

print("Kosakata:", vektorisasi.get_feature_names_out())
print("IDF     :", vektorisasi.idf_)
print("Matriks TF-IDF:\n", X.toarray())
print("Kemiripan kosinus antardokumen:\n", cosine_similarity(X))

kueri = vektorisasi.transform(["kucing makan"])
skor = cosine_similarity(kueri, X)[0]
for i in np.argsort(-skor):
    print(f"{skor[i]:.3f}  {dokumen[i]}")
