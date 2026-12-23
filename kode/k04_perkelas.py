"""F1 setiap kelas untuk tabel perbandingan klasifikator, beserta garis dasar kelas mayoritas."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from data_smsa import latih, uji

K = ["negative", "neutral", "positive"]
v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
X, U = v.fit_transform(latih.teks), v.transform(uji.teks)
print("bagian kelas data latih:", latih.label.value_counts(normalize=True).round(3).to_dict())
def lapor(nama, p):
    f = f1_score(uji.label, p, labels=K, average=None, zero_division=0)
    print(f"{nama:<22} akurasi={accuracy_score(uji.label, p):.3f}  " + "  ".join(f"{k}={x:.3f}" for k, x in zip(K, f)) + f"  makro={f.mean():.3f}")
lapor("Selalu positif", ["positive"] * len(uji))
for nama, m in {"Naive Bayes": MultinomialNB(), "Regresi Logistik": LogisticRegression(max_iter=2000), "SVM Linear": LinearSVC(),
                "Regresi Logistik (bb)": LogisticRegression(max_iter=2000, class_weight="balanced"),
                "SVM Linear (bb)": LinearSVC(class_weight="balanced")}.items():
    p = m.fit(X, latih.label).predict(U); lapor(nama, p)
    if nama == "Naive Bayes":
        print(f"   netral: presisi={precision_score(uji.label, p, labels=['neutral'], average=None)[0]:.3f} recall={recall_score(uji.label, p, labels=['neutral'], average=None)[0]:.3f}")
