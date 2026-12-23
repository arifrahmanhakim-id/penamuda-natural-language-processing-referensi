import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score

kolom = ["teks", "label"]
latih = pd.read_csv("../data/smsa_train_preprocess.tsv", sep="\t", header=None, names=kolom)
uji   = pd.read_csv("../data/smsa_valid_preprocess.tsv", sep="\t", header=None, names=kolom)

model = {
    "Naive Bayes":           MultinomialNB(),
    "Regresi Logistik":      LogisticRegression(max_iter=2000),
    "SVM Linear":            LinearSVC(),
    "Regresi Logistik (bb)": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "SVM Linear (bb)":       LinearSVC(class_weight="balanced"),
}
for nama, klasifikator in model.items():
    pipa = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        klasifikator)
    pipa.fit(latih.teks, latih.label)
    prediksi = pipa.predict(uji.teks)
    print(f"{nama:<22} akurasi={accuracy_score(uji.label, prediksi):.3f}  "
          f"F1-makro={f1_score(uji.label, prediksi, average='macro'):.3f}")
