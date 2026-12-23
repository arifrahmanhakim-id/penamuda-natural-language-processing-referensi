import json, hashlib, platform, joblib, sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from data_smsa import latih, uji

m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                  LogisticRegression(C=10, max_iter=2000, class_weight="balanced"))
m.fit(latih.teks, latih.label); p = m.predict(uji.teks)
joblib.dump(m, "model_sentimen.joblib", compress=3)
sidik = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()[:12]
kartu = {"nama": "sentimen-smsa", "versi": "1.0.0",
         "data_latih": sidik("../data/smsa_train_preprocess.tsv"),
         "python": platform.python_version(), "scikit-learn": sklearn.__version__,
         "akurasi": round(accuracy_score(uji.label, p), 3),
         "f1_makro": round(f1_score(uji.label, p, average="macro"), 3)}
json.dump(kartu, open("model_sentimen.json", "w"), indent=1)
print(json.dumps(kartu, indent=1))
