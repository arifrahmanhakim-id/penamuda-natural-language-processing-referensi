import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix

kolom = ["teks", "label"]
latih = pd.read_csv("../data/smsa_train_preprocess.tsv", sep="\t", header=None, names=kolom)
uji   = pd.read_csv("../data/smsa_valid_preprocess.tsv", sep="\t", header=None, names=kolom)

pipa = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                     LinearSVC(class_weight="balanced"))
pipa.fit(latih.teks, latih.label)
prediksi = pipa.predict(uji.teks)
print(classification_report(uji.label, prediksi, digits=3))
print(confusion_matrix(uji.label, prediksi, labels=["negative", "neutral", "positive"]))

# Fitur paling berpengaruh untuk setiap kelas
tfidf, svm = pipa.named_steps["tfidfvectorizer"], pipa.named_steps["linearsvc"]
fitur = tfidf.get_feature_names_out()
for k, kelas in enumerate(svm.classes_):
    teratas = np.argsort(-svm.coef_[k])[:6]
    print(f"{kelas:<9}:", ", ".join(fitur[teratas]))

for kalimat in ["pelayanannya ramah dan makanannya enak",
                "makanannya tidak enak dan mahal",
                "saya makan siang di warung itu kemarin"]:
    print(f"{pipa.predict([kalimat])[0]:<9} <- {kalimat}")
