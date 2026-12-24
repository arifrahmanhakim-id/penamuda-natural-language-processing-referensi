"""Bab 12: susunan contoh, kalimat perintah, dan nama label pada klasifikasi dengan prompt."""
import itertools, time, numpy as np, torch
from sklearn.metrics import f1_score
from slm import SLM
from data_smsa import latih, uji
torch.set_num_threads(2); s = SLM(); K = ["negatif", "netral", "positif"]; E = ["negative", "neutral", "positive"]
U = np.array([(t, l) for l in E for t in uji[uji.label == l].teks[:20]], dtype=object); y = [E.index(l) for l in U[:, 1]]
def jalan(perintah, contoh=(), label=K, akhir="Sentimen:"):
    P = [int(np.argmax(s.logprob(perintah + "\n\n" + "".join(f"Ulasan: {t}\n{akhir} {l}\n\n" for t, l in contoh) + f"Ulasan: {t[:300]}\n{akhir}", label))) for t in U[:, 0]]
    return f"akurasi={np.mean(np.array(P)==y):.3f} F1={f1_score(y, P, average='macro'):.3f} tebakan={np.bincount(P, minlength=3).tolist()}"
dasar = "Tentukan sentimen ulasan berikut. Jawab dengan satu kata, yaitu negatif, netral, atau positif."
print("[1] Kalimat perintah, tanpa contoh")
for nm, p, l in (("dasar", dasar, K), ("urutan label dibalik", dasar.replace("negatif, netral, atau positif", "positif, netral, atau negatif"), K), ("peran", "Anda adalah analis ulasan pelanggan. " + dasar, K),
  ("dengan batasan", dasar + " Netral berarti kalimat hanya memuat keterangan tanpa pendapat.", K), ("bahasa Inggris", "Classify the sentiment of the following Indonesian review. Answer with one word: negative, neutral, or positive.", E)):
    t = time.time(); print(f"{nm:<22}{jalan(p, label=l)} {(time.time()-t)/60:.2f} dtk per ulasan", flush=True)
print("[2] Enam susunan tiga contoh yang sama")
C = [(latih[(latih.label == l) & (latih.teks.str.len() < 90)].teks.iloc[3], k) for l, k in zip(E, K)]
for q in itertools.permutations(range(3)): print("-".join(K[i][:3] for i in q), jalan(dasar, [C[i] for i in q]), flush=True)
