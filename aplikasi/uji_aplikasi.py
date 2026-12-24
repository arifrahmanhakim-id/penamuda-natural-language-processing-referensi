"""Uji otomatis: python uji_aplikasi.py"""
import joblib
from streamlit.testing.v1 import AppTest
from inti import Pencari, jawab, susun

ULASAN = ["tempatnya nyaman dan makanannya enak", "sudah satu jam menunggu, pesanan tidak datang",
          "restoran ini buka sampai malam", "pelayan kasar dan nasinya basi"]
d = susun(joblib.load("model_sentimen.joblib"), ULASAN)
print(d[["datang", "kegentingan", "usulan", "ragu"]].to_string(index=False))
assert list(d.datang[:2]) == [2, 4]
cari = Pencari(ULASAN)
for t in ("apa keluhan tentang lama menunggu", "berapa harga saham hari ini"):
    isi, kutipan = jawab(t, d, cari); print(">", t, "\n ", isi, [int(i) for i in kutipan.datang])

h = AppTest.from_file("app.py", default_timeout=90).run()
assert not h.exception
h.chat_input[0].set_value("apa keluhan tentang kebersihan").run()
assert not h.exception; print("chat:", h.chat_message[2].markdown[0].value)
print({m.label: m.value for m in h.metric})
print("semua uji lolos")
