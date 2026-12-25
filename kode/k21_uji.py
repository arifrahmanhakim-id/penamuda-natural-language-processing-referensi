from fastapi.testclient import TestClient
from layanan import app

KASUS = [("makanannya enak sekali dan pelayanan ramah", "positive"),
         ("pelayanan lambat, makanan dingin, kecewa", "negative")]
with TestClient(app) as c:
    r = c.get("/sehat"); assert r.status_code == 200; print("sehat    ", r.json())
    for teks, harap in KASUS:
        r = c.post("/sentimen", json={"teks": teks}); d = r.json()
        assert r.status_code == 200 and d["label"] == harap
        d.pop("waktu_ms"); print("sentimen ", d)
    for nama, isi in [("kosong", {"teks": ""}), ("spasi", {"teks": "   "}),
                      ("panjang", {"teks": "a" * 3000}),
                      ("salah kunci", {"text": "halo"})]:
        r = c.post("/sentimen", json=isi); assert r.status_code == 422
        print(f"{nama:<12}-> {r.status_code}")
print("semua uji lolos")
