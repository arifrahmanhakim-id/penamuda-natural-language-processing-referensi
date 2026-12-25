import ast, json, operator, re, sys, time
from slm import SLM
from rag_sederhana import baca_kalimat, Retriever

OP = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
      ast.Div: operator.truediv}
def hitung(ungkapan):
    """Kalkulator aman: hanya angka dan + - * / ( )."""
    def f(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OP:
            return OP[type(n.op)](f(n.left), f(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -f(n.operand)
        raise ValueError("ungkapan tidak diizinkan")
    return f(ast.parse(ungkapan, mode="eval").body)

ret = Retriever(baca_kalimat("../data/panduan_akademik_fiktif.txt"))
ALAT = {"cari_dokumen": lambda kueri: ret.cari(kueri, k=2)[0]["teks"],
        "hitung": hitung}
SISTEM = """Pilih satu alat untuk menjawab pertanyaan. Balas hanya dengan satu baris JSON.
Alat:
- cari_dokumen(kueri): mencari aturan akademik kampus
- hitung(ungkapan): menghitung ungkapan aritmetika
- tidak_ada(): sapaan atau obrolan yang tidak memerlukan alat
Contoh:
Berapa 15 dikali 4? -> {"alat": "hitung", "argumen": "15*4"}
Apa syarat cuti? -> {"alat": "cari_dokumen", "argumen": "syarat cuti"}
Halo -> {"alat": "tidak_ada", "argumen": ""}"""
UJI = [("Berapa lama sidang skripsi?", "cari_dokumen", None), ("Berapa 24 ditambah 18?", "hitung", 42),
 ("Terima kasih banyak ya!", "tidak_ada", None), ("Kapan wisuda diadakan?", "cari_dokumen", None),
 ("Hitung 144 dikurangi 110", "hitung", 34), ("Selamat pagi", "tidak_ada", None),
 ("Berapa kali boleh cuti kuliah?", "cari_dokumen", None), ("Berapa hasil 3,5 dikali 20?", "hitung", 70),
 ("Apa sanksi plagiarisme?", "cari_dokumen", None), ("Berapa (90 + 30) dibagi 4?", "hitung", 30),
 ("Kamu siapa?", "tidak_ada", None), ("Berapa minimal SKS untuk skripsi?", "cari_dokumen", None),
 ("Jika 8 bimbingan dibagi 4 bulan, berapa per bulan?", "hitung", 2),
 ("Sampai jumpa lagi", "tidak_ada", None), ("Berapa persen kehadiran minimal untuk ikut UAS?", "cari_dokumen", None),
 ("Kurang berapa SKS dari 144 kalau sudah lulus 96?", "hitung", 48)]

def urai(t):
    m = re.search(r"\{.*?\}", t, re.S)
    try: d = json.loads(m[0]); return d["alat"], str(d.get("argumen", ""))
    except Exception: return None, t

for nama in [a for a in sys.argv[1:] if a.endswith("Instruct")] or ["Qwen/Qwen2.5-1.5B-Instruct"]:
    m = SLM(nama); sah = alat = arg = n = 0; t0 = time.time(); print("==", nama)
    for q, a, h in UJI:
        x, g = urai(m.tulis([{"role": "system", "content": SISTEM},
                             {"role": "user", "content": q}], 40))
        sah += x in (*ALAT, "tidak_ada"); alat += x == a
        hasil = None
        if x == "hitung":
            try: hasil = hitung(g)
            except Exception as e: hasil = f"galat ({e})"
        if h is not None: n += 1; arg += x == a and hasil == h
        print(f"  {'ok ' if x == a else 'SALAH'} {q[:29]:<29} -> {x}({g[:22]})",
              f"= {hasil}" if hasil is not None else "", flush=True)
    print(f"format sah {sah}/{len(UJI)}, alat tepat {alat}/{len(UJI)}, "
          f"hasil hitung tepat {arg}/{n}, {(time.time()-t0)/len(UJI):.1f} dtk")
