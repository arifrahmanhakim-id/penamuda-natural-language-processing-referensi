"""Meja Ulasan. Jalankan dari folder ini: streamlit run app.py"""
import json, joblib, pandas as pd, streamlit as st
from pathlib import Path
from inti import Pencari, dampak, jawab, susun

FOLDER = Path(__file__).parent              # aplikasi dapat dijalankan dari folder mana pun
st.set_page_config("Meja Ulasan", ":material/forum:", layout="wide")

@st.cache_resource
def muat():
    return joblib.load(FOLDER / "model_sentimen.joblib"), json.loads((FOLDER / "model_sentimen.json").read_text())
model, kartu = muat()

@st.cache_resource(show_spinner="Memuat transformer")
def muat_transformer():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(Pencari.MODEL, device="cpu")

with st.sidebar:
    st.header("Sumber ulasan")
    berkas = st.file_uploader("CSV dengan kolom teks", type="csv")
    kapasitas = st.slider("Ulasan yang sempat dibalas hari ini", 5, 50, 15, 5)
    st.caption(f"Model versi {kartu['versi']}, F1-makro {str(kartu['f1_makro']).replace('.', ',')}. "
               "Berkas hanya diolah selama halaman terbuka.")

data = pd.read_csv(berkas or FOLDER / "contoh_ulasan.csv")
if "teks" not in data or data.teks.dropna().empty:
    st.error("Kolom teks tidak ditemukan atau kosong."); st.stop()
data = data.dropna(subset="teks").head(2000)
teks = data.teks.astype(str).str.slice(0, 2000).tolist()
putusan = data.putusan.tolist() if "putusan" in data else None
if st.session_state.get("asal") != teks:                    # berkas baru, antrean baru
    st.session_state.update(asal=teks, antrean=susun(model, teks, putusan), pesan=[],
                            pencari=Pencari(teks, muat_transformer()))
d = st.session_state.antrean

st.html("""<div style="background:linear-gradient(120deg,#7B1E2B,#4A4A4A);color:white;padding:26px 32px;border-radius:18px">
<div style="font-size:2.1rem;font-weight:700">Meja Ulasan</div>
<div style="opacity:.9">Ulasan yang paling perlu dibalas tampil lebih dahulu. Keputusan tetap di tangan petugas.</div></div>""")
a, b, c, e = st.columns(4)
a.metric("Ulasan masuk", len(d), border=True)
b.metric("Diduga negatif", int((d.usulan == "negatif").sum()), border=True)
c.metric("Model ragu", int(d.ragu.sum()), border=True, help="Keyakinan model di bawah 0,80")
sudah = e.empty()

antre, tanya, hasil = st.tabs([":material/priority_high: Antrean", ":material/chat: Tanya Ulasan",
                               ":material/monitoring: Dampak"])
with antre:
    baru = st.data_editor(d, hide_index=True, height=390, disabled=["datang", "ulasan", "kegentingan", "usulan", "ragu"],
        column_config={"datang": st.column_config.NumberColumn("No.", width=45),
            "ulasan": st.column_config.TextColumn("Ulasan", width=375),
            "kegentingan": st.column_config.ProgressColumn("Kegentingan", min_value=0, max_value=1, format="%.2f", width=120),
            "usulan": st.column_config.TextColumn("Usulan", width=70), "ragu": st.column_config.CheckboxColumn("Ragu", width=55),
            "putusan": st.column_config.SelectboxColumn("Putusan petugas", options=["negatif", "netral", "positif"], width=120)})
    sudah.metric("Diputuskan petugas", f"{baru.putusan.notna().sum()} dari {len(d)}", border=True)
    st.download_button("Unduh hasil", baru.to_csv(index=False), "putusan.csv", "text/csv", icon=":material/download:")

with tanya:
    kotak = st.container(height=430)
    IKON = {"assistant": ":material/forum:", "user": ":material/person:"}
    kotak.chat_message("assistant", avatar=IKON["assistant"]).write("Tanyakan isi ulasan. Setiap jawaban disertai kutipan.")
    contoh = st.pills("Contoh", ["Apa keluhan tentang pesanan yang lama?", "Apa pujian soal sambal?"], label_visibility="collapsed",
                      key=f"pil{len(st.session_state.pesan)}")
    if t := (st.chat_input("Tulis pertanyaan") or contoh):
        isi, kutipan = jawab(t, baru, st.session_state.pencari)
        st.session_state.pesan += [("user", t, None), ("assistant", isi, kutipan)]
    for siapa, isi, kutipan in st.session_state.pesan:
        with kotak.chat_message(siapa, avatar=IKON[siapa]):
            st.write(isi)
            for r in (kutipan.itertuples() if kutipan is not None else ()):
                st.text(f"[{r.datang}] {r.ulasan}")

with hasil:
    if baru.putusan.isna().any():
        st.info("Dampak dihitung setelah semua ulasan diputuskan petugas."); st.stop()
    h = dampak(baru, kapasitas)
    x, y, z = st.columns(3)
    x.metric("Negatif terjangkau, urut datang", h["urut datang"], border=True)
    y.metric("Negatif terjangkau, dengan aplikasi", h["aplikasi"], h["aplikasi"] - h["urut datang"], border=True)
    z.metric("Usulan diterima petugas", f"{h['diterima']:.0%}", border=True)
    st.bar_chart(pd.DataFrame({"Cara": ["Urut datang", "Dengan aplikasi"], "Ulasan negatif terjangkau":
        [h["urut datang"], h["aplikasi"]]}), x="Cara", y="Ulasan negatif terjangkau", horizontal=True, height=200, color="#7B1E2B")
    st.caption("Dihitung dari putusan petugas, bukan dari usulan model.")
