# Natural Language Processing

Kode, notebook, data, dan soal latihan untuk buku referensi **Natural Language Processing, Pemrosesan Bahasa Alami dari Prapemrosesan Teks hingga Retrieval-Augmented Generation** karya Arif Rahman Hakim (Penamuda Media, Januari 2027).

Semua keluaran program yang tercetak di dalam buku berasal dari kode di repositori ini. Contohnya memakai bahasa Indonesia dan beberapa bahasa daerah.

## Isi repositori

| Folder | Isi |
|---|---|
| `notebook/` | Satu notebook untuk setiap bab, dapat dibuka di Jupyter atau Google Colab |
| `notebook/praktikum/` | Dua belas lembar praktikum dengan tes awal, percobaan dasar, dan tiga tugas, serta satu praktikum proyek aplikasi Meja Ulasan |
| `kode/` | Program Python `k01_*.py` sampai `k21_*.py`, bernomor menurut bab. Berkas `hasil_*.txt` memuat keluarannya |
| `data/` | Data dan dokumen yang dipakai dalam percobaan |
| `aplikasi/` | Meja Ulasan, aplikasi web Streamlit dengan antrean prioritas, chatbot, dan dasbor dampak |
| `soal/` | Soal latihan setiap bab (PDF) |
| `presentasi/` | Presentasi setiap bab |
| `referensi/` | Daftar pustaka dalam format RIS dan teks IEEE |

## Mulai cepat

Python 3.12 dianjurkan karena versi itulah yang dipakai untuk menghasilkan keluaran di buku.

```bash
git clone https://github.com/arifrahmanhakim-id/penamuda-natural-language-processing-referensi.git
cd penamuda-natural-language-processing-referensi
python -m venv nlp-env
source nlp-env/bin/activate        # Windows: nlp-env\Scripts\activate
pip install -r requirements.txt
cd kode
python k03_tfidf.py
```

Program dijalankan dari folder `kode/`. Tanpa memasang apa pun, notebook dapat dibuka langsung di Google Colab melalui tautan pada tabel berikut.

## Aplikasi Meja Ulasan

Aplikasi dari Bab 21 dipasang di lingkungan tersendiri karena versi pustakanya berbeda.

```bash
python -m venv aplikasi-env
source aplikasi-env/bin/activate    # Windows: aplikasi-env\Scripts\activate
pip install -r aplikasi/requirements.txt
streamlit run aplikasi/app.py
```

Uji otomatis dan evaluasinya dijalankan dari folder `aplikasi/` dengan `python uji_aplikasi.py` dan `python evaluasi.py`. Ulasan pada `contoh_ulasan.csv` adalah rekaan.

## Bab dan berkasnya

| Bab | Judul | Notebook | Program |
|---|---|---|---|
| 1 | Bahasa Alami dan Komputasi | [Jupyter](notebook/bab01_bahasa_alami_dan_komputasi.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-natural-language-processing-referensi/blob/main/notebook/bab01_bahasa_alami_dan_komputasi.ipynb) | [`k01_korpus.py`](kode/k01_korpus.py), [`k01_zipf.py`](kode/k01_zipf.py), [`k01_entropi.py`](kode/k01_entropi.py), [`k01_ranah.py`](kode/k01_ranah.py), [`k01_lanjut.py`](kode/k01_lanjut.py) |
| 2 | Penyiapan dan Normalisasi Teks | [Jupyter](notebook/bab02_penyiapan_dan_normalisasi_teks.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-natural-language-processing-referensi/blob/main/notebook/bab02_penyiapan_dan_normalisasi_teks.ipynb) | [`k02_praproses.py`](kode/k02_praproses.py), [`k02_jarak.py`](kode/k02_jarak.py), [`k02_ablasi.py`](kode/k02_ablasi.py), [`k02_bahasa.py`](kode/k02_bahasa.py), [`k02_lanjut.py`](kode/k02_lanjut.py) |
| 3 | Representasi Teks dan Temu Kembali | [Jupyter](notebook/bab03_representasi_teks_dan_temu_kembali.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-natural-language-processing-referensi/blob/main/notebook/bab03_representasi_teks_dan_temu_kembali.ipynb) | [`k03_sparsitas.py`](kode/k03_sparsitas.py), [`k03_tfidf.py`](kode/k03_tfidf.py), [`k03_indeks.py`](kode/k03_indeks.py), [`k03_minhash.py`](kode/k03_minhash.py), [`k03_ketik.py`](kode/k03_ketik.py), [`k03_lanjut.py`](kode/k03_lanjut.py) |
| 4 | Klasifikasi Teks | [Jupyter](notebook/bab04_klasifikasi_teks.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-natural-language-processing-referensi/blob/main/notebook/bab04_klasifikasi_teks.ipynb) | [`k04_klasifikasi.py`](kode/k04_klasifikasi.py), [`k04_laporan.py`](kode/k04_laporan.py), [`k04_perkelas.py`](kode/k04_perkelas.py), [`k04_gradien.py`](kode/k04_gradien.py), [`k04_uji.py`](kode/k04_uji.py), [`k04_kurva.py`](kode/k04_kurva.py), [`k04_tafsir.py`](kode/k04_tafsir.py), [`k04_lanjut.py`](kode/k04_lanjut.py) |
| 5 | Pemodelan Topik dan Pengelompokan | [Jupyter](notebook/bab05_pemodelan_topik_dan_pengelompokan.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-natural-language-processing-referensi/blob/main/notebook/bab05_pemodelan_topik_dan_pengelompokan.ipynb) | [`k05_topik.py`](kode/k05_topik.py), [`k05_neural.py`](kode/k05_neural.py), [`k05_lanjut.py`](kode/k05_lanjut.py) |
| 6 | Pelabelan Urutan | [Jupyter](notebook/bab06_pelabelan_urutan.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-natural-language-processing-referensi/blob/main/notebook/bab06_pelabelan_urutan.ipynb) | [`k06_hmm.py`](kode/k06_hmm.py), [`k06_crf.py`](kode/k06_crf.py), [`k06_ablasi.py`](kode/k06_ablasi.py), [`k06_lanjut.py`](kode/k06_lanjut.py) |
| 7 | Sintaksis dan Ekstraksi Informasi | [Jupyter](notebook/bab07_sintaksis_dan_ekstraksi_informasi.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-natural-language-processing-referensi/blob/main/notebook/bab07_sintaksis_dan_ekstraksi_informasi.ipynb) | [`k07_cky.py`](kode/k07_cky.py), [`k07_dependensi.py`](kode/k07_dependensi.py), [`k07_relasi.py`](kode/k07_relasi.py), [`k07_lanjut.py`](kode/k07_lanjut.py) |
| 8 | Model Bahasa dan Jaringan Sekuensial | [Jupyter](notebook/bab08_model_bahasa_dan_jaringan_sekuensial.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-natural-language-processing-referensi/blob/main/notebook/bab08_model_bahasa_dan_jaringan_sekuensial.ipynb) | [`k08_bigram.py`](kode/k08_bigram.py), [`k08_ngram.py`](kode/k08_ngram.py), [`k08_lstm.py`](kode/k08_lstm.py), [`k08_lenyap.py`](kode/k08_lenyap.py), [`k08_gradien.py`](kode/k08_gradien.py), [`k08_lanjut.py`](kode/k08_lanjut.py) |
| 9 | Embedding dan Transformer | [Jupyter](notebook/bab09_embedding_dan_transformer.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-natural-language-processing-referensi/blob/main/notebook/bab09_embedding_dan_transformer.ipynb) | [`k09_tokenisasi.py`](kode/k09_tokenisasi.py), [`k09_bpe.py`](kode/k09_bpe.py), [`k09_tokenizer.py`](kode/k09_tokenizer.py), [`k09_word2vec.py`](kode/k09_word2vec.py), [`k09_attention.py`](kode/k09_attention.py), [`k09_konteks.py`](kode/k09_konteks.py), [`k09_sbert.py`](kode/k09_sbert.py), [`k09_posisi.py`](kode/k09_posisi.py), [`k09_lanjut.py`](kode/k09_lanjut.py) |
| 10 | Penerjemahan dan Peringkasan | [Jupyter](notebook/bab10_penerjemahan_dan_peringkasan.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-natural-language-processing-referensi/blob/main/notebook/bab10_penerjemahan_dan_peringkasan.ipynb) | [`k10_terjemah.py`](kode/k10_terjemah.py), [`k10_textrank.py`](kode/k10_textrank.py), [`k10_nusax.py`](kode/k10_nusax.py), [`k10_lanjut.py`](kode/k10_lanjut.py) |
| 11 | Penyesuaian Model Pra-latih | [Jupyter](notebook/bab11_penyesuaian_model_pra_latih.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-natural-language-processing-referensi/blob/main/notebook/bab11_penyesuaian_model_pra_latih.ipynb) | [`k11_fitur.py`](kode/k11_fitur.py), [`k11_finetune.py`](kode/k11_finetune.py), [`k11_daerah.py`](kode/k11_daerah.py), [`k11_lanjut.py`](kode/k11_lanjut.py) |
| 12 | Model Bahasa Besar dan Prompting | [Jupyter](notebook/bab12_model_bahasa_besar_dan_prompting.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-natural-language-processing-referensi/blob/main/notebook/bab12_model_bahasa_besar_dan_prompting.ipynb) | [`k12_zeroshot.py`](kode/k12_zeroshot.py), [`k12_rantai.py`](kode/k12_rantai.py), [`k12_dpo.py`](kode/k12_dpo.py), [`k12_struktur.py`](kode/k12_struktur.py), [`k12_lanjut.py`](kode/k12_lanjut.py) |
| 13 | Small Language Models | [Jupyter](notebook/bab13_small_language_models.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-natural-language-processing-referensi/blob/main/notebook/bab13_small_language_models.ipynb) | [`k13_slm.py`](kode/k13_slm.py), [`k13_kuantisasi.py`](kode/k13_kuantisasi.py), [`k13_spekulatif.py`](kode/k13_spekulatif.py), [`k13_lanjut.py`](kode/k13_lanjut.py) |
| 14 | Arsitektur RAG | [Jupyter](notebook/bab14_arsitektur_rag.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-natural-language-processing-referensi/blob/main/notebook/bab14_arsitektur_rag.ipynb) | [`k14_retriever.py`](kode/k14_retriever.py), [`k14_parameter.py`](kode/k14_parameter.py), [`k14_infonce.py`](kode/k14_infonce.py), [`k14_ambang.py`](kode/k14_ambang.py), [`k14_lanjut.py`](kode/k14_lanjut.py) |
| 15 | Rekayasa Basis Pengetahuan | [Jupyter](notebook/bab15_rekayasa_basis_pengetahuan.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-natural-language-processing-referensi/blob/main/notebook/bab15_rekayasa_basis_pengetahuan.ipynb) | [`k15_chunking.py`](kode/k15_chunking.py), [`k15_ablasi.py`](kode/k15_ablasi.py), [`k15_semantik.py`](kode/k15_semantik.py), [`k15_faiss.py`](kode/k15_faiss.py), [`k15_ann.py`](kode/k15_ann.py), [`k15_tabel.py`](kode/k15_tabel.py), [`k15_sandi.py`](kode/k15_sandi.py), [`k15_lanjut.py`](kode/k15_lanjut.py) |
| 16 | Rancang Bangun Sistem RAG | [Jupyter](notebook/bab16_rancang_bangun_sistem_rag.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-natural-language-processing-referensi/blob/main/notebook/bab16_rancang_bangun_sistem_rag.ipynb) | [`k16_demo.py`](kode/k16_demo.py), [`k16_percakapan.py`](kode/k16_percakapan.py), [`k16_interaktif.py`](kode/k16_interaktif.py), [`k16_alat.py`](kode/k16_alat.py), [`k16_lanjut.py`](kode/k16_lanjut.py) |
| 17 | Evaluasi Sistem RAG | [Jupyter](notebook/bab17_evaluasi_sistem_rag.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-natural-language-processing-referensi/blob/main/notebook/bab17_evaluasi_sistem_rag.ipynb) | [`k17_evaluasi.py`](kode/k17_evaluasi.py), [`k17_ketidakpastian.py`](kode/k17_ketidakpastian.py), [`k17_hakim.py`](kode/k17_hakim.py), [`k17_lanjut.py`](kode/k17_lanjut.py) |
| 18 | Optimasi Sistem RAG | [Jupyter](notebook/bab18_optimasi_sistem_rag.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-natural-language-processing-referensi/blob/main/notebook/bab18_optimasi_sistem_rag.ipynb) | [`k18_retrieval.py`](kode/k18_retrieval.py), [`k18_mmr.py`](kode/k18_mmr.py), [`k18_konteks.py`](kode/k18_konteks.py), [`k18_validasi.py`](kode/k18_validasi.py), [`k18_optimasi.py`](kode/k18_optimasi.py), [`k18b_generator.py`](kode/k18b_generator.py), [`k18_lanjut.py`](kode/k18_lanjut.py) |
| 19 | Perancangan Proyek NLP | [Jupyter](notebook/bab19_perancangan_proyek_nlp.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-natural-language-processing-referensi/blob/main/notebook/bab19_perancangan_proyek_nlp.ipynb) | [`k19_proyek.py`](kode/k19_proyek.py) |
| 20 | Keamanan, Privasi, dan Keandalan | [Jupyter](notebook/bab20_keamanan_privasi_dan_keandalan.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-natural-language-processing-referensi/blob/main/notebook/bab20_keamanan_privasi_dan_keandalan.ipynb) | [`k20_injeksi.py`](kode/k20_injeksi.py), [`k20_pii.py`](kode/k20_pii.py), [`k20_bias.py`](kode/k20_bias.py), [`k20_hafal.py`](kode/k20_hafal.py), [`k20_lanjut.py`](kode/k20_lanjut.py) |
| 21 | Penyebaran dan Pengoperasian | [Jupyter](notebook/bab21_penyebaran_dan_pengoperasian.ipynb) · [Colab](https://colab.research.google.com/github/arifrahmanhakim-id/penamuda-natural-language-processing-referensi/blob/main/notebook/bab21_penyebaran_dan_pengoperasian.ipynb) | [`k21_latih.py`](kode/k21_latih.py), [`layanan.py`](kode/layanan.py), [`k21_uji.py`](kode/k21_uji.py), [`k21_beban.py`](kode/k21_beban.py), [`k21_ekspor.py`](kode/k21_ekspor.py), [`k21_rilis.py`](kode/k21_rilis.py), [`k21_lanjut.py`](kode/k21_lanjut.py), [`k21_dampak.py`](kode/k21_dampak.py), [`aplikasi/`](aplikasi) |

## Catatan pemakaian

- Model diunduh dari Hugging Face pada pemakaian pertama. Yang terbesar adalah Qwen2.5-1.5B, sekitar 3 GB.
- Tidak ada program yang mewajibkan GPU, tetapi beberapa di antaranya lama di CPU. Contohnya `k02_ablasi.py`, `k11_finetune.py`, `k12_zeroshot.py`, `k17_hakim.py`, `k18_optimasi.py`, dan `k20_injeksi.py`.
- Waktu yang tercetak berbeda di setiap komputer. Angka lain dapat berbeda tipis bila versi pustakanya tidak sama.

## Sumber data

| Data | Sumber | Lisensi |
|---|---|---|
| SmSA, POSP, NERGrit | [IndoNLU](https://github.com/IndoNLP/indonlu) | Apache 2.0 |
| NusaX | [NusaX](https://github.com/IndoNLP/nusax) | CC BY-SA 4.0 |
| Universal Dependencies Indonesian-GSD | [UD Indonesian-GSD](https://github.com/UniversalDependencies/UD_Indonesian-GSD) | CC BY-SA 4.0 |
| Panduan akademik dan artikel contoh | Rekaan penulis | - |

## Mengutip buku

> A. R. Hakim, *Natural Language Processing, Pemrosesan Bahasa Alami dari Prapemrosesan Teks hingga Retrieval-Augmented Generation*. Penamuda Media, 2027.

Kesalahan pada kode atau data dapat dilaporkan melalui menu Issues.
