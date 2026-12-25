"""Sistem RAG sederhana untuk buku Natural Language Processing.
Retriever hibrida (BM25 + embedding) dan generator SLM (Qwen2.5-0.5B-Instruct)."""
import re
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_EMBEDDING = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_GENERATOR = "Qwen/Qwen2.5-0.5B-Instruct"

def tokenisasi(teks):
    return re.findall(r"\w+", teks.lower())

def baca_kalimat(path):
    """Satu chunk = satu kalimat; judul BAB disimpan sebagai metadata."""
    chunks, bagian = [], None
    for baris in open(path, encoding="utf-8"):
        baris = baris.strip()
        if not baris or baris.startswith("PANDUAN"):
            continue
        if baris.startswith("BAB"):
            bagian = baris.split(". ", 1)[1].title()
            continue
        chunks.append({"teks": baris, "bagian": bagian})
    return chunks

class Retriever:
    def __init__(self, chunks, model_embedding=MODEL_EMBEDDING):
        self.chunks = chunks
        teks = [c["teks"] for c in chunks]
        self.bm25 = BM25Okapi([tokenisasi(t) for t in teks])
        self.encoder = SentenceTransformer(model_embedding)
        self.E = self.encoder.encode(teks, normalize_embeddings=True)

    def peringkat_bm25(self, kueri):
        return np.argsort(-self.bm25.get_scores(tokenisasi(kueri)))

    def peringkat_dense(self, kueri):
        q = self.encoder.encode([kueri], normalize_embeddings=True)[0]
        return np.argsort(-(self.E @ q))

    def peringkat_hibrida(self, kueri, k_rrf=60):
        skor = np.zeros(len(self.chunks))
        for peringkat in (self.peringkat_bm25(kueri), self.peringkat_dense(kueri)):
            for r, i in enumerate(peringkat, start=1):
                skor[i] += 1 / (k_rrf + r)              # Reciprocal Rank Fusion
        return np.argsort(-skor)

    def cari(self, kueri, k=3, metode="hibrida"):
        fungsi = {"bm25": self.peringkat_bm25, "dense": self.peringkat_dense,
                  "hibrida": self.peringkat_hibrida}[metode]
        return [self.chunks[i] for i in fungsi(kueri)[:k]]

PROMPT_SISTEM = ("Anda adalah asisten akademik. Jawab hanya berdasarkan "
                 "konteks yang diberikan. Jika jawabannya tidak ada "
                 "dalam konteks, katakan "
                 "'Informasi tidak tersedia dalam dokumen.' "
                 "Jawab singkat dalam bahasa Indonesia.")

class Generator:
    def __init__(self, nama=MODEL_GENERATOR):
        self.tok = AutoTokenizer.from_pretrained(nama)
        self.model = AutoModelForCausalLM.from_pretrained(
            nama, torch_dtype=torch.float32)
        self.model.eval()

    def jawab(self, pesan, maks_token=60):
        ids = self.tok.apply_chat_template(pesan, add_generation_prompt=True,
                                           return_tensors="pt")
        with torch.no_grad():
            keluaran = self.model.generate(
                ids, attention_mask=torch.ones_like(ids),
                max_new_tokens=maks_token, do_sample=False,
                repetition_penalty=1.1)
        return self.tok.decode(keluaran[0][ids.shape[1]:],
                               skip_special_tokens=True).strip()

class SistemRAG:
    def __init__(self, retriever, generator, k=3, prompt_sistem=PROMPT_SISTEM):
        self.retriever, self.generator = retriever, generator
        self.k, self.prompt_sistem = k, prompt_sistem

    def susun_prompt(self, pertanyaan, konteks):
        daftar = "\n".join(f"[{i}] {c['teks']}"
                           for i, c in enumerate(konteks, start=1))
        return [{"role": "system", "content": self.prompt_sistem},
                {"role": "user",
                 "content": f"Konteks:\n{daftar}\n\nPertanyaan: {pertanyaan}"}]

    def tanya(self, pertanyaan):
        konteks = self.retriever.cari(pertanyaan, k=self.k)
        jawaban = self.generator.jawab(self.susun_prompt(pertanyaan, konteks))
        return jawaban, konteks
