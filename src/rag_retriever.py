"""
Modul Hybrid Retriever (RAG) untuk Pedoman Akademik UIN Ar-Raniry 2023
Menggabungkan pencarian semantik (Sentence-Transformers) dan kecocokan kata kunci
untuk menemukan pasal/halaman relevan sebelum generasi jawaban oleh LLM.
"""

import json
import os
import re
from pathlib import Path
import torch
from sentence_transformers import SentenceTransformer

try:
    from src.config import (
        DEFAULT_EMBEDDING_MODEL_ID,
        RAG_SYSTEM_PROMPT,
        SYSTEM_PROMPT,
        get_cleaned_json,
        get_rag_index_file,
    )
except ImportError:
    from config import (
        DEFAULT_EMBEDDING_MODEL_ID,
        RAG_SYSTEM_PROMPT,
        SYSTEM_PROMPT,
        get_cleaned_json,
        get_rag_index_file,
    )


# Normalisasi singkatan & kata kasual mahasiswa agar pencarian kata kunci lebih akurat
_SLANG_MAP = {
    "brp": "berapa",
    "yg": "yang",
    "dgn": "dengan",
    "utk": "untuk",
    "kalo": "kalau",
    "kl": "kalau",
    "ga": "tidak",
    "gak": "tidak",
    "nggak": "tidak",
    "tdk": "tidak",
    "min": "",
    "kak": "",
    "pa": "penasihat akademik",
    "do": "drop out",
    "absen": "hadir kehadiran",
    "absensi": "kehadiran",
    "kuliah": "perkuliahan kuliah",
    "sks": "sks",
    "lulus": "lulus beban studi",
    "diselesaikan": "selesai diselesaikan",
    "menyelesaikan": "selesai",
    "s1": "sarjana s1 s-1",
    "s2": "magister s2 s-2",
    "s3": "doktor s3 s-3",
    "menetapkan": "ditetapkan penetapan",
    "tujuan": "bertujuan tujuan",
    "krs": "kartu rencana studi krs",
}

_STOPWORDS = {
    "apa", "apakah", "berapa", "bagaimana", "kapan", "siapa", "dimana", "di", "ke",
    "dari", "yang", "dan", "atau", "untuk", "pada", "dalam", "dengan", "adalah",
    "itu", "ini", "saya", "anda", "kita", "bisa", "dapat", "harus", "wajib",
    "jika", "apabila", "kalau", "ada", "nya", "ya", "sih", "aja", "dong",
    "uin", "ar", "raniry", "banda", "aceh", "mahasiswa",
}


def _normalize_query(query: str) -> str:
    """Menormalisasi singkatan kasual mahasiswa untuk query pencarian."""
    text = re.sub(r"(\d+)\s*persen\b", r"\1%", query.lower())
    tokens = re.findall(r"[a-z0-9%\-]+", text)
    expanded = []
    for tok in tokens:
        if tok.endswith("nya") and len(tok) > 4:
            tok = tok[:-3]
        mapped = _SLANG_MAP.get(tok, tok)
        if mapped:
            expanded.append(mapped)
    return " ".join(expanded)


def _extract_keywords(text: str) -> set[str]:
    """Mengekstrak kata kunci penting (termasuk angka dan persentase)."""
    normalized = _normalize_query(text)
    tokens = re.findall(r"[a-z0-9%\-]+", normalized)
    keywords = set()
    for tok in tokens:
        if tok.endswith("%") and len(tok) > 1:
            keywords.add(tok)
            keywords.add(tok[:-1])
        elif len(tok) >= 2 and tok not in _STOPWORDS:
            keywords.add(tok)
    return keywords


def _chunk_pages(pages: list[dict], max_chars: int = 1250) -> list[dict]:
    """Memecah teks bersih per halaman menjadi potongan paragraf dengan overlap 1 paragraf."""
    chunks = []
    for item in pages:
        page_num = item.get("page")
        content = (item.get("content") or "").strip()
        if not content:
            continue

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", content) if len(p.strip()) > 20]
        if not paragraphs:
            continue

        buf: list[str] = []
        buf_len = 0
        for para in paragraphs:
            if buf and buf_len + len(para) + 2 > max_chars:
                chunk_text = "\n\n".join(buf)
                chunks.append({
                    "page": str(page_num),
                    "text": chunk_text,
                    "keywords": _extract_keywords(chunk_text),
                })
                # Pertahankan 1 paragraf terakhir sebagai overlap konteks
                overlap = buf[-1] if len(buf[-1]) < max_chars // 2 else ""
                buf = [overlap, para] if overlap else [para]
                buf_len = sum(len(x) for x in buf) + (2 if overlap else 0)
            else:
                buf.append(para)
                buf_len += len(para) + (2 if len(buf) > 1 else 0)

        if buf:
            chunk_text = "\n\n".join(buf)
            chunks.append({
                "page": str(page_num),
                "text": chunk_text,
                "keywords": _extract_keywords(chunk_text),
            })
    return chunks


def _load_embedding_model(model_id: str, device: str) -> SentenceTransformer:
    """Memuat model SentenceTransformer dengan fallback cache lokal jika offline."""
    try:
        return SentenceTransformer(model_id, device=device)
    except OSError:
        return SentenceTransformer(model_id, device=device, local_files_only=True)


class AcademicGuideRetriever:
    """Retriever hibrida (semantik + kata kunci) untuk Buku Pedoman Akademik."""

    def __init__(
        self,
        cleaned_json: str | None = None,
        index_file: str | None = None,
        model_id: str = DEFAULT_EMBEDDING_MODEL_ID,
    ):
        self.cleaned_json = cleaned_json or get_cleaned_json()
        self.index_file = index_file or get_rag_index_file()
        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"[*] Memuat embedding retriever ({self.model_id}) di {self.device}...")
        self.model = _load_embedding_model(self.model_id, device=self.device)

        if self._try_load_index():
            print(f"[+] Indeks RAG dimuat dari: {self.index_file} ({len(self.chunks)} potongan)")
        else:
            self.chunks, self.embeddings = self._build_index()
            print(f"[+] Indeks RAG siap: {len(self.chunks)} potongan teks pedoman.")

    def _try_load_index(self) -> bool:
        """Memuat indeks vektor tersimpan jika valid dan sesuai model embedding."""
        if not os.path.exists(self.index_file):
            return False
        try:
            data = torch.load(self.index_file, map_location=self.device, weights_only=False)
            if data.get("model_id") != self.model_id:
                return False
            self.chunks = data["chunks"]
            for c in self.chunks:
                if "keywords" not in c:
                    c["keywords"] = _extract_keywords(c["text"])
            self.embeddings = data["embeddings"].to(self.device)
            return True
        except Exception:
            return False

    def _build_index(self):
        """Membangun ulang indeks vektor dari cleaned_academic_guide.json."""
        if not os.path.exists(self.cleaned_json):
            raise FileNotFoundError(
                f"File {self.cleaned_json} tidak ditemukan. Jalankan 'python main.py preprocess' terlebih dahulu."
            )

        with open(self.cleaned_json, "r", encoding="utf-8") as f:
            pages = json.load(f)

        chunks = _chunk_pages(pages, max_chars=1250)
        texts = [c["text"] for c in chunks]
        embeddings = self.model.encode(
            texts,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            device=self.device,
        )

        # Simpan indeks bila direktori dapat ditulis
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.index_file)), exist_ok=True)
            serializable_chunks = [{"page": c["page"], "text": c["text"]} for c in chunks]
            torch.save(
                {
                    "model_id": self.model_id,
                    "chunks": serializable_chunks,
                    "embeddings": embeddings.cpu(),
                },
                self.index_file,
            )
            print(f"[+] Indeks vektor RAG disimpan ke: {self.index_file}")
        except (OSError, RuntimeError) as exc:
            print(f"[!] Info: Indeks RAG berjalan di memori (tidak tersimpan ke disk: {exc})")

        return chunks, embeddings

    def rebuild_index(self):
        """Membangun ulang indeks secara eksplisit."""
        self.chunks, self.embeddings = self._build_index()
        return len(self.chunks)

    def retrieve(self, query: str, top_k: int = 2, min_score: float = 0.38) -> list[dict]:
        """Mencari potongan pedoman paling relevan berdasarkan skor hibrida semantik + kata kunci."""
        normalized_query = _normalize_query(query) or query
        query_keywords = _extract_keywords(query)

        query_emb = self.model.encode(
            normalized_query,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            device=self.device,
        )
        dense_scores = torch.matmul(self.embeddings, query_emb).tolist()

        scored_results = []
        for idx, chunk in enumerate(self.chunks):
            dense = float(dense_scores[idx])
            if query_keywords:
                overlap = len(query_keywords & chunk["keywords"]) / len(query_keywords)
            else:
                overlap = 0.0
            hybrid_score = 0.65 * dense + 0.35 * overlap
            scored_results.append({
                "page": chunk["page"],
                "text": chunk["text"],
                "dense_score": dense,
                "lexical_score": overlap,
                "score": hybrid_score,
            })

        scored_results.sort(key=lambda x: x["score"], reverse=True)

        selected = []
        for item in scored_results[:top_k]:
            # Cek ambang batas agar pertanyaan di luar domain (out-of-domain) tidak memaksa konteks tidak relevan
            if item["score"] >= min_score and (item["dense_score"] >= 0.38 or item["lexical_score"] >= 0.50):
                selected.append(item)
        return selected


def build_rag_user_prompt(query: str, matches: list[dict]) -> str:
    """Menyusun prompt pengguna yang menggabungkan kutipan rujukan resmi dengan pertanyaan."""
    if matches:
        context_lines = [
            f"[Kutipan Pedoman Akademik - Halaman {m['page']}]:\n{m['text']}"
            for m in matches
        ]
        context_block = "\n\n".join(context_lines)
        return (
            f"Kutipan Resmi Buku Pedoman Akademik UIN Ar-Raniry 2023:\n{context_block}\n\n"
            f"Pertanyaan Mahasiswa: {query}\n\n"
            "Berikan jawaban yang singkat, jelas, santun, dan hanya berdasar pada kutipan resmi di atas."
        )

    return (
        f"Pertanyaan Mahasiswa: {query}\n\n"
        "Catatan: Tidak ditemukan pasal atau ketentuan yang relevan dalam Buku Pedoman Akademik UIN Ar-Raniry 2023. "
        "Jawablah dengan jujur dan sopan bahwa informasi tersebut tidak diatur dalam buku pedoman akademik."
    )


def prepare_rag_prompts(
    query: str,
    retriever: AcademicGuideRetriever | None,
    top_k: int = 2,
) -> tuple[str, str, list[dict]]:
    """Menyiapkan system_prompt, user_content, dan hasil pencarian untuk RAG atau mode LoRA murni."""
    if retriever is None:
        return SYSTEM_PROMPT, query, []
    matches = retriever.retrieve(query, top_k=top_k)
    return RAG_SYSTEM_PROMPT, build_rag_user_prompt(query, matches), matches
