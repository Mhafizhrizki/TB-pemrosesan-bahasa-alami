"""
Modul Dense Vector Retriever (RAG) untuk Pedoman Akademik UIN Ar-Raniry 2023.
Menggunakan Sentence-Transformers (paraphrase-multilingual-MiniLM-L12-v2)
untuk pencarian semantik berkecepatan tinggi.
"""

import os
import torch
from sentence_transformers import SentenceTransformer, util

def _resolve_path(filename):
    for p in [os.path.join("data", filename), filename]:
        if os.path.exists(p):
            return p
    return os.path.join("data", filename)

INDEX_FILE = _resolve_path("academic_guide_index.pt")
TEXT_FILE = _resolve_path("cleaned_academic_guide.txt")
MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

class AcademicGuideRetriever:
    def __init__(self, index_file=INDEX_FILE, model_id=MODEL_ID):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[*] Memuat embedding model ({model_id}) pada {self.device}...")
        self.model = SentenceTransformer(model_id, device=self.device)
        
        if os.path.exists(index_file):
            print(f"[+] Memuat indeks vektor yang sudah tersimpan: {index_file}")
            data = torch.load(index_file, map_location=self.device, weights_only=False)
            self.chunks = data["chunks"]
            self.embeddings = data["embeddings"].to(self.device)
        else:
            print("[*] Indeks belum ada. Membangun indeks vektor dari buku pedoman...")
            self.chunks, self.embeddings = self._build_index(index_file)
            
        print(f"[+] Siap! Total {len(self.chunks)} potongan teks pedoman terindeks.")

    def _build_index(self, output_path):
        if not os.path.exists(TEXT_FILE):
            raise FileNotFoundError(f"File {TEXT_FILE} tidak ditemukan! Jalankan data_preprocessing.py terlebih dahulu.")
            
        with open(TEXT_FILE, "r", encoding="utf-8") as f:
            full_text = f.read()
            
        pages = full_text.split("=== HALAMAN ")
        chunks = []
        for p in pages:
            if not p.strip():
                continue
            parts = p.split(" ===\n", 1)
            page_num = parts[0].strip()
            content = parts[1] if len(parts) > 1 else ""
            paragraphs = [para.strip() for para in content.split("\n\n") if len(para.strip()) > 30]
            for para in paragraphs:
                chunks.append({
                    "page": page_num,
                    "text": para
                })
                
        doc_texts = [c["text"] for c in chunks]
        print(f"[*] Meng-encode {len(doc_texts)} paragraf ke vektor embedding...")
        embeddings = self.model.encode(doc_texts, convert_to_tensor=True, show_progress_bar=True, device=self.device)
        
        torch.save({"chunks": chunks, "embeddings": embeddings.cpu()}, output_path)
        print(f"[+] Indeks vektor berhasil disimpan ke {output_path}")
        return chunks, embeddings

    def retrieve(self, query: str, top_k: int = 2, min_score: float = 0.25):
        """Mencari paragraf pedoman paling relevan berdasarkan query."""
        query_emb = self.model.encode(query, convert_to_tensor=True, device=self.device)
        hits = util.semantic_search(query_emb, self.embeddings, top_k=top_k)[0]
        
        results = []
        for h in hits:
            score = float(h["score"])
            if score >= min_score:
                chunk = self.chunks[h["corpus_id"]]
                results.append({
                    "page": chunk["page"],
                    "text": chunk["text"],
                    "score": score
                })
        return results

if __name__ == "__main__":
    retriever = AcademicGuideRetriever()
    test_queries = [
        "brp total sks yg diperlukan untuk lulus di uin ar raniry?",
        "apabila saya sering tidak hadir itu bagaimana dengan nilai saya?",
        "jumlah sks semester pertama biasa nya berapa?"
    ]
    for q in test_queries:
        print("\n" + "=" * 60)
        print(f"Query: {q}")
        matches = retriever.retrieve(q, top_k=2)
        for i, m in enumerate(matches, 1):
            print(f"[{i}] Halaman {m['page']} (Skor: {m['score']:.3f}):")
            print(f"    {m['text'][:180]}...")
