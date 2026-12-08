"""
Modul Pra-pemrosesan Teks & Ekstraksi PDF Pedoman Akademik UIN Ar-Raniry 2023
Tugas PBA: Pemrosesan Bahasa Alami
"""

import os
import re
import json
import argparse
from pathlib import Path
import pymupdf

try:
    from src.config import get_raw_pdf, get_cleaned_json, get_cleaned_txt
except ImportError:
    from config import get_raw_pdf, get_cleaned_json, get_cleaned_txt

def extract_and_clean_pdf(pdf_path, start_page=11, end_page=53):
    """
    Mengekstrak dan membersihkan teks dari PDF Panduan Akademik UIN Ar-Raniry.
    start_page dan end_page adalah 1-indexed (halaman 11 s.d 53 berisi materi inti).
    """
    print(f"[*] Membuka PDF: {pdf_path}")
    doc = pymupdf.open(pdf_path)
    total_pages = len(doc)
    print(f"[*] Total halaman PDF: {total_pages}")

    extracted_text_blocks = []

    for page_num in range(start_page - 1, min(end_page, total_pages)):
        page = doc[page_num]
        raw_text = page.get_text()

        # 1. Hapus header/footer nomor halaman seperti '11 |', '21 |', atau angka berdiri sendiri
        cleaned = re.sub(r'^\s*\d+\s*\|?\s*$', '', raw_text, flags=re.MULTILINE)

        # 2. Tangani tanda hubung di akhir baris (hyphenation kata vs rentang angka)
        cleaned = re.sub(r'([a-zA-Z]+)-\s*\n\s*([a-zA-Z]+)', r'\1\2', cleaned)
        cleaned = re.sub(r'(\d+)-\s*\n\s*(\d+)', r'\1-\2', cleaned)

        # 3. Gabungkan baris-baris terputus menjadi satu alur paragraf
        lines = [line.strip() for line in cleaned.split('\n') if line.strip()]

        paragraph_tokens = []
        page_paragraphs = []

        for line in lines:
            paragraph_tokens.append(line)
            # Jika baris diakhiri titik, titik dua, atau titik koma dan panjang cukup
            if line.endswith(('.', ':', ';', '!', '?')) and len(' '.join(paragraph_tokens)) > 60:
                page_paragraphs.append(' '.join(paragraph_tokens))
                paragraph_tokens = []

        if paragraph_tokens:
            page_paragraphs.append(' '.join(paragraph_tokens))

        full_page_text = '\n\n'.join(page_paragraphs)
        if full_page_text.strip():
            extracted_text_blocks.append({
                "page": page_num + 1,
                "content": full_page_text
            })

    print(f"[+] Berhasil mengekstrak {len(extracted_text_blocks)} halaman dokumen inti.")
    return extracted_text_blocks

def parse_args():
    parser = argparse.ArgumentParser(description="Pra-pemrosesan & Ekstraksi PDF Pedoman Akademik")
    parser.add_argument("--pdf_path", type=str, default=get_raw_pdf(), help="Path file PDF")
    parser.add_argument("--output_json", type=str, default=get_cleaned_json(), help="Path output JSON")
    parser.add_argument("--output_txt", type=str, default=get_cleaned_txt(), help="Path output TXT")
    parser.add_argument("--start_page", type=int, default=11, help="Halaman awal ekstraksi")
    parser.add_argument("--end_page", type=int, default=53, help="Halaman akhir ekstraksi")
    return parser.parse_args()

def main():
    args = parse_args()
    if not os.path.exists(args.pdf_path):
        raise FileNotFoundError(f"File PDF tidak ditemukan: {args.pdf_path}")

    blocks = extract_and_clean_pdf(args.pdf_path, start_page=args.start_page, end_page=args.end_page)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_txt)), exist_ok=True)

    # Simpan ke JSON
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(blocks, f, ensure_ascii=False, indent=2)
    print(f"[+] Data bersih disimpan ke: {args.output_json}")

    # Simpan teks utuh
    with open(args.output_txt, "w", encoding="utf-8") as f:
        for b in blocks:
            f.write(f"=== HALAMAN {b['page']} ===\n")
            f.write(b["content"] + "\n\n")
    print(f"[+] Teks bersih disimpan ke: {args.output_txt}")

if __name__ == "__main__":
    main()
