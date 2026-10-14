import pymupdf
import re
import json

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

    import os
    pdf_candidates = [
        os.path.join("data", "pada panduan MBKM UIN-Ar Raniry. - 2023 - PANDUAN_AKADEMIK 2023 layout-eka.pdf"),
        "pada panduan MBKM UIN-Ar Raniry. - 2023 - PANDUAN_AKADEMIK 2023 layout-eka.pdf"
    ]
    pdf_file = next((p for p in pdf_candidates if os.path.exists(p)), pdf_candidates[0])
    blocks = extract_and_clean_pdf(pdf_file)
    
    out_dir = "data" if os.path.exists("data") else "."
    
    # Simpan ke JSON untuk RAG dan referensi
    output_json = os.path.join(out_dir, "cleaned_academic_guide.json")
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(blocks, f, ensure_ascii=False, indent=2)
    print(f"[+] Data bersih disimpan ke: {output_json}")
    
    # Simpan teks utuh untuk pembacaan mudah
    output_txt = os.path.join(out_dir, "cleaned_academic_guide.txt")
    with open(output_txt, "w", encoding="utf-8") as f:
        for b in blocks:
            f.write(f"=== HALAMAN {b['page']} ===\n")
            f.write(b["content"] + "\n\n")
    print(f"[+] Teks bersih disimpan ke: {output_txt}")
