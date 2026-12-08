# Pendekatan dan Strategi Penelitian (Chatbot Pedoman Akademik Berbasis RAG Hibrida + LoRA)

## 📌 Ringkasan Singkat
Proyek ini membangun asisten tanya-jawab (chatbot) cerdas untuk membantu mahasiswa dan staf memahami aturan pada **Buku Pedoman Akademik UIN Ar-Raniry Banda Aceh Tahun 2023**.

Agar chatbot dapat menjawab dengan bahasa santun sekaligus **tepat dalam menyebutkan angka aturan** (seperti batas kehadiran 80%, 144–160 SKS, dan batas maksimal 14 semester), sistem menggabungkan dua teknik:
1. **Pencarian Dokumen Otomatis (*RAG Hibrida*)**: Mencari kutipan halaman pedoman yang paling relevan dengan pertanyaan mahasiswa menggunakan kemiripan makna (*embedding* `paraphrase-multilingual-MiniLM-L12-v2`) dan pencocokan kata kunci.
2. **Adaptasi Model Bahasa (*PEFT/LoRA*)**: Melatih model terbuka **`Qwen/Qwen2.5-1.5B-Instruct`** dengan bobot tambahan ringan (`0,14%` parameter) agar memahami konteks kampus, bersikap santun dalam Bahasa Indonesia baku, dan menolak pertanyaan di luar topik pedoman kuliah.

---

## 🛠️ Cara Kerja & Langkah Teknis

1. **Mengambil dan Merapikan Teks PDF**
   - Mengambil isi utama Buku Pedoman Akademik 2023 (43 halaman inti dari halaman 11 sampai 53, dari total 53 halaman PDF).
   - Menghapus nomor halaman gantung dan menyambungkan kata yang terpotong di akhir baris agar menjadi paragraf bersih.

2. **Membangun Indeks Pencarian Dokumen (RAG)**
   - Teks bersih dari 43 halaman dipecah menjadi **44 potongan teks** yang saling bertumpuk (*overlap*) agar konteks pasal tidak terputus, lalu disimpan ke indeks vektor.
   - Pertanyaan mahasiswa yang memakai singkatan santai (seperti `brp`, `yg`, `pa`, `do`, `80 persen`) dinormalisasi otomatis sebelum pencarian, sementara pertanyaan di luar topik disaring agar sistem menolak dengan jujur.

3. **Membuat 70 Contoh Tanya-Jawab & Memperbaiki Pelatihan LoRA**
   - Menyusun **70 pasang soal-jawab** mencakup 11 topik aturan kuliah ditambah 5 contoh pertanyaan di luar topik, lalu dibagi menjadi **56 soal latihan (80%)** dan **14 soal ujian (20%)**.
   - Model **`Qwen/Qwen2.5-1.5B-Instruct`** dilatih secara lokal menggunakan LoRA selama 3 putaran (*17,5 menit*), dibandingkan dengan model awal **`Qwen/Qwen2.5-0.5B-Instruct`**.
   - Skrip pelatihan juga diperbarui dengan *assistant-only loss masking* sehingga pelatihan fokus pada isi jawaban asisten, bukan ikut menghafal instruksi sistem dan pertanyaan.

4. **Menjalankan Chatbot (RAG + LoRA)**
   - Saat mahasiswa bertanya, sistem terlebih dahulu mengambil maksimal 2 kutipan halaman paling relevan dari buku pedoman, menampilkannya sebagai sumber, lalu merangkai jawaban berdasarkan kutipan tersebut.

5. **Menguji Kualitas Jawaban & Ketepatan Fakta**
   - Mengukur kemiripan jawaban terhadap kunci jawaban pada 14 soal ujian memakai metrik **ROUGE**, dan membandingkan langsung hasil sebelum dan sesudah integrasi RAG.

---

## 📊 Alur Penelitian

```mermaid
flowchart TD
    subgraph P1["Tahap 1: Penyiapan Data & Indeks RAG"]
        A1["Buku Pedoman Akademik 2023 (PDF, 53 Hal.)"] --> A2["Ambil 43 Halaman Inti (Hal. 11-53) & Rapikan Teks"]
        A2 --> A3["Buat 44 Potongan Indeks Pencarian (RAG)"]
        A2 --> A4["Buat 70 Soal-Jawab: 56 Latih (80%) & 14 Uji (20%)"]
    end

    subgraph P2["Tahap 2: Adaptasi Model Bahasa (LoRA)"]
        A4 --> B1["Model Dasar: Qwen2.5-1.5B\n(plus Pembanding Qwen2.5-0.5B)"]
        B1 --> B2["Latih Bobot Tambahan LoRA\n(0,14% Parameter, 3 Putaran)"]
        B2 --> B3["Bobot Adaptasi Siap Pakai"]
    end

    subgraph P3["Tahap 3: Chatbot RAG + LoRA & Evaluasi"]
        C1["Pertanyaan Mahasiswa\n(Resmi / Santai)"] --> C2["Cari 2 Kutipan Halaman Relevan\n(RAG Semantik + Kata Kunci)"]
        A3 -.-> C2
        C2 --> C3["Model 1.5B + LoRA Merangkai Jawaban"]
        B3 --> C3
        C3 --> C4["Jawaban Akurat + Sumber Halaman"]
        C4 --> D1["Uji Skor ROUGE (14 Soal Ujian)\n43,06% | 20,64% | 39,48%"]
    end
```

> **Gambar Diagram:** Versi visual tersedia di [`docs/diagram_alur_penelitian.png`](./diagram_alur_penelitian.png) dan telah disisipkan pada dokumen Word [`Kelompok 2 sinopsis mini research.docx`](./Kelompok%202%20sinopsis%20mini%20research.docx).

---

## 📈 Perbandingan Hasil Pengujian (14 Soal Ujian)

Semakin tinggi persentase **ROUGE**, semakin mirip jawaban AI dengan kunci jawaban resmi:

| Ukuran Penilaian | Model Awal (`0.5B` LoRA) | `1.5B` Tanpa RAG | `1.5B` + RAG Hibrida | Arti & Peningkatan |
| :--- | :---: | :---: | :---: | :--- |
| **Kecocokan Kata (ROUGE-1)** | 33,73% | 36,89% | **43,06%** | Melonjak **+9,33%** dibanding model awal (`+6,17%` dari LoRA murni). |
| **Kecocokan Frasa 2 Kata (ROUGE-2)** | 15,57% | 14,17% | **20,64%** | Melonjak **+5,07%** dibanding model awal (`+6,47%` dari LoRA murni). |
| **Kemiripan Kalimat (ROUGE-L)** | 29,34% | 28,73% | **39,48%** | Melonjak **+10,14%** dibanding model awal (`+10,75%` dari LoRA murni). |

### Dampak Nyata RAG pada Ketepatan Fakta
- **Sebelum RAG (LoRA murni):** model masih menebak angka aturan (`75%` alih-alih `80%` kehadiran, `120 SKS` alih-alih `144–160 SKS`, `3 fakultas` alih-alih `9 fakultas`, `6 semester` alih-alih `14 semester`).
- **Setelah RAG Hibrida + LoRA:** seluruh contoh uji tersebut dijawab tepat (`80%` & nilai `E`, `144–160 SKS`, `9 Fakultas`, `14 semester`, `SK Dekan`, `18–24 SKS`) dan pertanyaan di luar topik seperti tarif seragam wisuda ditolak dengan sopan.

---

## 📁 Referensi Modul Kode Proyek
- Ekstraksi PDF: [`src/data_preprocessing.py`](../src/data_preprocessing.py)
- Pembuatan dataset tanya-jawab: [`src/dataset_builder.py`](../src/dataset_builder.py)
- Pencarian dokumen RAG hibrida: [`src/rag_retriever.py`](../src/rag_retriever.py)
- Pelatihan LoRA (*assistant-only loss masking*): [`src/train.py`](../src/train.py)
- Program chatbot & utilitas model: [`src/chat.py`](../src/chat.py), [`src/model_utils.py`](../src/model_utils.py)
- Evaluasi ROUGE: [`src/evaluate.py`](../src/evaluate.py)
