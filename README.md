# Sistem Tanya Jawab Pedoman Akademik UIN Ar-Raniry Banda Aceh
**Berbasis Parameter-Efficient Fine-Tuning (PEFT/LoRA) pada Large Language Model**

---

## 📌 Ringkasan Proyek
Proyek ini mengimplementasikan sistem tanya-jawab (*Question Answering*) cerdas untuk menjawab pertanyaan seputar regulasi dan kebijakan akademik di **Universitas Islam Negeri (UIN) Ar-Raniry Banda Aceh**. Sistem dibangun menggunakan arsitektur hibrida:
- **Retrieval-Augmented Generation (RAG Hibrida)**: Menelusuri kutipan relevan dari teks bersih Buku Pedoman Akademik UIN Ar-Raniry 2023 menggunakan pencarian semantik (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`) yang dipadukan dengan kecocokan kata kunci agar angka serta aturan kampus akurat.
- **Parameter-Efficient Fine-Tuning (PEFT / LoRA / QLoRA)**: Melatih dan mengadaptasi Large Language Model open-source (**`Qwen/Qwen2.5-1.5B-Instruct`** sebagai model default terlatih lokal, serta mendukung baseline **`Qwen/Qwen2.5-0.5B-Instruct`** maupun model lain via `--model_id`) menggunakan dataset instruksi (*ChatML*) dengan *assistant-only loss masking*.

---

## 📁 Struktur Direktori Proyek

```text
D:\tugas PBA\
├── data/                                  # Repositori data pedoman akademik
│   ├── raw/                               # Dokumen mentah
│   │   └── panduan_akademik_uin_2023.pdf  # PDF resmi Buku Pedoman Akademik 2023
│   └── processed/                         # Data hasil pemrosesan, indeks RAG & dataset ChatML
│       ├── academic_guide_index.pt        # Indeks vektor RAG (44 potongan teks pedoman)
│       ├── cleaned_academic_guide.txt     # Hasil ekstraksi teks bersih per halaman
│       ├── cleaned_academic_guide.json    # Format JSON teks pedoman akademik
│   │   ├── train_dataset.jsonl            # Dataset latih instruksional (ChatML)
│   │   └── val_dataset.jsonl              # Dataset validasi evaluasi (ChatML)
│
├── assets/                                # Aset visual resmi aplikasi
│   └── uin_arraniry_logo.png              # Logo resmi UIN Ar-Raniry
│
├── .streamlit/                            # Konfigurasi tema antarmuka Streamlit
│   └── config.toml
│
├── docs/                                  # Berkas dokumentasi & proposal riset
│   ├── Kelompok 2 sinopsis mini research.docx
│   ├── PENDEKATAN_DAN_STRATEGI_RAG.md
│   └── diagram_alur_penelitian_rag.png
│
├── models/                                # Repositori model & checkpoint bobot LoRA
│   ├── qwen2_5_1_5b_instruct_uin_lora_final/ # Bobot Adapter LoRA Qwen2.5-1.5B-Instruct (model default)
│   └── qwen_uin_lora_final/               # Bobot Adapter LoRA baseline Qwen2.5-0.5B-Instruct
│       ├── adapter_model.safetensors
│       ├── adapter_config.json
│       ├── tokenizer.json
│       ├── tokenizer_config.json
│       └── chat_template.jinja
│
├── src/                                   # Modul sumber kode (Source Code Modular)
│   ├── __init__.py                        # Inisialisasi package src
│   ├── config.py                          # Konfigurasi path, model default & prompt RAG/LoRA
│   ├── model_utils.py                     # Utilitas pemuatan model, kuantisasi 4-bit & inferensi
│   ├── rag_retriever.py                   # Retriever hibrida RAG (semantik + kata kunci)
│   ├── chat.py                            # Mesin inferensi chatbot interaktif (RAG + LoRA)
│   ├── evaluate.py                        # Modul evaluasi kuantitatif metrik ROUGE
│   ├── train.py                           # Modul training LoRA/QLoRA (assistant-only loss)
│   ├── dataset_builder.py                 # Pembangun dataset instruksi ChatML
│   ├── data_preprocessing.py              # Ekstraktor teks & regex pembersih PDF
│   └── web_app.py                         # Antarmuka web interaktif Streamlit (RAG + LoRA)
│
├── app.py                                 # [UI] Entrypoint antarmuka web Streamlit
├── chat.py                                # [SHORTCUT] Menjalankan chatbot secara langsung
├── main.py                                # [ENTRYPOINT] Antarmuka CLI utama proyek
├── requirements.txt                       # Daftar dependensi pustaka Python
├── .gitignore                             # Aturan pengabaian file Git
└── README.md                              # Dokumentasi resmi proyek
```

---

## ⚙️ Instalasi & Persiapan Lingkungan

Pasang dependensi yang diperlukan menggunakan file `requirements.txt`:
```powershell
pip install -r requirements.txt
```
*(Catatan: Model default `Qwen/Qwen2.5-1.5B-Instruct` dapat dijalankan dan dilatih di CPU (`torch.float32`) maupun GPU CUDA (`bitsandbytes` 4-bit otomatis aktif di CUDA). Untuk model lebih besar seperti `Qwen/Qwen3-4B-Instruct-2507` lewat `--model_id`, disarankan GPU CUDA dengan VRAM >= 6 GB atau Google Colab/Kaggle.)*

---

## 🚀 Panduan Menjalankan Sistem

Sistem dapat dijalankan melalui antarmuka web Streamlit maupun CLI terpadu `main.py`:

### 0. Menjalankan Antarmuka Web Interaktif (UI Streamlit)
Untuk membuka tampilan web asisten akademik beserta kutipan sumber pedoman dan ringkasan evaluasi ROUGE:
```powershell
python main.py ui
```
atau langsung dengan Streamlit:
```powershell
streamlit run app.py
```

### 1. Menjalankan Chatbot Asisten Akademik (CLI Interaktif)
Untuk memulai dialog interaktif tanya-jawab akademik:
```powershell
python main.py
```
atau menggunakan shortcut:
```powershell
python chat.py
```

Untuk menanyakan pertanyaan langsung satu kali eksekusi:
```powershell
python main.py chat --query "Berapa syarat batas minimal kehadiran kuliah?"
```

Jika ingin menggunakan model baseline `Qwen2.5-0.5B-Instruct` beserta adapter lama (`models/qwen_uin_lora_final`):
```powershell
python main.py chat --model_id Qwen/Qwen2.5-0.5B-Instruct
```

### 2. Menguji Evaluasi Kuantitatif (Metrik ROUGE)
Untuk menguji performa model pada data validasi (*unseen data*) dengan metrik ROUGE-1, ROUGE-2, dan ROUGE-L (default mode **RAG + LoRA**, tambahkan `--no_rag` untuk mode LoRA murni):
```powershell
python main.py evaluate
```

### 3. Membangun Ulang Indeks Vektor RAG & Dataset Instruksi
Jika teks pedoman diperbarui dan ingin membangun ulang indeks RAG (`data/processed/academic_guide_index.pt`):
```powershell
python main.py index
```

Jika ingin meregenerasi atau memperbarui pasangan tanya-jawab regulasi akademik (*train & validation*):
```powershell
python main.py dataset
```

### 4. Melatih Model LoRA / QLoRA (Fine-Tuning)
Untuk melatih ulang adapter LoRA bagi `Qwen/Qwen2.5-1.5B-Instruct` (tersimpan ke `models/qwen2_5_1_5b_instruct_uin_lora_final`):
```powershell
python main.py train --epochs 3 --lr 2e-4
```

### 5. Ekstraksi & Pra-pemrosesan PDF
Jika ingin mengekstrak teks bersih dari PDF buku pedoman akademik:
```powershell
python main.py preprocess
```

---

## 📊 Hasil Evaluasi Kuantitatif (Metrik NLP)

Pengujian kuantitatif performa model pada dataset validasi independen (`14` sampel):

### Sistem Utama: `Qwen/Qwen2.5-1.5B-Instruct` + LoRA + RAG Hibrida
| Metrik NLP | Nilai Capaian | Keterangan |
| :--- | :---: | :--- |
| **ROUGE-1** | **43.06%** | Mengukur kecocokan kata tunggal (*unigram overlap*) |
| **ROUGE-2** | **20.64%** | Mengukur kecocokan frasa 2 kata (*bigram overlap*) |
| **ROUGE-L** | **39.48%** | Mengukur kesamaan struktur kalimat terpanjang (*LCS*) |

### Model Default Tanpa RAG: `Qwen/Qwen2.5-1.5B-Instruct` + LoRA Murni
| Metrik NLP | Nilai Capaian | Keterangan |
| :--- | :---: | :--- |
| **ROUGE-1** | **36.89%** | Mengukur kecocokan kata tunggal (*unigram overlap*) |
| **ROUGE-2** | **14.17%** | Mengukur kecocokan frasa 2 kata (*bigram overlap*) |
| **ROUGE-L** | **28.73%** | Mengukur kesamaan struktur kalimat terpanjang (*LCS*) |

### Baseline: `Qwen/Qwen2.5-0.5B-Instruct` + LoRA Murni
| Metrik NLP | Nilai Capaian | Keterangan |
| :--- | :---: | :--- |
| **ROUGE-1** | **33.73%** | Mengukur kecocokan kata tunggal (*unigram overlap*) |
| **ROUGE-2** | **15.57%** | Mengukur kecocokan frasa 2 kata (*bigram overlap*) |
| **ROUGE-L** | **29.34%** | Mengukur kesamaan struktur kalimat terpanjang (*LCS*) |

---

## 👥 Pengembang
**Kelompok 2 - Pemrosesan Bahasa Alami (PBA)**  
Program Studi Informatika / Teknologi Informasi  
Universitas Islam Negeri Ar-Raniry Banda Aceh
