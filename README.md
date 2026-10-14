# Sistem Tanya Jawab Pedoman Akademik UIN Ar-Raniry Banda Aceh
**Berbasis Retrieval-Augmented Generation (RAG) dan Parameter-Efficient Fine-Tuning (PEFT/LoRA) pada Large Language Model**

---

## 📌 Ringkasan Proyek
Proyek ini mengimplementasikan sistem tanya-jawab (*Question Answering*) cerdas untuk menjawab pertanyaan seputar regulasi dan kebijakan akademik di **Universitas Islam Negeri (UIN) Ar-Raniry Banda Aceh**. Sistem dibangun dengan menggabungkan:
1. **Dense Semantic Retrieval (RAG)**: Mengambil potongan pasal dan regulasi faktual dari Buku Pedoman Akademik resmi 2023.
2. **PEFT / LoRA Fine-Tuning**: Mengadaptasi Large Language Model open-source (*Qwen2.5-0.5B-Instruct*) agar memiliki persona, kesopanan, dan gaya bahasa yang sesuai dengan institusi resmi kampus.

---

## 📁 Struktur Direktori Proyek

```
D:\tugas PBA\
├── data/                                  # Repositori data mentah, olahan, & indeks
│   ├── pada panduan MBKM UIN-Ar Raniry... # PDF resmi Buku Pedoman Akademik 2023
│   ├── cleaned_academic_guide.txt         # Hasil ekstraksi teks bersih per halaman
│   ├── cleaned_academic_guide.json        # Format JSON teks pedoman akademik
│   ├── academic_guide_index.pt            # Indeks vektor embedding semantik (160 paragraf)
│   ├── train_dataset.jsonl                # Dataset latih instruksional (ChatML)
│   └── val_dataset.jsonl                  # Dataset validasi evaluasi (ChatML)
│
├── docs/                                  # Berkas dokumentasi & proposal
│   └── Kelompok 2 sinopsis mini research.docx
│
├── qwen_uin_lora_final/                   # Bobot Adapter LoRA hasil pelatihan
│   ├── adapter_model.safetensors
│   ├── adapter_config.json
│   └── tokenizer.json
│
├── chat_rag.py                            # [UTAMA] Program Chat Interaktif RAG + LoRA
├── chat_fine_tuned.py                     # [PEMBANDING] Chat inferensi murni LoRA tanpa RAG
├── rag_retriever.py                       # Modul pencarian vektor semantik (Dense Retrieval)
├── evaluate_nlp.py                        # Modul evaluasi kuantitatif metrik NLP (ROUGE)
├── train_lora_local.py                    # Skrip pelatihan Fine-Tuning LoRA (PEFT)
├── dataset_builder.py                     # Skrip pembuat dataset instruksi ChatML
├── data_preprocessing.py                  # Skrip ekstraksi teks & regex cleaning PDF
└── README.md                              # Dokumentasi resmi proyek
```

---

## 🚀 Panduan Menjalankan Sistem

### 1. Menjalankan Chatbot Asisten Akademik (RAG + Fine-Tuning)
Program utama tanya-jawab dengan pencarian otomatis dokumen PDF dan bebas halusinasi:
```powershell
python chat_rag.py
```
*(Opsional: Jika ingin menggunakan varian model 1.5B untuk penalaran yang lebih luas, gunakan flag:)*
```powershell
python chat_rag.py --model_id Qwen/Qwen2.5-1.5B-Instruct
```

### 2. Menguji Evaluasi Kuantitatif (Metrik ROUGE)
Untuk menguji akurasi model pada data validasi (*unseen data*) dengan metrik NLP:
```powershell
python evaluate_nlp.py
```

### 3. Membangun Ulang Dataset Instruksi
Jika ingin memperbarui variasi Q&A:
```powershell
python dataset_builder.py
```

### 4. Melatih Ulang Model LoRA
Jika ingin melakukan fine-tuning ulang:
```powershell
python train_lora_local.py --epochs 3 --lr 2e-4
```

---

## 📊 Hasil Evaluasi Kuantitatif (Metrik NLP)

Pengujian kuantitatif dilakukan pada dataset validasi independen:

| Metrik NLP | Nilai Capaian | Keterangan |
| :--- | :---: | :--- |
| **ROUGE-1** | **33.64%** | Mengukur kecocokan kata tunggal (*unigram overlap*) |
| **ROUGE-2** | **15.19%** | Mengukur kecocokan frasa 2 kata (*bigram overlap*) |
| **ROUGE-L** | **28.79%** | Mengukur kesamaan struktur kalimat terpanjang (*LCS*) |

---

## 👥 Pengembang
**Kelompok 2 - Pemrosesan Bahasa Alami (PBA)**  
Program Studi Informatika / Teknologi Informasi  
Universitas Islam Negeri Ar-Raniry Banda Aceh
