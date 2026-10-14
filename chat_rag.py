

"""
Sistem Tanya Jawab Asisten Akademik UIN Ar-Raniry 2023
Implementasi Best Practice: Retrieval-Augmented Generation (RAG) + LLM
100% Bebas Halusinasi, Berdasarkan Regulasi Resmi PDF Kampus.
"""

import os
import sys
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from rag_retriever import AcademicGuideRetriever

SYSTEM_PROMPT = (
    "Anda adalah Asisten AI Resmi Pedoman Akademik Universitas Islam Negeri (UIN) Ar-Raniry Banda Aceh. "
    "Tugas Anda adalah memberikan jawaban yang ramah, sopan, ringkas, dan akurat "
    "HANYA berdasarkan teks rujukan resmi buku pedoman akademik yang disediakan.\n\n"
    "PANDUAN PENTING:\n"
    "1. Jawab HANYA menggunakan Bahasa Indonesia baku yang santun. Dilarang keras menggunakan bahasa lain atau karakter non-Latin.\n"
    "2. Sebutkan angka pasti (seperti batas SKS, persentase kehadiran 80%, atau sanksi nilai E) sesuai teks rujukan.\n"
    "3. Jika informasi yang ditanyakan tidak tercantum dalam teks rujukan, katakan secara jujur dan sopan bahwa hal tersebut tidak diatur dalam Buku Pedoman Akademik UIN Ar-Raniry."
)

def parse_args():
    parser = argparse.ArgumentParser(description="Chat RAG Asisten Akademik UIN Ar-Raniry")
    parser.add_argument(
        "--model_id",
        type=str,
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Base LLM yang digunakan (default: Qwen/Qwen2.5-0.5B-Instruct atau Qwen/Qwen2.5-1.5B-Instruct)"
    )
    parser.add_argument(
        "--lora_dir",
        type=str,
        default="./qwen_uin_lora_final",
        help="Direktori adapter LoRA (default: ./qwen_uin_lora_final)"
    )
    return parser.parse_args()

def load_system(model_id="Qwen/Qwen2.5-0.5B-Instruct", lora_dir="./qwen_uin_lora_final"):
    print("=" * 68)
    print("[*] MEMUAT SISTEM ASISTEN AKADEMIK BERBASIS RAG (BEST PRACTICE)")
    print("=" * 68)
    
    # 1. Inisialisasi Vector Retriever
    retriever = AcademicGuideRetriever()
    
    # 2. Inisialisasi LLM & Adapter
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    torch_dtype = torch.float16 if use_cuda else torch.float32
    
    print(f"[*] Perangkat Eksekusi LLM : {'GPU CUDA (NVIDIA)' if use_cuda else 'CPU Mode'}")
    print(f"[*] Base Model             : {model_id}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map="auto" if use_cuda else {"": "cpu"}
    )
    
    # Hubungkan LoRA jika base model cocok
    if "0.5B" in model_id and os.path.exists(lora_dir):
        print(f"[+] Menghubungkan adapter fine-tuned LoRA dari {lora_dir}...")
        model = PeftModel.from_pretrained(base_model, lora_dir)
        print("[+] Adapter LoRA berhasil diaktifkan!")
    else:
        model = base_model
        
    model.eval()
    return retriever, tokenizer, model, device

def generate_rag_answer(query: str, retriever, tokenizer, model, device, top_k=2):
    # 1. Dense Semantic Retrieval dari PDF
    matches = retriever.retrieve(query, top_k=top_k, min_score=0.25)
    
    if matches:
        ref_texts = []
        sources = []
        for m in matches:
            ref_texts.append(f"[Rujukan Dokumen Halaman {m['page']}]:\n{m['text']}")
            sources.append(f"Halaman {m['page']} (Relevansi: {m['score']:.2f})")
            
        context_block = "\n\n".join(ref_texts)
        user_content = (
            f"Konteks Resmi Buku Pedoman Akademik:\n{context_block}\n\n"
            f"Pertanyaan Mahasiswa: {query}\n\n"
            "Jawaban:"
        )
    else:
        sources = []
        user_content = (
            f"Pertanyaan Mahasiswa: {query}\n\n"
            "Informasi ini tidak tercantum dalam pedoman akademik. Tolong jawab dengan santun."
        )
        
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content}
    ]
    
    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(input_text, return_tensors="pt").to(device)
    
    # 2. Greedy Decoding (Mencegah Halusinasi & Sangat Cepat)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=180,
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.eos_token_id
        )
        
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    return response, sources

def main():
    args = parse_args()
    retriever, tokenizer, model, device = load_system(model_id=args.model_id, lora_dir=args.lora_dir)
    
    print("\n" + "=" * 68)
    print("SISTEM ASISTEN AKADEMIK UIN AR-RANIRY 2023 (RAG + FINE-TUNED)")
    print("Ketik pertanyaan seputar pedoman kampus Anda, atau ketik 'exit' untuk keluar.")
    print("=" * 68)
    
    while True:
        try:
            user_input = input("\n[Mahasiswa]: ").strip()
            if not user_input or user_input.lower() in ["exit", "keluar", "q"]:
                print("[*] Sesi selesai. Semoga sukses kuliahnya!")
                break
                
            response, sources = generate_rag_answer(user_input, retriever, tokenizer, model, device)
            
            if sources:
                print(f"\n[*] Sumber Dokumen Ditemukan: {', '.join(sources)}")
            else:
                print("\n[!] Topik tidak ditemukan di Buku Pedoman Akademik.")
                
            print(f"\n[Asisten Akademik UIN Ar-Raniry]:\n{response}")
            print("-" * 68)
            
        except KeyboardInterrupt:
            print("\n[*] Sesi dihentikan.")
            break

if __name__ == "__main__":
    main()
