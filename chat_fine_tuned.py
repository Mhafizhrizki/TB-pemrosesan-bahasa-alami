"""
Program Chat Interaktif Mandiri dengan Model Hasil Fine-Tuning LoRA
(100% Menggunakan Model Fine-Tuned Tanpa Komponen RAG)
Tugas PBA: Asisten Akademik UIN Ar-Raniry 2023
"""

import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

def load_fine_tuned_model(base_model_id="Qwen/Qwen2.5-0.5B-Instruct", lora_dir="./qwen_uin_lora_final"):
    print("=" * 65)
    print("[*] MEMUAT MODEL HASIL FINE-TUNING LOKAL...")
    print("=" * 65)
    
    use_cuda = torch.cuda.is_available()
    device = "cuda" if use_cuda else "cpu"
    torch_dtype = torch.float16 if use_cuda else torch.float32
    
    print(f"[*] Perangkat Eksekusi : {'GPU CUDA (NVIDIA RTX 3050)' if use_cuda else 'CPU Mode'}")
    print(f"[*] Base Model         : {base_model_id}")
    print(f"[*] Adapter LoRA       : {lora_dir}")
    
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch_dtype,
        device_map="auto" if use_cuda else {"": "cpu"}
    )
    
    if os.path.exists(lora_dir):
        print(f"[+] Menghubungkan adapter LoRA dari {lora_dir}...")
        model = PeftModel.from_pretrained(base_model, lora_dir)
        print("[+] Model LoRA berhasil dimuat 100%!")
    else:
        print("[!] Folder LoRA tidak ditemukan! Menggunakan base model.")
        model = base_model
        
    model.eval()
    return tokenizer, model, device

def main():
    tokenizer, model, device = load_fine_tuned_model()
    
    system_prompt = (
        "Anda adalah asisten AI resmi pedoman akademik Universitas Islam Negeri (UIN) Ar-Raniry Banda Aceh. "
        "Jawablah setiap pertanyaan mahasiswa secara santun, jelas, objektif, dan berlandaskan pada ketentuan buku pedoman akademik institusi. "
        "Selalu gunakan Bahasa Indonesia yang baik dan benar."
    )
    
    print("\n" + "=" * 65)
    print("SISTEM ASISTEN AKADEMIK UIN AR-RANIRY (PURE FINE-TUNED MODEL)")
    print("Ketik pertanyaan Anda, atau ketik 'exit' untuk keluar.")
    print("=" * 65)
    
    while True:
        try:
            user_input = input("\n[Mahasiswa]: ").strip()
            if not user_input or user_input.lower() in ["exit", "keluar", "q"]:
                print("[*] Sesi selesai. Terima kasih!")
                break
                
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_input}
            ]
            
            input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(input_text, return_tensors="pt").to(device)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=150,
                    do_sample=False,
                    repetition_penalty=1.05,
                    pad_token_id=tokenizer.eos_token_id
                )
                
            response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            
            print(f"\n[Asisten Akademik]:\n{response.strip()}")
            print("-" * 65)
            
        except KeyboardInterrupt:
            print("\n[*] Sesi dihentikan.")
            break

if __name__ == "__main__":
    main()
