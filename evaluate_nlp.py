"""
Modul Evaluasi Kuantitatif NLP untuk Model Fine-Tuning Mandiri
Menghitung Metrik ROUGE-1, ROUGE-2, dan ROUGE-L pada Dataset Validasi.
Tugas PBA: Evaluasi Fine-Tuning Model Bahasa Besar (LLM)
"""

import json
import torch
from rouge_score import rouge_scorer
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

def compute_rouge_scores(predictions, references):
    """Menghitung metrik ROUGE standar (F1-score)."""
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
    r1, r2, rl = [], [], []
    for pred, ref in zip(predictions, references):
        score = scorer.score(ref, pred)
        r1.append(score['rouge1'].fmeasure)
        r2.append(score['rouge2'].fmeasure)
        rl.append(score['rougeL'].fmeasure)
    return {
        "ROUGE-1": round(sum(r1) / len(r1) * 100, 2) if r1 else 0.0,
        "ROUGE-2": round(sum(r2) / len(r2) * 100, 2) if r2 else 0.0,
        "ROUGE-L": round(sum(rl) / len(rl) * 100, 2) if rl else 0.0
    }

def main():
    import os
    val_file = os.path.join("data", "val_dataset.jsonl") if os.path.exists(os.path.join("data", "val_dataset.jsonl")) else "val_dataset.jsonl"
    base_model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    lora_dir = "./qwen_uin_lora_final"
    
    print("=" * 65)
    print("[*] MEMULAI EVALUASI KUANTITATIF MODEL FINE-TUNING...")
    print("=" * 65)
    
    # 1. Memuat Dataset Validasi
    questions, ground_truths = [], []
    with open(val_file, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            msgs = item["messages"]
            questions.append(msgs[1]["content"])
            ground_truths.append(msgs[2]["content"])
            
    print(f"[+] Total data uji validasi: {len(questions)} sampel")
    
    # 2. Memuat Model Fine-Tuning
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    base_model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.float32, device_map={"": "cpu"})
    model = PeftModel.from_pretrained(base_model, lora_dir)
    model.eval()
    
    system_prompt = (
        "Anda adalah asisten AI resmi pedoman akademik Universitas Islam Negeri (UIN) Ar-Raniry Banda Aceh. "
        "Jawablah setiap pertanyaan mahasiswa secara santun, jelas, objektif, dan berlandaskan pada ketentuan buku pedoman akademik institusi."
    )
    
    # 3. Menghasilkan Prediksi
    print("[*] Menguji respons model pada seluruh data validasi...")
    predictions = []
    for q in questions:
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": q}]
        input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(input_text, return_tensors="pt")
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.3,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.eos_token_id
            )
        pred = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        predictions.append(pred.strip())
        
    # 4. Hitung Metrik ROUGE
    metrics = compute_rouge_scores(predictions, ground_truths)
    
    print("\n" + "=" * 65)
    print("HASIL EVALUASI MODEL FINE-TUNING (METRIK NLP)")
    print("=" * 65)
    print(f"ROUGE-1 (Unigram Overlap) : {metrics['ROUGE-1']}%")
    print(f"ROUGE-2 (Bigram Overlap)  : {metrics['ROUGE-2']}%")
    print(f"ROUGE-L (Longest Sequence): {metrics['ROUGE-L']}%")
    print("=" * 65)
    
    print("\n[Contoh Perbandingan Jawaban Sampel 1]:")
    print(f"Pertanyaan    : {questions[0]}")
    print(f"Ground Truth  : {ground_truths[0]}")
    print(f"Prediksi Model: {predictions[0]}")

if __name__ == "__main__":
    main()
