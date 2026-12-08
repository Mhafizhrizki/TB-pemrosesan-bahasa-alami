"""
Modul Evaluasi Kuantitatif NLP untuk Model Fine-Tuning Mandiri
Menghitung Metrik ROUGE-1, ROUGE-2, dan ROUGE-L pada Dataset Validasi.
Tugas PBA: Evaluasi Fine-Tuning Model Bahasa Besar (LLM)
"""

import os
import json
import argparse
from rouge_score import rouge_scorer

try:
    from src.config import DEFAULT_MODEL_ID, get_lora_dir, get_val_file
    from src.model_utils import load_model_for_inference, generate_response
    from src.rag_retriever import AcademicGuideRetriever, prepare_rag_prompts
except ImportError:
    from config import DEFAULT_MODEL_ID, get_lora_dir, get_val_file
    from model_utils import load_model_for_inference, generate_response
    from rag_retriever import AcademicGuideRetriever, prepare_rag_prompts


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


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluasi Kuantitatif ROUGE Model Fine-Tuning")
    parser.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID, help="Base model HuggingFace")
    parser.add_argument("--lora_dir", type=str, default=None, help="Direktori model LoRA")
    parser.add_argument("--val_file", type=str, default=get_val_file(), help="File dataset validasi JSONL")
    parser.add_argument("--max_tokens", type=int, default=150, help="Jumlah token maksimum inferensi")
    parser.add_argument(
        "--no_4bit",
        action="store_true",
        help="Nonaktifkan kuantisasi 4-bit di CUDA (gunakan FP16 penuh)"
    )
    parser.add_argument(
        "--no_rag",
        action="store_true",
        help="Evaluasi model LoRA murni tanpa retrieval dokumen RAG"
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=2,
        help="Jumlah kutipan pedoman teratas untuk RAG (default: 2)"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    lora_dir = args.lora_dir if args.lora_dir is not None else get_lora_dir(args.model_id)
    mode_label = "LoRA murni" if args.no_rag else "RAG + LoRA"

    print("=" * 65)
    print(f"[*] MEMULAI EVALUASI KUANTITATIF MODEL ({mode_label})...")
    print("=" * 65)
    print(f"[*] Base Model : {args.model_id}")
    print(f"[*] LoRA Dir   : {lora_dir}")
    print(f"[*] Val File   : {args.val_file}")

    if not os.path.exists(args.val_file):
        raise FileNotFoundError(f"File validasi tidak ditemukan di {args.val_file}")

    # 1. Memuat Dataset Validasi
    questions, ground_truths = [], []
    with open(args.val_file, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            msgs = item["messages"]
            questions.append(msgs[1]["content"])
            ground_truths.append(msgs[2]["content"])

    print(f"[+] Total data uji validasi: {len(questions)} sampel")

    # 2. Memuat Retriever (jika RAG aktif) dan Model
    retriever = None if args.no_rag else AcademicGuideRetriever()
    tokenizer, model = load_model_for_inference(
        base_model_id=args.model_id,
        lora_dir=lora_dir,
        load_in_4bit=not args.no_4bit,
        title="MEMUAT MODEL EVALUASI",
    )

    # 3. Inferensi untuk seluruh data uji
    print("[*] Melakukan inferensi pada seluruh sampel uji...")
    predictions = []
    for idx, q in enumerate(questions):
        sys_prompt, user_content, _ = prepare_rag_prompts(q, retriever, top_k=args.top_k)
        gen_text = generate_response(
            tokenizer,
            model,
            q,
            system_prompt=sys_prompt,
            max_new_tokens=args.max_tokens,
            user_content=user_content,
        )
        predictions.append(gen_text)
        print(f"    [{idx+1}/{len(questions)}] Selesai di-generate")

    # 4. Perhitungan Metrik ROUGE
    results = compute_rouge_scores(predictions, ground_truths)

    print("\n" + "=" * 65)
    print("📈 HASIL AKHIR EVALUASI KUANTITATIF (ROUGE SCORE)")
    print("=" * 65)
    print(f"  • ROUGE-1 (Unigram Overlap)  : {results['ROUGE-1']}%")
    print(f"  • ROUGE-2 (Bigram Overlap)   : {results['ROUGE-2']}%")
    print(f"  • ROUGE-L (Longest Match)    : {results['ROUGE-L']}%")
    print("=" * 65 + "\n")

    return results


if __name__ == "__main__":
    main()
