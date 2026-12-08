"""
Sistem Tanya Jawab Asisten Akademik UIN Ar-Raniry 2023
Model Berbasis Qwen, Parameter-Efficient Fine-Tuning (PEFT / LoRA), dan RAG
Tugas PBA: Pemrosesan Bahasa Alami
"""

import argparse

# Pastikan import dari src atau root berjalan mulus
try:
    from src.config import DEFAULT_MODEL_ID, get_lora_dir
    from src.model_utils import load_model_for_inference, generate_response
    from src.rag_retriever import AcademicGuideRetriever, prepare_rag_prompts
except ImportError:
    from config import DEFAULT_MODEL_ID, get_lora_dir
    from model_utils import load_model_for_inference, generate_response
    from rag_retriever import AcademicGuideRetriever, prepare_rag_prompts


def parse_args():
    parser = argparse.ArgumentParser(description="Chatbot Asisten Akademik UIN Ar-Raniry (RAG + LoRA)")
    parser.add_argument(
        "--model_id",
        type=str,
        default=DEFAULT_MODEL_ID,
        help=f"Base model ID HuggingFace (default: {DEFAULT_MODEL_ID})"
    )
    parser.add_argument(
        "--lora_dir",
        type=str,
        default=None,
        help="Direktori bobot LoRA adapter (default: auto-detect sesuai model_id di folder models/)"
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=256,
        help="Jumlah maksimum token yang di-generate (default: 256)"
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Pertanyaan langsung (satu kali eksekusi tanpa masuk ke loop interaktif)"
    )
    parser.add_argument(
        "--no_4bit",
        action="store_true",
        help="Nonaktifkan kuantisasi 4-bit di CUDA (gunakan FP16 penuh)"
    )
    parser.add_argument(
        "--no_rag",
        action="store_true",
        help="Nonaktifkan pencarian dokumen RAG (gunakan model LoRA tanpa rujukan)"
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=2,
        help="Jumlah kutipan pedoman teratas yang disertakan pada RAG (default: 2)"
    )
    return parser.parse_args()


def load_fine_tuned_model(base_model_id=DEFAULT_MODEL_ID, lora_dir=None, load_in_4bit=True):
    tokenizer, model = load_model_for_inference(
        base_model_id=base_model_id,
        lora_dir=lora_dir,
        load_in_4bit=load_in_4bit,
        title="MEMUAT MODEL ASISTEN AKADEMIK (QWEN / LoRA)",
    )
    return tokenizer, model, model.device


def _answer_with_rag(tokenizer, model, retriever, query_text, top_k, max_tokens):
    sys_prompt, user_content, matches = prepare_rag_prompts(query_text, retriever, top_k=top_k)
    if retriever is not None:
        if matches:
            pages = ", ".join(f"Halaman {m['page']} (skor {m['score']:.2f})" for m in matches)
            print(f"[*] Sumber Pedoman: {pages}")
        else:
            print("[!] Sumber Pedoman: Tidak ditemukan pasal relevan di buku pedoman.")

    return generate_response(
        tokenizer,
        model,
        query_text,
        system_prompt=sys_prompt,
        max_new_tokens=max_tokens,
        user_content=user_content,
    )


def main():
    args = parse_args()
    lora_dir = args.lora_dir if args.lora_dir is not None else get_lora_dir(args.model_id)
    retriever = None if args.no_rag else AcademicGuideRetriever()

    tokenizer, model, _ = load_fine_tuned_model(
        base_model_id=args.model_id,
        lora_dir=lora_dir,
        load_in_4bit=not args.no_4bit,
    )

    if args.query:
        print(f"\n[Pertanyaan]: {args.query}")
        ans = _answer_with_rag(tokenizer, model, retriever, args.query, args.top_k, args.max_tokens)
        print(f"[Jawaban Asisten]:\n{ans}\n")
        return

    mode_label = "LoRA murni" if args.no_rag else "RAG + LoRA"
    print("\n" + "=" * 65)
    print(f"🤖 ASISTEN AKADEMIK UIN AR-RANIRY ({args.model_id} | {mode_label})")
    print("Silakan ajukan pertanyaan seputar aturan & regulasi akademik.")
    print("Ketik 'exit' atau 'quit' untuk mengakhiri percakapan.")
    print("=" * 65 + "\n")

    while True:
        try:
            user_input = input("\n[Mahasiswa] > ").strip()
            if not user_input:
                continue
            if user_input.lower() in ["exit", "quit", "keluar"]:
                print("\nTerima kasih telah berkonsultasi. Semoga sukses perkuliahannya!")
                break

            print("[Asisten sedang memproses jawaban...]")
            response = _answer_with_rag(tokenizer, model, retriever, user_input, args.top_k, args.max_tokens)
            print(f"\n[Asisten]:\n{response}\n")
            print("-" * 65)
        except (KeyboardInterrupt, EOFError):
            print("\nSesi berakhir. Sampai jumpa!")
            break


if __name__ == "__main__":
    main()
