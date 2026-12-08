"""
Script Fine-Tuning LoRA / QLoRA Lokal untuk Model Qwen (Default: Qwen2.5-1.5B-Instruct)
Tugas PBA: Sistem Tanya Jawab Pedoman Akademik UIN Ar-Raniry 2023
Menggunakan Hugging Face Trainer & PEFT
"""

import os
import argparse
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import (
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
)

try:
    from src.config import PROJECT_ROOT, DEFAULT_MODEL_ID, get_train_file, get_val_file, get_lora_dir
    from src.model_utils import resolve_runtime_config, load_tokenizer, load_base_model
except ImportError:
    from config import PROJECT_ROOT, DEFAULT_MODEL_ID, get_train_file, get_val_file, get_lora_dir
    from model_utils import resolve_runtime_config, load_tokenizer, load_base_model


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-Tuning LoRA Lokal Pedoman Akademik UIN Ar-Raniry")
    parser.add_argument(
        "--model_id",
        type=str,
        default=DEFAULT_MODEL_ID,
        help=f"Model HuggingFace yang digunakan (default: {DEFAULT_MODEL_ID})"
    )
    parser.add_argument("--epochs", type=int, default=3, help="Jumlah epoch pelatihan (default: 3)")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size per device (default: 1)")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate (default: 2e-4)")
    parser.add_argument("--max_length", type=int, default=320, help="Max token length (default: 320)")
    parser.add_argument(
        "--target_modules",
        type=str,
        default="q_proj,v_proj",
        help="Target modules untuk LoRA (default: q_proj,v_proj)"
    )
    parser.add_argument("--train_file", type=str, default=get_train_file(), help="File dataset train")
    parser.add_argument("--val_file", type=str, default=get_val_file(), help="File dataset validasi")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Direktori output LoRA (default: otomatis sesuai model_id di folder models/)"
    )
    parser.add_argument(
        "--no_4bit",
        action="store_true",
        help="Nonaktifkan kuantisasi 4-bit QLoRA di CUDA (gunakan untuk GPU VRAM >= 16 GB)"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.output_dir is None:
        args.output_dir = get_lora_dir(args.model_id)

    use_cuda = torch.cuda.is_available()
    use_4bit = use_cuda and not args.no_4bit

    # 1. Konfigurasi Runtime & Kuantisasi 4-bit (QLoRA) jika CUDA tersedia
    bnb_config, torch_dtype, device_map = resolve_runtime_config(
        use_cuda=use_cuda,
        load_in_4bit=use_4bit,
        allow_cpu_offload=False,
        model_id=args.model_id,
    )

    print("=" * 65)
    print(f"[*] Target Model     : {args.model_id}")
    print(f"[*] Perangkat Akses  : {'CUDA (' + torch.cuda.get_device_name(0) + ')' if use_cuda else 'CPU Mode'}")
    if use_cuda:
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"[*] Kapasitas VRAM   : {vram_gb:.2f} GB")
        print(f"[*] Mode Training    : {'QLoRA 4-bit NF4' if use_4bit else 'LoRA FP16'}")
        if vram_gb < 6.0 and "4b" in args.model_id.lower():
            print("[!] Info VRAM: GPU <= 6 GB terdeteksi. Jika terjadi CUDA OOM pada model 4B,")
            print("    turunkan --max_length atau jalankan training di GPU cloud (Colab/Kaggle).")
    else:
        print(f"[!] Catatan: Berjalan di CPU Mode ({torch_dtype}).")
        print("[i] Training di CPU memerlukan waktu lebih lama dibanding GPU CUDA.")
    print(f"[*] Train Dataset    : {args.train_file}")
    print(f"[*] Val Dataset      : {args.val_file}")
    print(f"[*] Output Model     : {args.output_dir}")
    print("=" * 65)

    # 2. Inisialisasi Tokenizer
    print("[*] Mengunduh/memuat tokenizer...")
    tokenizer = load_tokenizer(args.model_id)

    # 3. Memuat Base Model
    print(f"[*] Memuat base model {args.model_id} (Dtype: {torch_dtype})...")
    model = load_base_model(args.model_id, bnb_config, torch_dtype, device_map)

    if use_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    elif use_cuda:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    # 4. Inisialisasi LoRA Adapter
    target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
    print(f"[*] Mengonfigurasi modul LoRA: target={target_modules}...")
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=target_modules,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, peft_config)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"[+] Parameter LoRA yang dilatih: {trainable:,} dari {total:,} ({100 * trainable / total:.2f}%)")

    # 5. Memuat Dataset dan Format Tokenisasi ChatML
    print("[*] Memuat & Tokenisasi dataset JSONL...")
    raw_dataset = load_dataset("json", data_files={"train": args.train_file, "validation": args.val_file})

    def preprocess_chat(example):
        messages = example["messages"]
        full_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )
        prompt_text = tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True
        )
        tokens = tokenizer(full_text, max_length=args.max_length, truncation=True)
        prompt_ids = tokenizer(prompt_text, max_length=args.max_length, truncation=True)["input_ids"]

        # Hitung panjang prefix prompt yang cocok agar loss hanya dihitung pada jawaban asisten
        prefix_len = 0
        for a, b in zip(tokens["input_ids"], prompt_ids):
            if a != b:
                break
            prefix_len += 1

        labels = tokens["input_ids"].copy()
        labels[:prefix_len] = [-100] * prefix_len
        tokens["labels"] = labels
        return tokens

    tokenized_dataset = raw_dataset.map(preprocess_chat, remove_columns=["messages"])

    # 6. Konfigurasi Standar TrainingArguments
    checkpoint_dir = str(PROJECT_ROOT / f"tmp_checkpoints_{Path(args.output_dir).name}")
    training_args = TrainingArguments(
        output_dir=checkpoint_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=2,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=3,
        logging_steps=2,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        fp16=use_cuda,
        use_cpu=not use_cuda,
        bf16=(torch_dtype == torch.bfloat16),
        max_grad_norm=0.3,
        optim="paged_adamw_8bit" if use_4bit else "adamw_torch",
        report_to="none"
    )

    # 7. Eksekusi Training dengan Hugging Face Trainer
    trainer = Trainer(
        model=model,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        args=training_args,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8, return_tensors="pt")
    )

    print("=" * 65)
    print(f"[*] Memulai Training ({args.epochs} Epochs)...")
    trainer.train()

    # 8. Menyimpan Adapter Akhir
    print("=" * 65)
    print(f"[*] Menyimpan Adapter LoRA ke: {args.output_dir}")
    os.makedirs(args.output_dir, exist_ok=True)
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("[+] Fine-Tuning Selesai dan Berhasil Disimpan!")

if __name__ == "__main__":
    main()
