"""
Script Fine-Tuning LoRA / QLoRA Lokal untuk Model Qwen2.5
Tugas PBA: Sistem Tanya Jawab Pedoman Akademik UIN Ar-Raniry 2023
Menggunakan Hugging Face Trainer & PEFT (Standar Industri, Rock-Solid)
"""

import os
import argparse
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training
)

def parse_args():
    parser = argparse.ArgumentParser(description="Fine-Tuning LoRA Lokal Pedoman Akademik UIN Ar-Raniry")
    parser.add_argument(
        "--model_id",
        type=str,
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Model HuggingFace yang digunakan (default: Qwen/Qwen2.5-0.5B-Instruct atau Qwen/Qwen2.5-1.5B-Instruct)"
    )
    parser.add_argument("--epochs", type=int, default=3, help="Jumlah epoch pelatihan (default: 3)")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size per device (default: 1)")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate (default: 2e-4)")
    default_train = os.path.join("data", "train_dataset.jsonl") if os.path.exists(os.path.join("data", "train_dataset.jsonl")) else "train_dataset.jsonl"
    default_val = os.path.join("data", "val_dataset.jsonl") if os.path.exists(os.path.join("data", "val_dataset.jsonl")) else "val_dataset.jsonl"
    parser.add_argument("--train_file", type=str, default=default_train, help="File dataset train")
    parser.add_argument("--val_file", type=str, default=default_val, help="File dataset validasi")
    parser.add_argument("--output_dir", type=str, default="./qwen_uin_lora_final", help="Direktori output LoRA")
    return parser.parse_args()

def main():
    args = parse_args()
    
    use_cuda = torch.cuda.is_available()
    print("=" * 65)
    print(f"[*] Target Model     : {args.model_id}")
    print(f"[*] Perangkat Akses  : {'CUDA (NVIDIA RTX 3050)' if use_cuda else 'CPU Mode'}")
    if use_cuda:
        print(f"[*] Nama GPU         : {torch.cuda.get_device_name(0)}")
        print(f"[*] Kapasitas VRAM   : {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
    else:
        print("[!] Catatan: Berjalan di CPU. Model 0.5B sangat cepat untuk training lokal.")
        print("    (Untuk GPU CUDA: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124)")
    print("=" * 65)

    # 1. Konfigurasi Kuantisasi 4-bit (QLoRA) jika CUDA tersedia
    if use_cuda:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True
        )
        torch_dtype = torch.float16
        device_map = "auto"
    else:
        bnb_config = None
        torch_dtype = torch.float32
        device_map = {"": "cpu"}

    # 2. Inisialisasi Tokenizer
    print("[*] Mengunduh/memuat tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 3. Memuat Base Model
    print(f"[*] Memuat base model {args.model_id}...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map=device_map,
        torch_dtype=torch_dtype,
        trust_remote_code=True
    )

    if use_cuda:
        model = prepare_model_for_kbit_training(model)
        model.gradient_checkpointing_enable()

    # 4. Inisialisasi LoRA Adapter
    print("[*] Mengonfigurasi modul LoRA...")
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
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
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False
        )
        tokens = tokenizer(text, max_length=512, truncation=True)
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    tokenized_dataset = raw_dataset.map(preprocess_chat, remove_columns=["messages"])

    # 6. Konfigurasi Standar TrainingArguments
    training_args = TrainingArguments(
        output_dir="./tmp_checkpoints",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=2,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=3,
        logging_steps=2,
        eval_strategy="epoch",
        save_strategy="epoch",
        fp16=use_cuda,
        bf16=False,
        max_grad_norm=0.3,
        optim="paged_adamw_8bit" if use_cuda else "adamw_torch",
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
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print("[+] Fine-Tuning Selesai dan Berhasil Disimpan!")

if __name__ == "__main__":
    main()
