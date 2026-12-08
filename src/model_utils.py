"""
Utilitas Bersama untuk Pemuatan Model, Kuantisasi 4-bit, dan Inferensi
Tugas PBA: Sistem Tanya Jawab Pedoman Akademik UIN Ar-Raniry 2023
"""

import os
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

try:
    from src.config import SYSTEM_PROMPT, DEFAULT_MODEL_ID, get_lora_dir, check_lora_compatibility
except ImportError:
    from config import SYSTEM_PROMPT, DEFAULT_MODEL_ID, get_lora_dir, check_lora_compatibility


def build_bnb_4bit_config(allow_cpu_offload: bool = False) -> BitsAndBytesConfig:
    """Membuat konfigurasi kuantisasi 4-bit NF4 (BitsAndBytes)."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        llm_int8_enable_fp32_cpu_offload=allow_cpu_offload,
    )


def _is_large_cpu_model(model_id: str) -> bool:
    """Mendeteksi model >= 3B yang perlu bfloat16 di CPU agar hemat RAM."""
    lowered = model_id.lower()
    return any(tag in lowered for tag in ("3b", "4b", "7b", "8b", "14b", "32b", "72b"))


def resolve_runtime_config(
    use_cuda: bool,
    load_in_4bit: bool = True,
    allow_cpu_offload: bool = False,
    model_id: str = DEFAULT_MODEL_ID,
):
    """Menentukan konfigurasi quantization, dtype, dan device_map sesuai hardware."""
    if use_cuda:
        bnb_config = build_bnb_4bit_config(allow_cpu_offload=allow_cpu_offload) if load_in_4bit else None
        torch_dtype = torch.float16
        device_map = "auto"
    else:
        bnb_config = None
        # Model <= 1.5B jauh lebih cepat di CPU dengan float32 (AVX2) dibanding bfloat16 emulasi
        torch_dtype = torch.bfloat16 if _is_large_cpu_model(model_id) else torch.float32
        device_map = {"": "cpu"}
    return bnb_config, torch_dtype, device_map


def _from_pretrained_cached(loader_cls, model_id: str, **kwargs):
    """Memuat dari Hugging Face dengan fallback cache lokal bila offline."""
    try:
        return loader_cls.from_pretrained(model_id, **kwargs)
    except OSError:
        return loader_cls.from_pretrained(model_id, local_files_only=True, **kwargs)


def load_tokenizer(model_id: str):
    """Memuat tokenizer dan memastikan pad_token terdefinisi."""
    tokenizer = _from_pretrained_cached(AutoTokenizer, model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(model_id: str, bnb_config, torch_dtype, device_map):
    """Memuat base causal language model dengan opsi kuantisasi dan efisiensi memori."""
    return _from_pretrained_cached(
        AutoModelForCausalLM,
        model_id,
        quantization_config=bnb_config,
        device_map=device_map,
        dtype=torch_dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )


def load_model_for_inference(
    base_model_id: str = DEFAULT_MODEL_ID,
    lora_dir: str | None = None,
    load_in_4bit: bool = True,
    title: str = "MEMUAT MODEL ASISTEN AKADEMIK",
):
    """Memuat base model (4-bit NF4 di CUDA / float32-bfloat16 di CPU) dan adapter LoRA jika kompatibel."""
    if lora_dir is None:
        lora_dir = get_lora_dir(base_model_id)

    use_cuda = torch.cuda.is_available()
    bnb_config, torch_dtype, device_map = resolve_runtime_config(
        use_cuda=use_cuda,
        load_in_4bit=load_in_4bit,
        allow_cpu_offload=True,
        model_id=base_model_id,
    )

    print("=" * 65)
    print(f"[*] {title}...")
    print("=" * 65)
    if use_cuda:
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[*] Perangkat Eksekusi : GPU CUDA ({torch.cuda.get_device_name(0)}, {vram_gb:.2f} GB VRAM)")
        print(f"[*] Mode Memori        : {'4-bit NF4 (BitsAndBytes)' if bnb_config else 'FP16'}")
    else:
        print("[*] Perangkat Eksekusi : CPU Mode")
        print(f"[*] Mode Memori        : {torch_dtype}")
        if _is_large_cpu_model(base_model_id):
            print("[!] Peringatan: Inferensi model >= 3B di CPU menggunakan bfloat16 dan berjalan lambat.")
            print("[i] Untuk akselerasi GPU, pastikan PyTorch CUDA terpasang.")

    print(f"[*] Base Model         : {base_model_id}")
    print(f"[*] Adapter LoRA       : {lora_dir}")

    tokenizer = load_tokenizer(base_model_id)
    base_model = load_base_model(base_model_id, bnb_config, torch_dtype, device_map)

    adapter_cfg_path = Path(lora_dir) / "adapter_config.json"
    if os.path.isdir(lora_dir) and adapter_cfg_path.is_file():
        compatible, adapter_base = check_lora_compatibility(lora_dir, base_model_id)
        if compatible:
            print(f"[+] Menghubungkan adapter LoRA dari {lora_dir}...")
            model = PeftModel.from_pretrained(base_model, lora_dir)
            print("[+] Model LoRA berhasil dimuat 100%!")
        else:
            print(
                f"[!] Adapter LoRA di {lora_dir} dilatih untuk '{adapter_base}', "
                f"tidak kompatibel dengan '{base_model_id}'. Menggunakan base model."
            )
            model = base_model
    else:
        print(f"[!] Adapter LoRA belum ditemukan di {lora_dir}. Menggunakan base model.")
        print(f"[i] Untuk melatih adapter LoRA, jalankan: python main.py train --model_id {base_model_id}")
        model = base_model

    model.eval()
    return tokenizer, model


def generate_response(
    tokenizer,
    model,
    query_text: str,
    system_prompt: str = SYSTEM_PROMPT,
    max_new_tokens: int = 200,
    user_content: str | None = None,
) -> str:
    """Menghasilkan respons deterministik dari prompt ChatML."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content if user_content is not None else query_text},
    ]
    input_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    target_device = model.device if model.device.type != "meta" else torch.device("cpu")
    inputs = tokenizer(input_text, return_tensors="pt").to(target_device)

    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=pad_token_id,
        )

    generated_ids = outputs[0][len(inputs.input_ids[0]):]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
