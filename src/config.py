"""
Konfigurasi Path dan Parameter Default Proyek PBA
"""

import json
import re
from pathlib import Path

# Path root proyek
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Base Model Hugging Face
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
LEGACY_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
QWEN3_4B_MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_EMBEDDING_MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Prompt Sistem Standar
SYSTEM_PROMPT = (
    "Anda adalah asisten AI resmi pedoman akademik Universitas Islam Negeri (UIN) Ar-Raniry Banda Aceh. "
    "Jawablah setiap pertanyaan mahasiswa secara santun, jelas, objektif, dan berlandaskan pada ketentuan buku pedoman akademik institusi. "
    "Selalu gunakan Bahasa Indonesia yang baik dan benar."
)

# Prompt Sistem Mode RAG (Grounded Generation)
RAG_SYSTEM_PROMPT = (
    "Anda adalah asisten AI resmi pedoman akademik Universitas Islam Negeri (UIN) Ar-Raniry Banda Aceh. "
    "Jawablah pertanyaan mahasiswa secara langsung (tanpa awalan 'Jawaban:'), santun, ringkas, dan HANYA berdasarkan kutipan resmi Buku Pedoman Akademik yang diberikan. "
    "Sebutkan angka atau ketentuan secara persis sesuai kutipan dan dilarang menambah rincian, nama, atau daftar yang tidak tertulis di dalam kutipan. "
    "Jika informasi yang ditanyakan tidak tercantum di dalam kutipan pedoman, sampaikan dengan jujur dan sopan bahwa hal tersebut tidak diatur dalam Buku Pedoman Akademik UIN Ar-Raniry 2023. "
    "Selalu gunakan Bahasa Indonesia yang baik dan benar."
)

def _slugify_model_id(model_id: str) -> str:
    """Membuat nama direktori aman dari model ID Hugging Face."""
    short_name = model_id.split("/")[-1].lower()
    slug = re.sub(r"[^a-z0-9]+", "_", short_name).strip("_")
    return slug or "custom_model"

def get_lora_dir(model_id: str | None = None) -> str:
    """Menentukan direktori adapter LoRA yang sesuai dengan base model."""
    target_model = model_id or DEFAULT_MODEL_ID

    if target_model == LEGACY_MODEL_ID:
        candidates = [
            PROJECT_ROOT / "models" / "qwen_uin_lora_final",
            PROJECT_ROOT / "models" / "qwen_uin_lora",
            PROJECT_ROOT / "qwen_uin_lora_final",
            Path("models/qwen_uin_lora_final"),
            Path("qwen_uin_lora_final"),
        ]
        for c in candidates:
            if c.exists():
                return str(c)
        return str(PROJECT_ROOT / "models" / "qwen_uin_lora_final")

    if target_model == QWEN3_4B_MODEL_ID:
        return str(PROJECT_ROOT / "models" / "qwen3_4b_uin_lora_final")

    return str(PROJECT_ROOT / "models" / f"{_slugify_model_id(target_model)}_uin_lora_final")

def check_lora_compatibility(lora_dir: str, base_model_id: str) -> tuple[bool, str | None]:
    """Memeriksa apakah adapter LoRA cocok dengan base model yang dipilih."""
    adapter_cfg_path = Path(lora_dir) / "adapter_config.json"
    if not adapter_cfg_path.is_file():
        return False, None

    try:
        with open(adapter_cfg_path, "r", encoding="utf-8") as f:
            adapter_cfg = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False, None

    adapter_base = adapter_cfg.get("base_model_name_or_path")
    if adapter_base and adapter_base != base_model_id:
        return False, adapter_base

    return True, adapter_base

def get_raw_pdf() -> str:
    """Mencari file PDF pedoman akademik mentah."""
    candidates = [
        PROJECT_ROOT / "data" / "raw" / "panduan_akademik_uin_2023.pdf",
        PROJECT_ROOT / "data" / "raw" / "pada panduan MBKM UIN-Ar Raniry. - 2023 - PANDUAN_AKADEMIK 2023 layout-eka.pdf",
        PROJECT_ROOT / "data" / "pada panduan MBKM UIN-Ar Raniry. - 2023 - PANDUAN_AKADEMIK 2023 layout-eka.pdf",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return str(PROJECT_ROOT / "data" / "raw" / "panduan_akademik_uin_2023.pdf")

def get_train_file() -> str:
    """Mencari file dataset training."""
    candidates = [
        PROJECT_ROOT / "data" / "processed" / "train_dataset.jsonl",
        PROJECT_ROOT / "data" / "train_dataset.jsonl",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return str(PROJECT_ROOT / "data" / "processed" / "train_dataset.jsonl")

def get_val_file() -> str:
    """Mencari file dataset validasi."""
    candidates = [
        PROJECT_ROOT / "data" / "processed" / "val_dataset.jsonl",
        PROJECT_ROOT / "data" / "val_dataset.jsonl",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return str(PROJECT_ROOT / "data" / "processed" / "val_dataset.jsonl")

def get_cleaned_json() -> str:
    """Mencari atau menentukan path cleaned JSON."""
    p = PROJECT_ROOT / "data" / "processed" / "cleaned_academic_guide.json"
    if p.exists() or (PROJECT_ROOT / "data" / "processed").exists():
        return str(p)
    return str(PROJECT_ROOT / "data" / "cleaned_academic_guide.json")

def get_cleaned_txt() -> str:
    """Mencari atau menentukan path cleaned TXT."""
    p = PROJECT_ROOT / "data" / "processed" / "cleaned_academic_guide.txt"
    if p.exists() or (PROJECT_ROOT / "data" / "processed").exists():
        return str(p)
    return str(PROJECT_ROOT / "data" / "cleaned_academic_guide.txt")


def get_rag_index_file() -> str:
    """Menentukan path file indeks vektor RAG."""
    p = PROJECT_ROOT / "data" / "processed" / "academic_guide_index.pt"
    if p.exists() or (PROJECT_ROOT / "data" / "processed").exists():
        return str(p)
    return str(PROJECT_ROOT / "data" / "academic_guide_index.pt")
