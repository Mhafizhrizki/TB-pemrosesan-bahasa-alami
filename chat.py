"""
Program Chat Interaktif Asisten Akademik UIN Ar-Raniry 2023
Tugas PBA: Pemrosesan Bahasa Alami
Shortcut untuk menjalankan src.chat
"""

import sys
from pathlib import Path

# Pastikan root direktori ada di sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.chat import main

if __name__ == "__main__":
    main()
