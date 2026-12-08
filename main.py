"""
Main Entrypoint - Sistem Tanya Jawab Pedoman Akademik UIN Ar-Raniry
Tugas Pemrosesan Bahasa Alami (PBA)

Penggunaan:
    python main.py                # Menjalankan chatbot interaktif (default)
    python main.py ui             # Menjalankan antarmuka web Streamlit
    python main.py chat           # Menjalankan chatbot interaktif
    python main.py evaluate       # Menjalankan evaluasi kuantitatif ROUGE
    python main.py index          # Membangun indeks vektor RAG pedoman
    python main.py train          # Melatih model LoRA
    python main.py dataset        # Membangun dataset ChatML dari Q&A
    python main.py preprocess     # Mengekstrak & membersihkan PDF pedoman
"""

import sys
import argparse
import subprocess
from pathlib import Path

# Pastikan root direktori ada di sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def main():
    # Jika dijalankan tanpa sub-argumen apa pun, langsung arahkan ke chatbot
    if len(sys.argv) == 1:
        from src.chat import main as chat_main
        chat_main()
        return

    parser = argparse.ArgumentParser(
        description="Sistem Tanya Jawab Pedoman Akademik UIN Ar-Raniry (Tugas PBA)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Contoh Penggunaan:
  python main.py                      Jalankan chatbot interaktif (RAG + LoRA)
  python main.py ui                   Jalankan antarmuka web Streamlit
  python main.py chat --query "..."   Tanyakan langsung satu pertanyaan
  python main.py evaluate             Evaluasi metrik ROUGE pada dataset validasi
  python main.py index                Bangun indeks vektor RAG dari teks pedoman
  python main.py train                Latih ulang adapter LoRA
  python main.py dataset              Bangun ulang dataset JSONL ChatML
  python main.py preprocess           Ekstraksi teks bersih dari PDF buku pedoman
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="Perintah yang tersedia")

    # Subcommand: chat
    subparsers.add_parser("chat", help="Jalankan chatbot asisten akademik (default)")

    # Subcommand: ui
    subparsers.add_parser("ui", help="Jalankan antarmuka web Streamlit (app.py)")

    # Subcommand: evaluate
    subparsers.add_parser("evaluate", help="Jalankan evaluasi kuantitatif metrik ROUGE")

    # Subcommand: index
    subparsers.add_parser("index", help="Bangun indeks vektor RAG dari teks pedoman")

    # Subcommand: train
    subparsers.add_parser("train", help="Latih adapter LoRA model")

    # Subcommand: dataset
    subparsers.add_parser("dataset", help="Bangun dataset instruksi ChatML (train & val)")

    # Subcommand: preprocess
    subparsers.add_parser("preprocess", help="Ekstraksi teks dari PDF pedoman akademik")

    # Deteksi command pertama
    cmd = sys.argv[1].lower()
    
    if cmd == "chat":
        sys.argv.pop(1)
        from src.chat import main as chat_main
        chat_main()
    elif cmd == "ui":
        sys.argv.pop(1)
        result = subprocess.run(
            [sys.executable, "-m", "streamlit", "run", str(PROJECT_ROOT / "app.py"), *sys.argv[1:]],
            check=False,
        )
        if result.returncode != 0:
            sys.exit(result.returncode)
    elif cmd == "evaluate":
        sys.argv.pop(1)
        from src.evaluate import main as eval_main
        eval_main()
    elif cmd == "index":
        sys.argv.pop(1)
        from src.rag_retriever import AcademicGuideRetriever
        AcademicGuideRetriever().rebuild_index()
    elif cmd == "train":
        sys.argv.pop(1)
        from src.train import main as train_main
        train_main()
    elif cmd == "dataset":
        sys.argv.pop(1)
        from src.dataset_builder import build_instruction_dataset
        build_instruction_dataset()
    elif cmd == "preprocess":
        sys.argv.pop(1)
        from src.data_preprocessing import main as prep_main
        prep_main()
    elif cmd in ["-h", "--help"]:
        parser.print_help()
    else:
        # Jika bukan sub-command yang dikenal, teruskan semua argumen ke chat
        from src.chat import main as chat_main
        chat_main()

if __name__ == "__main__":
    main()
