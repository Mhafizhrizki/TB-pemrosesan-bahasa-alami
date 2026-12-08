"""
Antarmuka Web Interaktif (Streamlit) - Asisten Pedoman Akademik UIN Ar-Raniry 2023
Menggabungkan Retrieval-Augmented Generation (RAG Hibrida) dan PEFT/LoRA pada Qwen2.5.
"""

import base64
from pathlib import Path
import pandas as pd
import streamlit as st

try:
    from src.config import (
        DEFAULT_MODEL_ID,
        LEGACY_MODEL_ID,
        PROJECT_ROOT,
        check_lora_compatibility,
        get_lora_dir,
        get_rag_index_file,
    )
except ImportError:
    from config import (
        DEFAULT_MODEL_ID,
        LEGACY_MODEL_ID,
        PROJECT_ROOT,
        check_lora_compatibility,
        get_lora_dir,
        get_rag_index_file,
    )


LOGO_PATH = PROJECT_ROOT / "assets" / "uin_arraniry_logo.png"
DIAGRAM_PATH = PROJECT_ROOT / "docs" / "diagram_alur_penelitian.png"

SAMPLE_QUESTIONS = [
    ("Batas Kehadiran Kuliah", "Berapa syarat batas minimal kehadiran kuliah?"),
    ("Total SKS Lulus S1", "Berapa total SKS yang harus diselesaikan untuk lulus S1 di UIN Ar-Raniry?"),
    ("Batas Studi & DO", "Berapa semester batas maksimal kuliah S1 sebelum terkena drop out (DO)?"),
    ("Jumlah Fakultas", "Berapa fakultas yang ada di UIN Ar-Raniry?"),
]


def _encode_image_base64(image_path: Path) -> str | None:
    """Mengonversi file gambar lokal menjadi string base64 untuk tampilan HTML masthead."""
    if not image_path.is_file():
        return None
    return base64.b64encode(image_path.read_bytes()).decode("ascii")


def _inject_styles():
    """Menambahkan CSS sederhana, berwarna khas UIN Ar-Raniry, dan aksesibel."""
    st.markdown(
        """
        <style>
        .stApp {
            overflow-x: hidden;
        }
        button, [role="tab"], [role="button"], select, summary, input[type="checkbox"] {
            cursor: pointer;
        }
        button:disabled, select:disabled, input:disabled {
            cursor: not-allowed;
        }
        button:focus-visible, [role="tab"]:focus-visible, input:focus-visible,
        textarea:focus-visible, select:focus-visible, summary:focus-visible {
            outline: 2px solid #B45309 !important;
            outline-offset: 2px !important;
        }
        .stButton > button {
            min-height: 44px;
            background-color: #ECFDF5;
            color: #14532D;
            border: 1px solid #166534;
            border-radius: 10px;
            font-weight: 600;
            transition: background-color 0.15s ease, border-color 0.15s ease;
        }
        .stButton > button:hover:not(:disabled) {
            background-color: #D1FAE5;
            color: #14532D;
            border-color: #14532D;
        }
        .stButton > button:active:not(:disabled) {
            background-color: #14532D;
            color: #FFFFFF;
        }
        [data-baseweb="tab-list"] {
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 10px;
            padding: 4px;
            gap: 6px;
        }
        [role="tab"] {
            min-height: 44px;
            border-radius: 8px !important;
            padding: 6px 14px !important;
            color: #374151 !important;
            font-weight: 600 !important;
        }
        [role="tab"][aria-selected="true"] {
            background-color: #14532D !important;
            color: #FFFFFF !important;
            border-bottom: 3px solid #FBBF24 !important;
        }
        .uin-masthead {
            display: flex;
            align-items: center;
            gap: 16px;
            flex-wrap: wrap;
            padding: 16px 20px;
            margin-bottom: 14px;
            background-color: #14532D;
            border-bottom: 4px solid #FBBF24;
            border-radius: 12px;
        }
        .uin-logo-frame {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            background-color: #FFFFFF;
            border: 2px solid #FBBF24;
            border-radius: 10px;
            padding: 5px;
            flex-shrink: 0;
        }
        .uin-masthead-logo {
            width: 58px;
            height: 59px;
            display: block;
        }
        .uin-masthead-kicker {
            margin: 0 0 2px 0;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            color: #FDE68A;
        }
        .uin-masthead-title {
            margin: 0;
            font-size: clamp(1.25rem, 2.3vw, 1.65rem);
            font-weight: 700;
            color: #FFFFFF;
            line-height: 1.25;
        }
        .uin-masthead-subtitle {
            margin: 4px 0 0 0;
            font-size: 0.93rem;
            color: #ECFDF5;
            line-height: 1.4;
        }
        .uin-empty-box {
            padding: 16px 18px;
            margin: 6px 0 14px 0;
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-top: 3px solid #FBBF24;
            border-left: 5px solid #14532D;
            border-radius: 10px;
            color: #111827;
            overflow-wrap: anywhere;
        }
        .uin-empty-box h2 {
            margin: 0 0 6px 0;
            font-size: 1.08rem;
            color: #14532D;
        }
        .uin-empty-box p {
            margin: 0;
            color: #374151;
            line-height: 1.5;
        }
        [data-testid="stChatMessage"] {
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-left: 4px solid #14532D;
            border-radius: 10px;
            padding: 12px 14px;
            margin-bottom: 10px;
        }
        .uin-citation-card {
            padding: 10px 12px;
            margin-bottom: 8px;
            background-color: #F0FDF4;
            border: 1px solid #166534;
            border-left: 4px solid #14532D;
            border-radius: 8px;
            color: #111827;
            font-size: 0.92rem;
            line-height: 1.45;
            overflow-wrap: anywhere;
        }
        .uin-citation-meta {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            align-items: center;
            margin-bottom: 6px;
        }
        .uin-page-tag {
            background-color: #14532D;
            color: #FFFFFF;
            font-size: 0.8rem;
            font-weight: 700;
            padding: 2px 8px;
            border-radius: 6px;
        }
        .uin-score-tag {
            background-color: #FEF3C7;
            color: #92400E;
            font-size: 0.8rem;
            font-weight: 700;
            padding: 2px 8px;
            border-radius: 6px;
        }
        .uin-status-note {
            padding: 8px 10px;
            background-color: #FFFBEB;
            border: 1px solid #B45309;
            border-radius: 8px;
            color: #92400E;
            font-size: 0.88rem;
            margin-top: 6px;
        }
        .uin-kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
            gap: 12px;
            margin: 8px 0 18px 0;
        }
        .uin-kpi-card {
            padding: 12px 14px;
            border-radius: 10px;
            border: 1px solid #CBD5E1;
        }
        .uin-kpi-green {
            background-color: #F0FDF4;
            border-left: 5px solid #14532D;
        }
        .uin-kpi-gold {
            background-color: #FFFBEB;
            border-left: 5px solid #B45309;
        }
        .uin-kpi-mint {
            background-color: #ECFDF5;
            border-left: 5px solid #166534;
        }
        .uin-kpi-label {
            font-size: 0.82rem;
            font-weight: 700;
            color: #374151;
            margin-bottom: 2px;
        }
        .uin-kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #111827;
            line-height: 1.2;
        }
        .uin-kpi-sub {
            font-size: 0.8rem;
            color: #374151;
            margin-top: 2px;
        }
        @media (max-width: 640px) {
            .uin-masthead {
                padding: 12px 14px;
                gap: 12px;
            }
            .uin-masthead-logo {
                width: 48px;
                height: 49px;
            }
        }
        @media (prefers-reduced-motion: reduce) {
            * {
                transition: none !important;
                animation: none !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_masthead():
    """Menampilkan header institusi berwarna hijau-emas dengan logo resmi UIN Ar-Raniry."""
    logo_b64 = _encode_image_base64(LOGO_PATH)
    if logo_b64:
        logo_html = (
            '<div class="uin-logo-frame">'
            '<img class="uin-masthead-logo" width="58" height="59" '
            f'src="data:image/png;base64,{logo_b64}" '
            'alt="Logo Resmi UIN Ar-Raniry Banda Aceh" />'
            "</div>"
        )
    else:
        logo_html = ""

    st.markdown(
        f"""
        <header class="uin-masthead">
            {logo_html}
            <div>
                <p class="uin-masthead-kicker">UIN AR-RANIRY BANDA ACEH</p>
                <h1 class="uin-masthead-title">Asisten Pedoman Akademik</h1>
                <p class="uin-masthead-subtitle">
                    Tanya ketentuan kuliah 2023 lengkap dengan kutipan halaman sumber
                </p>
            </div>
        </header>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def load_cached_retriever():
    """Memuat retriever RAG sekali dan menyimpannya dalam cache aplikasi."""
    try:
        from src.rag_retriever import AcademicGuideRetriever
    except ImportError:
        from rag_retriever import AcademicGuideRetriever

    return AcademicGuideRetriever()


@st.cache_resource(max_entries=1, show_spinner=False)
def load_cached_llm(model_id: str, lora_dir: str):
    """Memuat model bahasa dan adapter LoRA dengan batas 1 model di RAM."""
    try:
        from src.model_utils import load_model_for_inference
    except ImportError:
        from model_utils import load_model_for_inference

    return load_model_for_inference(
        base_model_id=model_id,
        lora_dir=lora_dir,
        load_in_4bit=True,
        title="MEMUAT MODEL ASISTEN WEB",
    )


def _render_citations(matches: list[dict], rag_used: bool):
    """Menampilkan sumber halaman pedoman yang ditemukan untuk satu jawaban."""
    if not rag_used:
        st.caption("Mode LoRA murni aktif (tanpa pencarian kutipan dokumen).")
        return

    if not matches:
        st.markdown(
            '<div class="uin-status-note">'
            "Tidak ditemukan kutipan yang relevan pada Buku Pedoman Akademik 2023 untuk pertanyaan ini."
            "</div>",
            unsafe_allow_html=True,
        )
        return

    label = f"Rujukan Pedoman Akademik ({len(matches)} kutipan ditemukan)"
    with st.expander(label, expanded=False):
        for m in matches:
            excerpt = m["text"].replace("<", "&lt;").replace(">", "&gt;")
            st.markdown(
                f"""
                <div class="uin-citation-card">
                    <div class="uin-citation-meta">
                        <span class="uin-page-tag">Halaman {m['page']}</span>
                        <span class="uin-score-tag">Relevansi {m['score']:.2f}</span>
                    </div>
                    <div>{excerpt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _process_query(query_text: str, model_id: str, lora_dir: str, use_rag: bool, top_k: int, max_tokens: int):
    """Menjalankan retrieval dan inferensi model lalu menyimpan hasil ke riwayat percakapan."""
    st.session_state.messages.append({"role": "user", "content": query_text})
    try:
        try:
            from src.model_utils import generate_response
            from src.rag_retriever import prepare_rag_prompts
        except ImportError:
            from model_utils import generate_response
            from rag_retriever import prepare_rag_prompts

        with st.spinner("Memuat model dan mencari kutipan pedoman..."):
            retriever = load_cached_retriever() if use_rag else None
            tokenizer, model = load_cached_llm(model_id, lora_dir)

        with st.spinner("Menyusun jawaban sesuai pedoman akademik..."):
            sys_prompt, user_content, matches = prepare_rag_prompts(query_text, retriever, top_k=top_k)
            answer = generate_response(
                tokenizer,
                model,
                query_text,
                system_prompt=sys_prompt,
                max_new_tokens=max_tokens,
                user_content=user_content,
            )

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "matches": matches,
                "rag_used": use_rag,
            }
        )
    except Exception as exc:
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": None,
                "error": (
                    f"Gagal memproses pertanyaan ({exc}). "
                    "Pastikan indeks RAG (python main.py index) dan model lokal tersedia."
                ),
            }
        )


def _render_sidebar() -> tuple[str, str, bool, int, int]:
    """Merender panel pengaturan model, RAG, dan status sistem."""
    with st.sidebar:
        st.header("Pengaturan Asisten")

        model_options = [DEFAULT_MODEL_ID, LEGACY_MODEL_ID]
        model_id = st.selectbox(
            "Model Bahasa Dasar",
            options=model_options,
            index=0,
            help="Pilih model utama Qwen2.5-1.5B-Instruct atau model pembanding 0.5B.",
        )

        use_rag = st.toggle(
            "Aktifkan Pencarian Dokumen (RAG)",
            value=True,
            help="Mencari kutipan resmi dari 43 halaman pedoman akademik sebelum model menjawab.",
        )

        top_k = st.slider(
            "Jumlah Kutipan Rujukan",
            min_value=1,
            max_value=4,
            value=2,
            disabled=not use_rag,
            help="Jumlah potongan halaman pedoman yang disisipkan ke konteks jawaban.",
        )

        max_tokens = st.slider(
            "Batas Panjang Jawaban (token)",
            min_value=100,
            max_value=400,
            value=256,
            step=16,
        )

        lora_dir = get_lora_dir(model_id)
        compatible, _ = check_lora_compatibility(lora_dir, model_id)
        index_exists = Path(get_rag_index_file()).is_file()

        st.divider()
        st.subheader("Status Sistem")
        st.write(f"Indeks RAG: {'Tersedia (44 potongan)' if index_exists else 'Dibangun otomatis saat tanya jawab'}")
        st.write(f"Adapter LoRA: {'Terhubung' if compatible else 'Belum tersedia (pakai base model)'}")

        has_history = len(st.session_state.messages) > 0
        if st.button("Bersihkan Percakapan", width="stretch", disabled=not has_history):
            st.session_state.messages = []
            st.rerun()

    return model_id, lora_dir, use_rag, top_k, max_tokens


def _render_chat_tab(model_id: str, lora_dir: str, use_rag: bool, top_k: int, max_tokens: int):
    """Merender tab tanya jawab interaktif beserta status kosong, loading, dan error."""
    if not st.session_state.messages:
        st.markdown(
            """
            <section class="uin-empty-box">
                <h2>Mau tanya aturan kuliah apa hari ini?</h2>
                <p>
                    Pilih salah satu topik di bawah atau ketik pertanyaan di kolom chat.
                    Jawaban dirujuk langsung ke Buku Pedoman Akademik UIN Ar-Raniry 2023.
                </p>
            </section>
            """,
            unsafe_allow_html=True,
        )

        cols = st.columns(2)
        for idx, (label, sample_q) in enumerate(SAMPLE_QUESTIONS):
            with cols[idx % 2]:
                if st.button(label, key=f"sample_q_{idx}", width="stretch"):
                    _process_query(sample_q, model_id, lora_dir, use_rag, top_k, max_tokens)
                    st.rerun()
    else:
        _, reset_col = st.columns([4, 1])
        with reset_col:
            if st.button("Reset Chat", key="reset_chat_inline", width="stretch"):
                st.session_state.messages = []
                st.rerun()

    for msg in st.session_state.messages:
        role = msg["role"]
        with st.chat_message(role):
            if msg.get("error"):
                st.error(msg["error"])
            else:
                st.write(msg["content"])
                if role == "assistant":
                    _render_citations(msg.get("matches", []), msg.get("rag_used", True))

    user_prompt = st.chat_input("Tulis pertanyaan seputar pedoman akademik...")
    if user_prompt:
        _process_query(user_prompt.strip(), model_id, lora_dir, use_rag, top_k, max_tokens)
        st.rerun()


def _render_evaluation_tab():
    """Merender tab ringkasan hasil evaluasi kuantitatif ROUGE dan metode sistem."""
    st.markdown(
        """
        <section class="uin-kpi-grid" aria-label="Ringkasan Skor Evaluasi Utama">
            <div class="uin-kpi-card uin-kpi-green">
                <div class="uin-kpi-label">ROUGE-1 Utama</div>
                <div class="uin-kpi-value">43.06%</div>
                <div class="uin-kpi-sub">1.5B + LoRA + RAG Hibrida</div>
            </div>
            <div class="uin-kpi-card uin-kpi-gold">
                <div class="uin-kpi-label">ROUGE-2 Utama</div>
                <div class="uin-kpi-value">20.64%</div>
                <div class="uin-kpi-sub">Naik dari 14.17% (tanpa RAG)</div>
            </div>
            <div class="uin-kpi-card uin-kpi-mint">
                <div class="uin-kpi-label">ROUGE-L Utama</div>
                <div class="uin-kpi-value">39.48%</div>
                <div class="uin-kpi-sub">14 soal validasi terukur</div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Perbandingan Hasil Evaluasi ROUGE (14 Soal Validasi)")
    eval_df = pd.DataFrame(
        [
            {
                "Konfigurasi": "Baseline Qwen2.5-0.5B + LoRA Murni",
                "ROUGE-1 (%)": 33.73,
                "ROUGE-2 (%)": 15.57,
                "ROUGE-L (%)": 29.34,
            },
            {
                "Konfigurasi": "Qwen2.5-1.5B + LoRA Murni",
                "ROUGE-1 (%)": 36.89,
                "ROUGE-2 (%)": 14.17,
                "ROUGE-L (%)": 28.73,
            },
            {
                "Konfigurasi": "Sistem Utama: Qwen2.5-1.5B + LoRA + RAG Hibrida",
                "ROUGE-1 (%)": 43.06,
                "ROUGE-2 (%)": 20.64,
                "ROUGE-L (%)": 39.48,
            },
        ]
    )
    st.dataframe(eval_df, width="stretch", hide_index=True)

    chart_df = eval_df.set_index("Konfigurasi")[["ROUGE-1 (%)", "ROUGE-2 (%)", "ROUGE-L (%)"]]
    st.bar_chart(chart_df, color=["#14532D", "#B45309", "#374151"])

    st.subheader("Contoh Perbandingan Ketepatan Fakta (Sebelum vs Sesudah RAG)")
    facts_df = pd.DataFrame(
        [
            {"Pertanyaan": "Minimal kehadiran kuliah", "Tanpa RAG (1.5B)": "75% (Keliru)", "Dengan RAG + LoRA": "80% dari pertemuan (Halaman 39)"},
            {"Pertanyaan": "Total SKS kelulusan S1", "Tanpa RAG (1.5B)": "120 SKS (Keliru)", "Dengan RAG + LoRA": "144-160 SKS (Halaman 41)"},
            {"Pertanyaan": "Jumlah fakultas UIN Ar-Raniry", "Tanpa RAG (1.5B)": "3 Fakultas (Keliru)", "Dengan RAG + LoRA": "9 Fakultas (Halaman 11)"},
            {"Pertanyaan": "Harga seragam wisuda", "Tanpa RAG (1.5B)": "Tidak diuji", "Dengan RAG + LoRA": "Ditolak sopan (di luar pedoman)"},
        ]
    )
    st.dataframe(facts_df, width="stretch", hide_index=True)

    if DIAGRAM_PATH.is_file():
        st.subheader("Alur Arsitektur Penelitian")
        st.image(
            str(DIAGRAM_PATH),
            caption="Alur penelitian sistem tanya jawab pedoman akademik UIN Ar-Raniry berbasis RAG Hibrida dan LoRA.",
            alt="Diagram alur arsitektur sistem tanya jawab pedoman akademik UIN Ar-Raniry berbasis RAG Hibrida dan LoRA.",
            width="stretch",
        )


def main():
    st.set_page_config(
        page_title="Asisten Pedoman Akademik UIN Ar-Raniry",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    if "messages" not in st.session_state:
        st.session_state.messages = []

    _inject_styles()
    _render_masthead()

    model_id, lora_dir, use_rag, top_k, max_tokens = _render_sidebar()

    tab_chat, tab_eval = st.tabs(["Tanya Jawab", "Ringkasan Evaluasi & Metode"])
    with tab_chat:
        _render_chat_tab(model_id, lora_dir, use_rag, top_k, max_tokens)
    with tab_eval:
        _render_evaluation_tab()


if __name__ == "__main__":
    main()
