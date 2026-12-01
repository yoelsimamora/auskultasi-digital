"""
Auskultasi Digital: dashboard klasifikasi suara paru (ICBHI 2017)

Struktur repository:
    app.py
    icbhi_inference.py
    requirements.txt
    .streamlit/config.toml
    models/
        model_terbaik_4kelas.joblib
        model_terbaik_biner.joblib
        ringkasan_cv.csv            (opsional, untuk tab "Tentang model")
"""
import io
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

from icbhi_inference import ModelICBHI, baca_anotasi, segmen_jendela_tetap

st.set_page_config(
    page_title="Auskultasi Digital",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

FOLDER_MODEL = Path(__file__).parent / "models"
TUGAS = {
    "Jenis bunyi (Normal, Crackle, Wheeze, Both)": "4kelas",
    "Normal atau abnormal": "biner",
}

# Palet utama: Deep Forest Green (#1F3B2C) & Warm Parchment Cream (#F1E3D3)
INK = "#1F3B2C"
INK_DARK = "#14271D"
BG_CREAM = "#F1E3D3"
SIDEBAR_BG = "#1F3B2C"
SIDEBAR_TEXT = "#F1E3D3"
SIDEBAR_MUTED = "#CBBBA7"
SIDEBAR_ACCENT = "#E2B47D"
SURFACE = "#FAF4EC"
SURFACE_ALT = "#F5ECE0"
BORDER = "#D5C2AC"
MUTED = "#526358"

# Grid kertas grafik klinis hangat
PAPER_BG = "#FCF8F2"
GRID_MINOR = "#EDE0D0"
GRID_MAJOR = "#D8C3AA"

# Warna tetap per kelas bunyi
WARNA = {
    "Normal": "#2A7B6F",
    "Crackle": "#C86428",
    "Wheeze": "#2B6CB0",
    "Both": "#7B4B94",
    "Abnormal": "#B84A27",
}
URUTAN_KELAS = ["Normal", "Crackle", "Wheeze", "Both", "Abnormal"]

DESKRIPSI = {
    "Normal": {
        "ringkas": "Aliran udara vesikuler lembut tanpa suara tambahan.",
        "detail": "Energi akustik terkonsentrasi pada frekuensi rendah (100–200 Hz) dan meredup halus saat ekspirasi.",
        "ciri_spektrogram": "Pita energi rendah yang merata tanpa lonjakan tajam.",
    },
    "Crackle": {
        "ringkas": "Letupan singkat dan terputus (kurang dari 20 ms), seperti gemeresik.",
        "detail": "Muncul akibat pembukaan mendadak saluran napas kecil yang kolaps, umumnya terdengar saat inspirasi.",
        "ciri_spektrogram": "Garis vertikal tipis sesaat yang membentang ke frekuensi tinggi.",
    },
    "Wheeze": {
        "ringkas": "Bunyi bernada kontinu seperti siulan (lebih dari 100 ms).",
        "detail": "Dihasilkan oleh penyempitan saluran napas yang menyebabkan osilasi dinding bronkus.",
        "ciri_spektrogram": "Pita horizontal terang dan berkelanjutan pada frekuensi tertentu.",
    },
    "Both": {
        "ringkas": "Kombinasi crackle dan wheeze dalam satu siklus napas yang sama.",
        "detail": "Menunjukkan adanya gangguan aliran udara sekaligus keterlibatan saluran napas perifer.",
        "ciri_spektrogram": "Perpaduan garis vertikal singkat dan pita horizontal kontinu.",
    },
}

GELOMBANG_SVG = {
    "Normal": f'<svg viewBox="0 0 140 36" fill="none"><path d="M4 18 Q20 8, 36 18 T68 18 T100 18 T136 18" stroke="{WARNA["Normal"]}" stroke-width="2.4" stroke-linecap="round"/></svg>',
    "Crackle": f'<svg viewBox="0 0 140 36" fill="none"><path d="M4 18 H26 L30 5 L34 31 L38 14 L42 18 H74 L78 4 L82 32 L86 15 L90 18 H136" stroke="{WARNA["Crackle"]}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    "Wheeze": f'<svg viewBox="0 0 140 36" fill="none"><path d="M4 18 H24 C29 6, 33 30, 38 18 C43 6, 47 30, 52 18 C57 6, 61 30, 66 18 C71 6, 75 30, 80 18 C85 6, 89 30, 94 18 C99 6, 103 30, 108 18 H136" stroke="{WARNA["Wheeze"]}" stroke-width="2.2" stroke-linecap="round"/></svg>',
    "Both": f'<svg viewBox="0 0 140 36" fill="none"><path d="M4 18 H18 L22 5 L26 31 L30 18 C36 7, 41 29, 47 18 C53 7, 58 29, 64 18 C70 7, 75 29, 81 18 H94 L98 6 L102 30 L106 18 H136" stroke="{WARNA["Both"]}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:ital,wght@0,400;0,700;1,400&family=JetBrains+Mono:wght@500;600&display=swap');

html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, label {{
    font-family: 'Atkinson Hyperlegible', system-ui, sans-serif !important;
    color: {INK};
}}

/* Latar utama & header transparan */
.stApp {{
    background-color: {BG_CREAM};
}}
[data-testid="stHeader"] {{
    background-color: rgba(241, 227, 211, 0.85);
    backdrop-filter: blur(8px);
}}
.block-container {{
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1180px;
}}

/* =========================================================
   SIDEBAR GELAP (#1F3B2C) & KONTROL COLLAPSE/UNCOLLAPSE
   ========================================================= */
[data-testid="stSidebar"] {{
    background-color: {SIDEBAR_BG} !important;
    border-right: 1px solid rgba(241, 227, 211, 0.16);
}}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {{
    color: {SIDEBAR_TEXT} !important;
}}
[data-testid="stSidebar"] hr {{
    border-color: rgba(241, 227, 211, 0.2) !important;
}}

/* Radio button di dalam sidebar */
[data-testid="stSidebar"] [data-baseweb="radio"] > div:first-of-type {{
    background-color: #F1E3D3 !important;
}}

/* Bagian dalam lingkaran */
[data-testid="stSidebar"] [data-baseweb="radio"] > div:first-of-type > div {{
    background-color: #1F3B2C !important;
}}

/* Radio button yang belum dipilih */
[data-testid="stSidebar"] [data-baseweb="radio"]:not(:has(input:checked)) > div:first-of-type {{
    background-color: transparent !important;
    border: 2px solid #A9B7AD !important;
    box-sizing: border-box !important;
}}

/* Efek hover */
[data-testid="stSidebar"] [data-baseweb="radio"]:hover > div:first-of-type {{
    background-color: #F4C48E !important;
}}

/* Saat opsi dipilih */
[data-testid="stSidebar"] [data-baseweb="radio"]:has(input:checked) > div:first-of-type {{
    background-color: #D47A3A !important;
    border: none !important;
}}

[data-testid="stSidebar"] [data-baseweb="radio"]:has(input:checked) > div:first-of-type > div {{
    background-color: #FFFFFF !important;
}}

/* Slider di dalam sidebar */
[data-testid="stSidebar"] [data-baseweb="slider"] > div > div {{
    background-color: rgba(241, 227, 211, 0.28) !important;
}}
[data-testid="stSidebar"] [data-baseweb="slider"] > div > div > div {{
    background-color: #F4C48E !important;
}}
[data-testid="stSidebar"] [data-baseweb="slider"] [role="slider"] {{
    background-color: #F4C48E !important;
    border: 2px solid #1F3B2C !important;
    box-shadow: 0 0 0 2px #F4C48E !important;
}}
[data-testid="stSidebar"] [data-testid="stSliderThumbValue"],
[data-testid="stSidebar"] [data-testid="stThumbValue"] {{
    color: #F4C48E !important;
    font-weight: 700 !important;
}}
[data-testid="stSidebar"] [data-testid="stSliderTickBarMin"],
[data-testid="stSidebar"] [data-testid="stSliderTickBarMax"],
[data-testid="stSidebar"] [data-testid="stTickBarMin"],
[data-testid="stSidebar"] [data-testid="stTickBarMax"] {{
    color: #E5D6C3 !important;
    opacity: 1 !important;
}}
[data-testid="stSidebar"] [data-testid="stTooltipIcon"] svg {{
    fill: #E5D6C3 !important;
    color: #E5D6C3 !important;
}}

/* Tombol collapse (di dalam sidebar saat terbuka) */
[data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebarHeader"] button {{
    color: {SIDEBAR_TEXT} !important;
    border-radius: 8px !important;
}}
[data-testid="stSidebarCollapseButton"] button:hover,
[data-testid="stSidebarHeader"] button:hover {{
    background-color: rgba(241, 227, 211, 0.12) !important;
}}
[data-testid="stSidebarCollapseButton"] svg,
[data-testid="stSidebarHeader"] svg {{
    fill: {SIDEBAR_TEXT} !important;
    color: {SIDEBAR_TEXT} !important;
}}

/* Tombol uncollapse (muncul di area utama saat sidebar tertutup) */
[data-testid="collapsedControl"],
[data-testid="stExpandSidebarButton"] {{
    background-color: {SURFACE} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 10px !important;
    box-shadow: 0 2px 8px rgba(31, 59, 44, 0.12) !important;
}}
[data-testid="collapsedControl"] svg,
[data-testid="stExpandSidebarButton"] svg {{
    fill: {INK} !important;
    color: {INK} !important;
}}

/* Kotak catatan klinis khusus sidebar gelap */
.sidebar-disclaimer {{
    background-color: rgba(241, 227, 211, 0.08);
    border: 1px solid rgba(241, 227, 211, 0.2);
    border-left: 4px solid {SIDEBAR_ACCENT};
    border-radius: 10px;
    padding: 0.8rem 0.95rem;
    font-size: 0.86rem;
    color: {SIDEBAR_MUTED};
    line-height: 1.48;
    margin-top: 0.9rem;
}}
.sidebar-disclaimer strong {{
    color: {SIDEBAR_TEXT};
}}

/* =========================================================
   KONTEN UTAMA
   ========================================================= */
h1, h2, h3, h4 {{
    color: {INK} !important;
    letter-spacing: -0.015em;
}}

/* Hero Header */
.hero {{
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 2rem;
    align-items: center;
    background: linear-gradient(135deg, {SURFACE} 0%, {SURFACE_ALT} 100%);
    border: 1px solid {BORDER};
    border-left: 6px solid {INK};
    border-radius: 16px;
    padding: 1.5rem 1.8rem;
    margin-bottom: 1.4rem;
    box-shadow: 0 4px 18px rgba(31, 59, 44, 0.05);
}}
.hero-badge {{
    display: inline-block;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: {INK};
    background-color: {BG_CREAM};
    border: 1px solid {BORDER};
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    margin-bottom: 0.55rem;
}}
.hero .judul {{
    font-size: 2.35rem;
    line-height: 1.08;
    margin: 0;
    font-weight: 700;
    color: {INK};
}}
.hero p {{
    color: {MUTED};
    font-size: 1.02rem;
    max-width: 62ch;
    margin: 0.55rem 0 0 0;
    line-height: 1.5;
}}
.hero svg {{
    width: 138px;
    height: auto;
}}

/* Tab Navigasi */
[data-baseweb="tab-list"] {{
    gap: 0.5rem;
    border-bottom: 1px solid {BORDER};
    padding-bottom: 0.2rem;
}}
[data-baseweb="tab"] {{
    background-color: transparent !important;
    border-radius: 10px 10px 0 0 !important;
    padding: 0.55rem 1.1rem !important;
    color: {MUTED} !important;
    font-weight: 700 !important;
}}
[data-baseweb="tab"][aria-selected="true"] {{
    background-color: {SURFACE} !important;
    color: {INK} !important;
    border: 1px solid {BORDER} !important;
    border-bottom: 2px solid {INK} !important;
}}

/* File Uploader & Audio Input */
/* =========================================================
   AUDIO INPUT & TOMBOL MIKROFON
   ========================================================= */

/* Area perekaman */
[data-testid="stAudioInput"] {{
    background-color: #FAF4EC !important;
    border: 1.5px solid #D5C2AC !important;
    border-radius: 14px !important;
    padding: 1rem !important;
}}

/* Label audio input */
[data-testid="stAudioInput"] label {{
    color: #1F3B2C !important;
    font-weight: 700 !important;
}}

/* Tombol mikrofon */
[data-testid="stAudioInput"] button {{
    background-color: #1F3B2C !important;
    color: #F1E3D3 !important;
    border: 2px solid #D47A3A !important;
    border-radius: 50% !important;
    min-width: 46px !important;
    min-height: 46px !important;
    box-shadow: 0 2px 6px rgba(31, 59, 44, 0.18) !important;
    transition: all 0.2s ease !important;
}}

/* Ikon mikrofon */
[data-testid="stAudioInput"] button svg {{
    color: #F1E3D3 !important;
    stroke: #F1E3D3 !important;
    fill: none !important;
}}

/* Hover tombol mikrofon */
[data-testid="stAudioInput"] button:hover {{
    background-color: #D47A3A !important;
    border-color: #1F3B2C !important;
}}

/* Ikon ketika hover */
[data-testid="stAudioInput"] button:hover svg {{
    color: #FFFFFF !important;
    stroke: #FFFFFF !important;
}}

/* Focus keyboard */
[data-testid="stAudioInput"] button:focus-visible {{
    outline: 3px solid #E2B47D !important;
    outline-offset: 3px !important;
}}

/* Tombol disabled */
[data-testid="stAudioInput"] button:disabled {{
    background-color: #E5D6C3 !important;
    border-color: #B8A995 !important;
    color: #526358 !important;
    opacity: 1 !important;
}}

[data-testid="stFileUploaderDropzone"] {{
    background-color: {SURFACE};
    border: 1.5px dashed {BORDER};
    border-radius: 14px;
    padding: 1rem;
}}
[data-testid="stFileUploaderDropzone"]:hover {{
    border-color: {INK};
    background-color: #FCF8F2;
}}

/* Kartu Umum & Hasil Klinis */
.card {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 1.25rem 1.4rem;
    margin-bottom: 1.1rem;
    box-shadow: 0 2px 10px rgba(31, 59, 44, 0.04);
}}
.status-pill {{
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.82rem;
    font-weight: 700;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    margin-bottom: 0.5rem;
}}
.status-normal {{
    background-color: rgba(42, 123, 111, 0.14);
    color: #1E5B52;
    border: 1px solid rgba(42, 123, 111, 0.35);
}}
.status-abnormal {{
    background-color: rgba(200, 100, 40, 0.14);
    color: #9A4414;
    border: 1px solid rgba(200, 100, 40, 0.35);
}}
.stMarkdown p.lead, p.lead {{
    font-size: 1.32rem !important;
    font-weight: 700;
    color: {INK};
    max-width: 65ch;
    line-height: 1.38;
    margin: 0.15rem 0 0.75rem 0;
}}

/* Komposisi Siklus */
.komposisi {{
    display: flex;
    height: 16px;
    border-radius: 999px;
    overflow: hidden;
    background-color: {BG_CREAM};
    border: 1px solid {BORDER};
    margin: 0.5rem 0 0.7rem 0;
}}
.komposisi span {{
    display: block;
    height: 100%;
    transition: width 0.3s ease;
}}
.legenda {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem 1.2rem;
    color: {INK};
    font-size: 0.93rem;
}}
.legenda-item {{
    display: inline-flex;
    align-items: center;
    background-color: {BG_CREAM};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 0.22rem 0.65rem;
}}
.legenda i {{
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 3px;
    margin-right: 0.45rem;
}}

/* Grid Kartu Edukasi Bunyi */
.grid-bunyi {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 1rem;
    margin-top: 0.6rem;
}}
.kelas-card {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-top: 5px solid;
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    box-shadow: 0 2px 10px rgba(31, 59, 44, 0.04);
}}
.kelas-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.55rem;
}}
.kelas-title {{
    font-size: 1.18rem;
    font-weight: 700;
}}
.kelas-ringkas {{
    font-weight: 700;
    color: {INK};
    margin: 0 0 0.35rem 0;
    font-size: 0.98rem;
}}
.kelas-detail {{
    color: {MUTED};
    font-size: 0.92rem;
    margin: 0 0 0.65rem 0;
    line-height: 1.45;
}}
.kelas-spek {{
    font-size: 0.85rem;
    background-color: {BG_CREAM};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 0.45rem 0.65rem;
    color: {INK};
}}

/* Kartu Metrik Model */
.metric-box {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 14px;
    padding: 1.1rem 1.25rem;
    box-shadow: 0 2px 8px rgba(31, 59, 44, 0.04);
}}
.metric-label {{
    font-size: 0.86rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: {MUTED};
}}
.metric-val {{
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 2rem;
    font-weight: 600;
    color: {INK};
    margin: 0.2rem 0;
}}
.metric-sub {{
    font-size: 0.86rem;
    color: {MUTED};
}}

/* Catatan & Disclaimer Area Utama */
.catatan {{
    color: {MUTED};
    font-size: 0.89rem;
    line-height: 1.48;
}}
.disclaimer-box {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-left: 4px solid {INK};
    border-radius: 10px;
    padding: 0.75rem 0.9rem;
    font-size: 0.86rem;
    color: {MUTED};
    line-height: 1.45;
    margin-top: 0.8rem;
}}

/* Tombol Download */
.stDownloadButton > button {{
    background-color: {INK} !important;
    color: {BG_CREAM} !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.5rem 1.1rem !important;
    font-weight: 700 !important;
}}
.stDownloadButton > button:hover {{
    background-color: {INK_DARK} !important;
}}

@media (max-width: 768px) {{
    .hero {{ grid-template-columns: 1fr; }}
    .hero svg {{ display: none; }}
    .hero .judul {{ font-size: 1.85rem; }}
    .grid-bunyi {{ grid-template-columns: 1fr; }}
}}

/* =========================================================
   TOMBOL UMUM
   ========================================================= */

.stButton > button {{
    background-color: #1F3B2C !important;
    color: #F1E3D3 !important;
    border: 1px solid #1F3B2C !important;
    border-radius: 9px !important;
    font-weight: 700 !important;
}}

/* Hover tombol umum */
.stButton > button:hover {{
    background-color: #D47A3A !important;
    color: #FFFFFF !important;
    border-color: #D47A3A !important;
}}

/* =========================================================
   TOMBOL UPLOAD
   ========================================================= */

[data-testid="stFileUploaderDropzone"] button {{
    background-color: #1F3B2C !important;
    color: #F1E3D3 !important;
    border: 1px solid #1F3B2C !important;
    border-radius: 9px !important;
}}

[data-testid="stFileUploaderDropzone"] button:hover {{
    background-color: #D47A3A !important;
    color: #FFFFFF !important;
    border-color: #D47A3A !important;
}}
</style>
"""

PARU_SVG = f"""
<svg viewBox="0 0 130 105" fill="none" stroke="{INK}" stroke-width="2.8" stroke-linecap="round"
     stroke-linejoin="round" aria-hidden="true">
  <circle cx="65" cy="52" r="48" fill="{BG_CREAM}" stroke="{BORDER}" stroke-width="1.5"/>
  <path d="M65 12 V42 M65 42 C59 48 55 50 51 52 M65 42 C71 48 75 50 79 52"/>
  <path d="M51 30 C35 24 19 42 17 66 C16 80 24 89 37 87 C46 85 52 78 52 67 V52" fill="{SURFACE}"/>
  <path d="M79 30 C95 24 111 42 113 66 C114 80 106 89 93 87 C84 85 78 78 78 67 V52" fill="{SURFACE}"/>
  <path d="M26 68 h5 l3 -8 l4 14 l3 -6 h5" stroke="{WARNA['Crackle']}" stroke-width="2.3"/>
  <path d="M84 65 c4 -5 7 5 11 0 s7 5 11 0" stroke="{WARNA['Wheeze']}" stroke-width="2.3"/>
</svg>
"""


def _ambil_secret(kunci):
    try:
        return st.secrets.get(kunci)
    except Exception:
        return None


@st.cache_resource(max_entries=1, show_spinner="Memuat model...")
def muat_model(slug):
    path = FOLDER_MODEL / f"model_terbaik_{slug}.joblib"
    if not path.exists():
        url = _ambil_secret(f"MODEL_URL_{slug.upper()}")
        if not url:
            raise FileNotFoundError(
                f"File models/{path.name} belum ada. Salin file model dari Google Drive ke folder models/, "
                f"atau isi secret MODEL_URL_{slug.upper()} di pengaturan aplikasi."
            )
        import gdown
        FOLDER_MODEL.mkdir(exist_ok=True)
        gdown.download(url, str(path), quiet=True, fuzzy=True)
    return ModelICBHI.muat(path)


def simpan_sementara(berkas, akhiran):
    with tempfile.NamedTemporaryFile(suffix=akhiran, delete=False) as f:
        f.write(berkas.getvalue())
        return f.name


def strip_ritme(audio_bytes, hasil):
    """Gelombang suara di atas kertas grafik klinis hangat, dengan pita prediksi per siklus."""
    x, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    x = x - x.mean()
    x = x / (np.abs(x).max() + 1e-9)
    durasi = len(x) / sr
    langkah = max(1, len(x) // 24000)
    t = np.arange(len(x))[::langkah] / sr

    fig, (ax, ax_p) = plt.subplots(
        2, 1, figsize=(12, 3.7), sharex=True, gridspec_kw={"height_ratios": [4, 1.05], "hspace": 0.08}
    )
    fig.patch.set_alpha(0)
    ax.set_facecolor(PAPER_BG)

    for v in np.arange(0, durasi + 0.2, 0.2):
        is_major = abs(v - round(v)) < 1e-6
        ax.axvline(
            v,
            color=GRID_MAJOR if is_major else GRID_MINOR,
            lw=0.9 if is_major else 0.5,
            zorder=0,
        )
    for h in np.arange(-1, 1.01, 0.25):
        ax.axhline(
            h,
            color=GRID_MAJOR if h in (-1, 0, 1) else GRID_MINOR,
            lw=0.6 if h == 0 else 0.5,
            zorder=0,
        )

    for r in hasil.itertuples():
        if r.prediksi != "Normal":
            ax.axvspan(r.start, r.end, color=WARNA.get(r.prediksi, MUTED), alpha=0.14, lw=0, zorder=1)

    ax.plot(t, x[::langkah], color=INK, lw=0.6, zorder=2)
    ax.set_ylim(-1.05, 1.05)
    ax.set_yticks([])
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BORDER)

    ax_p.set_facecolor("none")
    for r in hasil.itertuples():
        w = r.end - r.start
        ax_p.barh(
            0, w, left=r.start, height=0.82,
            color=WARNA.get(r.prediksi, MUTED), edgecolor=PAPER_BG, lw=1.4
        )
        if w > durasi / 26:
            ax_p.text(
                r.start + w / 2, 0, r.prediksi,
                ha="center", va="center", color="white",
                fontsize=8.5, fontweight="bold"
            )
    ax_p.set_ylim(-0.5, 0.5)
    ax_p.set_yticks([])
    ax_p.set_xlim(0, durasi)
    ax_p.set_xlabel("Waktu (detik)", color=INK, fontsize=9.5, fontweight="bold")
    ax_p.tick_params(colors=MUTED, labelsize=8.5)
    for s in ["top", "right", "left"]:
        ax_p.spines[s].set_visible(False)
    ax_p.spines["bottom"].set_color(BORDER)
    return fig


def spektrogram(audio_bytes):
    import librosa
    import librosa.display
    from icbhi_inference import ke_4khz, bandpass, zscore, TARGET_SR, BAND

    x, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    x = zscore(bandpass(ke_4khz(x - x.mean(), sr)))
    S = librosa.power_to_db(
        librosa.feature.melspectrogram(
            y=x, sr=TARGET_SR, n_fft=256, win_length=100, hop_length=40,
            n_mels=40, fmin=BAND[0], fmax=BAND[1]
        ),
        ref=np.max,
    )
    fig, ax = plt.subplots(figsize=(12, 2.7))
    fig.patch.set_alpha(0)
    librosa.display.specshow(
        S, sr=TARGET_SR, hop_length=40, x_axis="time", y_axis="mel",
        fmin=BAND[0], fmax=BAND[1], ax=ax,
        cmap="mako" if "mako" in plt.colormaps() else "viridis",
    )
    ax.set_xlabel("Waktu (detik)", color=INK, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Frekuensi (Hz)", color=INK, fontsize=9.5, fontweight="bold")
    ax.tick_params(colors=MUTED, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
    fig.tight_layout()
    return fig


def komposisi_html(jumlah, total):
    bar = "".join(
        f'<span style="width:{100 * v / total:.2f}%;background:{WARNA.get(k, MUTED)}" title="{k}: {v}"></span>'
        for k, v in jumlah.items() if v > 0
    )
    leg = "".join(
        f'<span class="legenda-item"><i style="background:{WARNA.get(k, MUTED)}"></i>'
        f'<b>{k}</b>: {v} siklus ({v / total:.0%})</span>'
        for k, v in jumlah.items()
    )
    return f'<div class="komposisi">{bar}</div><div class="legenda">{leg}</div>'


# ---------------------------------------------------------------------------
# Tata letak
# ---------------------------------------------------------------------------
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    f"""<div class="hero">
<div>
<span class="hero-badge">ICBHI 2017 · Respiratory Acoustics</span>
<div class="judul" role="heading" aria-level="1">Auskultasi Digital</div>
<p>Unggah rekaman stetoskop untuk memetakan bunyi napas tambahan pada setiap siklus respirasi.
Dilengkapi visualisasi strip ritme, spektrogram Mel, dan probabilitas per segmen.</p>
</div>
{PARU_SVG}
</div>""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### Pengaturan Analisis")
    pilihan = st.radio("Mode klasifikasi", list(TUGAS))
    slug = TUGAS[pilihan]

    st.markdown("---")
    panjang_jendela = st.slider(
        "Panjang potongan tanpa anotasi (detik)", 1.0, 5.0, 2.5, 0.5,
        help="Dipakai otomatis hanya jika file anotasi siklus (.txt) tidak diunggah.",
    )
    st.markdown(
        '<div class="sidebar-disclaimer">'
        '<strong>Catatan Klinis:</strong> Hasil analisis ini ditujukan untuk keperluan riset dan pembelajaran. '
        'Bukan pengganti pemeriksaan fisik maupun diagnosis oleh tenaga kesehatan.'
        '</div>',
        unsafe_allow_html=True,
    )

try:
    model = muat_model(slug)
except Exception as e:
    st.error(f"Model belum bisa dimuat. {e}")
    st.stop()

tab_analisis, tab_bunyi, tab_model = st.tabs(["Analisis rekaman", "Kenali bunyi paru", "Tentang model"])

with tab_analisis:
    mode = st.segmented_control(
        "Sumber suara", ["Unggah file", "Rekam langsung"], default="Unggah file",
        selection_mode="single", key="mode_sumber",
    ) or "Unggah file"

    txt_up = None
    if mode == "Unggah file":
        kiri, kanan = st.columns(2)
        wav_up = kiri.file_uploader("Rekaman stetoskop (.wav)", type=["wav"])
        txt_up = kanan.file_uploader(
            "Anotasi siklus napas (.txt, opsional)", type=["txt"],
            help="Format ICBHI: satu siklus per baris (waktu mulai & selesai dalam detik). "
                 "Tanpa anotasi, rekaman dibagi menggunakan jendela tetap.",
        )
        petunjuk = (
            "Unggah berkas rekaman **.wav** untuk memulai analisis. Anda dapat menggunakan sampel dari "
            "folder pada dataset ICBHI 2017 beserta berkas pasangannya."
        )
    else:
        st.markdown(
            '<p class="catatan">Tekan tombol mikrofon, izinkan akses browser, lalu bernapas perlahan dan dalam '
            'selama 15–20 detik. Hasil terbaik diperoleh menggunakan stetoskop digital di ruangan tenang.</p>',
            unsafe_allow_html=True,
        )
        wav_up = st.audio_input("Rekam suara napas", sample_rate=16000)
        petunjuk = "Belum ada rekaman. Tekan tombol mikrofon di atas untuk mulai merekam suara napas."
        st.warning(
            "Model dilatih pada rekaman stetoskop klinis. Mikrofon laptop atau ponsel memiliki respons frekuensi "
            "berbeda sehingga hasil perekaman langsung hanya bersifat demonstratif."
        )

    if wav_up is None:
        st.info(petunjuk)
    else:
        audio = wav_up.getvalue()
        nama_file = "rekaman_mikrofon.wav" if mode == "Rekam langsung" else wav_up.name
        wav_path = simpan_sementara(wav_up, ".wav")
        txt_path = simpan_sementara(txt_up, ".txt") if txt_up is not None else None
        hasil = None
        try:
            durasi = sf.info(wav_path).duration
            if txt_path:
                segmen = [(s, min(e, durasi)) for s, e in baca_anotasi(txt_path) if s < durasi and e > s]
                sumber = "siklus napas dari file anotasi (.txt)"
            else:
                segmen = segmen_jendela_tetap(durasi, panjang=panjang_jendela)
                sumber = (
                    f"potongan jendela tetap {panjang_jendela:g} detik "
                    f"(unggah file anotasi .txt untuk segmentasi siklus presisi)"
                )
            if durasi < 3:
                segmen = []
                st.error(
                    f"Rekaman terlalu pendek ({durasi:.1f} detik). "
                    f"Gunakan rekaman minimal beberapa siklus napas (sekitar 15 detik)."
                )
            elif not segmen:
                st.error("Tidak ada siklus yang berada dalam rentang durasi rekaman. Periksa kembali file anotasi.")
            else:
                with st.spinner("Menganalisis karakteristik akustik rekaman..."):
                    hasil = model.prediksi_rekaman(wav_path, segmen=segmen)
        except Exception as e:
            st.error(f"File tidak dapat diproses: {e}. Pastikan berkas berformat .wav yang valid.")
        finally:
            for p in (wav_path, txt_path):
                if p and os.path.exists(p):
                    os.remove(p)

        if hasil is not None:
            n = len(hasil)
            n_abn = int((hasil.prediksi != "Normal").sum())
            n_norm = n - n_abn

            if n_abn == 0:
                badge_cls = "status-normal"
                badge_txt = "● Tidak Terdeteksi Bunyi Tambahan"
                kalimat = f"Seluruh {n} siklus napas terklasifikasi Normal oleh model."
            else:
                badge_cls = "status-abnormal"
                badge_txt = f"▲ Terdeteksi pada {n_abn} dari {n} Siklus"
                kalimat = f"Bunyi napas tambahan terdeteksi pada {n_abn} dari {n} siklus yang dianalisis."

            urut = [k for k in URUTAN_KELAS if k in model.kelas]
            hitung_kelas = hasil.prediksi.value_counts().reindex(urut, fill_value=0)

            st.markdown(
                f"""<div class="card">
<span class="status-pill {badge_cls}">{badge_txt}</span>
<p class="lead">{kalimat}</p>
{komposisi_html(hitung_kelas, n)}
<p class="catatan" style="margin-top:0.75rem;margin-bottom:0;">
Durasi rekaman <b>{durasi:.1f} detik</b> · Segmentasi berdasarkan {sumber}.
</p>
</div>""",
                unsafe_allow_html=True,
            )

            col_aud, col_k1, col_k2, col_k3 = st.columns([2.2, 1, 1, 1])
            with col_aud:
                st.audio(audio, format="audio/wav")
            col_k1.metric("Total Siklus", f"{n}")
            col_k2.metric("Siklus Normal", f"{n_norm}")
            col_k3.metric("Siklus Abnormal", f"{n_abn}")

            st.markdown("#### Strip ritme & pemetaan siklus")
            st.pyplot(strip_ritme(audio, hasil), clear_figure=True)

            with st.expander("Lihat spektrogram Mel (rentang frekuensi paru)"):
                st.pyplot(spektrogram(audio), clear_figure=True)
                st.caption(
                    "Panduan baca: Crackle tampak sebagai garis vertikal tajam yang singkat (< 20 ms), "
                    "sedangkan wheeze muncul sebagai pita horizontal kontinu (> 100 ms)."
                )

            st.markdown("#### Rincian prediksi per siklus")
            tampil = hasil.copy()
            tampil.insert(0, "siklus", np.arange(1, n + 1))
            kol_p = [f"p_{k}" for k in URUTAN_KELAS if f"p_{k}" in tampil.columns]
            tampil = tampil[["siklus", "start", "end", "prediksi"] + kol_p]
            st.dataframe(
                tampil,
                hide_index=True,
                width="stretch",
                column_config={
                    "siklus": st.column_config.NumberColumn("Siklus", format="%d"),
                    "start": st.column_config.NumberColumn("Mulai (dtk)", format="%.2f"),
                    "end": st.column_config.NumberColumn("Selesai (dtk)", format="%.2f"),
                    "prediksi": st.column_config.TextColumn("Prediksi"),
                    **{
                        c: st.column_config.ProgressColumn(
                            f"Peluang {c[2:]}", min_value=0, max_value=1, format="%.2f"
                        )
                        for c in kol_p
                    },
                },
            )
            st.download_button(
                "Unduh hasil analisis (.csv)",
                tampil.to_csv(index=False).encode("utf-8"),
                file_name=f"hasil_{Path(nama_file).stem}.csv",
                mime="text/csv",
            )

with tab_bunyi:
    st.markdown(
        "Empat kategori utama siklus napas dalam dataset **ICBHI 2017** beserta karakteristik visualnya:"
    )
    kartu_html = ['<div class="grid-bunyi">']
    for k, info in DESKRIPSI.items():
        kartu_html.append(
            f'<div class="kelas-card" style="border-top-color:{WARNA[k]}">'
            f'<div class="kelas-head">'
            f'<span class="kelas-title" style="color:{WARNA[k]}">{k}</span>'
            f'{GELOMBANG_SVG[k]}'
            f'</div>'
            f'<p class="kelas-ringkas">{info["ringkas"]}</p>'
            f'<p class="kelas-detail">{info["detail"]}</p>'
            f'<div class="kelas-spek"><b>Pola spektrogram:</b> {info["ciri_spektrogram"]}</div>'
            f'</div>'
        )
    kartu_html.append("</div>")
    st.markdown("".join(kartu_html), unsafe_allow_html=True)

    st.markdown(
        '<div class="disclaimer-box">'
        'Pada mode klasifikasi <b>"Normal atau abnormal"</b>, kategori <i>Crackle</i>, <i>Wheeze</i>, dan '
        '<i>Both</i> digabungkan menjadi satu kelas <b>Abnormal</b> untuk skrining awal.'
        '</div>',
        unsafe_allow_html=True,
    )

with tab_model:
    b, m = model.bundle, model.bundle["metrik_cv"]
    st.markdown(
        f"""<div class="card">
<span class="hero-badge">Arsitektur & Dataset Latih</span>
<p class="lead" style="margin-bottom:0.35rem;">{b['nama_model']}</p>
<p class="catatan" style="margin:0;">
Dilatih menggunakan <b>{b['n_siklus_latih']:,} siklus napas</b> dari <b>{b['n_pasien_latih']} pasien</b>
pada Respiratory Sound Database ICBHI 2017 dengan skema validasi silang 5-fold berbasis pasien (<i>patient-wise split</i>).
</p>
</div>""",
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f"""<div class="metric-box">
<div class="metric-label">ICBHI Score</div>
<div class="metric-val">{m['ICBHI']:.3f}</div>
<div class="metric-sub">Rata-rata Specificity & Sensitivity (baseline acak/mayoritas: 0.500)</div>
</div>""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""<div class="metric-box">
<div class="metric-label">Specificity (Sp)</div>
<div class="metric-val">{m['Sp']:.3f}</div>
<div class="metric-sub">Proporsi siklus normal yang dikenali tepat sebagai normal</div>
</div>""",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""<div class="metric-box">
<div class="metric-label">Sensitivity (Se)</div>
<div class="metric-val">{m['Se']:.3f}</div>
<div class="metric-sub">Proporsi siklus abnormal yang terdeteksi sesuai kelasnya</div>
</div>""",
            unsafe_allow_html=True,
        )

    path_cv = FOLDER_MODEL / "ringkasan_cv.csv"
    if path_cv.exists():
        st.markdown("#### Perbandingan model pada validasi silang")
        cv = pd.read_csv(path_cv).rename(columns={"task": "Kelas", "model": "Model", "macro_F1": "Macro F1"})
        kol = [c for c in ["Kelas", "Model", "ICBHI", "Macro F1"] if c in cv.columns]
        df_fmt = cv[kol].copy()

        for c in ["ICBHI", "macro_F1"]:
            if c in df_fmt.columns:
                df_fmt[c] = df_fmt[c].map(lambda x: f"{x:.3f}" if pd.notnull(x) else "")

        header_html = "".join(f"<th>{c}</th>" for c in df_fmt.columns)
        rows_html = "".join(
            "<tr>" + "".join(f"<td>{val}</td>" for val in row) + "</tr>"
            for row in df_fmt.itertuples(index=False)
        )

        st.markdown(
            f"<style>"
            f".tabel-cv {{ width: 100%; border-collapse: separate; border-spacing: 0; "
            f"background-color: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; "
            f"overflow: hidden; font-size: 0.94rem; }}"
            f".tabel-cv th {{ background-color: {INK}; color: #FFFFFF !important; text-align: center; "
            f"font-weight: 700; padding: 0.75rem 0.8rem; border-bottom: 1px solid {BORDER}; }}"
            f".tabel-cv td {{ text-align: center; padding: 0.65rem 0.8rem; "
            f"border-bottom: 1px solid {BORDER}; color: {INK}; }}"
            f".tabel-cv tbody tr:last-child td {{ border-bottom: none; }}"
            f"</style>"
            f'<table class="tabel-cv"><thead><tr>{header_html}</tr></thead><tbody>{rows_html}</tbody></table>',
            unsafe_allow_html=True,
        )
