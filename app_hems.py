import os
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import hems_engine as engine

# ==========================================
# 1. KONFIGURASI HALAMAN & SESSION STATE
# ==========================================
st.set_page_config(
    page_title="HEMS Studio — Hybrid PSO-GWO",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

ALGO_OPTIONS = [
    "Bandingkan Semua (PSO vs GWO vs Hybrid)",
    "Hybrid PSO-GWO",
    "PSO",
    "GWO",
]

if "algo_mode" not in st.session_state:
    st.session_state["algo_mode"] = ALGO_OPTIONS[0]


def set_algo_mode(mode_name: str):
    st.session_state["algo_mode"] = mode_name


def render_html(html_str: str):
    """Render HTML dengan menghapus indentasi agar Markdown tidak membacanya sebagai code block."""
    cleaned = "\n".join(line.strip() for line in html_str.strip().splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


# ==========================================
# 2. LOAD DATASET MELALUI BACKEND ENGINE
# ==========================================
@st.cache_data
def cached_load_dataset(path):
    return engine.load_and_prepare_dataset(path)


if os.path.exists(engine.DEFAULT_CSV_PATH):
    df_all, house_options, house_label_map, day_options, day_label_map = cached_load_dataset(
        engine.DEFAULT_CSV_PATH
    )
else:
    st.error(f"File `{engine.DEFAULT_CSV_PATH}` tidak ditemukan di folder proyek!")
    uploaded = st.file_uploader(f"Upload file `{engine.DEFAULT_CSV_PATH}` di sini:", type=["csv"])
    if uploaded is not None:
        df_all, house_options, house_label_map, day_options, day_label_map = engine.load_and_prepare_dataset(
            uploaded
        )
    else:
        st.stop()

n_houses_total = len(house_options)
n_days_total = len(day_options)
tgl_mulai = day_options["Tanggal"].iloc[0]
tgl_akhir = day_options["Tanggal"].iloc[-1]


# ==========================================
# 3. SIDEBAR: MODERN SAAS NAVIGATION & CONTROLS
# ==========================================
with st.sidebar:
    render_html("""
    <div class="brand-wrap">
        <div class="brand-icon">⚡</div>
        <div>
            <div class="brand-title">HEMS Studio</div>
            <div class="brand-sub">Hybrid PSO-GWO Engine</div>
        </div>
    </div>
    """)

    light_mode = st.toggle("☀️ Light Mode (Cocok Proyektor)", value=False)

    render_html('<div class="nav-label">TARGET SIMULASI</div>')
    selected_id = st.selectbox(
        "Profil Rumah",
        options=list(house_label_map.keys()),
        format_func=lambda x: house_label_map[x],
        help="Pilih salah satu dari 5 profil rumah dengan golongan daya PLN berbeda.",
    )
    selected_day = st.selectbox(
        "Hari Observasi",
        options=list(day_label_map.keys()),
        format_func=lambda x: day_label_map[x],
        help=f"Rentang observasi {n_days_total} hari ({tgl_mulai} s.d. {tgl_akhir}).",
    )

    meta_sel = house_options[house_options["ID_Rumah"] == selected_id].iloc[0]

    # SINKRON DENGAN SHORTCUT ALGORITMA DI HALAMAN UTAMA
    render_html('<div class="nav-label">ALGORITMA OPTIMASI</div>')
    algo_mode = st.selectbox(
        "Pilih Algoritma (Tab 1)",
        options=ALGO_OPTIONS,
        key="algo_mode",
        help="Tersinkronisasi otomatis dengan tombol Shortcut Cepat di halaman utama.",
    )
    algo_pilihan = "ALL" if algo_mode.startswith("Bandingkan") else algo_mode

    render_html('<div class="nav-label">MODE EKSEKUSI</div>')
    preset = st.radio(
        "Preset Kecepatan",
        ["Demo Cepat (5 Runs)", "Standar (10 Runs)", "Final Paper (30 Runs)"],
        index=1,
        label_visibility="collapsed",
        help="Gunakan 'Demo Cepat' saat presentasi live, dan 'Final Paper (30 Runs)' untuk data statistik lengkap.",
    )
    default_runs = {"Demo Cepat (5 Runs)": 5, "Standar (10 Runs)": 10, "Final Paper (30 Runs)": 30}[preset]

    render_html('<div class="nav-label">KONFIGURASI LANJUTAN</div>')
    with st.expander("⚙️ MCB, Tarif & Parameter", expanded=False):
        P_MAX = st.number_input(
            "Batas MCB (kW)",
            min_value=0.45,
            max_value=15.0,
            value=float(meta_sel["Batas_MCB_kW"]),
            step=0.1,
            key=f"mcb_{selected_id}",
        )
        tarif_normal = st.number_input(
            "Tarif Normal (Rp/kWh)",
            value=float(meta_sel["Tarif_Normal_Rp_kWh"]),
            step=10.0,
            key=f"tnorm_{selected_id}",
        )
        tarif_peak = st.number_input(
            "Tarif Peak 17.00–21.59 (Rp/kWh)",
            value=float(meta_sel["Tarif_Peak_Rp_kWh"]),
            step=10.0,
            key=f"tpeak_{selected_id}",
        )

        st.markdown("---")
        pop_size = st.slider("Ukuran Populasi (N)", 10, 60, 30, step=5)
        max_iter = st.slider("Iterasi Maksimum (T_max)", 20, 200, 100, step=10)
        n_runs = st.slider("Override Jumlah Runs", 1, 30, default_runs)

        w_pso = st.slider("PSO Inertia Weight (w)", 0.1, 1.0, 0.7, 0.05)
        c1_pso = st.slider("PSO Cognitive (c1)", 0.5, 2.5, 1.5, 0.1)
        c2_pso = st.slider("PSO Social (c2)", 0.5, 2.5, 1.5, 0.1)

    render_html(f"""
    <div class="sidebar-footer">
        <div><span class="dot-green"></span> Engine: <b>hems_engine.py</b></div>
        <div style="margin-top:4px; opacity:0.75;">Dataset: {n_houses_total} Rumah &times; {n_days_total} Hari</div>
    </div>
    """)


# ==========================================
# 4. MODERN DESIGN SYSTEM CSS (TAILWIND / SHADCN INSPIRED)
# ==========================================
if light_mode:
    T = {
        "bg": "#F8FAFC",
        "sidebar_bg": "#FFFFFF",
        "card_bg": "#FFFFFF",
        "card_hover": "#F8FAFC",
        "border": "#E2E8F0",
        "text": "#0F172A",
        "muted": "#64748B",
        "accent": "#4F46E5",
        "accent_soft": "rgba(79, 70, 229, 0.10)",
        "success": "#059669",
        "success_soft": "rgba(5, 150, 105, 0.12)",
        "danger": "#E11D48",
        "danger_soft": "rgba(225, 29, 72, 0.10)",
        "warn": "#D97706",
        "warn_soft": "rgba(217, 119, 6, 0.12)",
        "tab_bg": "#F1F5F9",
        "tab_active": "#FFFFFF",
        "shadow": "0 1px 3px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04)",
    }
else:
    T = {
        "bg": "#09090B",
        "sidebar_bg": "#0F1117",
        "card_bg": "#131620",
        "card_hover": "#1A1F2E",
        "border": "#232838",
        "text": "#F8FAFC",
        "muted": "#94A3B8",
        "accent": "#6366F1",
        "accent_soft": "rgba(99, 102, 241, 0.16)",
        "success": "#10B981",
        "success_soft": "rgba(16, 185, 129, 0.15)",
        "danger": "#F43F5E",
        "danger_soft": "rgba(244, 63, 94, 0.15)",
        "warn": "#F59E0B",
        "warn_soft": "rgba(245, 158, 11, 0.15)",
        "tab_bg": "#131620",
        "tab_active": "#1E2436",
        "shadow": "0 4px 20px rgba(0, 0, 0, 0.28)",
    }

st.markdown(
    f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }}

    .stApp {{
        background-color: {T['bg']};
        color: {T['text']};
    }}
    section[data-testid="stSidebar"] {{
        background-color: {T['sidebar_bg']};
        border-right: 1px solid {T['border']};
    }}
    section[data-testid="stSidebar"] * {{
        color: {T['text']};
    }}

    #MainMenu {{visibility: hidden;}}
    footer {{visibility: hidden;}}
    header[data-testid="stHeader"] {{
        background: transparent;
    }}
    .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1380px;
    }}

    .brand-wrap {{
        display: flex;
        align-items: center;
        gap: 0.75rem;
        padding: 0.6rem 0.75rem;
        margin-bottom: 1rem;
        background: {T['card_bg']};
        border: 1px solid {T['border']};
        border-radius: 12px;
    }}
    .brand-icon {{
        width: 38px;
        height: 38px;
        border-radius: 10px;
        background: linear-gradient(135deg, #4F46E5 0%, #06B6D4 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.2rem;
        color: white;
        box-shadow: 0 4px 12px rgba(79, 70, 229, 0.35);
    }}
    .brand-title {{
        font-weight: 800;
        font-size: 1.05rem;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }}
    .brand-sub {{
        font-size: 0.74rem;
        color: {T['muted']};
        font-weight: 500;
    }}
    .nav-label {{
        font-size: 0.70rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        color: {T['muted']};
        margin: 1.1rem 0 0.4rem 0.1rem;
        text-transform: uppercase;
    }}
    .sidebar-footer {{
        margin-top: 1.35rem;
        padding: 0.75rem 0.85rem;
        border-radius: 10px;
        background: {T['card_bg']};
        border: 1px solid {T['border']};
        font-size: 0.78rem;
        color: {T['muted']};
    }}
    .dot-green {{
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #10B981;
        margin-right: 5px;
    }}

    .topbar-card {{
        background: {T['card_bg']};
        border: 1px solid {T['border']};
        border-radius: 16px;
        padding: 1.35rem 1.65rem;
        margin-bottom: 1.25rem;
        box-shadow: {T['shadow']};
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: center;
        gap: 1rem;
    }}
    .breadcrumb {{
        font-size: 0.76rem;
        font-weight: 600;
        color: {T['accent']};
        letter-spacing: 0.03em;
        margin-bottom: 0.25rem;
    }}
    .topbar-title {{
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        color: {T['text']};
        margin: 0;
        line-height: 1.2;
    }}
    .topbar-sub {{
        font-size: 0.88rem;
        color: {T['muted']};
        margin-top: 0.3rem;
    }}
    .pill-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }}
    .pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.35rem 0.75rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        border: 1px solid {T['border']};
        background: {T['bg']};
        color: {T['text']};
    }}
    .pill-accent {{
        background: {T['accent_soft']};
        color: {T['accent']};
        border-color: transparent;
    }}

    .shortcut-label {{
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: {T['muted']};
        text-transform: uppercase;
        margin: 0.25rem 0 0.45rem 0;
    }}

    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 0.9rem;
        margin: 0.75rem 0 1.25rem 0;
    }}
    .kpi-grid-3 {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.9rem;
        margin: 0.75rem 0 1.25rem 0;
    }}
    @media (max-width: 900px) {{
        .kpi-grid, .kpi-grid-3 {{
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }}
    }}
    .kpi-card {{
        background: {T['card_bg']};
        border: 1px solid {T['border']};
        border-radius: 14px;
        padding: 1.05rem 1.2rem;
        box-shadow: {T['shadow']};
        transition: border-color 0.2s ease, transform 0.2s ease;
    }}
    .kpi-card:hover {{
        border-color: {T['accent']};
        transform: translateY(-1px);
    }}
    .kpi-top {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.55rem;
    }}
    .kpi-label {{
        font-size: 0.78rem;
        font-weight: 600;
        color: {T['muted']};
    }}
    .kpi-icon {{
        width: 30px;
        height: 30px;
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.9rem;
        background: {T['accent_soft']};
        color: {T['accent']};
    }}
    .kpi-value {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.45rem;
        font-weight: 700;
        color: {T['text']};
        letter-spacing: -0.02em;
        line-height: 1.2;
    }}
    .kpi-sub {{
        margin-top: 0.45rem;
        font-size: 0.76rem;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        padding: 0.18rem 0.55rem;
        border-radius: 999px;
    }}
    .sub-neutral {{ background: {T['tab_bg']}; color: {T['muted']}; }}
    .sub-success {{ background: {T['success_soft']}; color: {T['success']}; }}
    .sub-danger  {{ background: {T['danger_soft']}; color: {T['danger']}; }}
    .sub-accent  {{ background: {T['accent_soft']}; color: {T['accent']}; }}

    .verdict-banner {{
        background: {T['card_bg']};
        border: 1px solid {T['border']};
        border-left: 4px solid {T['success']};
        border-radius: 14px;
        padding: 1.1rem 1.35rem;
        margin: 0.9rem 0 1.1rem 0;
        box-shadow: {T['shadow']};
    }}
    .verdict-banner.info {{
        border-left-color: {T['accent']};
    }}
    .verdict-title {{
        font-size: 0.95rem;
        font-weight: 700;
        color: {T['text']};
        margin-bottom: 0.4rem;
    }}
    .verdict-body {{
        font-size: 0.87rem;
        color: {T['muted']};
        line-height: 1.55;
    }}
    .verdict-body b {{
        color: {T['text']};
    }}

    .section-hdr {{
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin: 1.1rem 0 0.55rem 0;
    }}
    .section-hdr h3 {{
        margin: 0;
        font-size: 1.05rem;
        font-weight: 700;
        color: {T['text']};
    }}
    .section-hdr span {{
        font-size: 0.78rem;
        color: {T['muted']};
    }}

    .stTabs [data-baseweb="tab-list"] {{
        gap: 0.4rem;
        background-color: {T['tab_bg']};
        padding: 0.35rem;
        border-radius: 12px;
        border: 1px solid {T['border']};
    }}
    .stTabs [data-baseweb="tab"] {{
        height: 40px;
        border-radius: 9px;
        padding: 0 1.1rem;
        font-weight: 600;
        font-size: 0.86rem;
        color: {T['muted']};
        border: none !important;
        background: transparent;
    }}
    .stTabs [aria-selected="true"] {{
        background-color: {T['tab_active']} !important;
        color: {T['text']} !important;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.12);
    }}
    .stTabs [data-baseweb="tab-highlight"] {{
        display: none;
    }}

    button[kind="primary"] {{
        background: linear-gradient(135deg, #4F46E5 0%, #2563EB 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 11px !important;
        font-weight: 700 !important;
        font-size: 0.90rem !important;
        padding: 0.55rem 1.1rem !important;
        box-shadow: 0 4px 14px rgba(79, 70, 229, 0.32) !important;
        transition: all 0.2s ease !important;
    }}
    button[kind="primary"]:hover {{
        filter: brightness(1.08);
        transform: translateY(-1px);
    }}
    button[kind="secondary"] {{
        background-color: {T['card_bg']} !important;
        color: {T['text']} !important;
        border: 1px solid {T['border']} !important;
        border-radius: 11px !important;
        font-weight: 600 !important;
        font-size: 0.86rem !important;
        transition: all 0.18s ease !important;
    }}
    button[kind="secondary"]:hover {{
        border-color: {T['accent']} !important;
        color: {T['accent']} !important;
    }}

    div[data-testid="stExpander"] {{
        background-color: {T['card_bg']};
        border: 1px solid {T['border']};
        border-radius: 14px;
    }}
    div[data-testid="stDataFrame"], div[data-testid="stDataEditor"] {{
        border: 1px solid {T['border']};
        border-radius: 12px;
        overflow: hidden;
    }}
</style>
""",
    unsafe_allow_html=True,
)


# ==========================================
# 5. HELPER KOMPONEN UI & GRAFIK MODERN
# ==========================================
def render_kpi_cards(cards, cols=4):
    grid_cls = "kpi-grid" if cols == 4 else "kpi-grid-3"
    html_items = []
    for c in cards:
        badge_cls = c.get("badge_cls", "sub-neutral")
        card_html = (
            f'<div class="kpi-card">'
            f'<div class="kpi-top">'
            f'<span class="kpi-label">{c["label"]}</span>'
            f'<span class="kpi-icon">{c["icon"]}</span>'
            f'</div>'
            f'<div class="kpi-value">{c["value"]}</div>'
            f'<div class="kpi-sub {badge_cls}">{c["sub"]}</div>'
            f'</div>'
        )
        html_items.append(card_html)
    st.markdown(f'<div class="{grid_cls}">{"".join(html_items)}</div>', unsafe_allow_html=True)


def make_convergence_figure(all_curves, title, is_light=True):
    bg = "#FFFFFF" if is_light else "#131620"
    fg = "#0F172A" if is_light else "#F8FAFC"
    muted = "#64748B" if is_light else "#94A3B8"
    grid_c = "#E2E8F0" if is_light else "#232838"

    fig, ax = plt.subplots(figsize=(7, 4.1), facecolor=bg)
    ax.set_facecolor(bg)
    styles = {
        "PSO": ("--", "#F59E0B"),
        "GWO": ("-.", "#A855F7"),
        "Hybrid PSO-GWO": ("-", "#3B82F6"),
    }
    for name, curve in all_curves.items():
        ls, clr = styles.get(name, ("-", "#3B82F6"))
        ax.plot(curve, linestyle=ls, color=clr, linewidth=2.3, label=name)
    ax.set_title(title, fontsize=11, fontweight="bold", color=fg, pad=10)
    ax.set_xlabel("Iterasi", color=muted, fontsize=9)
    ax.set_ylabel("Nilai Fungsi Objektif (Rp)", color=muted, fontsize=9)
    ax.tick_params(colors=muted, labelsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.55, color=grid_c)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(grid_c)
    ax.spines["bottom"].set_color(grid_c)
    leg = ax.legend(frameon=True, facecolor=bg, edgecolor=grid_c, fontsize=8.5)
    for txt in leg.get_texts():
        txt.set_color(fg)
    fig.tight_layout()
    return fig


def make_load_profile_figure(baseline_power, opt_power, p_max, best_algo, title, is_light=True):
    bg = "#FFFFFF" if is_light else "#131620"
    fg = "#0F172A" if is_light else "#F8FAFC"
    muted = "#64748B" if is_light else "#94A3B8"
    grid_c = "#E2E8F0" if is_light else "#232838"
    peak_fill = "#FEF3C7" if is_light else "#F59E0B"
    peak_alpha = 0.70 if is_light else 0.14
    mcb_color = "#0F172A" if is_light else "#F8FAFC"

    fig, ax = plt.subplots(figsize=(7, 4.1), facecolor=bg)
    ax.set_facecolor(bg)
    hours = np.arange(24)

    ax.axvspan(16.5, 21.5, color=peak_fill, alpha=peak_alpha, zorder=0, label="Zona Peak (17.00–21.59)")
    ax.bar(hours - 0.19, baseline_power, width=0.38, label="Sebelum Optimasi", color="#F43F5E", alpha=0.85, zorder=2)
    ax.bar(hours + 0.19, opt_power, width=0.38, label=f"Sesudah ({best_algo})", color="#3B82F6", alpha=0.95, zorder=3)
    ax.axhline(p_max, color=mcb_color, linestyle="--", linewidth=1.5, zorder=4, label=f"Batas MCB ({p_max:.1f} kW)")

    ax.set_xticks(hours)
    ax.set_xticklabels([f"{h:02d}" for h in hours], fontsize=7.8)
    ax.set_title(title, fontsize=11, fontweight="bold", color=fg, pad=10)
    ax.set_xlabel("Jam Operasional (00.00 – 23.00)", color=muted, fontsize=9)
    ax.set_ylabel("Total Daya (kW)", color=muted, fontsize=9)
    ax.tick_params(colors=muted, labelsize=8.5)
    ax.grid(True, axis="y", linestyle="--", alpha=0.55, color=grid_c, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(grid_c)
    ax.spines["bottom"].set_color(grid_c)
    leg = ax.legend(fontsize=7.8, loc="upper left", frameon=True, facecolor=bg, edgecolor=grid_c)
    for txt in leg.get_texts():
        txt.set_color(fg)
    fig.tight_layout()
    return fig


def make_batch_bar_figure(df_summary_nd, n_days, n_houses, is_light=True):
    bg = "#FFFFFF" if is_light else "#131620"
    fg = "#0F172A" if is_light else "#F8FAFC"
    muted = "#64748B" if is_light else "#94A3B8"
    grid_c = "#E2E8F0" if is_light else "#232838"

    fig, ax = plt.subplots(figsize=(9.6, 4.3), facecolor=bg)
    ax.set_facecolor(bg)
    col_best = f"Best Total {n_days}H (Rp)"
    piv = df_summary_nd.pivot(index="ID_Rumah", columns="Metode", values=col_best)
    piv = piv[["Baseline", "PSO", "GWO", "Hybrid PSO-GWO"]]
    piv.plot(kind="bar", ax=ax, color=["#F43F5E", "#F59E0B", "#A855F7", "#3B82F6"], width=0.76)

    ax.set_title(f"Perbandingan Total Biaya Listrik {n_days} Hari pada {n_houses} Rumah", fontsize=11.5, fontweight="bold", color=fg, pad=10)
    ax.set_xlabel("Profil Rumah", color=muted, fontsize=9)
    ax.set_ylabel(f"Total Biaya {n_days} Hari (Rp)", color=muted, fontsize=9)
    ax.tick_params(axis="x", rotation=0, colors=muted, labelsize=9)
    ax.tick_params(axis="y", colors=muted, labelsize=8.5)
    ax.grid(True, axis="y", linestyle="--", alpha=0.55, color=grid_c)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(grid_c)
    ax.spines["bottom"].set_color(grid_c)
    leg = ax.legend(title="Metode", frameon=True, facecolor=bg, edgecolor=grid_c, fontsize=8.5)
    leg.get_title().set_color(fg)
    for txt in leg.get_texts():
        txt.set_color(fg)
    fig.tight_layout()
    return fig


# ==========================================
# 6. TOP SAAS HEADER BAR & TUTORIAL PENGGUNAAN
# ==========================================
render_html(f"""
<div class="topbar-card">
    <div>
        <div class="breadcrumb">HEMS DASHBOARD / BIO-INSPIRED OPTIMIZATION / HYBRID PSO-GWO</div>
        <h1 class="topbar-title">Smart Home Energy Management System</h1>
        <div class="topbar-sub">
            Penjadwalan beban listrik pintar untuk <b>minimasi biaya Time-of-Use</b> &amp; <b>proteksi batas MCB PLN</b>.
        </div>
    </div>
    <div class="pill-row">
        <span class="pill pill-accent">⚡ {n_houses_total} Profil Rumah</span>
        <span class="pill">📅 {n_days_total} Hari ({tgl_mulai} – {tgl_akhir})</span>
        <span class="pill">🏷️ Tarif PLN Des 2026</span>
    </div>
</div>
""")

with st.expander("📖 Panduan Cara Menggunakan Aplikasi HEMS Studio", expanded=False):
    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown("**1. Pilih Rumah, Hari & Algoritma**")
        st.caption(
            "Pilih **Profil Rumah (R1–R5)** dan **Hari Observasi** di sidebar kiri. "
            "Tentukan metode yang ingin dijalankan (**PSO**, **GWO**, **Hybrid PSO-GWO**, atau **Bandingkan Semua**) "
            "langsung lewat tombol **Shortcut Cepat** di bawah atau dari sidebar."
        )
    with g2:
        st.markdown("**2. Cek Perangkat & Jalankan Simulasi**")
        st.caption(
            "Kamu bisa mencentang/mengubah daya (Watt), durasi, atau jam mulai perangkat di tabel secara langsung. "
            "Pilih mode kecepatan (**Demo Cepat** untuk presentasi atau **30 Runs** untuk uji penuh), lalu klik **Jalankan Optimasi**."
        )
    with g3:
        st.markdown("**3. Pahami Hasil & Terapkan Jadwal**")
        st.caption(
            "Baca **Kesimpulan Otomatis** & kartu penghematan di atas hasil. Pastikan batang biru di **Grafik 24 Jam** "
            "berada di bawah garis batas MCB dan keluar dari zona kuning (*Peak Hours*), lalu ikuti **Tabel Rekomendasi Jadwal**."
        )


# ==========================================
# 7. MAIN TABS (PILL STYLE)
# ==========================================
tab1, tab2, tab3 = st.tabs(
    [
        "🏠 Simulasi Harian",
        f"📊 Batch {n_houses_total} Rumah × {n_days_total} Hari",
        "🔧 Parameter Tuning",
    ]
)

# ------------------------------------------
# TAB 1: SIMULASI HARIAN
# ------------------------------------------
with tab1:
    cols_edit = [
        "Aktif",
        "Perangkat",
        "Daya_Watt",
        "Kategori",
        "Durasi_Jam",
        "Jam_Awal_Min",
        "Jam_Akhir_Max",
        "Jam_Aktual",
    ]
    df_house_day_init = df_all[
        (df_all["ID_Rumah"] == selected_id) & (df_all["Hari_Ke"] == selected_day)
    ][cols_edit].reset_index(drop=True)

    active_init = df_house_day_init[df_house_day_init["Aktif"] == True]
    est_kwh_day = float(((active_init["Daya_Watt"] / 1000.0) * active_init["Durasi_Jam"]).sum())
    n_shift_init = int((active_init["Kategori"] == "Shiftable").sum())

    render_html(f"""
    <div class="section-hdr">
        <h3>{house_label_map[selected_id]}</h3>
        <span>📅 {day_label_map[selected_day]} &bull; {meta_sel['Golongan_PLN']} &bull; Aktif: <b>{algo_mode}</b></span>
    </div>
    """)

    render_kpi_cards(
        [
            {
                "label": "Batas Daya MCB",
                "icon": "🛡️",
                "value": f"{P_MAX:.1f} kW",
                "sub": meta_sel["Golongan_PLN"],
                "badge_cls": "sub-accent",
            },
            {
                "label": "Tarif Normal / Peak",
                "icon": "💳",
                "value": f"Rp {tarif_normal:,.0f}",
                "sub": f"Peak: Rp {tarif_peak:,.0f}/kWh",
                "badge_cls": "sub-neutral",
            },
            {
                "label": "Perangkat Aktif",
                "icon": "🔌",
                "value": f"{len(active_init)} Unit",
                "sub": f"{n_shift_init} fleksibel (Shiftable)",
                "badge_cls": "sub-neutral",
            },
            {
                "label": "Estimasi Energi Harian",
                "icon": "⚡",
                "value": f"{est_kwh_day:.2f} kWh",
                "sub": "Total siklus 24 jam",
                "badge_cls": "sub-neutral",
            },
        ],
        cols=4,
    )

    # SHORTCUT CEPAT PILIH ALGORITMA (1 KLIK LANGSUNG GANTI & SINKRON SIDEBAR)
    render_html('<div class="shortcut-label">⚡ Shortcut Cepat — Pilih Algoritma Optimasi</div>')
    sc1, sc2, sc3, sc4 = st.columns(4)
    shortcut_items = [
        (sc1, "⚡ Semua (3 Algoritma)", ALGO_OPTIONS[0], "sc_all"),
        (sc2, "🔵 Hybrid PSO-GWO", ALGO_OPTIONS[1], "sc_hybrid"),
        (sc3, "🟠 PSO (Konvensional)", ALGO_OPTIONS[2], "sc_pso"),
        (sc4, "🟣 GWO (Konvensional)", ALGO_OPTIONS[3], "sc_gwo"),
    ]
    for col_obj, label, target_mode, key_name in shortcut_items:
        is_active = st.session_state["algo_mode"] == target_mode
        col_obj.button(
            label,
            key=key_name,
            type="primary" if is_active else "secondary",
            use_container_width=True,
            on_click=set_algo_mode,
            args=(target_mode,),
        )

    with st.expander("📋 Daftar & Kontrol Perangkat Elektronik (Klik sel untuk edit langsung)", expanded=True):
        st.caption(
            "**Fixed** = Jam nyala tetap  •  **Shiftable** = Jam mulai dioptimasi algoritma dalam rentang "
            "Min Jam (α) s.d. Max Jam (β)."
        )
        df_devices = st.data_editor(
            df_house_day_init,
            key=f"editor_{selected_id}_{selected_day}",
            use_container_width=True,
            num_rows="dynamic",
            column_config={
                "Aktif": st.column_config.CheckboxColumn("Aktif?", default=True, width="small"),
                "Perangkat": st.column_config.TextColumn("Nama Perangkat", width="large"),
                "Kategori": st.column_config.SelectboxColumn("Kategori", options=["Fixed", "Shiftable"], width="small"),
                "Daya_Watt": st.column_config.NumberColumn("Daya (W)", min_value=1, max_value=10000, format="%d W"),
                "Durasi_Jam": st.column_config.NumberColumn("Durasi", min_value=1, max_value=24, format="%d jam"),
                "Jam_Awal_Min": st.column_config.NumberColumn("Min (α)", min_value=0, max_value=23, format="%02d:00"),
                "Jam_Akhir_Max": st.column_config.NumberColumn("Max (β)", min_value=0, max_value=23, format="%02d:00"),
                "Jam_Aktual": st.column_config.NumberColumn("Jam Awal", min_value=0, max_value=23, format="%02d:00"),
            },
        )

    btn_algo_label = "PSO vs GWO vs Hybrid" if algo_pilihan == "ALL" else algo_pilihan
    if st.button(
        f"🚀 Jalankan Optimasi ({selected_id} — Hari {selected_day} • {btn_algo_label} • {n_runs} Runs)",
        type="primary",
        use_container_width=True,
    ):
        algos_to_run = ["PSO", "GWO", "Hybrid PSO-GWO"] if algo_pilihan == "ALL" else [algo_pilihan]
        with st.spinner(f"Menjalankan optimasi {selected_id} (Hari {selected_day}) selama {n_runs} independent runs..."):
            res = engine.run_daily_simulation(
                df_devices=df_devices,
                p_max=P_MAX,
                tarif_normal=tarif_normal,
                tarif_peak=tarif_peak,
                algos_to_run=algos_to_run,
                pop_size=pop_size,
                max_iter=max_iter,
                n_runs=n_runs,
                w_pso=w_pso,
                c1_pso=c1_pso,
                c2_pso=c2_pso,
            )

        if res["error"]:
            st.warning(res["error"])
        else:
            best_algo = res["best_algo_name"]

            if res["baseline_trip"] and res["opt_safe"]:
                render_html(f"""
                <div class="verdict-banner">
                    <div class="verdict-title">🎯 Kesimpulan Optimasi — MCB Diselamatkan &amp; Biaya Lebih Hemat ({best_algo})</div>
                    <div class="verdict-body">
                        • <b>Proteksi MCB:</b> Jadwal kebiasaan awal memicu <b>OVERLOAD ({res['baseline_max_kw']:.2f} kW &gt; batas {P_MAX:.1f} kW)</b>.
                        Setelah dijadwalkan ulang, beban puncak turun menjadi <b>{res['best_opt_max']:.2f} kW (AMAN)</b>.<br>
                        • <b>Efisiensi Biaya:</b> Tagihan harian turun dari <b>Rp {res['baseline_raw_cost']:,.0f}</b> menjadi
                        <b>Rp {res['best_opt_cost']:,.0f}</b> (hemat <b>Rp {res['hemat_rp']:,.0f}/hari</b> atau <b>{res['hemat_pct']:.2f}%</b>).
                    </div>
                </div>
                """)
            else:
                render_html(f"""
                <div class="verdict-banner info">
                    <div class="verdict-title">🎯 Kesimpulan Optimasi — Jadwal Lebih Efisien ({best_algo})</div>
                    <div class="verdict-body">
                        • <b>Efisiensi Biaya:</b> Tagihan harian turun dari <b>Rp {res['baseline_raw_cost']:,.0f}</b> menjadi
                        <b>Rp {res['best_opt_cost']:,.0f}</b> (hemat <b>Rp {res['hemat_rp']:,.0f}/hari</b> atau <b>{res['hemat_pct']:.2f}%</b>).<br>
                        • <b>Pemerataan Beban:</b> Beban puncak harian turun dari <b>{res['baseline_max_kw']:.2f} kW</b> menjadi
                        <b>{res['best_opt_max']:.2f} kW</b> (aman di bawah batas MCB <b>{P_MAX:.1f} kW</b>).
                    </div>
                </div>
                """)

            render_kpi_cards(
                [
                    {
                        "label": "Biaya Awal (Baseline)",
                        "icon": "📉",
                        "value": f"Rp {res['baseline_raw_cost']:,.0f}",
                        "sub": f"Puncak {res['baseline_max_kw']:.2f} kW ({'TRIP!' if res['baseline_trip'] else 'Aman'})",
                        "badge_cls": "sub-danger" if res["baseline_trip"] else "sub-neutral",
                    },
                    {
                        "label": f"Biaya Optimal ({best_algo})",
                        "icon": "✨",
                        "value": f"Rp {res['best_opt_cost']:,.0f}",
                        "sub": f"-Rp {res['hemat_rp']:,.0f} / hari",
                        "badge_cls": "sub-success",
                    },
                    {
                        "label": "Penghematan Biaya",
                        "icon": "💰",
                        "value": f"{res['hemat_pct']:.2f}%",
                        "sub": f"Proyeksi {n_days_total}H: -Rp {res['hemat_rp'] * n_days_total:,.0f}",
                        "badge_cls": "sub-success",
                    },
                    {
                        "label": "Beban Puncak Baru",
                        "icon": "🛡️",
                        "value": f"{res['best_opt_max']:.2f} kW",
                        "sub": f"MCB {P_MAX:.1f} kW ({'AMAN' if res['opt_safe'] else 'OVERLOAD'})",
                        "badge_cls": "sub-success" if res["opt_safe"] else "sub-danger",
                    },
                ],
                cols=4,
            )

            render_html(
                '<div class="section-hdr"><h3>📈 Visualisasi Performa &amp; Distribusi Daya</h3><span>Grafik 300 DPI otomatis tersimpan di folder proyek</span></div>'
            )
            col_g1, col_g2 = st.columns(2)
            img1_name = f"Gambar1_Konvergensi_{selected_id}_H{selected_day}.png"
            img2_name = f"Gambar2_Jadwal_Energi_{selected_id}_H{selected_day}.png"
            title1 = f"Kurva Konvergensi — {selected_id} Hari {selected_day} ({n_runs} Runs)"
            title2 = f"Profil Beban 24 Jam — {selected_id} (Hari {selected_day})"

            with col_g1:
                fig1_ui = make_convergence_figure(res["all_curves"], title1, is_light=light_mode)
                st.pyplot(fig1_ui)
                plt.close(fig1_ui)

                fig1_paper = make_convergence_figure(res["all_curves"], title1, is_light=True)
                fig1_paper.savefig(img1_name, dpi=300, facecolor="#FFFFFF")
                plt.close(fig1_paper)
                st.caption("Semakin cepat garis turun dan mendatar di titik terendah, semakin efisien algoritmanya.")

            with col_g2:
                fig2_ui = make_load_profile_figure(
                    res["baseline_power"], res["best_opt_power"], P_MAX, best_algo, title2, is_light=light_mode
                )
                st.pyplot(fig2_ui)
                plt.close(fig2_ui)

                fig2_paper = make_load_profile_figure(
                    res["baseline_power"], res["best_opt_power"], P_MAX, best_algo, title2, is_light=True
                )
                fig2_paper.savefig(img2_name, dpi=300, facecolor="#FFFFFF")
                plt.close(fig2_paper)
                st.caption("Area kuning = jam tarif mahal (Peak). Batang biru harus berada di bawah garis putus-putus MCB.")

            render_html(
                '<div class="section-hdr"><h3>🗓️ Rekomendasi Jadwal Perangkat</h3><span>Panduan jam nyala optimal untuk penghuni rumah</span></div>'
            )
            st.dataframe(res["df_schedule"], use_container_width=True, hide_index=True)

            render_html(
                '<div class="section-hdr"><h3>📊 Perbandingan Statistik Algoritma</h3><span>Evaluasi multi-run PSO vs GWO vs Hybrid PSO-GWO</span></div>'
            )
            st.dataframe(res["df_summary"], use_container_width=True, hide_index=True)
            st.success(f"✅ Grafik resolusi tinggi (300 DPI) tersimpan: `{img1_name}` & `{img2_name}`")


# ------------------------------------------
# TAB 2: BATCH RUN MULTI-RUMAH & MULTI-HARI
# ------------------------------------------
with tab2:
    render_html(f"""
    <div class="section-hdr">
        <h3>Pengujian Serentak {n_houses_total} Rumah &times; {n_days_total} Hari</h3>
        <span>Periode {tgl_mulai} s.d. {tgl_akhir} &bull; Pop={pop_size}, Iter={max_iter}, Runs={n_runs}</span>
    </div>
    """)
    st.info(
        f"⚙️ Parameter aktif: **Populasi = {pop_size}**, **Iterasi = {max_iter}**, **Runs = {n_runs}**. "
        "Pilih preset **Final Paper (30 Runs)** di sidebar kiri sebelum menjalankan untuk mengambil data statistik lengkap."
    )

    if st.button(
        f"⚡ Jalankan Batch Run Semua {n_houses_total} Rumah ({n_days_total} Hari)",
        type="primary",
        use_container_width=True,
    ):
        progress = st.progress(0)
        status_txt = st.empty()

        def on_progress(frac, msg):
            progress.progress(min(max(frac, 0.0), 1.0))
            if msg:
                status_txt.text(msg)

        batch_res = engine.run_batch_simulation(
            df_all=df_all,
            house_options=house_options,
            day_options=day_options,
            pop_size=pop_size,
            max_iter=max_iter,
            n_runs=n_runs,
            w_pso=w_pso,
            c1_pso=c1_pso,
            c2_pso=c2_pso,
            progress_callback=on_progress,
        )

        status_txt.success(f"✅ Batch Run {n_houses_total} Rumah × {n_days_total} Hari selesai!")

        render_kpi_cards(
            [
                {
                    "label": f"Total Biaya Baseline ({n_houses_total} Rumah)",
                    "icon": "🏠",
                    "value": f"Rp {batch_res['total_base_all_houses']:,.0f}",
                    "sub": f"Akumulasi {n_days_total} hari",
                    "badge_cls": "sub-neutral",
                },
                {
                    "label": "Total Penghematan (Hybrid)",
                    "icon": "💰",
                    "value": f"Rp {batch_res['total_saved_rp']:,.0f}",
                    "sub": f"Hemat {batch_res['total_saved_pct']:.2f}%",
                    "badge_cls": "sub-success",
                },
                {
                    "label": "Kejadian MCB Trip Dicegah",
                    "icon": "🛡️",
                    "value": f"{batch_res['total_trip_prevented']} Hari-Rumah",
                    "sub": "Seluruh 5 rumah aman 100%",
                    "badge_cls": "sub-success",
                },
            ],
            cols=3,
        )

        df_summary_nd = batch_res["df_summary"]
        df_detail_daily = batch_res["df_detail"]

        render_html(
            f'<div class="section-hdr"><h3>Rekap Total Biaya {n_days_total} Hari</h3><span>Perbandingan PSO, GWO &amp; Hybrid PSO-GWO</span></div>'
        )
        st.dataframe(df_summary_nd, use_container_width=True, hide_index=True)

        img3_name = f"Gambar3_Perbandingan_{n_days_total}Hari_5Rumah.png"
        fig3_ui = make_batch_bar_figure(df_summary_nd, n_days_total, n_houses_total, is_light=light_mode)
        st.pyplot(fig3_ui)
        plt.close(fig3_ui)

        fig3_paper = make_batch_bar_figure(df_summary_nd, n_days_total, n_houses_total, is_light=True)
        fig3_paper.savefig(img3_name, dpi=300, facecolor="#FFFFFF")
        plt.close(fig3_paper)

        col_dl1, col_dl2 = st.columns(2)
        with col_dl1:
            st.download_button(
                f"📥 Download Rekap Total {n_days_total} Hari (.CSV)",
                data=df_summary_nd.to_csv(index=False).encode("utf-8"),
                file_name=f"rekap_total_{n_days_total}hari_5_rumah_hems.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with col_dl2:
            st.download_button(
                f"📥 Download Detail Harian Hari 1–{n_days_total} (.CSV)",
                data=df_detail_daily.to_csv(index=False).encode("utf-8"),
                file_name=f"detail_harian_{n_days_total}hari_5_rumah_hems.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with st.expander(f"🔎 Lihat Rincian Per Hari ({n_houses_total * n_days_total} Skenario)"):
            st.dataframe(df_detail_daily, use_container_width=True, hide_index=True)


# ------------------------------------------
# TAB 3: MANUAL PARAMETER TUNING (TABEL 2)
# ------------------------------------------
with tab3:
    render_html(f"""
    <div class="section-hdr">
        <h3>Manual Parameter Tuning — {house_label_map[selected_id]}</h3>
        <span>Hari {selected_day} &bull; Uji 9 Kombinasi Parameter</span>
    </div>
    """)
    st.caption(
        "Menguji 9 kombinasi parameter (w, c1, c2 untuk PSO serta ukuran populasi N = 20, 30, 40 untuk GWO & Hybrid) "
        "guna menentukan konfigurasi terbaik."
    )

    tune_runs = st.slider("Jumlah Runs per Kombinasi Tuning", 3, 20, 5)
    if st.button("🔧 Jalankan Eksperimen Tuning", type="primary"):
        df_h_tune = df_all[
            (df_all["ID_Rumah"] == selected_id) & (df_all["Hari_Ke"] == selected_day)
        ].reset_index(drop=True)

        with st.spinner("Menjalankan pengujian 9 kombinasi parameter..."):
            df_tune = engine.run_parameter_tuning(
                df_house_day=df_h_tune,
                p_max=P_MAX,
                tarif_normal=tarif_normal,
                tarif_peak=tarif_peak,
                max_iter=max_iter,
                tune_runs=tune_runs,
            )

        st.dataframe(df_tune, use_container_width=True, hide_index=True)
        st.download_button(
            "📥 Download Hasil Tuning (.CSV)",
            data=df_tune.to_csv(index=False).encode("utf-8"),
            file_name=f"hasil_tuning_{selected_id}_H{selected_day}.csv",
            mime="text/csv",
        )