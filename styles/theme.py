import streamlit as st

PALETTE = {
    "deep_burgundy": "#571B2B",
    "kidney_red": "#A83E55",
    "soft_rose": "#E9A0A9",
    "warm_cream": "#F5E9E4",
    "medical_teal": "#183C46",
}

def apply_nephro_theme(dark_mode: bool = False):
    if not dark_mode:
        bg_gradient = "linear-gradient(135deg, #FDF8F6 0%, #F5E9E4 52%, #EFE0DB 100%)"
        card_bg = "rgba(255, 255, 255, 0.88)"
        card_border = "rgba(168, 62, 85, 0.22)"
        text_primary = "#2A0D16"
        text_muted = "#6E434E"
        sidebar_bg = "linear-gradient(180deg, #FFFDFC 0%, #F7ECE8 100%)"
        sidebar_border = "rgba(168, 62, 85, 0.18)"
        nav_idle_bg = "rgba(255, 255, 255, 0.74)"
        nav_idle_text = "#3A131F"
        nav_hover_bg = "rgba(233, 160, 169, 0.24)"
        input_bg = "#FFFFFF"
    else:
        bg_gradient = "radial-gradient(circle at 15% 15%, #4A1624 0%, #240911 55%, #14050A 100%)"
        card_bg = "rgba(87, 27, 43, 0.34)"
        card_border = "rgba(233, 160, 169, 0.28)"
        text_primary = "#F5E9E4"
        text_muted = "#DFBFC6"
        sidebar_bg = "linear-gradient(180deg, #2B0C15 0%, #1B070D 100%)"
        sidebar_border = "rgba(233, 160, 169, 0.22)"
        nav_idle_bg = "rgba(87, 27, 43, 0.38)"
        nav_idle_text = "#F5E9E4"
        nav_hover_bg = "rgba(168, 62, 85, 0.36)"
        input_bg = "rgba(43, 12, 21, 0.85)"

    st.markdown(f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap');

        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}

        .stApp {{
            background: {bg_gradient};
            color: {text_primary};
            font-family: 'Plus Jakarta Sans', sans-serif;
        }}

        h1, h2, h3, .nephro-display {{
            font-family: 'Space Grotesk', sans-serif;
            color: {text_primary} !important;
            letter-spacing: -0.02em;
        }}

        .glass-card {{
            background: {card_bg};
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid {card_border};
            border-radius: 20px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 10px 28px rgba(87, 27, 43, 0.08), inset 0 1px 0 rgba(255, 255, 255, 0.65);
            transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
            margin-bottom: 0.9rem;
        }}
        .glass-card:hover {{
            transform: translateY(-3px);
            border-color: #A83E55;
            box-shadow: 0 14px 34px rgba(168, 62, 85, 0.16);
        }}

        .kpi-label {{
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {text_muted};
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.55rem;
            font-weight: 700;
            color: #571B2B;
        }}
        {" .kpi-value { color: #F5E9E4 !important; } " if dark_mode else ""}

        .teal-badge {{
            display: inline-block;
            background: #183C46;
            color: #F5E9E4;
            border: 1px solid rgba(24, 60, 70, 0.3);
            padding: 0.28rem 0.78rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            margin-bottom: 0.6rem;
        }}

        div.stButton > button {{
            background: linear-gradient(135deg, #A83E55 0%, #571B2B 100%);
            color: #FFFFFF !important;
            border: 1px solid rgba(233, 160, 169, 0.45);
            border-radius: 13px;
            padding: 0.58rem 1.15rem;
            font-weight: 600;
            transition: all 0.22s ease;
            box-shadow: 0 6px 18px rgba(87, 27, 43, 0.22);
        }}
        div.stButton > button:hover {{
            border-color: #E9A0A9;
            box-shadow: 0 8px 24px rgba(168, 62, 85, 0.35);
            transform: translateY(-1px);
        }}

        [data-testid="stSidebar"] {{
            background: {sidebar_bg} !important;
            border-right: 1px solid {sidebar_border} !important;
            box-shadow: 4px 0 24px rgba(87, 27, 43, 0.06);
        }}
        [data-testid="stSidebar"] * {{
            color: {nav_idle_text};
        }}

        [data-testid="stSidebar"] div.stButton > button {{
            background: {nav_idle_bg} !important;
            color: {nav_idle_text} !important;
            border: 1px solid {sidebar_border} !important;
            border-radius: 12px !important;
            padding: 0.48rem 0.85rem !important;
            font-size: 0.88rem !important;
            font-weight: 500 !important;
            justify-content: flex-start !important;
            text-align: left !important;
            box-shadow: none !important;
            margin-bottom: 2px !important;
        }}
        [data-testid="stSidebar"] div.stButton > button:hover {{
            background: {nav_hover_bg} !important;
            border-color: #A83E55 !important;
            transform: translateX(3px) !important;
        }}
        [data-testid="stSidebar"] div.stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #A83E55 0%, #571B2B 100%) !important;
            color: #FFFFFF !important;
            border: 1px solid #E9A0A9 !important;
            font-weight: 600 !important;
            box-shadow: 0 6px 16px rgba(168, 62, 85, 0.28) !important;
        }}

        [data-testid="stSidebar"] input {{
            background: {input_bg} !important;
            color: {nav_idle_text} !important;
            border-radius: 12px !important;
            border: 1px solid {sidebar_border} !important;
        }}

        .brand-card {{
            background: linear-gradient(135deg, #571B2B 0%, #A83E55 100%);
            color: #F5E9E4 !important;
            padding: 1rem 1.05rem;
            border-radius: 16px;
            margin-bottom: 0.85rem;
            box-shadow: 0 8px 22px rgba(87, 27, 43, 0.24);
        }}
        .brand-card * {{
            color: #F5E9E4 !important;
        }}
        .nav-section-label {{
            font-size: 0.70rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: {text_muted} !important;
            margin: 0.75rem 0 0.35rem 0.2rem;
        }}
    </style>
    """, unsafe_allow_html=True)
