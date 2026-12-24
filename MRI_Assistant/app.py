"""Streamlit interface for the Brain MRI Review Assistant."""
from datetime import datetime
from html import escape as html_escape
import io
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from backend import get_history, load_model_bundle, predict_image, save_history
from groq_service import (
    AI_REPORT_DISCLAIMER,
    GroqServiceError,
    generate_explanation,
    is_groq_api_key_configured,
)

try:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
except ModuleNotFoundError as exc:
    if exc.name != "reportlab":
        raise
    letter = None
    canvas = None

REPORTLAB_AVAILABLE = canvas is not None
HISTORY_LIMIT = 200
NAVIGATION = [
    "Overview",
    "Brain MRI Review",
    "Analysis History",
]
MEDICAL_DISCLAIMER = (
    "This application is an educational AI prototype and does not provide a medical "
    "diagnosis. All AI-generated predictions require qualified radiologist review. "
    "Final clinical decisions must be made by healthcare professionals."
)

st.set_page_config(
    page_title="Brain MRI Review Assistant",
    page_icon="🧠",
    layout="wide",
)

st.sidebar.markdown(
    """
    <div class="brand-lockup">
        <div class="brand-mark">MRI</div>
        <div><strong>Brain MRI Review Assistant</strong><small>Imaging Review Dashboard</small></div>
    </div>
    """,
    unsafe_allow_html=True,
)
light_mode = st.sidebar.toggle("Light Mode", value=False, key="light_mode")
theme = {
    "background": "#F1F7FC" if light_mode else "#061321",
    "sidebar": "#FFFFFF" if light_mode else "#091A2A",
    "sidebar_gradient_start": "#07152F" if light_mode else "#08172B",
    "sidebar_gradient_mid": "#0A2C68" if light_mode else "#0B3345",
    "sidebar_gradient_end": "#123D68" if light_mode else "#101E3D",
    "nav_active_start": "rgba(20, 169, 236, .5)" if light_mode else "rgba(25, 197, 205, .24)",
    "nav_active_end": "rgba(71, 97, 226, .64)" if light_mode else "rgba(72, 101, 225, .28)",
    "sidebar_heading": "#FFFFFF" if light_mode else "#F4FBFF",
    "sidebar_text": "#F5FBFF" if light_mode else "#E7F4FA",
    "sidebar_icon": "#8CF4FF" if light_mode else "#E7F4FA",
    "sidebar_muted": "#C5DDF0" if light_mode else "#9CB7C8",
    "sidebar_accent": "#8CF4FF" if light_mode else "#4CDCF5",
    "sidebar_accent_soft": "rgba(140,244,255,.2)" if light_mode else "#123A4B",
    "sidebar_brand_subtitle": "#FFFFFF" if light_mode else "#4CDCF5",
    "sidebar_border": "rgba(133, 220, 255, .3)" if light_mode else "#123A4B",
    "sidebar_surface_start": "rgba(255,255,255,.06)" if light_mode else "#0C2032",
    "sidebar_surface_end": "rgba(78,191,255,.14)" if light_mode else "#123A4B",
    "sidebar_track": "rgba(113, 211, 255, .3)" if light_mode else "#102B40",
    "sidebar_hover": "rgba(95, 205, 255, .14)" if light_mode else "#102B40",
    "sidebar_item_border": "rgba(136,220,255,.35)" if light_mode else "#1D4056",
    "surface": "#FFFFFF" if light_mode else "#0C2032",
    "surface_alt": "#EAF3FA" if light_mode else "#102B40",
    "border": "#D6E4EE" if light_mode else "#1D4056",
    "text": "#183246" if light_mode else "#E7F4FA",
    "heading": "#102D43" if light_mode else "#F4FBFF",
    "muted": "#60798B" if light_mode else "#9CB7C8",
    "accent": "#087F9E" if light_mode else "#4CDCF5",
    "accent_soft": "#D8F3F8" if light_mode else "#123A4B",
    "button_text": "#FFFFFF" if light_mode else "#04202C",
    "scheme": "light" if light_mode else "dark",
}
review_text = "#183246" if light_mode else theme["text"]
review_heading = "#102D43" if light_mode else theme["heading"]
review_muted = "#4B6070" if light_mode else "#B2C8D6"
review_accent = "#006B82" if light_mode else theme["accent"]
review_success_background = "#EAF8EF" if light_mode else "#103A28"
review_success_border = "#22A447" if light_mode else "#3AC977"
review_success_text = "#14532D" if light_mode else "#C8F7D9"
review_success_icon = "#15803D" if light_mode else "#5EE38C"

st.markdown(
    f"""
    <style>
    :root {{ color-scheme: {theme["scheme"]}; }}
    html, body, .stApp, [data-testid="stAppViewContainer"] {{
        background: {theme["background"]};
        color: {theme["text"]};
        font-family: Inter, "Segoe UI", Arial, sans-serif;
    }}
    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stAppViewContainer"] .main .block-container {{
        max-width: 1440px;
        padding: 2rem 2.4rem 3rem;
    }}
    section[data-testid="stSidebar"] {{
        min-width: 275px;
        background: linear-gradient(158deg, {theme["sidebar_gradient_start"]} 0%, {theme["sidebar_gradient_mid"]} 55%, {theme["sidebar_gradient_end"]} 100%);
        border-right: 1px solid {theme["sidebar_border"]};
        box-shadow: 12px 0 34px rgba(2, 14, 30, .14);
    }}
    section[data-testid="stSidebar"] > div {{
        background: transparent;
    }}
    .brand-lockup {{
        display: flex;
        align-items: center;
        gap: 13px;
        padding: 12px 6px 22px;
        color: {theme["sidebar_heading"]};
    }}
    .brand-lockup strong {{
        display: block;
        color: {theme["sidebar_heading"]};
        font-size: 1.02rem;
        font-weight: 760;
        line-height: 1.3;
        letter-spacing: -.015em;
    }}
    .brand-lockup small {{
        display: block;
        color: {theme["sidebar_brand_subtitle"]};
        margin-top: 5px;
        font-size: .68rem;
        font-weight: 700;
        letter-spacing: .11em;
        text-transform: uppercase;
    }}
    .brand-mark {{
        position: relative;
        display: grid;
        place-items: center;
        flex: 0 0 48px;
        width: 48px;
        height: 48px;
        border: 1px solid rgba(116, 239, 255, .55);
        border-radius: 16px;
        background: linear-gradient(140deg, #31D5D0, #168EBB 58%, #526EF3);
        color: #FFFFFF;
        font-size: .86rem;
        font-weight: 800;
        letter-spacing: .04em;
        text-shadow: 0 1px 4px rgba(0, 27, 44, .36);
        box-shadow: 0 0 21px rgba(47, 218, 231, .28), 0 8px 20px rgba(4, 17, 40, .25), inset 0 1px 0 rgba(255,255,255,.34);
    }}
    .brand-mark::after {{
        content: "";
        position: absolute;
        inset: 5px;
        border: 1px solid rgba(255,255,255,.25);
        border-radius: 11px;
        pointer-events: none;
    }}
    .stApp, .stApp p, .stApp label, .stApp [data-testid="stMarkdownContainer"] {{
        color: {theme["text"]} !important;
    }}
    h1, h2, h3, h4 {{ color: {theme["heading"]} !important; letter-spacing: -.025em; }}
    [data-testid="stSidebar"] h4 {{ color: {theme["sidebar_heading"]} !important; }}
    [data-testid="stCaptionContainer"], .stCaption {{
        color: {theme["muted"]} !important;
    }}
    [data-testid="stRadio"] label, [data-testid="stCheckbox"] label,
    [data-testid="stToggle"] label, [data-testid="stFileUploader"] label {{
        color: {theme["text"]};
    }}
    [data-testid="stAlert"] p, [data-testid="stNotification"] p {{
        color: {theme["text"]} !important;
    }}
    [data-testid="stAlert"] *, [data-testid="stNotification"] * {{
        color: {theme["text"]} !important;
    }}
    div[data-testid="stMetric"] {{
        background: {theme["surface"]};
        border: 1px solid {theme["border"]};
        border-radius: 16px;
        padding: 16px 18px;
        box-shadow: 0 8px 24px rgba(10, 40, 60, .07);
    }}
    [data-testid="stMetricLabel"] {{ color: {theme["muted"]} !important; }}
    [data-testid="stMetricValue"] {{ color: {theme["heading"]} !important; }}
    div.stButton > button, div[data-testid="stDownloadButton"] > button {{
        background: {theme["accent"]};
        color: {theme["button_text"]};
        border: 0;
        border-radius: 11px;
        font-weight: 700;
        min-height: 42px;
        transition: filter .15s ease, transform .15s ease;
    }}
    div.stButton > button,
    div.stButton > button *,
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-primary"] * {{
        color: {theme["button_text"]} !important;
    }}
    [data-testid="stBaseButton-primary"] {{
        background: {theme["accent"]} !important;
        border: 1px solid {theme["accent"]} !important;
        border-radius: 12px !important;
        font-weight: 750 !important;
        min-height: 46px;
    }}
    div.stButton > button:hover, div[data-testid="stDownloadButton"] > button:hover {{
        filter: brightness(1.08);
        transform: translateY(-1px);
        border: 0;
    }}
    [data-testid="stFileUploader"] section {{
        background: {theme["surface"]};
        border: 1px dashed {theme["accent"]};
        border-radius: 16px;
        transition: border-color .2s ease, box-shadow .2s ease;
    }}
    [data-testid="stFileUploader"] section:hover {{
        border-color: {theme["accent"]};
        box-shadow: 0 0 0 3px {theme["accent_soft"]};
    }}
    [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {{
        background: {theme["surface"]} !important;
        border-color: {theme["border"]} !important;
    }}
    [data-testid="stFileUploader"] p,
    [data-testid="stFileUploader"] span,
    [data-testid="stFileUploader"] small {{
        color: {theme["text"]} !important;
    }}
    [data-testid="stFileUploader"] button {{
        color: {theme["button_text"]} !important;
        background: {theme["accent"]} !important;
        border: 0 !important;
        border-radius: 9px !important;
        font-weight: 700 !important;
    }}
    [data-testid="stFileUploader"] button * {{ color: {theme["button_text"]} !important; }}
    [data-testid="stDownloadButton"] button,
    [data-testid="stDownloadButton"] button * {{
        color: {theme["button_text"]} !important;
    }}
    [data-testid="stVerticalBlockBorderWrapper"] {{
        background: {theme["surface"]};
        border: 1px solid {theme["border"]};
        border-radius: 18px;
        box-shadow: 0 12px 30px rgba(7, 37, 57, .1);
    }}
    div[data-baseweb="select"] > div {{
        background: {theme["surface"]};
        border-color: {theme["border"]};
    }}
    [data-testid="stDataFrame"], [data-testid="stTable"] {{
        border: 1px solid {theme["border"]};
        border-radius: 12px;
        overflow: hidden;
    }}
    [data-testid="stImage"] img {{
        border: 1px solid {theme["border"]};
        border-radius: 16px;
        box-shadow: 0 12px 28px rgba(7, 37, 57, .14);
    }}
    .hero {{
        display: block;
        position: relative;
        overflow: hidden;
        padding: 30px 38px;
        margin: 0 0 22px;
        border: 1px solid {theme["border"]};
        border-radius: 24px;
        background:
            radial-gradient(circle at 82% 50%, {theme["accent_soft"]} 0, transparent 35%),
            radial-gradient(circle at 98% 0%, rgba(76, 220, 245, .10), transparent 40%),
            linear-gradient(115deg, {theme["surface_alt"]}, {theme["surface"]} 76%);
        box-shadow: 0 18px 48px rgba(0, 7, 18, .24), inset 0 1px 0 rgba(255,255,255,.035);
        animation: rise-in .45s ease-out both;
        transition: border-color .2s ease, box-shadow .2s ease, transform .2s ease;
    }}
    .hero:hover {{ border-color: {theme["accent"]}; box-shadow: 0 18px 44px {theme["accent_soft"]}; }}
    .hero-summary {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 20px;
        min-height: 220px;
    }}
    .hero-expanded {{
        margin-top: 16px;
        padding: 14px 17px;
        border: 1px solid {theme["border"]};
        border-radius: 13px;
        background: {theme["surface"]};
        color: {theme["muted"]};
        animation: slide-open .28s ease-out both;
    }}
    .hero-copy {{ position: relative; z-index: 1; max-width: 650px; min-width: 0; }}
    .hero h1 {{ margin: 9px 0 12px; font-size: clamp(2rem, 3.8vw, 3rem); line-height: 1.1; }}
    .hero p {{ color: {theme["muted"]}; margin: 0; font-size: 1.05rem; max-width: 600px; }}
    .hero-note {{
        display: inline-flex;
        align-items: center;
        gap: 8px;
        margin-top: 21px;
        padding: 8px 12px;
        border: 1px solid {theme["border"]};
        border-radius: 999px;
        color: {theme["text"]};
        background: {theme["surface"]};
        font-size: .82rem;
    }}
    .review-page-hero {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 24px;
        min-height: 210px;
        padding: 25px 32px;
        margin: 0 0 20px;
        border: 1px solid {theme["border"]};
        border-radius: 22px;
        background:
            radial-gradient(circle at 82% 50%, {theme["accent_soft"]} 0, transparent 36%),
            radial-gradient(circle at 100% 0%, rgba(76, 220, 245, .09), transparent 42%),
            linear-gradient(118deg, {theme["surface_alt"]}, {theme["surface"]} 76%);
        box-shadow: 0 16px 42px rgba(0, 7, 18, .22), inset 0 1px 0 rgba(255,255,255,.035);
        animation: rise-in .38s ease-out both;
    }}
    .review-page-hero:hover {{
        border-color: {theme["accent"]};
        box-shadow: 0 17px 40px {theme["accent_soft"]};
    }}
    .review-hero-copy {{ max-width: 720px; }}
    .review-hero-copy h1 {{
        margin: 7px 0 9px;
        color: {theme["heading"]} !important;
        font-size: clamp(1.8rem, 3.2vw, 2.55rem);
        line-height: 1.12;
    }}
    .review-hero-copy p {{
        margin: 0;
        color: {theme["muted"]} !important;
        font-size: 1rem;
    }}
    .review-hero-tags {{
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 16px;
    }}
    .review-hero-tags span {{
        padding: 6px 10px;
        border: 1px solid {theme["border"]};
        border-radius: 999px;
        background: {theme["surface"]};
        color: {theme["text"]} !important;
        font-size: .76rem;
        font-weight: 650;
    }}
    .mri-visual {{
        position: relative;
        isolation: isolate;
        flex: 0 0 220px;
        width: 220px;
        height: 220px;
        display: grid;
        place-items: center;
        border-radius: 50%;
        border: 1px solid {theme["border"]};
        background: radial-gradient(circle, {theme["surface_alt"]}, {theme["surface"]} 68%);
        box-shadow: 0 0 38px {theme["accent_soft"]}, inset 0 0 28px {theme["accent_soft"]};
        animation: scanner-glow 4.5s ease-in-out infinite;
    }}
    .mri-visual svg {{ width: 86%; height: 86%; filter: drop-shadow(0 0 9px {theme["accent"]}); }}
    .mri-visual::before, .mri-visual::after {{
        content: "";
        position: absolute;
        z-index: -1;
        top: 50%;
        left: 50%;
        border-radius: 50%;
        pointer-events: none;
    }}
    .mri-visual::before {{
        width: 132%;
        height: 78%;
        border: 1px solid {theme["accent"]};
        border-left-color: transparent;
        border-right-color: {theme["accent"]};
        opacity: .78;
        animation: scanner-orbit 13s linear infinite;
    }}
    .mri-visual::after {{
        width: 78%;
        height: 132%;
        border: 1px dashed {theme["accent"]};
        opacity: .55;
        animation: scanner-orbit-reverse 19s linear infinite;
    }}
    .sidebar-title {{
        margin: 12px 0 10px;
        color: {theme["sidebar_accent"]};
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .16em;
    }}
    [data-testid="stSidebar"] label:has([role="switch"]) {{
        display: flex;
        align-items: center;
        gap: 12px;
        margin: 8px 0 23px;
        padding: 11px 13px;
        border: 1px solid {theme["sidebar_border"]};
        border-radius: 14px;
        background: linear-gradient(115deg, {theme["sidebar_surface_start"]}, {theme["sidebar_surface_end"]});
        box-shadow: 0 8px 20px rgba(0, 12, 28, .12), inset 0 1px 0 rgba(255,255,255,.05);
    }}
    [data-testid="stSidebar"] label:has([role="switch"]) > div:first-of-type {{
        width: 40px;
        height: 22px;
        border: 1px solid {theme["sidebar_item_border"]};
        border-radius: 999px;
        background: {theme["sidebar_track"]};
        box-shadow: inset 0 1px 3px rgba(0, 10, 25, .16);
        transition: background .18s ease, border-color .18s ease, box-shadow .18s ease;
    }}
    [data-testid="stSidebar"] label:has([role="switch"])[data-selected="true"] > div:first-of-type {{
        background: linear-gradient(120deg, {theme["sidebar_accent"]}, #547CF3);
        border-color: {theme["sidebar_accent"]};
        box-shadow: 0 0 12px {theme["sidebar_accent_soft"]};
    }}
    [data-testid="stSidebar"] label:has([role="switch"]) > div:first-of-type > div {{
        width: 16px;
        height: 16px;
        border-radius: 50%;
        background: #FFFFFF;
        box-shadow: 0 1px 4px rgba(0, 12, 28, .28);
    }}
    [data-testid="stSidebar"] label:has([role="switch"]) [data-testid="stMarkdownContainer"] p {{
        color: {theme["sidebar_heading"]} !important;
        font-size: .88rem;
        font-weight: 650;
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input) {{
        display: flex;
        align-items: center;
        width: 100%;
        min-height: 48px;
        padding: 10px 13px;
        margin: 7px 0;
        border: 1px solid transparent;
        border-radius: 14px;
        color: {theme["sidebar_icon"]} !important;
        background: transparent;
        transition: background .2s ease, border-color .2s ease, transform .2s ease, box-shadow .2s ease;
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input)::before {{
        content: "";
        display: block;
        flex: 0 0 20px;
        width: 20px;
        height: 20px;
        margin-right: 12px;
        background: currentColor;
        mask-position: center;
        mask-repeat: no-repeat;
        mask-size: contain;
        opacity: .84;
        transition: color .2s ease, opacity .2s ease, transform .2s ease;
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:nth-of-type(1)::before {{
        mask-image: url("data:image/svg+xml,%3Csvg%20xmlns='http://www.w3.org/2000/svg'%20viewBox='0%200%2024%2024'%20fill='none'%20stroke='%23ffffff'%20stroke-width='1.8'%20stroke-linecap='round'%20stroke-linejoin='round'%3E%3Crect%20x='3'%20y='3'%20width='7'%20height='7'%20rx='1.4'/%3E%3Crect%20x='14'%20y='3'%20width='7'%20height='7'%20rx='1.4'/%3E%3Crect%20x='3'%20y='14'%20width='7'%20height='7'%20rx='1.4'/%3E%3Crect%20x='14'%20y='14'%20width='7'%20height='7'%20rx='1.4'/%3E%3C/svg%3E");
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:nth-of-type(2)::before {{
        mask-image: url("data:image/svg+xml,%3Csvg%20xmlns='http://www.w3.org/2000/svg'%20viewBox='0%200%2024%2024'%20fill='none'%20stroke='%23ffffff'%20stroke-width='1.7'%20stroke-linecap='round'%20stroke-linejoin='round'%3E%3Cpath%20d='M12%203.5c-2.4-1.8-5.8-.2-6%202.6-2.6.8-3.2%204.1-1.5%206-1.8%202.1-.4%205.2%202.2%205.6.6%202.3%203.1%203%205.3%201.2m0-15.4c2.4-1.8%205.8-.2%206%202.6%202.6.8%203.2%204.1%201.5%206%201.8%202.1.4%205.2-2.2%205.6-.6%202.3-3.1%203-5.3%201.2M12%203.5v15.4'/%3E%3Cpath%20d='M7.3%207c1.4-.2%202.4.7%202.5%202m-3.6%203.5c1.3-.6%202.4-.2%203%201M16.7%207c-1.4-.2-2.4.7-2.5%202m3.6%203.5c-1.3-.6-2.4-.2-3%201'/%3E%3C/svg%3E");
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:nth-of-type(3)::before {{
        mask-image: url("data:image/svg+xml,%3Csvg%20xmlns='http://www.w3.org/2000/svg'%20viewBox='0%200%2024%2024'%20fill='none'%20stroke='%23ffffff'%20stroke-width='1.8'%20stroke-linecap='round'%20stroke-linejoin='round'%3E%3Ccircle%20cx='12'%20cy='12'%20r='9'/%3E%3Cpath%20d='M12%207v5l3.5%202'/%3E%3C/svg%3E");
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input):hover {{
        background: {theme["sidebar_hover"]};
        border-color: {theme["sidebar_item_border"]};
        transform: translateX(3px);
        box-shadow: 0 6px 16px rgba(0, 12, 28, .12);
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {{
        color: {theme["sidebar_heading"]} !important;
        background: linear-gradient(112deg, {theme["nav_active_start"]}, {theme["nav_active_end"]});
        border-color: {theme["sidebar_accent"]};
        box-shadow: 0 8px 20px rgba(0, 12, 28, .14), inset 0 1px 0 rgba(255,255,255,.12);
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked)::before {{
        color: {theme["sidebar_accent"]};
        opacity: 1;
        transform: scale(1.05);
    }}
    [data-testid="stSidebar"] [data-testid="stRadioOption"] > div:first-of-type > div:first-of-type {{
        border-color: {theme["sidebar_item_border"]} !important;
    }}
    [data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] > div:first-of-type > div:first-of-type > div:first-of-type {{
        background: {theme["sidebar_accent"]} !important;
        box-shadow: 0 0 8px {theme["sidebar_accent"]};
    }}
    [data-testid="stSidebar"] .brand-lockup small {{
        color: {theme["sidebar_brand_subtitle"]} !important;
    }}
    [data-testid="stSidebar"] .sidebar-footer,
    [data-testid="stSidebar"] .sidebar-footer span:not(.sidebar-footer-dot) {{
        color: {theme["sidebar_muted"]} !important;
    }}
    [data-testid="stSidebar"] hr {{
        margin: 18px 0 13px;
        border-color: {theme["sidebar_border"]};
        opacity: .72;
    }}
    .sidebar-footer {{
        display: flex;
        align-items: center;
        gap: 9px;
        padding: 8px 4px 12px;
        color: {theme["sidebar_muted"]};
        font-size: .72rem;
        font-weight: 650;
        letter-spacing: .02em;
    }}
    .sidebar-footer-dot {{
        flex: 0 0 7px;
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: {theme["sidebar_accent"]};
        box-shadow: 0 0 9px {theme["sidebar_accent"]};
    }}
    .hero-kicker, .section-kicker {{
        color: {theme["accent"]};
        font-size: .75rem;
        font-weight: 800;
        letter-spacing: .13em;
        text-transform: uppercase;
    }}
    .page-heading {{ margin-bottom: 20px; }}
    .page-heading h1 {{ margin: 4px 0 7px; }}
    .page-heading p {{ color: {theme["muted"]}; margin: 0; }}
    .section-heading {{ margin: 28px 0 12px; }}
    .info-card {{
        height: 100%;
        padding: 19px 21px;
        border: 1px solid {theme["border"]};
        border-radius: 16px;
        background: {theme["surface"]};
        box-shadow: 0 10px 28px rgba(0, 7, 18, .16), inset 0 1px 0 rgba(255,255,255,.025);
    }}
    .info-card h3 {{ margin: 0 0 7px; font-size: 1.05rem; }}
    .info-card p {{ margin: 0; color: {theme["muted"]}; }}
    .review-upload-heading {{
        display: flex;
        align-items: center;
        gap: 15px;
        padding: 3px 4px 15px;
    }}
    .review-upload-heading h3 {{ color: {theme["heading"]} !important; margin: 0 0 4px; }}
    .review-upload-heading p {{ color: {theme["muted"]} !important; margin: 0; }}
    .review-upload-icon {{
        display: grid;
        place-items: center;
        flex: 0 0 48px;
        width: 48px;
        height: 48px;
        border-radius: 15px;
        color: #FFFFFF !important;
        background: linear-gradient(145deg, {theme["accent"]}, #57D4DB);
        box-shadow: 0 7px 20px {theme["accent_soft"]};
        font-size: 1.35rem;
    }}
    .review-upload-icon svg {{ width: 25px; height: 25px; stroke: #FFFFFF; }}
    .review-status {{
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 16px 0 18px;
        padding: 12px 14px;
        border: 1px solid {theme["border"]};
        border-radius: 13px;
        background: {theme["surface_alt"]};
        color: {theme["text"]} !important;
    }}
    .review-status-dot {{
        flex: 0 0 10px;
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: {theme["accent"]};
        box-shadow: 0 0 12px {theme["accent"]};
    }}
    .review-status strong {{ display: block; color: {theme["heading"]} !important; }}
    .review-status small {{ display: block; margin-top: 2px; color: {theme["muted"]} !important; }}
    .scan-info-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(118px, 1fr));
        gap: 9px;
        margin-top: 13px;
    }}
    .scan-info {{
        min-width: 0;
        padding: 12px;
        border: 1px solid {theme["border"]};
        border-radius: 12px;
        background: {theme["surface_alt"]};
    }}
    .scan-info span {{
        display: block;
        color: {theme["muted"]} !important;
        font-size: .68rem;
        font-weight: 750;
        letter-spacing: .08em;
        text-transform: uppercase;
    }}
    .scan-info strong {{
        display: block;
        margin-top: 5px;
        color: {theme["heading"]} !important;
        font-size: .9rem;
        overflow-wrap: anywhere;
    }}
    .analysis-summary-card {{
        padding: 17px 19px;
        margin: 12px 0 18px;
        border-left: 4px solid {theme["accent"]};
        border-radius: 13px;
        background: {theme["surface"]};
        box-shadow: 0 7px 20px rgba(7, 37, 57, .08);
    }}
    .analysis-summary-card h3 {{
        margin: 0 0 7px;
        color: {theme["heading"]} !important;
    }}
    .analysis-summary-card p {{
        margin: 0;
        color: {theme["muted"]} !important;
    }}
    .preview-meta {{
        padding: 9px 12px;
        border-radius: 10px;
        background: {theme["surface_alt"]};
        color: {theme["muted"]} !important;
        font-size: .88rem;
    }}
    .analysis-saved-status {{
        display: flex;
        align-items: center;
        gap: 11px;
        margin: 18px 0 4px;
        padding: 14px 16px;
        border: 1px solid {review_success_border};
        border-radius: 14px;
        background: {review_success_background};
        color: {review_success_text} !important;
        box-shadow: 0 8px 22px rgba(11, 80, 42, .12);
        font-weight: 700;
    }}
    .analysis-saved-status svg {{
        flex: 0 0 23px;
        width: 23px;
        height: 23px;
        color: {review_success_icon};
    }}
    .analysis-saved-status span {{ color: {review_success_text} !important; }}
    .result-card {{
        padding: 22px 24px;
        margin: 12px 0 18px;
        border: 1px solid {theme["accent"]};
        border-radius: 18px;
        background: linear-gradient(135deg, {theme["surface_alt"]}, {theme["surface"]});
        box-shadow: 0 12px 30px rgba(7, 37, 57, .14), 0 0 24px {theme["accent_soft"]};
        animation: rise-in .35s ease-out both;
    }}
    .result-label {{
        color: {theme["accent"]};
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .14em;
        text-transform: uppercase;
    }}
    .result-value {{
        margin-top: 7px;
        color: {theme["heading"]};
        font-size: clamp(1.7rem, 3vw, 2.25rem);
        font-weight: 750;
        line-height: 1.2;
        overflow-wrap: anywhere;
    }}
    .result-caption {{
        color: {theme["muted"]} !important;
        margin-top: 8px;
        font-size: .92rem;
    }}
    .overview-stat {{
        height: 100%;
        border: 1px solid {theme["border"]};
        border-radius: 17px;
        background: {theme["surface"]};
        box-shadow: 0 12px 30px rgba(0, 7, 18, .18), inset 0 1px 0 rgba(255,255,255,.025);
        overflow: hidden;
        transition: border-color .18s ease, transform .18s ease, box-shadow .18s ease;
    }}
    .overview-stat:hover {{
        border-color: {theme["accent"]};
        transform: translateY(-2px);
        box-shadow: 0 14px 30px {theme["accent_soft"]};
    }}
    .overview-stat-content {{
        display: flex;
        flex-direction: column;
        gap: 6px;
        padding: 18px 20px;
    }}
    .overview-stat .stat-label {{
        color: {theme["muted"]};
        font-size: .8rem;
        font-weight: 700;
        letter-spacing: .06em;
        text-transform: uppercase;
    }}
    .overview-stat .stat-value {{
        color: {theme["heading"]};
        font-size: 2rem;
        font-weight: 750;
        line-height: 1.15;
    }}
    .overview-stat .stat-details {{
        padding: 12px 20px 17px;
        border-top: 1px solid {theme["border"]};
        color: {theme["muted"]};
        font-size: .86rem;
    }}
    .history-card {{
        margin: 10px 0;
        border: 1px solid {theme["border"]};
        border-radius: 16px;
        background: {theme["surface"]};
        box-shadow: 0 10px 28px rgba(0, 7, 18, .17), inset 0 1px 0 rgba(255,255,255,.025);
        overflow: hidden;
        transition: border-color .18s ease, box-shadow .18s ease, transform .18s ease;
    }}
    .history-card:hover {{
        border-color: {theme["accent"]};
        box-shadow: 0 12px 28px {theme["accent_soft"]};
        transform: translateY(-2px);
    }}
    .history-card summary {{
        display: flex;
        align-items: center;
        gap: 14px;
        padding: 16px 18px;
        cursor: pointer;
        list-style: none;
    }}
    .history-card summary::-webkit-details-marker {{ display: none; }}
    .history-card summary:active {{ transform: scale(.995); }}
    .history-card summary::after {{
        content: "＋";
        margin-left: auto;
        color: {theme["accent"]};
        font-size: 1.1rem;
        font-weight: 700;
    }}
    .history-card[open] summary::after {{ content: "−"; }}
    .history-icon {{
        display: grid;
        place-items: center;
        flex: 0 0 46px;
        width: 46px;
        height: 46px;
        border-radius: 14px;
        background: {theme["accent_soft"]};
        font-size: 1.35rem;
    }}
    .history-primary {{ min-width: 0; }}
    .history-date {{
        color: {theme["muted"]};
        font-size: .78rem;
        font-weight: 650;
    }}
    .history-filename {{
        display: block;
        margin-top: 3px;
        color: {theme["heading"]};
        font-size: 1rem;
        font-weight: 700;
        overflow-wrap: anywhere;
    }}
    .history-finding {{
        display: inline-block;
        margin-top: 7px;
        padding: 4px 9px;
        border: 1px solid {theme["border"]};
        border-radius: 999px;
        background: {theme["surface_alt"]};
        color: {theme["accent"]};
        font-size: .78rem;
        font-weight: 700;
    }}
    .history-expanded {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 12px;
        padding: 14px 18px 17px;
        border-top: 1px solid {theme["border"]};
        animation: slide-open .25s ease-out both;
    }}
    .history-detail-label {{
        display: block;
        color: {theme["muted"]};
        font-size: .73rem;
        font-weight: 700;
        letter-spacing: .05em;
        text-transform: uppercase;
    }}
    .history-detail-value {{
        display: block;
        margin-top: 4px;
        color: {theme["text"]};
        font-size: .9rem;
        overflow-wrap: anywhere;
    }}
    @keyframes rise-in {{
        from {{ opacity: 0; transform: translateY(8px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes slide-open {{
        from {{ opacity: 0; transform: translateY(-5px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes scanner-orbit {{
        from {{ transform: translate(-50%, -50%) rotate(0deg); }}
        to {{ transform: translate(-50%, -50%) rotate(360deg); }}
    }}
    @keyframes scanner-orbit-reverse {{
        from {{ transform: translate(-50%, -50%) rotate(360deg); }}
        to {{ transform: translate(-50%, -50%) rotate(0deg); }}
    }}
    @keyframes scanner-glow {{
        0%, 100% {{ box-shadow: 0 0 28px {theme["accent_soft"]}, inset 0 0 22px {theme["accent_soft"]}; }}
        50% {{ box-shadow: 0 0 46px {theme["accent_soft"]}, inset 0 0 31px {theme["accent_soft"]}; }}
    }}
    @media (prefers-reduced-motion: reduce) {{
        *, *::before, *::after {{ animation-duration: .01ms !important; transition-duration: .01ms !important; }}
    }}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span {{
        color: {theme["sidebar_text"]};
    }}
    [data-testid="stSidebar"] [data-testid="stRadioOption"] p {{
        color: {theme["sidebar_text"]} !important;
    }}
    [data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p {{
        color: {theme["sidebar_heading"]} !important;
    }}
    input, textarea, [data-baseweb="select"] * {{
        color: {theme["text"]} !important;
    }}
    [data-testid="stLayoutWrapper"]:has(.groq-explanation-scope) [data-testid="stMarkdownContainer"],
    [data-testid="stLayoutWrapper"]:has(.groq-explanation-scope) [data-testid="stMarkdownContainer"] * {{
        color: {theme["text"]} !important;
    }}
    [data-testid="stLayoutWrapper"]:has(.groq-explanation-scope) h1,
    [data-testid="stLayoutWrapper"]:has(.groq-explanation-scope) h2,
    [data-testid="stLayoutWrapper"]:has(.groq-explanation-scope) h3,
    [data-testid="stLayoutWrapper"]:has(.groq-explanation-scope) h4,
    [data-testid="stLayoutWrapper"]:has(.groq-explanation-scope) label {{
        color: {theme["heading"]} !important;
    }}
    [data-testid="stLayoutWrapper"]:has(.groq-explanation-scope) [data-testid="stCaptionContainer"],
    [data-testid="stLayoutWrapper"]:has(.groq-explanation-scope) .stCaption {{
        color: {theme["muted"]} !important;
    }}
    [data-testid="stLayoutWrapper"]:has(.groq-explanation-scope) [data-testid="stTextArea"] textarea,
    [data-testid="stLayoutWrapper"]:has(.groq-explanation-scope) [data-testid="stTextInput"] input {{
        background: #0B1B2A !important;
        border: 1px solid #64748B !important;
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        caret-color: #FFFFFF !important;
    }}
    [data-testid="stLayoutWrapper"]:has(.groq-explanation-scope) [data-testid="stTextArea"] textarea::placeholder,
    [data-testid="stLayoutWrapper"]:has(.groq-explanation-scope) [data-testid="stTextInput"] input::placeholder {{
        color: #CBD5E1 !important;
        -webkit-text-fill-color: #CBD5E1 !important;
        opacity: 1 !important;
    }}
    [data-testid="stLayoutWrapper"]:has(.groq-explanation-scope) [data-testid="stTextArea"] textarea:focus,
    [data-testid="stLayoutWrapper"]:has(.groq-explanation-scope) [data-testid="stTextInput"] input:focus {{
        border-color: #38BDF8 !important;
        box-shadow: 0 0 0 2px rgba(56, 189, 248, .28) !important;
    }}
    [data-testid="stLayoutWrapper"]:has(.groq-explanation-scope) [data-testid="stAlert"] {{
        background: #FEF3C7 !important;
        border: 1px solid #F59E0B !important;
        border-radius: 12px !important;
    }}
    [data-testid="stLayoutWrapper"]:has(.groq-explanation-scope) [data-testid="stAlert"] * {{
        color: #422006 !important;
    }}
    [data-testid="stLayoutWrapper"]:has(.groq-explanation-scope) div.stButton > button {{
        background: #0B5CAB !important;
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
        border-color: #60A5FA !important;
    }}
    [data-testid="stLayoutWrapper"]:has(.groq-explanation-scope) div.stButton > button * {{
        background: transparent !important;
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }}
    [data-testid="stLayoutWrapper"]:has(.groq-explanation-scope) div.stButton > button:hover {{
        background: #084C91 !important;
    }}
    [data-testid="stElementContainer"]:has(.groq-explanation-scope) {{
        display: none !important;
    }}
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) p,
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) label,
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) li {{
        color: {review_text} !important;
    }}
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) h1,
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) h2,
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) h3,
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) h4,
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) h5,
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) h6,
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) strong {{
        color: {review_heading} !important;
    }}
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) .review-page-hero .hero-kicker,
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) .result-label {{
        color: {review_accent} !important;
    }}
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) .review-page-hero p,
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) .review-upload-heading p,
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) .info-card p,
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) .review-status small,
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) .scan-info span,
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) .analysis-summary-card p,
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) .preview-meta,
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) .result-caption,
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) [data-testid="stCaptionContainer"],
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) .stCaption {{
        color: {review_muted} !important;
    }}
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) div.stButton > button,
    [data-testid="stMainBlockContainer"]:has(.brain-review-page-scope) div.stButton > button * {{
        color: #FFFFFF !important;
        -webkit-text-fill-color: #FFFFFF !important;
    }}
    [data-testid="stElementContainer"]:has(.brain-review-page-scope) {{
        display: none !important;
    }}
    @media (max-width: 1100px) {{
        .hero {{ padding: 24px; }}
        .hero-summary {{ gap: 16px; }}
        .hero h1 {{
            font-size: clamp(1.7rem, 2.4vw, 2.45rem);
            text-wrap: balance;
        }}
        .hero .mri-visual,
        .review-page-hero .mri-visual {{
            flex-basis: 150px;
            width: 150px;
            height: 150px;
        }}
        .review-page-hero {{ gap: 18px; padding: 22px 24px; }}
        .review-hero-copy h1 {{
            font-size: clamp(1.65rem, 2.4vw, 2.2rem);
            text-wrap: balance;
        }}
    }}
    @media (max-width: 760px) {{
        [data-testid="stAppViewContainer"] .main .block-container {{ padding: 1.2rem 1rem 2rem; }}
        .hero {{ padding: 24px 21px; }}
        .hero-summary {{ min-height: 0; }}
        .mri-visual {{ flex-basis: 110px; width: 110px; height: 110px; }}
        .review-page-hero {{ padding: 22px 20px; }}
        .review-page-hero .mri-visual {{ flex-basis: 112px; width: 112px; height: 112px; }}
        .hero-note {{ font-size: .76rem; }}
        section[data-testid="stSidebar"] {{ min-width: 245px; }}
    }}
    @media (max-width: 520px) {{
        .hero-summary {{ align-items: flex-start; }}
        .mri-visual {{ flex-basis: 76px; width: 76px; height: 76px; }}
        .review-page-hero {{ align-items: flex-start; }}
        .review-page-hero .mri-visual {{ flex-basis: 76px; width: 76px; height: 76px; }}
        .brand-lockup strong {{ font-size: 1rem; }}
        .history-expanded {{ grid-template-columns: 1fr; }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

if st.session_state.get("active_page") not in NAVIGATION:
    st.session_state["active_page"] = "Overview"

st.sidebar.markdown("#### WORKSPACE")
page = st.sidebar.radio(
    "Navigation",
    NAVIGATION,
    key="active_page",
    label_visibility="collapsed",
)
st.sidebar.divider()
st.sidebar.markdown(
    """
    <div class="sidebar-footer">
        <span class="sidebar-footer-dot"></span>
        <span>AI-Powered MRI Review Workspace</span>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_artifact():
    return load_model_bundle()


@st.cache_data(ttl=3, show_spinner=False)
def load_recent_history():
    return get_history(limit=HISTORY_LIMIT)


def history_dataframe(rows):
    return pd.DataFrame(
        [row[:3] for row in rows],
        columns=["Date and time", "Filename", "Predicted class"],
    )


def page_heading(title, subtitle):
    st.markdown(
        f"""
        <div class="page-heading">
            <div class="section-kicker">BRAIN MRI REVIEW</div>
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def make_pdf(
    filename,
    predicted_class,
    image_bytes,
    analyzed_at,
    ai_explanation=None,
    model_metrics=None,
    model_confidence=None,
):
    if not REPORTLAB_AVAILABLE:
        raise RuntimeError("PDF reports require the optional ReportLab dependency.")

    from reportlab.lib.colors import HexColor, white
    from reportlab.lib.utils import ImageReader, simpleSplit
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    assert canvas is not None and letter is not None
    font_candidates = (
        Path(r"C:\Windows\Fonts\arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    )
    font_path = next((path for path in font_candidates if path.is_file()), None)
    if font_path is None:
        raise FileNotFoundError("A Unicode TrueType font is required to create the PDF report.")
    font_name = "NeuroScanReport"
    if font_name not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(font_name, str(font_path)))

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    page_width, page_height = letter
    margin = 52
    content_width = page_width - 2 * margin
    navy = HexColor("#15324B")
    teal = HexColor("#168F91")
    pale = HexColor("#F1F7F8")
    muted = HexColor("#526477")
    pdf.setTitle("Brain MRI Review Assistant - MRI Analysis Report")
    pdf.setFillColor(white)
    pdf.rect(0, 0, page_width, page_height, fill=1, stroke=0)
    pdf.setFillColor(navy)
    pdf.rect(0, page_height - 10, page_width, 10, fill=1, stroke=0)
    pdf.setFont(font_name, 20)
    pdf.drawCentredString(
        page_width / 2,
        page_height - 58,
        "Brain MRI Review Assistant – MRI Analysis Report",
    )
    pdf.setStrokeColor(teal)
    pdf.setLineWidth(1.5)
    pdf.line(margin, page_height - 76, page_width - margin, page_height - 76)

    y = page_height - 108
    pdf.setFillColor(muted)
    pdf.setFont("Helvetica-Bold", 10)
    pdf.drawString(margin, y, "IMAGE FILENAME")
    y -= 17
    pdf.setFillColor(navy)
    pdf.setFont(font_name, 11)
    for line in simpleSplit(str(filename), font_name, 11, content_width):
        pdf.drawString(margin, y, line)
        y -= 14

    y -= 10
    pdf.setFillColor(muted)
    pdf.setFont("Helvetica-Bold", 10)
    pdf.drawString(margin, y, "MRI REVIEW FINDING")
    y -= 12
    class_lines = simpleSplit(str(predicted_class), font_name, 13, content_width - 28)
    card_height = max(40, len(class_lines) * 17 + 18)
    card_top = y
    pdf.setFillColor(pale)
    pdf.roundRect(margin, card_top - card_height, content_width, card_height, 8, fill=1, stroke=0)
    pdf.setFillColor(navy)
    pdf.setFont(font_name, 13)
    for line in class_lines:
        pdf.drawCentredString(page_width / 2, y - 22, line)
        y -= 17
    y = card_top - card_height - 23

    pdf.setFillColor(navy)
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(margin, y, "Uploaded MRI image preview")
    image_box_top = y - 12
    image_box_height = 260
    image_box_bottom = image_box_top - image_box_height
    pdf.setFillColor(HexColor("#FAFCFD"))
    pdf.setStrokeColor(HexColor("#D5E0E7"))
    pdf.roundRect(margin, image_box_bottom, content_width, image_box_height, 8, fill=1, stroke=1)
    image = ImageReader(io.BytesIO(image_bytes))
    image_width, image_height = image.getSize()
    scale = min(
        (content_width - 24) / image_width,
        (image_box_height - 24) / image_height,
    )
    rendered_width = image_width * scale
    rendered_height = image_height * scale
    pdf.drawImage(
        image,
        margin + (content_width - rendered_width) / 2,
        image_box_bottom + (image_box_height - rendered_height) / 2,
        width=rendered_width,
        height=rendered_height,
        mask="auto",
    )

    y = image_box_bottom - 23
    pdf.setFillColor(navy)
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(margin, y, "Analysis Summary")
    y -= 17
    summary_lines = [
        "Review status: completed.",
        f"Review time: {analyzed_at}.",
        f"Image file: {filename}.",
        f"MRI Review Finding: {predicted_class}.",
        "Output: image classification only; no measurements are generated.",
        "Clinical interpretation: not provided by this application.",
        "Next step: have a qualified radiologist review the scan.",
    ]
    if str(predicted_class).strip().casefold() == "pituitary":
        summary_lines.append(
            "Pituitary region finding: The AI-assisted review classified this scan as Pituitary. "
            "The pituitary gland is located at the base of the brain and helps regulate "
            "important body functions."
        )
    pdf.setFillColor(muted)
    pdf.setFont("Helvetica", 10)
    for summary_line in summary_lines:
        for line in simpleSplit(summary_line, "Helvetica", 10, content_width):
            pdf.drawString(margin, y, line)
            y -= 13

    disclaimer_lines = simpleSplit(MEDICAL_DISCLAIMER, "Helvetica", 9, content_width - 24)
    panel_height = 28 + len(disclaimer_lines) * 12
    panel_bottom = margin
    pdf.setFillColor(pale)
    pdf.roundRect(margin, panel_bottom, content_width, panel_height, 7, fill=1, stroke=0)
    pdf.setFillColor(navy)
    pdf.setFont("Helvetica-Bold", 9)
    pdf.drawString(margin + 12, panel_bottom + panel_height - 15, "IMPORTANT DISCLAIMER")
    pdf.setFillColor(muted)
    pdf.setFont("Helvetica", 9)
    for index, line in enumerate(disclaimer_lines):
        pdf.drawString(margin + 12, panel_bottom + panel_height - 28 - index * 12, line)

    if ai_explanation and str(ai_explanation).strip():
        footer_lines = simpleSplit(
            AI_REPORT_DISCLAIMER, font_name, 8, content_width - 20
        )
        footer_height = 30 + len(footer_lines) * 10
        content_floor = margin + footer_height + 12

        def draw_ai_header():
            pdf.setFillColor(white)
            pdf.rect(0, 0, page_width, page_height, fill=1, stroke=0)
            pdf.setFillColor(navy)
            pdf.rect(0, page_height - 66, page_width, 66, fill=1, stroke=0)
            pdf.setFillColor(teal)
            pdf.rect(0, page_height - 66, 7, 66, fill=1, stroke=0)
            pdf.setFillColor(white)
            pdf.setFont(font_name, 15)
            pdf.drawString(
                margin,
                page_height - 40,
                "Groq AI-Powered Analysis Explanation",
            )
            pdf.setFillColor(muted)
            pdf.setFont(font_name, 9)
            pdf.drawString(
                margin,
                page_height - 88,
                "Supplementary educational context for the local ML classification",
            )
            return page_height - 112

        def draw_ai_footer():
            pdf.setFillColor(pale)
            pdf.roundRect(
                margin,
                margin,
                content_width,
                footer_height,
                7,
                fill=1,
                stroke=0,
            )
            pdf.setFillColor(navy)
            pdf.setFont(font_name, 8)
            pdf.drawString(
                margin + 10,
                margin + footer_height - 13,
                "MEDICAL DISCLAIMER",
            )
            pdf.setFillColor(muted)
            for index, line in enumerate(footer_lines):
                pdf.drawString(
                    margin + 10,
                    margin + footer_height - 25 - index * 10,
                    line,
                )

        pdf.showPage()
        y = draw_ai_header()

        def ensure_ai_space(required_height):
            nonlocal y
            if y - required_height < content_floor:
                draw_ai_footer()
                pdf.showPage()
                y = draw_ai_header()

        def write_ai_heading(text):
            nonlocal y
            ensure_ai_space(30)
            y -= 2
            pdf.setFillColor(teal)
            pdf.setFont(font_name, 11)
            pdf.drawString(margin, y, text)
            y -= 16

        def write_ai_text(text, font_size=9, leading=13, indent=0):
            nonlocal y
            for line in simpleSplit(
                str(text),
                font_name,
                font_size,
                content_width - indent,
            ):
                ensure_ai_space(leading)
                pdf.setFillColor(muted)
                pdf.setFont(font_name, font_size)
                pdf.drawString(margin + indent, y, line)
                y -= leading

        write_ai_heading("ML prediction result")
        write_ai_text(f"Predicted category: {predicted_class}")
        if isinstance(model_confidence, (int, float)) and not isinstance(
            model_confidence, bool
        ) and 0 <= float(model_confidence) <= 1:
            write_ai_text(f"Model confidence: {float(model_confidence):.1%}")
        else:
            write_ai_text(
                "Model confidence: Not available from the existing classifier."
            )

        write_ai_heading("Model-level evaluation metrics")
        metric_labels = (
            ("accuracy", "Accuracy"),
            ("precision_macro", "Macro precision"),
            ("recall_macro", "Macro recall"),
            ("f1_macro", "Macro F1"),
        )
        metric_lines = []
        if isinstance(model_metrics, dict):
            for metric_name, label in metric_labels:
                value = model_metrics.get(metric_name)
                if (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and 0 <= float(value) <= 1
                ):
                    metric_lines.append(f"{label}: {float(value):.1%}")
        if metric_lines:
            write_ai_text("; ".join(metric_lines))
            write_ai_text(
                "These are held-out model evaluation results, not confidence "
                "scores for this individual scan."
            )
        else:
            write_ai_text("No model-level evaluation metrics are available.")

        write_ai_heading("AI-generated explanation")
        for raw_line in str(ai_explanation).splitlines():
            line = raw_line.strip()
            if not line:
                ensure_ai_space(6)
                y -= 6
                continue
            if line.startswith("#"):
                heading = re.sub(r"^#+\s*", "", line).replace("**", "").strip()
                write_ai_heading(heading)
            elif re.match(r"^\d+[.)]\s+", line):
                write_ai_heading(re.sub(r"^\d+[.)]\s+", "", line).replace("**", ""))
            elif line.startswith(("- ", "* ")):
                write_ai_text(f"- {line[2:].replace('**', '')}", indent=10)
            else:
                write_ai_text(line.replace("**", "").replace("`", ""))

        write_ai_heading("Medical Disclaimer")
        write_ai_text(AI_REPORT_DISCLAIMER)
        draw_ai_footer()

    pdf.save()
    buffer.seek(0)
    return buffer.getvalue()


def render_pdf_download(analysis, key):
    with st.container(border=True):
        st.markdown("#### PDF report")
        st.caption(
            "Includes the MRI preview, local prediction, and medical disclaimer. "
            "The Groq explanation is included when available."
        )
        if not REPORTLAB_AVAILABLE:
            st.info(
                "PDF download is unavailable because ReportLab is not installed. "
                "Install the optional dependency with "
                "`python -m pip install -r requirements-pdf.txt`."
            )
            return
        try:
            pdf_data = make_pdf(
                analysis["filename"],
                analysis["result"]["predicted_class"],
                analysis["image_bytes"],
                analysis["analyzed_at"],
                ai_explanation=analysis.get("ai_explanation"),
                model_metrics=analysis.get("model_metrics"),
                model_confidence=analysis["result"].get("confidence"),
            )
            st.download_button(
                (
                    "Download enhanced PDF report"
                    if analysis.get("ai_explanation")
                    else "Download PDF report"
                ),
                data=pdf_data,
                file_name="brain_mri_review_report.pdf",
                mime="application/pdf",
                key=key,
            )
        except Exception as exc:
            st.error(f"Could not generate the PDF report: {exc}")


def render_analysis(analysis):
    if not analysis:
        st.info("No MRI analysis is available in this session. Select Brain MRI Review to begin.")
        return

    finding = html_escape(str(analysis["result"]["predicted_class"]))
    filename = html_escape(str(analysis["filename"]))
    analyzed_at = html_escape(str(analysis["analyzed_at"]))
    image_size = len(analysis["image_bytes"])
    size_label = f"{image_size / 1024:.1f} KB" if image_size < 1024 * 1024 else f"{image_size / (1024 * 1024):.2f} MB"
    file_type = html_escape(Path(analysis["filename"]).suffix.lstrip(".").upper() or "Image")

    st.markdown(
        f'<div class="result-card">'
        f'<div class="result-label">MRI Review Finding</div>'
        f'<div class="result-value">{finding}</div>'
        f'<div class="result-caption">AI-assisted classification result</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="scan-info-grid">
            <div class="scan-info"><span>Image file</span><strong>{filename}</strong></div>
            <div class="scan-info"><span>File format</span><strong>{file_type}</strong></div>
            <div class="scan-info"><span>File size</span><strong>{html_escape(size_label)}</strong></div>
        </div>
        <div class="analysis-summary-card">
            <h3>Analysis summary</h3>
            <p>The review pipeline returned <strong>{finding}</strong> for this image.
            The result is an image classification; no additional clinical measurements
            were generated.</p>
        </div>
        <div class="preview-meta">Review completed · {analyzed_at}</div>
        """,
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.markdown(
            '<span class="groq-explanation-scope" aria-hidden="true"></span>',
            unsafe_allow_html=True,
        )
        st.markdown("#### Groq AI-Powered Analysis Explanation")
        st.caption(
            "Optional educational context based on the local model output. "
            "It does not replace clinical interpretation."
        )
        if not is_groq_api_key_configured():
            st.info(
                "Optional Groq explanations are disabled until GROQ_API_KEY is set "
                "in the project .env file."
            )
        if st.button(
            "Generate AI Explanation",
            key=f"groq_explanation_{analysis['analyzed_at']}",
        ):
            try:
                with st.spinner("Generating educational explanation with Groq..."):
                    explanation = generate_explanation(
                        filename=analysis["filename"],
                        predicted_class=analysis["result"]["predicted_class"],
                        analyzed_at=analysis["analyzed_at"],
                        model_metrics=analysis.get("model_metrics"),
                        model_confidence=analysis["result"].get("confidence"),
                    )
                analysis["ai_explanation"] = explanation
                st.session_state["latest_analysis"] = analysis
            except GroqServiceError as exc:
                st.warning(str(exc))

        if analysis.get("ai_explanation"):
            st.markdown(analysis["ai_explanation"])
            st.caption(
                "Privacy: the MRI image and original filename are not sent to Groq."
            )
    render_pdf_download(analysis, key=f"pdf_{analysis['analyzed_at']}")


try:
    history_rows = load_recent_history()
    history_df = history_dataframe(history_rows)
    history_error = None
except Exception as exc:
    history_rows = None
    history_df = history_dataframe([])
    history_error = str(exc)


def show_history_error():
    if history_error:
        st.error(f"Could not load scan history: {history_error}")


def mri_brain_visual():
    return f"""
    <div class="mri-visual" aria-hidden="true">
        <svg viewBox="0 0 220 220" fill="none" xmlns="http://www.w3.org/2000/svg">
            <defs>
                <radialGradient id="brain-depth" cx="0" cy="0" r="1" gradientTransform="matrix(46 48 -46 42 79 78)" gradientUnits="userSpaceOnUse">
                    <stop stop-color="{theme["accent"]}" stop-opacity=".72"/>
                    <stop offset="1" stop-color="{theme["surface_alt"]}" stop-opacity=".3"/>
                </radialGradient>
            </defs>
            <circle cx="110" cy="110" r="96" stroke="{theme["accent"]}" stroke-opacity=".28"/>
            <circle cx="110" cy="110" r="80" stroke="{theme["accent"]}" stroke-opacity=".4" stroke-dasharray="3 7"/>
            <circle cx="110" cy="110" r="61" fill="{theme["accent"]}" fill-opacity=".12" stroke="{theme["accent"]}" stroke-opacity=".65"/>
            <path d="M51 40H169C180 40 189 49 189 60V160C189 171 180 180 169 180H51C40 180 31 171 31 160V60C31 49 40 40 51 40Z"
                  stroke="{theme["accent"]}" stroke-opacity=".38" stroke-width="1.5"/>
            <path d="M31 110H46M174 110H189M110 40V55M110 165V180"
                  stroke="{theme["accent"]}" stroke-opacity=".68" stroke-width="2" stroke-linecap="round"/>
            <path d="M109 58C94 43 70 50 66 69C48 73 43 96 54 109C43 126 52 146 69 151C73 171 92 179 109 165V58Z"
                  fill="url(#brain-depth)" stroke="{theme["heading"]}" stroke-width="2.4"/>
            <path d="M111 58C126 43 150 50 154 69C172 73 177 96 166 109C177 126 168 146 151 151C147 171 128 179 111 165V58Z"
                  fill="url(#brain-depth)" stroke="{theme["heading"]}" stroke-width="2.4"/>
            <path d="M110 57V168M70 82C88 80 96 91 97 103M63 119C79 113 91 120 98 133M150 82C132 80 124 91 123 103M157 119C141 113 129 120 122 133"
                  stroke="{theme["heading"]}" stroke-width="2" stroke-linecap="round"/>
            <circle cx="110" cy="110" r="5" fill="{theme["accent"]}"/>
        </svg>
    </div>
    """.strip()


def render_overview():
    st.markdown(
        f"""
        <section class="hero">
            <div class="hero-summary">
                <div class="hero-copy">
                    <div class="hero-kicker">WELCOME TO YOUR IMAGING WORKSPACE</div>
                    <h1>Brain MRI Review Assistant</h1>
                    <p>Review brain MRI scans in a focused workspace with clear, AI-assisted findings and recent activity.</p>
                    <div class="hero-note">✦ &nbsp; Imaging overview · Recent review activity</div>
                </div>
                {mri_brain_visual()}
            </div>
            <div class="hero-expanded">
                Use <strong>Brain MRI Review</strong> to review an uploaded scan, or open
                <strong>Analysis History</strong> to revisit recent saved results. The cards
                summarize the latest activity returned by the application.
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        "Use **Brain MRI Review** in the sidebar to analyze an image. "
        "Saved reviews appear here and in Analysis History."
    )

    show_history_error()
    records = history_rows or []
    history_metric = len(records) if history_rows is not None else "Unavailable"
    if history_rows is not None:
        dates = pd.to_datetime(history_df["Date and time"], errors="coerce")
        recent_cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=6)
        recent_reviews = int((dates >= recent_cutoff).sum())
    else:
        recent_reviews = "Unavailable"
    if records:
        most_common_finding = history_df["Predicted class"].mode().iloc[0]
    else:
        most_common_finding = "No reviews yet"
    metric_columns = st.columns(3)
    metric_columns[0].markdown(
        f"""
        <div class="overview-stat">
            <div class="overview-stat-content">
                <span class="stat-label">Total scans reviewed</span>
                <span class="stat-value">{html_escape(str(history_metric))}</span>
            </div>
            <div class="stat-details">Completed review records returned by local scan history.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    metric_columns[1].markdown(
        f"""
        <div class="overview-stat">
            <div class="overview-stat-content">
                <span class="stat-label">Recent reviews · 7 days</span>
                <span class="stat-value">{html_escape(str(recent_reviews))}</span>
            </div>
            <div class="stat-details">Counted from saved review timestamps in the last seven calendar days.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    metric_columns[2].markdown(
        f"""
        <div class="overview-stat">
            <div class="overview-stat-content">
                <span class="stat-label">Most frequent finding</span>
                <span class="stat-value">{html_escape(str(most_common_finding))}</span>
            </div>
            <div class="stat-details">Most common finding among the history records currently loaded.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        f"Counts use the most recent {HISTORY_LIMIT} locally stored history records. "
        "Review status beyond completed analyses is not stored by the application."
    )

    recent_column, chart_column = st.columns([1.2, 1], gap="large")
    with recent_column:
        st.markdown(
            '<div class="section-heading"><h3>Recent analysis history</h3></div>',
            unsafe_allow_html=True,
        )
        if history_rows is None:
            st.info("Recent reviews are unavailable because scan history could not be loaded.")
        elif records:
            recent = history_df.head(5).rename(columns={
                "Date and time": "Date",
                "Filename": "Scan",
                "Predicted class": "MRI Review Finding",
            })
            st.dataframe(recent, hide_index=True, use_container_width=True)
        else:
            st.info("No completed reviews have been saved yet.")

    with chart_column:
        st.markdown(
            '<div class="section-heading"><h3>Review activity · last 7 days</h3></div>',
            unsafe_allow_html=True,
        )
        if history_rows is not None and records:
            dates = pd.to_datetime(history_df["Date and time"], errors="coerce").dropna()
            if not dates.empty:
                today = pd.Timestamp.now().normalize()
                days = pd.date_range(end=today, periods=7, freq="D")
                daily_counts = dates.dt.normalize().value_counts()
                values = [int(daily_counts.get(day, 0)) for day in days]
                fig, ax = plt.subplots(figsize=(6.2, 3.2))
                ax.bar(days.strftime("%a"), values, color=theme["accent"], width=0.62)
                ax.set_facecolor(theme["surface"])
                fig.patch.set_facecolor(theme["surface"])
                ax.set_ylabel("Reviews")
                ax.grid(axis="y", alpha=0.18, color=theme["muted"])
                ax.set_axisbelow(True)
                ax.tick_params(colors=theme["muted"], labelsize=9)
                ax.yaxis.label.set_color(theme["muted"])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            else:
                st.info("No usable review timestamps are available for the chart.")
        elif history_rows is not None:
            st.info("Chart activity will appear after the first completed review.")


def render_upload():
    st.markdown(
        '<span class="brain-review-page-scope" aria-hidden="true"></span>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <section class="review-page-hero">
            <div class="review-hero-copy">
                <div class="hero-kicker">NEURO IMAGING WORKSTATION</div>
                <h1>Brain MRI Review</h1>
                <p>Upload a scan to receive an AI-assisted image classification and a clear review summary.</p>
                <div class="review-hero-tags">
                    <span>JPG · JPEG · PNG</span>
                    <span>Secure image intake</span>
                    <span>Review-ready output</span>
                </div>
            </div>
            {mri_brain_visual()}
        </section>
        """,
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.markdown(
            """
            <div class="review-upload-heading">
                <div class="review-upload-icon">
                    <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                        <path d="M12 16V4m0 0L7 9m5-5 5 5M5 15v4h14v-4"
                              stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
                    </svg>
                </div>
                <div>
                    <h3>Secure MRI scan intake</h3>
                    <p>Drag a scan into the drop zone or browse from your device.</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader(
            "Choose a JPG, JPEG, or PNG scan",
            type=["jpg", "jpeg", "png"],
            key="mri_upload",
            help="Supported formats: JPG, JPEG, PNG.",
        )
    if not uploaded:
        return

    image_bytes = uploaded.getvalue()
    file_type = html_escape(
        uploaded.type.split("/")[-1].upper()
        if uploaded.type
        else Path(uploaded.name).suffix.lstrip(".").upper()
    )
    file_size = (
        f"{len(image_bytes) / 1024:.1f} KB"
        if len(image_bytes) < 1024 * 1024
        else f"{len(image_bytes) / (1024 * 1024):.2f} MB"
    )
    preview_column, action_column = st.columns([1.1, 1], gap="large")
    with preview_column:
        with st.container(border=True):
            st.markdown("#### 🧠 Scan preview")
            st.image(image_bytes, caption=uploaded.name, use_container_width=True)
            st.markdown(
                f'<div class="scan-info-grid">'
                f'<div class="scan-info"><span>Image file</span>'
                f'<strong>{html_escape(uploaded.name)}</strong></div>'
                f'<div class="scan-info"><span>Format</span>'
                f'<strong>{file_type}</strong></div>'
                f'<div class="scan-info"><span>Size</span>'
                f'<strong>{html_escape(file_size)}</strong></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
    with action_column:
        with st.container(border=True):
            st.markdown("#### ✦ Ready for review")
            st.markdown(
                '<div class="info-card"><h3>Review preparation</h3>'
                '<p>Your original image is ready for classification. Review output will appear below.</p></div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="review-status"><span class="review-status-dot"></span>'
                '<span><strong>Scan loaded</strong>'
                '<small>Image preview and file details are ready.</small></span></div>',
                unsafe_allow_html=True,
            )
            analyze_clicked = st.button(
                "Analyze MRI",
                type="primary",
                use_container_width=True,
            )
        if analyze_clicked:
            try:
                with st.spinner("Analyzing MRI image..."):
                    artifact = get_artifact()
                    result = predict_image(image_bytes, artifact)
                    save_history(uploaded.name, result)
                    metrics_by_model = artifact.get("metrics", {})
                    selected_metrics = (
                        metrics_by_model.get(result.get("selected_model"), {})
                        if isinstance(metrics_by_model, dict)
                        else {}
                    )
                    analysis = {
                        "filename": uploaded.name,
                        "image_bytes": image_bytes,
                        "result": result,
                        "model_metrics": selected_metrics,
                        "analyzed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }
                    st.session_state["latest_analysis"] = analysis
                    load_recent_history.clear()
            except Exception as exc:
                st.error(f"Could not analyze this MRI scan: {exc}")

    analysis = st.session_state.get("latest_analysis")
    if analysis and analysis["filename"] == uploaded.name and analysis["image_bytes"] == image_bytes:
        st.markdown(
            '<div class="section-heading"><h3>Review result</h3></div>',
            unsafe_allow_html=True,
        )
        render_analysis(analysis)
        st.markdown(
            """
            <div class="analysis-saved-status" role="status">
                <svg viewBox="0 0 24 24" fill="none" aria-hidden="true">
                    <circle cx="12" cy="12" r="9.25" stroke="currentColor" stroke-width="1.8"/>
                    <path d="m7.8 12.2 2.7 2.7 5.8-6" stroke="currentColor"
                          stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
                </svg>
                <span>Analysis completed and saved to local scan history.</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_history():
    page_heading(
        "Analysis History",
        f"Search and export the latest {HISTORY_LIMIT} locally saved analysis records.",
    )
    show_history_error()
    if history_rows is None:
        return
    if history_df.empty:
        st.info("No analyses have been saved yet. Visit Brain MRI Review to begin.")
        return

    search_column, class_column = st.columns([2, 1])
    search = search_column.text_input("Search filename, predicted class, or date")
    classes = ["All classes"] + sorted(history_df["Predicted class"].dropna().unique().tolist())
    selected_class = class_column.selectbox("Predicted class", classes)
    filtered = history_df.copy()
    if selected_class != "All classes":
        filtered = filtered[filtered["Predicted class"] == selected_class]
    if search:
        searchable = filtered.astype(str).agg(" ".join, axis=1)
        filtered = filtered[searchable.str.contains(search, case=False, regex=False)]

    st.caption(f"Showing {len(filtered)} of {len(history_df)} loaded history records.")
    if filtered.empty:
        st.info("No review records match the selected filters.")
    else:
        for reviewed_at, filename, finding in filtered.itertuples(index=False, name=None):
            reviewed_at = html_escape(str(reviewed_at))
            filename = html_escape(str(filename))
            finding = html_escape(str(finding))
            st.markdown(
                f"""
                <details class="history-card">
                    <summary>
                        <span class="history-icon">🩻</span>
                        <span class="history-primary">
                            <span class="history-date">{reviewed_at}</span>
                            <span class="history-filename">{filename}</span>
                            <span class="history-finding">MRI Review Finding · {finding}</span>
                        </span>
                    </summary>
                    <div class="history-expanded">
                        <div>
                            <span class="history-detail-label">Review date</span>
                            <span class="history-detail-value">{reviewed_at}</span>
                        </div>
                        <div>
                            <span class="history-detail-label">Image file</span>
                            <span class="history-detail-value">{filename}</span>
                        </div>
                        <div>
                            <span class="history-detail-label">Review finding</span>
                            <span class="history-detail-value">{finding}</span>
                        </div>
                    </div>
                </details>
                """,
                unsafe_allow_html=True,
            )
    st.download_button(
        "Export visible history as CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="brain_mri_review_history.csv",
        mime="text/csv",
    )


if page == "Overview":
    render_overview()
elif page == "Brain MRI Review":
    render_upload()
else:
    render_history()
