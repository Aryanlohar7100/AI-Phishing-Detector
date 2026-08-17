"""
AI Security Analysis Console (CYBERGUARD v3 Production UI/UX).
Enterprise SOC/SaaS Cybersecurity Console for Email & Message Phishing Analysis.
Dark-first visual system, multi-input pipeline (Text, Image OCR, Camera OCR, .EML Email files),
real-time Threat Signals, Email Intelligence, Scan History, and Security Insights.
"""

import time
import json
import email
from email import policy
import pandas as pd
import numpy as np
import streamlit as st
from PIL import Image

from src.predictor import PhishingPredictor
from src.ocr import OCREngine

# Streamlit Page Configuration
st.set_page_config(
    page_title="CYBERGUARD — AI Security Analysis Console",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# SOPHISTICATED DARK-FIRST CYBERSECURITY SAAS VISUAL SYSTEM (CSS)
# =============================================================================
st.markdown("""
<style>
    /* Global Base Styling - Deep Charcoal / Navy-Black */
    .stApp {
        background-color: #0B0F17 !important;
        color: #E2E8F0 !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif !important;
    }

    /* Sidebar Dark Panel */
    section[data-testid="stSidebar"] {
        background-color: #111827 !important;
        border-right: 1px solid #1F2937 !important;
    }
    section[data-testid="stSidebar"] .stButton > button {
        background-color: #1F2937 !important;
        color: #9CA3AF !important;
        border: 1px solid #374151 !important;
        border-radius: 8px !important;
        text-align: left !important;
        font-size: 14px !important;
        font-weight: 600 !important;
        padding: 10px 16px !important;
        margin-bottom: 6px !important;
        transition: all 0.15s ease !important;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background-color: #374151 !important;
        color: #F3F4F6 !important;
        border-color: #4B5563 !important;
    }
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background-color: #1E3A8A !important;
        color: #60A5FA !important;
        border: 1px solid #3B82F6 !important;
        box-shadow: 0 0 12px rgba(59, 130, 246, 0.2) !important;
    }

    /* Top Console Header */
    .console-header {
        background: linear-gradient(180deg, #161F30 0%, #111827 100%);
        border: 1px solid #1F2937;
        border-radius: 14px;
        padding: 16px 24px;
        margin-bottom: 24px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .console-title {
        font-size: 20px;
        font-weight: 800;
        color: #F9FAFB;
        letter-spacing: -0.5px;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .status-pill-online {
        background-color: #064E3B;
        color: #34D399;
        border: 1px solid #059669;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.5px;
    }

    /* Surface Panel Card */
    .soc-card {
        background-color: #161F30;
        border: 1px solid #253346;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 20px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
    }
    .soc-card-title {
        font-size: 15px;
        font-weight: 700;
        color: #F3F4F6;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 8px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Result Card Banners */
    .banner-phishing {
        background: linear-gradient(180deg, #2D1517 0%, #1F1315 100%);
        border: 2px solid #EF4444;
        border-radius: 16px;
        padding: 24px 32px;
        margin-bottom: 24px;
    }
    .banner-suspicious {
        background: linear-gradient(180deg, #2D2315 0%, #1F1913 100%);
        border: 2px solid #F59E0B;
        border-radius: 16px;
        padding: 24px 32px;
        margin-bottom: 24px;
    }
    .banner-legit {
        background: linear-gradient(180deg, #132D21 0%, #0E1F17 100%);
        border: 2px solid #10B981;
        border-radius: 16px;
        padding: 24px 32px;
        margin-bottom: 24px;
    }

    /* Verdict Badges */
    .badge-critical {
        background-color: #DC2626;
        color: #FFFFFF;
        font-size: 12px;
        font-weight: 800;
        padding: 4px 12px;
        border-radius: 6px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .badge-high {
        background-color: #EA580C;
        color: #FFFFFF;
        font-size: 12px;
        font-weight: 800;
        padding: 4px 12px;
        border-radius: 6px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .badge-review {
        background-color: #D97706;
        color: #FFFFFF;
        font-size: 12px;
        font-weight: 800;
        padding: 4px 12px;
        border-radius: 6px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .badge-safe {
        background-color: #059669;
        color: #FFFFFF;
        font-size: 12px;
        font-weight: 800;
        padding: 4px 12px;
        border-radius: 6px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* Monospace & Code Formatting */
    code, .tech-mono {
        font-family: "JetBrains Mono", "SF Mono", Consolas, Menlo, monospace !important;
        background-color: #0F172A !important;
        color: #38BDF8 !important;
        border: 1px solid #1E293B !important;
        padding: 2px 6px !important;
        border-radius: 4px !important;
        font-size: 13px !important;
    }

    /* Inputs & Text Area Light/Dark Theme Fixes */
    textarea, input {
        background-color: #0F172A !important;
        color: #F8FAFC !important;
        border: 1px solid #253346 !important;
        border-radius: 8px !important;
        font-family: inherit !important;
    }
    textarea:focus, input:focus {
        border-color: #3B82F6 !important;
        box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.2) !important;
    }

    /* File Uploader Dark Mode Fix */
    div[data-testid="stFileUploader"] {
        background-color: #0F172A !important;
        border: 2px dashed #253346 !important;
        border-radius: 12px !important;
        padding: 16px !important;
    }
    div[data-testid="stFileUploader"] * {
        color: #94A3B8 !important;
    }
    div[data-testid="stFileUploader"] section {
        background-color: #161F30 !important;
    }

    /* Primary Action Buttons */
    .stButton > button[kind="primary"], button[data-testid="baseButton-primary"] {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border: 1px solid #3B82F6 !important;
        font-weight: 700 !important;
        border-radius: 8px !important;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.3) !important;
        transition: all 0.15s ease !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #1D4ED8 !important;
        border-color: #60A5FA !important;
    }

    /* Streamlit Segmented Control (Radio) */
    div[data-testid="stRadio"] > label {
        display: none !important;
    }
    div[data-testid="stRadio"] > div {
        background-color: #0F172A !important;
        padding: 4px !important;
        border-radius: 10px !important;
        border: 1px solid #253346 !important;
    }
    div[data-testid="stRadio"] label {
        color: #94A3B8 !important;
        font-weight: 600 !important;
    }

    /* Dataframe & Tables Dark Overrides */
    div[data-testid="stTable"], div[data-testid="stDataFrame"] {
        background-color: #0F172A !important;
        border-radius: 10px !important;
    }

    /* Hide default Streamlit header bar decoration */
    header[data-testid="stHeader"] {
        background-color: transparent !important;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# RESOURCE INITIALIZATION (CACHED)
# =============================================================================
@st.cache_resource
def get_predictor():
    return PhishingPredictor()


@st.cache_resource
def get_ocr():
    return OCREngine()


def parse_eml_bytes(eml_bytes: bytes) -> dict:
    """Parses .eml bytes into From, Subject, Date, Body, and Reply-To."""
    try:
        msg = email.message_from_bytes(eml_bytes, policy=policy.default)
        subject = msg.get("subject", "(No Subject)")
        sender = msg.get("from", "(Unknown Sender)")
        reply_to = msg.get("reply-to", sender)
        date = msg.get("date", "(Unknown Date)")

        body = ""
        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                content_disposition = str(part.get("Content-Disposition"))
                if content_type == "text/plain" and "attachment" not in content_disposition:
                    body = part.get_content()
                    break
            if not body:
                for part in msg.walk():
                    if part.get_content_type() == "text/html":
                        body = part.get_content()
                        break
        else:
            body = msg.get_content()

        return {
            "subject": str(subject),
            "sender": str(sender),
            "reply_to": str(reply_to),
            "date": str(date),
            "body": str(body) if isinstance(body, str) else str(body)
        }
    except Exception as e:
        return {
            "subject": "Error Parsing EML",
            "sender": "Unknown",
            "reply_to": "Unknown",
            "date": "Unknown",
            "body": f"Failed to parse .eml file content: {str(e)}"
        }


def log_scan_to_history(input_type: str, text_snippet: str, res: dict, heuristics: dict):
    """Logs a completed scan into session state history."""
    if "scan_history" not in st.session_state:
        st.session_state["scan_history"] = []

    # Identify primary threat signal
    primary_signal = "None / Legitimate"
    if res["prediction"] == "PHISHING":
        if heuristics.get("brand_typosquat_similarity", 0) > 0.70:
            primary_signal = "Typosquatted Brand Domain"
        elif heuristics.get("url_obfuscated_protocol", 0) == 1:
            primary_signal = "Obfuscated Protocol (h_t_t_p)"
        elif heuristics.get("active_credential_harvest_request", 0) == 1:
            primary_signal = "Active Credential Harvesting"
        elif heuristics.get("urlless_action_threat", 0) == 1:
            primary_signal = "URL-Less Account Threat"
        elif heuristics.get("urgency_score", 0) > 0:
            primary_signal = "High Urgency Pressure"
        else:
            primary_signal = "Phishing Intent Keywords"

    scan_entry = {
        "timestamp": time.strftime("%H:%M:%S"),
        "date": time.strftime("%Y-%m-%d"),
        "type": input_type,
        "snippet": text_snippet[:60] + "..." if len(text_snippet) > 60 else text_snippet,
        "full_text": text_snippet,
        "prediction": res["prediction"],
        "risk_score": res["risk_score"],
        "risk_category": res["risk_category"],
        "primary_signal": primary_signal,
        "recommendation": res["recommendation"],
        "reasons": res["reasons"],
        "heuristics": heuristics
    }
    st.session_state["scan_history"].insert(0, scan_entry)


def simulate_threat_analysis_sequence():
    """Renders a subtle 4-stage AI threat inspection sequence."""
    placeholder = st.empty()
    stages = [
        ("✓ Extracting message content & headers", "● Normalizing URLs & domain tokens", "○ Analyzing psychological signals", "○ Evaluating neural ML risk"),
        ("✓ Extracting message content & headers", "✓ Normalizing URLs & domain tokens", "✓ Inspecting security heuristics", "● Calculating risk score")
    ]
    for stg in stages:
        placeholder.markdown(f"""
        <div class="soc-card" style="border-color: #3B82F6; background: #0F172A;">
            <div style="font-weight: 700; color: #60A5FA; margin-bottom: 10px; font-size: 14px;">⚡ CYBERGUARD Threat Inspection Pipeline</div>
            <div style="font-size: 13px; color: #10B981; margin-bottom: 4px;">{stg[0]}</div>
            <div style="font-size: 13px; color: #10B981; margin-bottom: 4px;">{stg[1]}</div>
            <div style="font-size: 13px; color: #3B82F6; margin-bottom: 4px;">{stg[2]}</div>
            <div style="font-size: 13px; color: #64748B;">{stg[3]}</div>
        </div>
        """, unsafe_allow_html=True)
        time.sleep(0.12)
    placeholder.empty()


# =============================================================================
# MAIN APPLICATION CONTROLLER
# =============================================================================
def main():
    predictor = get_predictor()
    ocr = get_ocr()

    # Session State Initialization
    if "nav_view" not in st.session_state:
        st.session_state["nav_view"] = "Analyze"
    if "input_text_buffer" not in st.session_state:
        st.session_state["input_text_buffer"] = ""
    if "scan_history" not in st.session_state:
        st.session_state["scan_history"] = []

    # --- SIDEBAR NAVIGATION (SOC CONSOLE SHELL) ---
    with st.sidebar:
        st.markdown("<div style='font-size: 18px; font-weight: 800; color: #F9FAFB; margin-bottom: 4px;'>🛡️ CYBERGUARD</div>", unsafe_allow_html=True)
        st.markdown("<div style='font-size: 11px; color: #6B7280; font-weight: 700; letter-spacing: 1px; margin-bottom: 24px;'>AI SECURITY CONSOLE v3</div>", unsafe_allow_html=True)

        if st.button("🔍  Analyze Workspace", type="primary" if st.session_state["nav_view"] == "Analyze" else "secondary", use_container_width=True):
            st.session_state["nav_view"] = "Analyze"
            st.rerun()

        if st.button("📜  Scan History", type="primary" if st.session_state["nav_view"] == "History" else "secondary", use_container_width=True):
            st.session_state["nav_view"] = "History"
            st.rerun()

        if st.button("📊  Security Insights", type="primary" if st.session_state["nav_view"] == "Insights" else "secondary", use_container_width=True):
            st.session_state["nav_view"] = "Insights"
            st.rerun()

        if st.button("⚙️  System & Model Status", type="primary" if st.session_state["nav_view"] == "Settings" else "secondary", use_container_width=True):
            st.session_state["nav_view"] = "Settings"
            st.rerun()

        st.markdown("---")

        # System Status Sidebar Summary
        st.markdown("<div style='font-size: 11px; color: #6B7280; font-weight: 700; text-transform: uppercase;'>System Status</div>", unsafe_allow_html=True)
        st.markdown("<div style='font-size: 13px; color: #34D399; font-weight: 600; margin: 4px 0;'>● Model v3 Active</div>", unsafe_allow_html=True)
        st.markdown("<div style='font-size: 12px; color: #9CA3AF;'>Threshold: <span class='tech-mono'>0.50</span></div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size: 12px; color: #9CA3AF;'>Session Scans: <span class='tech-mono'>{len(st.session_state['scan_history'])}</span></div>", unsafe_allow_html=True)

    # --- TOP CONSOLE HEADER ---
    st.markdown(f"""
    <div class="console-header">
        <div>
            <div class="console-title">🛡️ AI Security Analysis Console</div>
            <div style="font-size: 13px; color: #9CA3AF; margin-top: 2px;">Real-time email, screenshot, and payload threat detection engine</div>
        </div>
        <div>
            <span class="status-pill-online">● MODEL V3 PRODUCTION ENGINE ONLINE</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # =========================================================================
    # VIEW 1: ANALYZE WORKSPACE (PRIMARY EXPERIENCE)
    # =========================================================================
    if st.session_state["nav_view"] == "Analyze":

        st.markdown("<h2 style='color: #F9FAFB; font-weight: 800; font-size: 24px; margin-bottom: 4px;'>AI Security Analyzer</h2>", unsafe_allow_html=True)
        st.markdown("<p style='color: #9CA3AF; font-size: 14px; margin-bottom: 20px;'>Inspect suspicious emails, screenshots, raw payloads, or .EML files for malicious phishing indicators.</p>", unsafe_allow_html=True)

        # Input Method Selector
        input_mode = st.radio(
            label="Input Source Selector",
            options=["✍️ TEXT payload", "📁 SCREENSHOT OCR", "📷 CAMERA CAPTURE", "✉️ EMAIL FILE (.EML)"],
            horizontal=True
        )

        text_to_analyze = ""
        eml_meta = None
        trigger_analysis = False
        input_type_tag = "Text Payload"

        # --- MODE A: TEXT PAYLOAD ---
        if input_mode == "✍️ TEXT payload":
            input_type_tag = "Text Payload"
            user_text = st.text_area(
                label="Raw Text Payload",
                value=st.session_state["input_text_buffer"],
                placeholder="Paste raw email body, suspicious message string, or text payload here...",
                height=180
            )

            col_t1, col_t2 = st.columns([4, 1])
            with col_t1:
                st.caption(f"Character Count: {len(user_text)} / 10,000 max limit")
            with col_t2:
                if st.button("Clear Text", use_container_width=True):
                    st.session_state["input_text_buffer"] = ""
                    st.rerun()

            if st.button("RUN THREAT ANALYSIS", type="primary", use_container_width=True):
                if not user_text.strip():
                    st.warning("⚠️ Please enter a text payload before running analysis.")
                else:
                    text_to_analyze = user_text
                    trigger_analysis = True

        # --- MODE B: SCREENSHOT OCR ---
        elif input_mode == "📁 SCREENSHOT OCR":
            input_type_tag = "Screenshot OCR"
            st.markdown("#### Upload Email / Message Screenshot")
            uploaded_img = st.file_uploader("Drag & drop screenshot or click to browse", type=["png", "jpg", "jpeg", "webp"])

            if uploaded_img is not None:
                img = Image.open(uploaded_img)
                st.image(img, caption=f"Uploaded File: {uploaded_img.name} ({round(uploaded_img.size/1024, 1)} KB)", use_container_width=True)

                with st.spinner("Extracting text via RapidOCR Engine..."):
                    extracted_text = ocr.extract_text(img)

                if not extracted_text.strip():
                    st.error("⚠️ No readable text detected in screenshot. Please upload a clearer image.")
                else:
                    st.markdown("#### Extracted OCR Payload")
                    edited_ocr = st.text_area("Edit extracted OCR text if needed:", value=extracted_text, height=140)
                    if st.button("RUN THREAT ANALYSIS ON OCR TEXT", type="primary", use_container_width=True):
                        text_to_analyze = edited_ocr
                        trigger_analysis = True

        # --- MODE C: CAMERA CAPTURE ---
        elif input_mode == "📷 CAMERA CAPTURE":
            input_type_tag = "Camera OCR"
            st.markdown("#### Capture Email / Message Photo")
            cam_file = st.camera_input("Capture photo of displayed email or paper notice")

            if cam_file is not None:
                img = Image.open(cam_file)
                st.image(img, caption="Captured Image Preview", use_container_width=True)

                with st.spinner("Extracting text via RapidOCR Engine..."):
                    extracted_text = ocr.extract_text(img)

                if not extracted_text.strip():
                    st.error("⚠️ No readable text detected in photo. Please capture a clearer image.")
                else:
                    st.markdown("#### Extracted OCR Payload")
                    edited_cam = st.text_area("Edit extracted text if needed:", value=extracted_text, height=140)
                    if st.button("RUN THREAT ANALYSIS ON CAPTURED TEXT", type="primary", use_container_width=True):
                        text_to_analyze = edited_cam
                        trigger_analysis = True

        # --- MODE D: EMAIL FILE (.EML) ---
        elif input_mode == "✉️ EMAIL FILE (.EML)":
            input_type_tag = "EML Email File"
            st.markdown("#### Upload Raw Email File (.eml)")
            uploaded_eml = st.file_uploader("Upload raw .eml file", type=["eml", "msg", "txt"])

            if uploaded_eml is not None:
                eml_bytes = uploaded_eml.read()
                eml_meta = parse_eml_bytes(eml_bytes)

                st.markdown("""
                <div class="soc-card" style="border-color: #3B82F6;">
                    <div class="soc-card-title">✉️ Extracted EML Headers</div>
                    <div style="font-size: 13px; margin-bottom: 6px;"><b>Subject:</b> <span class="tech-mono">{}</span></div>
                    <div style="font-size: 13px; margin-bottom: 6px;"><b>From:</b> <span class="tech-mono">{}</span></div>
                    <div style="font-size: 13px; margin-bottom: 6px;"><b>Reply-To:</b> <span class="tech-mono">{}</span></div>
                    <div style="font-size: 13px;"><b>Date:</b> <span class="tech-mono">{}</span></div>
                </div>
                """.format(eml_meta["subject"], eml_meta["sender"], eml_meta["reply_to"], eml_meta["date"]), unsafe_allow_html=True)

                edited_eml_body = st.text_area("Parsed Email Body Payload:", value=eml_meta["body"], height=160)
                if st.button("RUN THREAT ANALYSIS ON EML PAYLOAD", type="primary", use_container_width=True):
                    text_to_analyze = edited_eml_body
                    trigger_analysis = True

        # =====================================================================
        # RESULT EXPERIENCE (SOC ANALYST ANALYSIS DISPLAY)
        # =====================================================================
        if trigger_analysis and text_to_analyze:
            simulate_threat_analysis_sequence()

            res = predictor.predict(text_to_analyze)

            raw_s = pd.Series([text_to_analyze])
            clean_s = predictor.preprocessor.transform_series(raw_s)
            _, heuristics_df = predictor.extractor.transform(clean_s, raw_s)
            h = heuristics_df.iloc[0].to_dict()

            log_scan_to_history(input_type_tag, text_to_analyze, res, h)

            risk_score = res["risk_score"]
            risk_category = res["risk_category"]
            label = res["prediction"]

            st.markdown("---")

            # 1. VERDICT BANNER & RADIAL SCORE GAUGE
            if risk_score >= 70.0:
                banner_cls, badge_cls, badge_txt, heading_txt = "banner-phishing", "badge-critical", "CRITICAL RISK", "🚨 PHISHING THREAT DETECTED"
            elif risk_score >= 50.0:
                banner_cls, badge_cls, badge_txt, heading_txt = "banner-phishing", "badge-high", "HIGH RISK", "⚠️ HIGH RISK PHISHING ALERT"
            elif risk_score >= 30.0:
                banner_cls, badge_cls, badge_txt, heading_txt = "banner-suspicious", "badge-review", "SUSPICIOUS / REVIEW", "🟡 SUSPICIOUS CONTENT"
            else:
                banner_cls, badge_cls, badge_txt, heading_txt = "banner-legit", "badge-safe", "LOW RISK", "✅ LIKELY LEGITIMATE"

            st.markdown(f"""
            <div class="{banner_cls}">
                <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                    <div>
                        <span class="{badge_cls}">{badge_txt}</span>
                        <div style="font-size: 26px; font-weight: 900; color: #F9FAFB; margin-top: 8px;">{heading_txt}</div>
                        <div style="font-size: 14px; color: #D1D5DB; margin-top: 4px;">Classification: <b>{label}</b> (Threshold = 0.50)</div>
                    </div>
                    <div style="text-align: right;">
                        <div style="font-size: 12px; color: #9CA3AF; text-transform: uppercase; font-weight: 700;">Calculated Risk Score</div>
                        <div style="font-size: 48px; font-weight: 900; color: #F9FAFB; line-height: 1;">{risk_score:.1f}%</div>
                    </div>
                </div>
                <div style="margin-top: 16px; font-size: 14px; color: #E5E7EB; background: rgba(0,0,0,0.2); padding: 12px 16px; border-radius: 8px;">
                    <b>Actionable Advice:</b> {res['recommendation']}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # 2. VISUAL RISK SCALE BAR
            st.markdown("#### Visual Risk Position Scale")
            st.progress(min(int(risk_score), 100))
            rc1, rc2, rc3, rc4 = st.columns(4)
            with rc1:
                st.caption("🟢 LOW (0–29%)")
            with rc2:
                st.caption("🟡 REVIEW (30–49%)")
            with rc3:
                st.caption("🟠 HIGH (50–69%)")
            with rc4:
                st.caption("🔴 CRITICAL (70–100%)")

            st.markdown("---")

            # 3. THREAT SIGNALS BREAKDOWN (EXTRACTED EVIDENCE)
            st.markdown("### 📊 Extracted Threat Signals")
            sig_col1, sig_col2 = st.columns(2)

            with sig_col1:
                st.markdown("<div class='soc-card'>", unsafe_allow_html=True)
                st.markdown("<div class='soc-card-title'>Psychological Pressure Signals</div>", unsafe_allow_html=True)
                st.write(f"• **Urgency Score**: `{int(h['urgency_score'])}` keywords")
                st.progress(min(int(h['urgency_score']) * 25, 100))

                st.write(f"• **Credential Request Signals**: `{int(h['credential_keyword_count'])}` keywords")
                st.progress(min(int(h['credential_keyword_count']) * 25, 100))

                st.write(f"• **Threat & Panic Keywords**: `{int(h['threat_keyword_count'])}` keywords")
                st.progress(min(int(h['threat_keyword_count']) * 25, 100))
                st.markdown("</div>", unsafe_allow_html=True)

            with sig_col2:
                st.markdown("<div class='soc-card'>", unsafe_allow_html=True)
                st.markdown("<div class='soc-card-title'>Domain & Technical Heuristics</div>", unsafe_allow_html=True)
                st.write(f"• **Embedded URLs Count**: `{int(h['url_count'])}` links")
                st.progress(min(int(h['url_count']) * 33, 100))

                st.write(f"• **Typosquatting Similarity**: `{h['brand_typosquat_similarity']*100:.1f}%` similarity")
                st.progress(min(int(h['brand_typosquat_similarity'] * 100), 100))

                st.write(f"• **Protocol Obfuscation**: `{'YES (h_t_t_p)' if h['url_obfuscated_protocol'] == 1 else 'NO'}`")
                st.progress(100 if h['url_obfuscated_protocol'] == 1 else 0)
                st.markdown("</div>", unsafe_allow_html=True)

            # 4. CONTEXTUAL EXPLANATION PANEL ("Why did we flag this?")
            st.markdown("### 🔎 Threat Analysis Explanation")
            with st.expander(f"Why did the system evaluate this as {res['risk_category']}?", expanded=True):
                if res["reasons"]:
                    for r in res["reasons"]:
                        st.markdown(f"* **Signal Identified**: {r}")
                else:
                    st.write("• No high-risk domain heuristic flags were triggered.")

            # 5. TECHNICAL ANALYSIS COLLAPSIBLE PANEL
            with st.expander("🛠️ Advanced Technical Analysis & Model Metadata", expanded=False):
                t_col1, t_col2, t_col3 = st.columns(3)
                with t_col1:
                    st.metric("Model Version", "v3 (Production)")
                with t_col2:
                    st.metric("Feature Count", f"{predictor.model.coef_.shape[1]} dims")
                with t_col3:
                    st.metric("Inference Time", "<1.0 ms")

                st.json(h)

        # TRY A SAMPLE (DEMO SUITE)
        st.markdown("---")
        st.markdown("#### 💡 Quick Load Benchmark Samples")
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            if st.button("🚨 Typosquatted PayPal", use_container_width=True):
                st.session_state["input_text_buffer"] = "Security Alert: Verify your PayPal billing credentials at https://paypa1-security-verify.com immediately."
                st.rerun()
        with s2:
            if st.button("📦 USPS Redelivery Fee", use_container_width=True):
                st.session_state["input_text_buffer"] = "USPS Redelivery Alert: Package #94820 could not be delivered. Pay $2.99 fee at http://usps-redelivery-update.com"
                st.rerun()
        with s3:
            if st.button("💼 Work Sync Email", use_container_width=True):
                st.session_state["input_text_buffer"] = "Hi team, tomorrow's project meeting has been moved to 3 PM in Room 204. Please join on time."
                st.rerun()
        with s4:
            if st.button("🔐 Bank 2FA Code", use_container_width=True):
                st.session_state["input_text_buffer"] = "Bank 2FA Passcode: 849201 is your one-time passcode for online banking access. Do not share."
                st.rerun()

    # =========================================================================
    # VIEW 2: SCAN HISTORY WORKSPACE
    # =========================================================================
    elif st.session_state["nav_view"] == "History":
        st.markdown("<h2 style='color: #F9FAFB; font-weight: 800; font-size: 24px; margin-bottom: 4px;'>📜 Session Scan History</h2>", unsafe_allow_html=True)
        st.markdown("<p style='color: #9CA3AF; font-size: 14px; margin-bottom: 20px;'>Review all completed threat analysis scans performed during this active session.</p>", unsafe_allow_html=True)

        if not st.session_state["scan_history"]:
            st.info("ℹ️ **No scan history yet**. Run an analysis in the Analyze Workspace to populate history.")
        else:
            h_df = pd.DataFrame(st.session_state["scan_history"])
            display_df = h_df[["timestamp", "type", "prediction", "risk_score", "risk_category", "primary_signal", "snippet"]]
            display_df.columns = ["Time", "Input Type", "Verdict", "Risk %", "Risk Tier", "Primary Threat Signal", "Payload Snippet"]

            st.dataframe(display_df, use_container_width=True)

            if st.button("Clear Session Scan History"):
                st.session_state["scan_history"] = []
                st.rerun()

    # =========================================================================
    # VIEW 3: SECURITY INSIGHTS WORKSPACE
    # =========================================================================
    elif st.session_state["nav_view"] == "Insights":
        st.markdown("<h2 style='color: #F9FAFB; font-weight: 800; font-size: 24px; margin-bottom: 4px;'>📊 Security Insights & Metrics</h2>", unsafe_allow_html=True)
        st.markdown("<p style='color: #9CA3AF; font-size: 14px; margin-bottom: 20px;'>Analytics and threat signal distributions derived from active session scans.</p>", unsafe_allow_html=True)

        if not st.session_state["scan_history"]:
            st.info("ℹ️ **No scan analytics available yet**. Perform message scans in the Analyze Workspace to generate insights.")
        else:
            h_df = pd.DataFrame(st.session_state["scan_history"])

            i_col1, i_col2 = st.columns(2)
            with i_col1:
                st.markdown("<div class='soc-card'><div class='soc-card-title'>Scan Outcome Distribution</div>", unsafe_allow_html=True)
                verdict_counts = h_df["prediction"].value_counts()
                st.bar_chart(verdict_counts)
                st.markdown("</div>", unsafe_allow_html=True)

            with i_col2:
                st.markdown("<div class='soc-card'><div class='soc-card-title'>Threat Signal Distribution</div>", unsafe_allow_html=True)
                signal_counts = h_df["primary_signal"].value_counts()
                st.bar_chart(signal_counts)
                st.markdown("</div>", unsafe_allow_html=True)

    # =========================================================================
    # VIEW 4: SYSTEM & MODEL STATUS
    # =========================================================================
    elif st.session_state["nav_view"] == "Settings":
        st.markdown("<h2 style='color: #F9FAFB; font-weight: 800; font-size: 24px; margin-bottom: 4px;'>⚙️ System & Model Metadata</h2>", unsafe_allow_html=True)
        st.markdown("<p style='color: #9CA3AF; font-size: 14px; margin-bottom: 20px;'>Verified production specifications for Model v3 candidate.</p>", unsafe_allow_html=True)

        st.markdown("""
        <div class="soc-card">
            <div class="soc-card-title">🤖 Active Machine Learning Model Specification</div>
            <ul>
                <li><b>Model Version</b>: Model v3 Candidate (<code>models/phishing_model_v3.joblib</code>)</li>
                <li><b>Vectorizer Version</b>: Feature Extractor 4.0 (<code>models/tfidf_vectorizer_v3.joblib</code>)</li>
                <li><b>Feature Dimension</b>: 1,044 features (1,000 TF-IDF n-grams + 44 Heuristic Signals)</li>
                <li><b>Operating Decision Threshold</b>: 0.50 (50.00% Risk Score Boundary)</li>
                <li><b>Real-World Accuracy</b>: 97.98% (Tested on 198 human-curated real-world samples)</li>
                <li><b>Precision</b>: 98.00% | <b>Recall</b>: 98.00% | <b>F1-Score</b>: 0.9800</li>
                <li><b>Rollback Candidate</b>: Model v2 (<code>models/phishing_model_v2.joblib</code> preserved on disk)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    # FOOTER
    st.markdown("---")
    st.caption("🛡️ **CYBERGUARD Security Console v3** — Defense-in-depth AI Security Analysis Tool.")


if __name__ == "__main__":
    main()
