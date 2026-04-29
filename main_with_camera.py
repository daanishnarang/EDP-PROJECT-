# ─────────────────────────────────────────────────────────────────────
# InvoiceShield — Main Application
# Run this file with:  streamlit run main.py
# ─────────────────────────────────────────────────────────────────────

import streamlit as st
import cv2
import numpy as np
import time
import os
import sys

# Add project root to path so Python can find our layers folder
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from layers.capture      import preprocess, img_to_bytes
from layers.forgery      import run_ela, detect_document_regions, draw_forgery_annotations, get_forgery_verdict
from layers.ocr_extract  import extract_text, parse_fields, draw_ocr_boxes
from layers.fraud_engine import run_fraud_engine
from layers.verdict      import DBManager, compute_verdict, generate_pdf_report

# ── PAGE CONFIG ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="InvoiceShield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── CUSTOM CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #F4FFFE; }

    /* Top header bar */
    .main-header {
        background: linear-gradient(135deg, #028090 0%, #02C39A 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .main-header h1 { color: white; margin: 0; font-size: 2.2rem; }
    .main-header p  { color: rgba(255,255,255,0.85); margin: 0.3rem 0 0; font-size: 1rem; }

    /* Verdict boxes */
    .verdict-clean      { background:#D5F5E3; border:2px solid #27AE60; border-radius:10px; padding:1rem; }
    .verdict-suspicious { background:#FDEBD0; border:2px solid #E67E22; border-radius:10px; padding:1rem; }
    .verdict-fraudulent { background:#FADBD8; border:2px solid #E74C3C; border-radius:10px; padding:1rem; }

    /* Score card */
    .score-card {
        background: white;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        margin-bottom: 0.8rem;
        border-left: 4px solid #028090;
    }

    /* Layer badge */
    .layer-badge {
        display: inline-block;
        background: #028090;
        color: white;
        padding: 3px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: bold;
        margin-bottom: 0.5rem;
    }

    /* Hide streamlit default elements */
    #MainMenu {visibility: hidden;}
    footer    {visibility: hidden;}
    .stDeployButton {visibility: hidden;}

    /* Custom metric cards */
    .metric-box {
        background: white;
        border-radius: 8px;
        padding: 0.8rem;
        text-align: center;
        box-shadow: 0 2px 6px rgba(0,0,0,0.07);
    }
    .metric-big { font-size: 2rem; font-weight: 700; color: #028090; }
    .metric-lbl { font-size: 0.8rem; color: #666; }
</style>
""", unsafe_allow_html=True)

# ── DATABASE (shared across sessions) ─────────────────────────────────
@st.cache_resource
def get_db():
    return DBManager()

db = get_db()

# ── SIDEBAR ───────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://via.placeholder.com/200x60/028090/FFFFFF?text=InvoiceShield", use_column_width=True)
    st.markdown("---")

    page = st.radio(
        "Navigate",
        ["🔍 Scan Document", "📊 Dashboard", "ℹ️ How It Works"],
        label_visibility="collapsed"
    )

    st.markdown("---")
    stats = db.get_stats()
    st.markdown(f"""
    **Session Stats**
    - Total Scanned: **{stats['total']}**
    - ✅ Clean: **{stats['clean']}**
    - ⚠️ Suspicious: **{stats['suspicious']}**
    - 🚨 Fraudulent: **{stats['fraudulent']}**
    """)
    st.markdown("---")
    st.caption("InvoiceShield v1.0 | Edge-Native | No Cloud")


# ════════════════════════════════════════════════════════════════════
# PAGE 1 — SCAN DOCUMENT
# ════════════════════════════════════════════════════════════════════
if "🔍 Scan Document" in page:

    st.markdown("""
    <div class="main-header">
        <h1>🛡️ InvoiceShield</h1>
        <p>Edge-Native Financial Document Fraud Intelligence System</p>
    </div>
    """, unsafe_allow_html=True)

    # File uploader
    uploaded = st.file_uploader(
        "Upload an invoice or financial document (JPG, PNG, PDF screenshot)",
        type=['jpg', 'jpeg', 'png'],
        help="Upload a clear photo or scanned image of the document"
    )

    if uploaded is None:
        st.info("👆 Upload a document above to begin scanning.")
        st.markdown("""
        ### What InvoiceShield Checks
        | Layer | What It Does |
        |-------|-------------|
        | 🔬 Layer 1 | Cleans and preprocesses your document image |
        | 👁️ Layer 2 | Detects pixel-level forgery using Error Level Analysis + YOLOv8 |
        | 📝 Layer 3 | Reads all text and extracts financial fields using OCR |
        | 💰 Layer 4 | Runs 6 fraud detection algorithms on extracted data |
        | ⚖️ Layer 5 | Computes Master Score and generates full audit report |
        """)
        st.stop()

    image_bytes = uploaded.read()

    # ── RUN PIPELINE ─────────────────────────────────────────────────
    with st.spinner("Running InvoiceShield pipeline..."):

        # Progress bar
        progress = st.progress(0, text="Starting pipeline...")
        start_time = time.time()

        # LAYER 1 — Preprocessing
        progress.progress(10, text="Layer 1: Preprocessing image...")
        processed_img, status = preprocess(image_bytes)

        if processed_img is None:
            st.error(f"Could not process image: {status}")
            st.stop()

        time.sleep(0.2)
        progress.progress(25, text="Layer 2: Running forgery detection (ELA + YOLOv8)...")

        # LAYER 2 — Forgery Detection
        ela_image, forgery_score, tampered_regions = run_ela(processed_img)
        annotated_forgery = draw_forgery_annotations(processed_img.copy(), tampered_regions, forgery_score)
        yolo_img, detections, seal_detected, signature_detected = detect_document_regions(processed_img)

        time.sleep(0.2)
        progress.progress(50, text="Layer 3: Running OCR and extracting fields...")

        # LAYER 3 — OCR
        ocr_results = extract_text(processed_img)
        fields = parse_fields(ocr_results)
        ocr_annotated = draw_ocr_boxes(processed_img.copy(), ocr_results)

        time.sleep(0.2)
        progress.progress(70, text="Layer 4: Running financial fraud engine...")

        # LAYER 4 — Fraud Engine
        fraud_report = run_fraud_engine(fields, db)

        time.sleep(0.2)
        progress.progress(85, text="Layer 5: Computing verdict and generating report...")

        # LAYER 5 — Verdict
        verdict_data = compute_verdict(forgery_score, fraud_report['financial_risk_score'])

        # Save to DB
        db.store_invoice(
            fraud_report['invoice_hash'], fields,
            verdict_data['verdict'], verdict_data['master_score']
        )
        db.log_audit(
            fraud_report['invoice_hash'],
            verdict_data['verdict'],
            fraud_report['flags']
        )

        elapsed = time.time() - start_time
        progress.progress(100, text=f"Done! Processed in {elapsed:.2f} seconds")
        time.sleep(0.3)
        progress.empty()

    # ── DISPLAY RESULTS ───────────────────────────────────────────────

    # VERDICT BANNER
    verdict = verdict_data['verdict']
    css_class = {'CLEAN': 'verdict-clean', 'SUSPICIOUS': 'verdict-suspicious', 'FRAUDULENT': 'verdict-fraudulent'}[verdict]

    st.markdown(f"""
    <div class="{css_class}">
        <h2>{verdict_data['emoji']} VERDICT: {verdict}</h2>
        <p style="font-size:1.1rem; margin:0.3rem 0 0;">
            <strong>Master Integrity Score: {verdict_data['master_score']:.1f} / 100</strong>
            &nbsp;|&nbsp; Forgery: {forgery_score:.1f} &nbsp;|&nbsp; Financial Risk: {fraud_report['financial_risk_score']:.1f}
            &nbsp;|&nbsp; ⏱️ {elapsed:.2f}s
        </p>
        <p style="margin:0.5rem 0 0;">{verdict_data['message']}</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # TABS for each layer
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📸 Layer 1: Image", "🔬 Layer 2: Forgery", "📝 Layer 3: OCR",
        "💰 Layer 4: Fraud Engine", "📄 Layer 5: Report"
    ])

    # ── TAB 1 — PREPROCESSED IMAGE ────────────────────────────────
    with tab1:
        st.markdown('<div class="layer-badge">LAYER 1 — CAPTURE AND PREPROCESSING</div>', unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            st.image(image_bytes, caption="Original Uploaded Document", use_column_width=True)
        with col2:
            st.image(img_to_bytes(processed_img), caption="Preprocessed (CLAHE + Denoised + Deskewed)", use_column_width=True)
        st.success(f"Image preprocessed successfully. Size: {processed_img.shape[1]}×{processed_img.shape[0]}px")

    # ── TAB 2 — FORGERY DETECTION ─────────────────────────────────
    with tab2:
        st.markdown('<div class="layer-badge">LAYER 2 — FORGERY DETECTION (COMPUTER VISION)</div>', unsafe_allow_html=True)

        forgery_label, forgery_emoji, forgery_color = get_forgery_verdict(forgery_score)
        st.markdown(f"""
        <div class="score-card">
            <strong>ELA Forgery Score:</strong> {forgery_score:.1f}/100 &nbsp;
            <span style="color:{forgery_color}; font-weight:bold;">{forgery_emoji} {forgery_label}</span>
            &nbsp;|&nbsp; Tampered Regions Detected: <strong>{len(tampered_regions)}</strong>
            &nbsp;|&nbsp; Seal: {'✅ Found' if seal_detected else '❌ Not found'}
            &nbsp;|&nbsp; Signature: {'✅ Found' if signature_detected else '❌ Not found'}
        </div>
        """, unsafe_allow_html=True)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(img_to_bytes(annotated_forgery), caption="Tampered Region Highlights", use_column_width=True)
        with col2:
            st.image(img_to_bytes(ela_image), caption="ELA Heatmap (Red = High Error = Suspicious)", use_column_width=True)
        with col3:
            st.image(img_to_bytes(yolo_img), caption="YOLOv8 Region Detection", use_column_width=True)

        if tampered_regions:
            st.warning(f"⚠️ {len(tampered_regions)} potentially tampered region(s) detected by ELA.")
        else:
            st.success("✅ No significant tampered regions detected by ELA.")

    # ── TAB 3 — OCR ───────────────────────────────────────────────
    with tab3:
        st.markdown('<div class="layer-badge">LAYER 3 — OCR AND FIELD EXTRACTION</div>', unsafe_allow_html=True)

        col1, col2 = st.columns([1.2, 0.8])
        with col1:
            st.image(img_to_bytes(ocr_annotated), caption="Detected Text Regions", use_column_width=True)
        with col2:
            st.markdown("**Extracted Fields:**")
            field_display = {
                '🏢 Vendor Name': fields.get('vendor_name'),
                '🔢 GSTIN': fields.get('gstin'),
                '🪪 PAN Number': fields.get('pan_number'),
                '📄 Invoice Number': fields.get('invoice_number'),
                '📅 Invoice Date': fields.get('invoice_date'),
                '💵 Total Amount': f"₹ {fields['total_amount']:,.2f}" if fields.get('total_amount') else None,
                '🏦 Bank Account': fields.get('bank_account'),
            }
            for label, value in field_display.items():
                if value:
                    st.success(f"{label}: **{value}**")
                else:
                    st.warning(f"{label}: *Not extracted*")

            st.metric("Extraction Confidence", f"{fields.get('_extraction_confidence', 0):.0f}%")

    # ── TAB 4 — FRAUD ENGINE ──────────────────────────────────────
    with tab4:
        st.markdown('<div class="layer-badge">LAYER 4 — FINANCIAL FRAUD ENGINE</div>', unsafe_allow_html=True)

        st.metric("Financial Risk Score", f"{fraud_report['financial_risk_score']:.1f} / 100")

        if fraud_report['flags']:
            st.error("**Fraud Flags Triggered:**")
            for flag in fraud_report['flags']:
                st.error(f"🚩 {flag}")
        else:
            st.success("✅ No fraud flags triggered by any algorithm.")

        st.markdown("**Algorithm Results:**")
        for alg_key, alg in fraud_report['algorithms'].items():
            is_bad = alg['result'] in ['FAIL', 'DUPLICATE', 'ANOMALY', 'SUSPICIOUS',
                                        'BLACKLISTED', 'POSSIBLE IMPERSONATION']
            icon = "🚨" if is_bad else "✅"
            with st.expander(f"{icon} {alg['name']} — {alg['result']} (Risk: +{alg['risk_contribution']:.0f})"):
                st.write(alg['detail'])

    # ── TAB 5 — REPORT ────────────────────────────────────────────
    with tab5:
        st.markdown('<div class="layer-badge">LAYER 5 — VERDICT AND AUDIT REPORT</div>', unsafe_allow_html=True)

        # Score breakdown
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Forgery Score",     f"{forgery_score:.1f}",                    delta="Weight: 45%")
        with col2:
            st.metric("Financial Risk",    f"{fraud_report['financial_risk_score']:.1f}", delta="Weight: 55%")
        with col3:
            st.metric("Master Score",      f"{verdict_data['master_score']:.1f}",       delta=verdict)

        st.markdown("---")

        if st.button("📥 Generate and Download PDF Report", type="primary"):
            with st.spinner("Generating PDF..."):
                pdf_path = generate_pdf_report(fields, fraud_report, verdict_data)
                with open(pdf_path, 'rb') as f:
                    pdf_bytes = f.read()
            st.download_button(
                label="📄 Download Audit Report PDF",
                data=pdf_bytes,
                file_name=f"InvoiceShield_Report_{verdict}.pdf",
                mime="application/pdf"
            )
            st.success(f"Report saved to: {pdf_path}")


# ════════════════════════════════════════════════════════════════════
# PAGE 2 — DASHBOARD
# ════════════════════════════════════════════════════════════════════
elif "📊 Dashboard" in page:
    st.markdown("""
    <div class="main-header">
        <h1>📊 InvoiceShield Dashboard</h1>
        <p>All processed invoices and aggregate statistics</p>
    </div>
    """, unsafe_allow_html=True)

    stats = db.get_stats()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Scanned",  stats['total'])
    col2.metric("✅ Clean",        stats['clean'])
    col3.metric("⚠️ Suspicious",   stats['suspicious'])
    col4.metric("🚨 Fraudulent",   stats['fraudulent'])

    if stats['total'] > 0:
        import plotly.express as px
        import pandas as pd

        pie_data = pd.DataFrame({
            'Verdict': ['CLEAN', 'SUSPICIOUS', 'FRAUDULENT'],
            'Count': [stats['clean'], stats['suspicious'], stats['fraudulent']]
        })
        fig = px.pie(pie_data, values='Count', names='Verdict',
                     color='Verdict',
                     color_discrete_map={'CLEAN':'#27AE60','SUSPICIOUS':'#E67E22','FRAUDULENT':'#E74C3C'},
                     title="Verdict Distribution")
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Recent Invoices")
        rows = db.get_all_invoices()
        if rows:
            df = pd.DataFrame(rows, columns=['Vendor','Invoice No','Date','Amount','Verdict','Risk Score','Processed At'])
            st.dataframe(df, use_container_width=True)
    else:
        st.info("No invoices scanned yet. Go to 'Scan Document' to get started.")


# ════════════════════════════════════════════════════════════════════
# PAGE 3 — HOW IT WORKS
# ════════════════════════════════════════════════════════════════════
elif "ℹ️ How It Works" in page:
    st.markdown("""
    <div class="main-header">
        <h1>ℹ️ How InvoiceShield Works</h1>
        <p>The complete five-layer pipeline explained</p>
    </div>
    """, unsafe_allow_html=True)

    layers_info = [
        ("🔬 Layer 1", "Capture and Preprocessing",
         "Your document image is first cleaned up using OpenCV. "
         "We apply CLAHE contrast enhancement, Non-Local Means denoising to remove scanner noise, "
         "and automatic deskewing to straighten tilted documents."),
        ("👁️ Layer 2", "Forgery Detection — Computer Vision",
         "Error Level Analysis (ELA) re-compresses your image and measures per-pixel error. "
         "Forged regions show anomalous error spikes. YOLOv8 simultaneously detects seals, "
         "signatures, and document regions. Together they produce a Forgery Score from 0 to 100."),
        ("📝 Layer 3", "OCR and Data Extraction",
         "EasyOCR reads every character on the document. "
         "A custom field parser then extracts GSTIN, invoice number, date, total amount, "
         "vendor name, PAN number, and bank account details using regex patterns."),
        ("💰 Layer 4", "Financial Fraud Engine",
         "Six algorithms run on the extracted data: "
         "(1) GSTIN checksum validation using the official GST Council algorithm, "
         "(2) SHA-256 duplicate detection, "
         "(3) Round-number bias analysis, "
         "(4) Fuzzy vendor name matching for impersonation detection, "
         "(5) Temporal anomaly checking for backdated invoices, "
         "(6) Benford's Law analysis on financial amounts."),
        ("⚖️ Layer 5", "Verdict and Reporting",
         "Forgery Score (45% weight) and Financial Risk Score (55% weight) are combined into "
         "a Master Integrity Score. Below 25 = CLEAN, 25-60 = SUSPICIOUS, above 60 = FRAUDULENT. "
         "A full PDF audit report is generated with all findings."),
    ]

    for icon, title, desc in layers_info:
        with st.expander(f"{icon}  {title}", expanded=True):
            st.write(desc)

    st.markdown("---")
    st.markdown("""
    ### Verdict Thresholds
    | Score Range | Verdict | Meaning |
    |------------|---------|---------|
    | 0 – 24 | ✅ CLEAN | Document appears genuine |
    | 25 – 59 | ⚠️ SUSPICIOUS | Some anomalies — human review recommended |
    | 60 – 100 | 🚨 FRAUDULENT | High confidence fraud — do not process |
    """)