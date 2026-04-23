import streamlit as st
import spacy
import nltk
import pickle
import os
import html
import pdfplumber
import pandas as pd
import re
import plotly.graph_objects as go
import plotly.express as px
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.probability import FreqDist

# --- 1. PAGE SETUP ---
st.set_page_config(
    page_title="Clause Risk Highlighter",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom CSS for improved UI ---
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 20px 30px;
        border-radius: 12px;
        margin-bottom: 20px;
        color: white;
    }
    .risk-badge-high {
        background: #ff4d4d; color: white; padding: 3px 10px;
        border-radius: 12px; font-weight: bold; font-size: 12px;
    }
    .risk-badge-medium {
        background: #ff9800; color: white; padding: 3px 10px;
        border-radius: 12px; font-weight: bold; font-size: 12px;
    }
    .risk-badge-low {
        background: #4caf50; color: white; padding: 3px 10px;
        border-radius: 12px; font-weight: bold; font-size: 12px;
    }
    .clause-card {
        background: #fff8f8;
        border-left: 4px solid #ff4d4d;
        border-radius: 8px;
        padding: 12px 16px;
        margin: 8px 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .metric-card {
        background: #f0f4ff;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# --- 2. SETUP & DOWNLOADS (Cached so it only runs once) ---
@st.cache_resource
def load_libraries_and_models():
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)

    try:
        nlp_model = spacy.load("en_core_web_sm")
    except OSError:
        os.system("python -m spacy download en_core_web_sm")
        try:
            nlp_model = spacy.load("en_core_web_sm")
        except OSError:
            st.error("❌ spaCy model not found. Run: python -m spacy download en_core_web_sm")
            return None, None, None

    # Resolve model path relative to this script's directory
    base_dir = os.path.dirname(os.path.abspath(__file__))
    vec_path = os.path.join(base_dir, "models", "tfidf_vectorizer.pkl")
    clf_path = os.path.join(base_dir, "models", "redflag_classifier.pkl")

    try:
        with open(vec_path, "rb") as f:
            vec = pickle.load(f)
        with open(clf_path, "rb") as f:
            clf = pickle.load(f)
    except FileNotFoundError:
        st.error("❌ ML models not found! Please run `python train_model.py` first.")
        vec, clf = None, None

    return nlp_model, vec, clf


nlp, vectorizer, classifier = load_libraries_and_models()

# --- 3. RULE-BASED ENGINES ---

# Clause Type Classifier (NEW)
CLAUSE_TYPES = {
    "liability": ["liability", "liable", "damages", "indemnif"],
    "termination": ["terminat", "cancel", "end of contract", "notice period"],
    "arbitration": ["arbitrat", "dispute", "class action", "mediat"],
    "intellectual property": ["intellectual property", "copyright", "trademark", "patent", "ip rights", "license"],
    "payment": ["payment", "invoice", "fee", "compensat", "salary", "wage"],
    "confidentiality": ["confidential", "non-disclosure", "nda", "proprietary", "trade secret"],
    "auto-renewal": ["auto-renew", "automatically renew", "renewal", "opt-out"],
    "data privacy": ["personal data", "data sharing", "privacy", "gdpr", "third-party affiliate"],
    "warranty": ["warrant", "guarantee", "as-is", "fitness for purpose"],
    "governing law": ["governed by", "jurisdiction", "laws of"],
}

def classify_clause_type(text):
    text_lower = text.lower()
    for clause_type, keywords in CLAUSE_TYPES.items():
        if any(kw in text_lower for kw in keywords):
            return clause_type.title()
    return "General"

# Mitigation Engine
MITIGATION_STRATEGIES = {
    "sole discretion": "Negotiate to require 'reasonable discretion' or mutual agreement.",
    "perpetuity": "Limit the duration to a specific, finite timeframe (e.g., 2-5 years).",
    "penalty": "Replace 'penalty' with 'liquidated damages' capped at a reasonable percentage.",
    "without notice": "Require a minimum of 15 to 30 days written notice.",
    "waive all rights": "Retain moral rights; limit waivers to specific, clearly defined scopes.",
    "arbitration": "Ensure arbitration is mutual, or preserve the right to small claims court.",
    "auto-renew": "Require explicit written consent before the contract can renew.",
    "liability": "Add a mutual cap on liability (e.g., limited to the total fees paid).",
    "indemnif": "Cap indemnification obligations and exclude indirect/consequential damages.",
    "non-refundable": "Negotiate partial refunds or a pro-rata refund policy.",
    "third-party": "Require a list of approved third parties and opt-out rights.",
    "data": "Ensure GDPR/CCPA compliance; request data deletion rights.",
}

def get_mitigation_suggestion(risky_text):
    suggestions = []
    text_lower = risky_text.lower()
    for keyword, advice in MITIGATION_STRATEGIES.items():
        if keyword in text_lower:
            suggestions.append(advice)
    if not suggestions:
        return "Request clarification or mutualize this clause so it applies to both parties equitably."
    return " | ".join(suggestions)

# Risk Severity Scorer (NEW)
HIGH_RISK_KEYWORDS = ["perpetuity", "sole discretion", "waive all rights", "no refund", "unlimited liability",
                       "any reason", "without notice", "all liability", "universe"]
MEDIUM_RISK_KEYWORDS = ["arbitration", "auto-renew", "penalty", "sole", "mandatory", "non-refundable",
                         "third-party", "personal data", "indemnif"]

def get_risk_severity(text):
    text_lower = text.lower()
    if any(kw in text_lower for kw in HIGH_RISK_KEYWORDS):
        return "High", "🔴"
    elif any(kw in text_lower for kw in MEDIUM_RISK_KEYWORDS):
        return "Medium", "🟡"
    else:
        return "Low", "🟠"

# Metadata Extractor
def extract_contract_metadata(raw_text):
    metadata = {
        "Governing Law": "Not clearly defined",
        "Agreement Type": "General Contract",
        "Effective Date": "Not specified",
        "Contract Duration": "Not specified",
        "Parties": []
    }

    law_match = re.search(r'(?i)governed by the laws of (?:the State of )?([A-Z][a-zA-Z\s]+)', raw_text)
    if law_match:
        metadata["Governing Law"] = law_match.group(1).strip()

    date_match = re.search(r'(?i)(?:effective|dated?|as of)[:\s]+([A-Z][a-z]+\s+\d{1,2},?\s+\d{4}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4})', raw_text)
    if date_match:
        metadata["Effective Date"] = date_match.group(1).strip()

    duration_match = re.search(r'(?i)(?:term|period|duration)[:\s]+(?:of\s+)?(\d+\s+(?:year|month|day)s?)', raw_text)
    if duration_match:
        metadata["Contract Duration"] = duration_match.group(1).strip()

    first_200_chars = raw_text[:300].lower()
    if "non-disclosure" in first_200_chars or "nda" in first_200_chars:
        metadata["Agreement Type"] = "Non-Disclosure Agreement (NDA)"
    elif "employment" in first_200_chars:
        metadata["Agreement Type"] = "Employment Agreement"
    elif "lease" in first_200_chars or "tenant" in first_200_chars:
        metadata["Agreement Type"] = "Lease / Rental Agreement"
    elif "service" in first_200_chars:
        metadata["Agreement Type"] = "Service Agreement"
    elif "software" in first_200_chars or "license" in first_200_chars:
        metadata["Agreement Type"] = "Software License Agreement"
    elif "purchase" in first_200_chars or "sale" in first_200_chars:
        metadata["Agreement Type"] = "Purchase / Sale Agreement"

    # Extract party names using NLP
    if nlp:
        doc_snippet = nlp(raw_text[:1000])
        orgs = list(set([ent.text.strip() for ent in doc_snippet.ents if ent.label_ == "ORG"]))
        persons = list(set([ent.text.strip() for ent in doc_snippet.ents if ent.label_ == "PERSON"]))
        metadata["Parties"] = (orgs + persons)[:4]

    return metadata

# --- 4. CORE FUNCTIONS ---

def safe_escape(text):
    """Escape HTML special characters to prevent injection."""
    return html.escape(str(text))

def process_pdf(uploaded_file):
    document_data = []
    full_text = ""
    try:
        with pdfplumber.open(uploaded_file) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text()
                # BUG FIX: guard against None from extract_text()
                if text and text.strip():
                    document_data.append({"page": i + 1, "text": text})
                    full_text += text + "\n"
    except Exception as e:
        st.error(f"❌ Error reading PDF: {e}")
    return document_data, full_text

def get_confidence_score(text):
    """Return ML confidence score for risk classification."""
    if vectorizer and classifier and hasattr(classifier, "predict_proba"):
        try:
            proba = classifier.predict_proba(vectorizer.transform([text]))[0]
            return round(float(proba[1]) * 100, 1)
        except Exception:
            return None
    return None

def analyze_document(document_pages, raw_text):
    """Core analysis: returns red_flags, relationships, summary, metadata."""
    # --- Auto-Summarization (using nltk sent_tokenize for consistency) ---
    stop_words = set(stopwords.words('english'))
    words = [w.lower() for w in word_tokenize(raw_text) if w.isalnum() and w.lower() not in stop_words]
    freq = FreqDist(words)
    sent_scores = {}
    for sent in sent_tokenize(raw_text):
        for word in word_tokenize(sent.lower()):
            if word in freq:
                sent_scores[sent] = sent_scores.get(sent, 0) + freq[word]
    summary_sentences = sorted(sent_scores, key=sent_scores.get, reverse=True)[:3]

    # --- ML Classification & Tracking ---
    total_sentences = 0
    red_flags_found = []

    if nlp is None:
        return red_flags_found, [], summary_sentences, extract_contract_metadata(raw_text), 0

    for page_data in document_pages:
        page_doc = nlp(page_data["text"])
        for line_idx, sent in enumerate(page_doc.sents):
            total_sentences += 1
            sent_str = sent.text.strip().replace('\n', ' ')

            if vectorizer and classifier and len(sent_str.split()) > 4:
                try:
                    pred = classifier.predict(vectorizer.transform([sent_str]))
                    if pred[0] == 1:
                        severity, severity_icon = get_risk_severity(sent_str)
                        confidence = get_confidence_score(sent_str)
                        clause_type = classify_clause_type(sent_str)
                        advice = get_mitigation_suggestion(sent_str)

                        entry = {
                            "Severity": f"{severity_icon} {severity}",
                            "Page": page_data["page"],
                            "Clause #": line_idx + 1,
                            "Type": clause_type,
                            "Risky Text": sent_str,
                            "💡 How to Reduce Risk": advice,
                        }
                        if confidence is not None:
                            entry["Confidence"] = f"{confidence}%"
                        red_flags_found.append(entry)
                except Exception:
                    pass

    # --- Entity Relationships ---
    relationships = []
    full_doc = nlp(raw_text[:5000])  # limit for performance
    for token in full_doc:
        if token.lemma_ in ["pay", "provide", "deliver", "waive", "terminate", "agree", "grant", "assign"]:
            subjs = [w.text for w in token.lefts if w.dep_ in ["nsubj", "nsubjpass"]]
            objs = [w.text for w in token.rights if w.dep_ in ["dobj", "dative", "pobj"]]
            if subjs and objs:
                relationships.append(f"**{subjs[0]}** → *{token.lemma_}* → **{objs[0]}**")

    metadata = extract_contract_metadata(raw_text)
    return red_flags_found, list(set(relationships))[:8], summary_sentences, metadata, total_sentences

def generate_highlights_html(doc_pages):
    """Generates HTML with inline CSS for visual highlighting. HTML-escaped for safety."""
    if nlp is None:
        return "<p>⚠️ NLP model not loaded. Cannot generate highlights.</p>"

    html_output = "<div style='line-height: 2.0; font-size: 15px; font-family: Georgia, serif;'>"
    for page_data in doc_pages:
        html_output += f"<p style='color:#888; font-size:12px; margin-top:16px;'>— Page {page_data['page']} —</p>"
        try:
            page_doc = nlp(page_data["text"])
        except Exception:
            html_output += safe_escape(page_data["text"])
            continue

        for sent in page_doc.sents:
            sent_str = sent.text.strip().replace('\n', ' ')
            is_risky = False

            if vectorizer and classifier and len(sent_str.split()) > 4:
                try:
                    pred = classifier.predict(vectorizer.transform([sent_str]))
                    if pred[0] == 1:
                        is_risky = True
                except Exception:
                    pass

            if is_risky:
                severity, icon = get_risk_severity(sent_str)
                color = "#ff4d4d" if severity == "High" else "#ff9800"
                bg = "#fff0f0" if severity == "High" else "#fff8ee"
                # BUG FIX: HTML-escape content before injecting into HTML
                escaped = safe_escape(sent_str)
                html_output += (
                    f"<span title='{icon} {severity} Risk' style='background-color:{bg}; "
                    f"padding:3px 6px; border-radius:4px; border-left:4px solid {color}; "
                    f"display:inline; cursor:help;'>{escaped}</span> "
                )
            else:
                annotated_sent = ""
                for token in sent:
                    escaped_tok = safe_escape(token.text_with_ws)
                    if token.ent_type_ == "ORG":
                        annotated_sent += f"<span style='background-color:#cce5ff; padding:1px 3px; border-radius:3px; font-weight:500;' title='Organization'>{escaped_tok}</span>"
                    elif token.ent_type_ == "PERSON":
                        annotated_sent += f"<span style='background-color:#d4edda; padding:1px 3px; border-radius:3px;' title='Person'>{escaped_tok}</span>"
                    elif token.ent_type_ == "MONEY":
                        annotated_sent += f"<span style='background-color:#fff3cd; padding:1px 3px; border-radius:3px; font-weight:500;' title='Money'>{escaped_tok}</span>"
                    elif token.ent_type_ == "DATE":
                        annotated_sent += f"<span style='background-color:#e8d5ff; padding:1px 3px; border-radius:3px;' title='Date'>{escaped_tok}</span>"
                    elif token.ent_type_ == "GPE":
                        annotated_sent += f"<span style='background-color:#d0f0fd; padding:1px 3px; border-radius:3px;' title='Location'>{escaped_tok}</span>"
                    else:
                        annotated_sent += escaped_tok
                html_output += annotated_sent + " "

    html_output += "</div>"
    return html_output

def build_risk_gauge(risk_pct):
    """Build a Plotly gauge chart for overall risk score."""
    color = "#4caf50" if risk_pct < 20 else ("#ff9800" if risk_pct < 50 else "#f44336")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_pct,
        number={"suffix": "%", "font": {"size": 32}},
        title={"text": "Overall Risk Score", "font": {"size": 16}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 20], "color": "#e8f5e9"},
                {"range": [20, 50], "color": "#fff8e1"},
                {"range": [50, 100], "color": "#ffebee"},
            ],
            "threshold": {"line": {"color": "red", "width": 3}, "thickness": 0.75, "value": 70},
        }
    ))
    fig.update_layout(height=220, margin=dict(t=40, b=10, l=20, r=20))
    return fig

def build_risk_breakdown_chart(red_flags):
    """Pie chart of risk types."""
    if not red_flags:
        return None
    type_counts = pd.DataFrame(red_flags)["Type"].value_counts().reset_index()
    type_counts.columns = ["Clause Type", "Count"]
    fig = px.pie(type_counts, names="Clause Type", values="Count",
                 title="Risk Breakdown by Clause Type",
                 color_discrete_sequence=px.colors.qualitative.Set3)
    fig.update_layout(height=280, margin=dict(t=40, b=10))
    return fig

def build_severity_bar(red_flags):
    """Bar chart of severity distribution."""
    if not red_flags:
        return None
    df = pd.DataFrame(red_flags)
    df["_sev"] = df["Severity"].str.extract(r'(High|Medium|Low)')
    counts = df["_sev"].value_counts().reindex(["High", "Medium", "Low"], fill_value=0)
    fig = go.Figure(go.Bar(
        x=counts.index,
        y=counts.values,
        marker_color=["#f44336", "#ff9800", "#ff7043"],
        text=counts.values,
        textposition="auto"
    ))
    fig.update_layout(title="Severity Distribution", height=250,
                      margin=dict(t=40, b=10), xaxis_title="Severity", yaxis_title="Count")
    return fig

# --- 5. KEYWORD SEARCH (NEW) ---
def keyword_search(document_pages, query):
    """Search for a keyword across document pages and return matches."""
    results = []
    if not query or nlp is None:
        return results
    query_lower = query.lower()
    for page_data in document_pages:
        page_doc = nlp(page_data["text"])
        for sent in page_doc.sents:
            if query_lower in sent.text.lower():
                results.append({"Page": page_data["page"], "Match": sent.text.strip()})
    return results

# --- 6. UI LAYOUT ---
st.markdown("""
<div class="main-header">
    <h1 style="margin:0; font-size:28px;">⚖️ Clause Risk Highlighter</h1>
    <p style="margin:4px 0 0; opacity:0.8; font-size:14px;">
        AI-powered contract review — detect red flags, extract entities, and get mitigation advice
    </p>
</div>
""", unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.header("📂 Input")
    uploaded_file = st.file_uploader("Upload a PDF contract", type=["pdf"])
    st.markdown("---")
    st.header("✍️ Or Paste Text")
    text_input = st.text_area("Paste contract text here", height=180,
                              placeholder="Paste any legal clause or full contract...")
    st.markdown("---")
    analyze_button = st.button("🔍 Analyze Contract", type="primary", use_container_width=True)

    st.markdown("---")
    st.header("🔎 Keyword Search")
    search_query = st.text_input("Search within document", placeholder="e.g. arbitration, penalty...")
    search_button = st.button("Search", use_container_width=True)

    st.markdown("---")
    st.caption("📌 **How it works:** Upload a PDF or paste text, then click Analyze. "
               "The ML model flags risky clauses; NLP annotates entities.")

# --- Session State for persistence ---
if "analysis_done" not in st.session_state:
    st.session_state.analysis_done = False
if "document_pages" not in st.session_state:
    st.session_state.document_pages = []

# --- SEARCH FEATURE ---
if search_button and search_query and st.session_state.document_pages:
    results = keyword_search(st.session_state.document_pages, search_query)
    if results:
        st.info(f"🔎 Found **{len(results)}** match(es) for '{search_query}':")
        for r in results:
            highlighted = r["Match"].replace(
                search_query,
                f"<mark style='background:#ffe066;'>{safe_escape(search_query)}</mark>"
            )
            st.markdown(f"**Page {r['Page']}:** {highlighted}", unsafe_allow_html=True)
    else:
        st.warning(f"No matches found for '{search_query}'.")

# --- MAIN ANALYSIS ---
if analyze_button:
    if uploaded_file is None and not text_input.strip():
        st.warning("⚠️ Please upload a PDF or paste some text to analyze.")
    else:
        with st.spinner("🔬 Analyzing legal clauses, detecting risks, and building report..."):

            # Extract text
            if uploaded_file is not None:
                document_pages, raw_text = process_pdf(uploaded_file)
                if not document_pages:
                    st.error("❌ Could not extract text from the PDF. Try a different file.")
                    st.stop()
            else:
                raw_text = text_input.strip()
                document_pages = [{"page": 1, "text": raw_text}]

            # Store in session state for keyword search
            st.session_state.document_pages = document_pages

            # Run analysis
            red_flags_found, relationships, summary_sentences, metadata, total_sentences = analyze_document(
                document_pages, raw_text
            )
            risk_pct = (len(red_flags_found) / total_sentences * 100) if total_sentences > 0 else 0

            st.session_state.analysis_done = True

        st.success("✅ Analysis complete!")

        # --- TABS ---
        tab1, tab2, tab3 = st.tabs(["📊 Overview & Report", "🔬 Document Viewer", "📈 Analytics"])

        # ============================================================
        # TAB 1 — OVERVIEW
        # ============================================================
        with tab1:
            # Top Metrics
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("📝 Clauses Scanned", total_sentences)
            col2.metric("🚨 Issues Detected", len(red_flags_found),
                        delta=f"{risk_pct:.1f}% of clauses",
                        delta_color="inverse")
            col3.metric("📄 Pages Scanned", len(document_pages))
            high_risk = sum(1 for r in red_flags_found if "High" in r["Severity"])
            col4.metric("🔴 High-Risk Clauses", high_risk)

            st.markdown("---")

            # Risk Gauge + Deal Sheet side by side
            gauge_col, meta_col = st.columns([1, 1])
            with gauge_col:
                fig_gauge = build_risk_gauge(round(risk_pct, 1))
                st.plotly_chart(fig_gauge, use_container_width=True)

            with meta_col:
                st.subheader("📋 Contract Deal Sheet")
                st.markdown(f"**📄 Document Type:** {metadata['Agreement Type']}")
                st.markdown(f"**⚖️ Governing Law:** {metadata['Governing Law']}")
                st.markdown(f"**📅 Effective Date:** {metadata['Effective Date']}")
                st.markdown(f"**⏳ Duration:** {metadata['Contract Duration']}")
                if metadata["Parties"]:
                    st.markdown(f"**👥 Detected Parties:** {', '.join(metadata['Parties'])}")

            st.markdown("---")

            # Summary + Relationships
            left_col, right_col = st.columns(2)
            with left_col:
                st.subheader("📌 Top 3 Key Clauses")
                for i, s in enumerate(summary_sentences, 1):
                    clean_s = s.strip().replace('\n', ' ')
                    st.info(f"**{i}.** {clean_s}")

            with right_col:
                st.subheader("🔗 Entity Relationships")
                if relationships:
                    for r in relationships:
                        st.success(r)
                else:
                    st.write("No transactional relationships detected.")

            st.markdown("---")

            # Red Flags Table
            st.subheader("🚨 Critical Red Flags Detected")
            if red_flags_found:
                df_red_flags = pd.DataFrame(red_flags_found)
                st.dataframe(df_red_flags, use_container_width=True, hide_index=True)

                col_dl1, col_dl2 = st.columns(2)
                with col_dl1:
                    csv_data = df_red_flags.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="⬇️ Download Risk Report (CSV)",
                        data=csv_data,
                        file_name="legal_risk_report.csv",
                        mime="text/csv",
                        type="primary",
                        use_container_width=True
                    )
                with col_dl2:
                    # JSON export (NEW)
                    json_data = df_red_flags.to_json(orient="records", indent=2).encode('utf-8')
                    st.download_button(
                        label="⬇️ Download Risk Report (JSON)",
                        data=json_data,
                        file_name="legal_risk_report.json",
                        mime="application/json",
                        use_container_width=True
                    )
            else:
                st.success("✅ No critical red flags detected in this document.")

        # ============================================================
        # TAB 2 — DOCUMENT VIEWER (BUG FIX: broken emoji tab label fixed)
        # ============================================================
        with tab2:
            st.markdown(
                "**Legend:** "
                "<span style='background:#fff0f0;border-left:4px solid #f44336;padding:2px 6px;'>🔴 High Risk</span> "
                "<span style='background:#fff8ee;border-left:4px solid #ff9800;padding:2px 6px;'>🟡 Medium Risk</span> "
                "<span style='background:#cce5ff;padding:2px 4px;border-radius:3px;'>Organization</span> "
                "<span style='background:#d4edda;padding:2px 4px;border-radius:3px;'>Person</span> "
                "<span style='background:#fff3cd;padding:2px 4px;border-radius:3px;'>Money</span> "
                "<span style='background:#e8d5ff;padding:2px 4px;border-radius:3px;'>Date</span> "
                "<span style='background:#d0f0fd;padding:2px 4px;border-radius:3px;'>Location</span>",
                unsafe_allow_html=True
            )
            st.markdown("<br>", unsafe_allow_html=True)

            with st.spinner("Rendering annotated document..."):
                highlighted_html = generate_highlights_html(document_pages)
            st.markdown(highlighted_html, unsafe_allow_html=True)

        # ============================================================
        # TAB 3 — ANALYTICS (NEW)
        # ============================================================
        with tab3:
            st.subheader("📈 Risk Analytics Dashboard")

            if red_flags_found:
                chart_col1, chart_col2 = st.columns(2)
                with chart_col1:
                    fig_pie = build_risk_breakdown_chart(red_flags_found)
                    if fig_pie:
                        st.plotly_chart(fig_pie, use_container_width=True)

                with chart_col2:
                    fig_bar = build_severity_bar(red_flags_found)
                    if fig_bar:
                        st.plotly_chart(fig_bar, use_container_width=True)

                # Risk by page (NEW)
                df_rf = pd.DataFrame(red_flags_found)
                if "Page" in df_rf.columns and len(document_pages) > 1:
                    page_risk = df_rf.groupby("Page").size().reset_index(name="Risk Count")
                    fig_page = px.bar(page_risk, x="Page", y="Risk Count",
                                      title="Risk Flags per Page",
                                      color="Risk Count",
                                      color_continuous_scale="Reds")
                    fig_page.update_layout(height=260, margin=dict(t=40, b=10))
                    st.plotly_chart(fig_page, use_container_width=True)

                # Summary stats
                st.markdown("---")
                st.subheader("📊 Summary Statistics")
                stat1, stat2, stat3 = st.columns(3)
                stat1.metric("Risk Rate", f"{risk_pct:.1f}%")
                stat2.metric("Avg Risks/Page",
                             f"{len(red_flags_found)/max(len(document_pages),1):.1f}")
                most_common_type = df_rf["Type"].value_counts().idxmax() if "Type" in df_rf.columns else "N/A"
                stat3.metric("Most Common Risk Type", most_common_type)
            else:
                st.info("✅ No risks detected — analytics not applicable.")
