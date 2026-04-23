# ⚖️ Clause Risk Highlighter

> **AI-powered contract review — detect red flags, extract entities, and get mitigation advice**

![Clause Risk Highlighter UI](screenshot.png)

---

## 📌 Overview

**Clause Risk Highlighter** is an intelligent legal document analysis tool built with Python and Streamlit. It uses a combination of **Machine Learning (Random Forest + TF-IDF)** and **Natural Language Processing (spaCy + NLTK)** to automatically scan contracts, flag risky clauses, extract key metadata, and provide actionable legal mitigation advice — all in a clean, interactive web interface.

Whether you're reviewing an NDA, employment agreement, lease, or software license, this tool helps you instantly spot the clauses that could cost you.

---

## 🖥️ App Screenshot

![App UI](screenshot.png)

The sidebar accepts either a **PDF upload** or **pasted text**. After clicking **Analyze**, the app returns a full risk report across three tabs: Overview & Report, Document Viewer, and Analytics.

---

## ✨ Features

### 🔍 Core Analysis
- **ML-based Red Flag Detection** — A trained `RandomForestClassifier` on TF-IDF features flags risky clauses with confidence scores
- **Risk Severity Scoring** — Each flagged clause is rated 🔴 High / 🟡 Medium / 🟠 Low based on keyword danger level
- **Clause Type Classification** — Flags are categorized: Liability, Arbitration, IP, Payment, Data Privacy, Auto-Renewal, etc.
- **Mitigation Advice** — Each red flag comes with professional negotiation tips

### 📋 Contract Intelligence
- **Deal Sheet / Metadata Extraction** — Auto-detects Agreement Type, Governing Law, Effective Date, Duration, and Party Names
- **Auto-Summarization** — Surfaces the top 3 most important clauses using NLTK frequency scoring
- **Entity Relationship Mapping** — Extracts subject → action → object relationships (who pays/provides/terminates what)

### 🎨 Document Viewer
- **Color-coded annotation** of the full document:
  - 🔴 Red flag clauses (High/Medium severity)
  - 🔵 Organizations
  - 🟢 Persons
  - 🟡 Money amounts
  - 🟣 Dates
  - 🩵 Locations (GPE)

### 📈 Analytics Dashboard
- **Risk Gauge** — Overall document risk score (0–100%)
- **Risk Breakdown Pie Chart** — Distribution by clause type
- **Severity Bar Chart** — High / Medium / Low counts
- **Risk Per Page Chart** — Identify the most problematic sections

### 🔎 Other Features
- **Keyword Search** — Search for any term across the analyzed document
- **Export Reports** — Download risk report as **CSV** or **JSON**
- **PDF & Plain Text support** — Works with uploaded PDFs or pasted contract text

---

## 🗂️ Project Structure

```
legal_doc/
│
├── app.py                  # Main Streamlit application
├── train_model.py          # ML model training script (Random Forest + TF-IDF)
├── make_data.py            # Synthetic legal dataset generator
├── run.py                  # App launcher (runs streamlit)
├── requirements.txt        # Python dependencies
│
├── data/
│   └── legal_dataset.csv   # Labeled training dataset (safe vs. risky clauses)
│
└── models/
    ├── tfidf_vectorizer.pkl        # Trained TF-IDF vectorizer
    ├── redflag_classifier.pkl      # Trained Random Forest classifier
    └── training_evaluation.png    # Model evaluation charts (4-graph dashboard)
```

---

## ⚙️ Installation & Setup

### 1. Clone / Extract the project
```bash
unzip legal_doc_fixed.zip
cd legal_doc_fixed
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download the spaCy language model
```bash
python -m spacy download en_core_web_sm
```

### 5. (Optional) Retrain the ML model
Only needed if you want to regenerate the models from scratch:
```bash
python make_data.py        # Re-generates data/legal_dataset.csv
python train_model.py      # Retrains and saves models to models/
```

### 6. Run the app
```bash
python run.py
# OR directly:
streamlit run app.py
```

Then open **http://localhost:8501** in your browser.

---

## 🧠 How It Works

```
Input (PDF / Text)
      │
      ▼
Text Extraction (pdfplumber)
      │
      ▼
Sentence Segmentation (spaCy)
      │
      ├──► TF-IDF Vectorization ──► Random Forest ──► Risk Flag (0 / 1)
      │                                                      │
      │                                              Severity + Clause Type
      │                                              Mitigation Advice
      │
      ├──► Named Entity Recognition (spaCy NER)
      │       ORG │ PERSON │ MONEY │ DATE │ GPE
      │
      ├──► Dependency Parsing → Entity Relationships
      │
      ├──► NLTK Frequency Scoring → Auto-Summary
      │
      └──► Regex Patterns → Metadata (Governing Law, Dates, Duration)
```

---

## 📊 ML Model Details

| Component | Choice |
|---|---|
| Vectorizer | TF-IDF (English stop words removed) |
| Classifier | Random Forest (100 estimators) |
| Training Split | 80% train / 20% test |
| Dataset | 40 labeled clauses (20 safe, 20 risky) |
| Evaluation | Confusion Matrix, ROC-AUC, Precision-Recall, Feature Importance |

> 💡 To improve accuracy, expand `data/legal_dataset.csv` with more labeled examples and re-run `train_model.py`.

---

## 🔴 Red Flag Keywords Detected

| Category | Example Phrases |
|---|---|
| Unlimited discretion | `sole discretion`, `any reason we deem fit` |
| Perpetual terms | `in perpetuity`, `across the universe` |
| Penalty clauses | `penalty`, `daily fine` |
| No-notice termination | `without notice`, `immediately suspended` |
| Rights waiver | `waive all rights`, `hold harmless` |
| Forced arbitration | `mandatory binding arbitration`, `waive class action` |
| Auto-renewal traps | `auto-renew`, `opt-out within 24 hours` |
| Data misuse | `third-party affiliates`, `personal data sharing` |

---

## 📦 Dependencies

```
streamlit          # Web UI framework
spacy              # NLP: NER, dependency parsing, sentence segmentation
nltk               # Tokenization, stopwords, frequency distribution
scikit-learn       # TF-IDF vectorizer + Random Forest classifier
pandas             # Data manipulation
numpy              # Numerical operations
pdfplumber         # PDF text extraction
plotly             # Interactive charts (gauge, pie, bar)
matplotlib         # Static model evaluation charts
seaborn            # Heatmap styling for confusion matrix
```

---

## 🐛 Known Bugs Fixed (v2)

| # | Bug | Fix Applied |
|---|---|---|
| 1 | `requirements.txt` missing newline — `pip install` failed | Added proper line break after `seaborn` |
| 2 | Tab 2 had broken/invisible emoji in label | Replaced with `🔬 Document Viewer` |
| 3 | Raw contract text injected into HTML (XSS) | Added `html.escape()` on all user content |
| 4 | PDF pages returning `None` → crash | Added `if text and text.strip()` guard |
| 5 | `nlp(...)` called when model failed to load → crash | Added `None` guards throughout |
| 6 | Relative model paths broke when run outside project root | Fixed with `os.path.abspath(__file__)` |

---

## 🚀 Future Improvements

- [ ] Support for `.docx` contract uploads
- [ ] Multi-language support (French, German legal contracts)
- [ ] GPT/Claude API integration for natural language explanations
- [ ] Clause comparison: "Is this clause standard in your industry?"
- [ ] User-defined custom risk keyword dictionary
- [ ] Database integration to track document history
- [ ] Authentication for multi-user deployment

---

## 📄 License

This project is for educational and demonstration purposes. Not a substitute for professional legal advice.

---

## 👨‍💻 Author

Built with ❤️ using Python, Streamlit, spaCy, NLTK, and scikit-learn.
