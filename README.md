# 🤖 AI Resume Ranker

An intelligent **Streamlit** web application that ranks candidate resumes against a job description using semantic embeddings (**HuggingFace Sentence Transformers**) and cosine similarity, paired with keyword-gap analysis and interactive **Plotly** analytics.

[![Deploy on Streamlit Community Cloud](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=Nerry-AXL/ai-resume-ranker&branch=main&mainModule=app.py)

---

## ✨ Key Features

- **Multi-Format Parsing** — Upload resumes and job descriptions in **PDF** (`PyMuPDF`), **DOCX** (`python-docx`, including tables), or **TXT**, or paste job descriptions directly.
- **Semantic Ranking** — Switch between Sentence Transformer models in the sidebar:
  - `all-MiniLM-L6-v2` *(384-dim, fast & lightweight — default)*
  - `all-mpnet-base-v2` *(768-dim, higher semantic accuracy)*
  - `multi-qa-MiniLM-L6-cos-v1` *(optimized for query-to-document matching)*
- **1-Click Sample Demo** — Load bundled sample job descriptions and resumes from `examples/` directly in the UI.
- **Interactive Results & Filtering** — Filter ranked candidates by minimum similarity score, confidence tier, or keyword search, with progress-bar match scores.
- **Candidate Inspector** — Inspect any candidate's **matched vs. missing job description keywords**, top extracted terms, detected resume sections, contact info, and extracted text preview.
- **Visual Analytics** — Explore horizontal ranking charts, confidence-tier breakdowns, top keyword frequencies, and a **candidate-to-candidate similarity heatmap**.
- **Exportable Reports** — Download ranked results as **CSV** or a formatted **Markdown report** (`.md`).
- **Cached Model Loading** — Uses `@st.cache_resource` so models load once and stay in memory across reruns.

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Frontend & App Server** | Streamlit (`>=1.48.0`) |
| **NLP & Embeddings** | HuggingFace `sentence-transformers`, PyTorch |
| **Document Parsing** | `PyMuPDF` (`fitz`), `python-docx` |
| **Similarity & Data** | `scikit-learn` (cosine similarity), `pandas`, `numpy` |
| **Visualization** | `plotly` |

---

## 🚀 Quick Start (Local)

### Prerequisites
- **Python 3.10+** (tested on Python 3.12)
- `pip`

### Installation & Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/Nerry-AXL/ai-resume-ranker.git
   cd ai-resume-ranker
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv

   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1

   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify the setup (optional)**
   ```bash
   python test_setup.py
   ```

5. **Run the application**
   ```bash
   streamlit run app.py
   ```
   Open **http://localhost:8501** in your browser.

---

## 📖 How to Use

1. **Upload & Analyze Tab**
   - Click **✨ Load Sample Data** to try the bundled examples, or paste/upload your own **Job Description** (`TXT`, `PDF`, `DOCX`).
   - Upload one or more **Candidate Resumes** (`PDF`, `DOCX`, `TXT`).
   - Optionally choose an embedding model, max upload size (`1–20 MB`), and batch size (`8–64`) in the sidebar.
   - Click **🔍 Analyze & Rank Resumes**.
2. **Results Tab**
   - Review summary metrics, filter candidates by score/confidence/keywords, and inspect individual **Matched vs. Missing JD Keywords** in the **Candidate Inspector**.
   - Export rankings as **CSV** or **Markdown Report**.
3. **Analytics Tab**
   - View the ranked score bar chart, match quality breakdown, pairwise resume similarity matrix, and top extracted keywords.

---

## ☁️ Deployment

### Option 1: Streamlit Community Cloud (1-Click)
Click the deploy badge above or open:
`https://share.streamlit.io/deploy?repository=Nerry-AXL/ai-resume-ranker&branch=main&mainModule=app.py`

Settings:
- **Repository:** `Nerry-AXL/ai-resume-ranker`
- **Branch:** `main`
- **Main file path:** `app.py`
- **Python version:** `3.12` (recommended in *Advanced settings*)

### Option 2: Docker / Docker Compose
```bash
# Build and start on port 8501
docker compose up --build -d

# Or using the helper script (Linux/macOS)
chmod +x deploy.sh
./deploy.sh deploy
```
For production behind Nginx (ports `80`/`443`), enable the `production` profile:
```bash
docker compose --profile production up --build -d
```

---

## 📁 Project Structure

```text
ai-resume-ranker/
├── app.py                        # Main Streamlit UI (Upload & Analyze, Results, Analytics)
├── .streamlit/
│   └── config.toml               # Theme and server settings (headless, fileWatcherType)
├── src/
│   ├── __init__.py
│   ├── document_processor.py     # PDF, DOCX, TXT extraction, cleaning, metadata & keywords
│   ├── embedding_model.py        # Sentence Transformer wrapper & batch encoding
│   ├── similarity_analyzer.py    # Cosine similarity ranking, confidence tiers & comparison
│   └── utils.py                  # Validation, temp file management, formatting & logging
├── examples/
│   ├── sample_job_description.txt
│   ├── sample_resume_1.txt
│   └── sample_resume_2.txt
├── assets/
│   └── css/style.css             # Optional custom CSS reference
├── data/
│   └── .gitkeep
├── requirements.txt              # Python dependencies
├── test_setup.py                 # Environment & module verification script
├── Dockerfile                    # Multi-stage container build
├── docker-compose.yml            # App + optional Nginx reverse proxy
├── nginx.conf                    # Nginx configuration
├── deploy.sh                     # Deployment helper script
├── QUICKSTART.md                 # Step-by-step setup guide
└── README.md
```

---

## ⚙️ Configuration & Notes

- **Default Settings** (configurable in the sidebar & `.streamlit/config.toml`):
  - **Model:** `all-MiniLM-L6-v2`
  - **Similarity Metric:** Cosine similarity (`0%–100%`)
  - **Confidence Tiers:** Excellent (`≥80%`), Good (`60–79%`), Moderate (`40–59%`), Weak (`20–39%`), Poor (`<20%`)
  - **Default Max File Size:** `10 MB` (adjustable `1–20 MB`)
- **HuggingFace Downloads:** `app.py` sets `HF_HUB_DISABLE_XET=1` by default to prevent stalled downloads on networks where HuggingFace Xet transfer hangs.
- **Hardware:** Automatically uses CUDA (`torch.cuda.is_available()`) when a GPU is available, otherwise runs on CPU.

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m "Add your feature"`)
4. Push to your branch (`git push origin feature/your-feature`)
5. Open a Pull Request
