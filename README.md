# ResumeIQ v2 — Smart Resume Analyzer

## Quick Start

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...   # optional for ML-only mode
python app.py
```
Open http://localhost:5000

## What's Fixed in v2
- All CSS is now **inline inside each HTML template** — no external file linking issues
- Complete visual redesign with Outfit + JetBrains Mono fonts
- Gradient score ring, animated steps, polished card layouts

## Features
- JWT auth with PBKDF2 password hashing
- PDF drag-and-drop upload (pdfplumber)  
- TF-IDF cosine similarity ML scoring (scikit-learn)
- Claude AI bullet rewrites + coaching (optional)
- Analysis history per user

## Files
```
resumeiq2/
├── app.py             ← Flask backend (auth, ML, API)
├── requirements.txt
├── README.md
├── templates/
│   ├── index.html     ← Login/Register (inline CSS)
│   └── app.html       ← Main analyzer (inline CSS)
└── static/
    └── uploads/       ← Temp PDF storage (auto-cleaned)
```

## Password Rules
- 8+ characters
- At least one uppercase letter
- At least one number
