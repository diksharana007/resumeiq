"""
ResumeIQ v2 — Flask Backend
Auth + PDF + ML + Claude AI
"""
import os, re, json, uuid, hashlib, secrets, datetime, pathlib, sqlite3
from functools import wraps
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import jwt

try:
    import pdfplumber
    PDF_OK = True
except ImportError:
    PDF_OK = False

GROQ_API_KEY = "your-groq-api-key-here"

try:
    from groq import Groq
    GROQ_CLIENT = Groq(api_key=GROQ_API_KEY)
    GROQ_OK = True
except ImportError:
    GROQ_OK = False
    GROQ_CLIENT = None
    print("❌ Run: pip install groq")

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", secrets.token_hex(32))
CORS(app, supports_credentials=True)

JWT_SECRET  = os.environ.get("JWT_SECRET", secrets.token_hex(32))
JWT_ALG     = "HS256"
JWT_HOURS   = 24
UPLOAD_DIR  = os.path.join(os.path.dirname(__file__), "static", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

import pathlib             # username → {password_hash, salt, email, created_at, analyses[]}

DB_FILE = pathlib.Path(__file__).parent / "resumeiq.db"

def get_db():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    conn.execute('''
        CREATE TABLE IF NOT EXISTS users (
            username     TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL,
            salt         TEXT NOT NULL,
            email        TEXT DEFAULT '',
            created_at   TEXT NOT NULL
        )
    ''')
    conn.execute('''
        CREATE TABLE IF NOT EXISTS analyses (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            username  TEXT NOT NULL,
            score     INTEGER NOT NULL,
            job       TEXT NOT NULL,
            ts        TEXT NOT NULL,
            FOREIGN KEY (username) REFERENCES users(username)
        )
    ''')
    conn.commit()
    conn.close()

init_db()   

# ── Skill taxonomy ────────────────────────────────────────────────────────────
SKILLS = {
    "Languages":  ["python","javascript","typescript","java","c++","c#","go","rust","ruby","php","swift","kotlin","scala","r","sql","bash"],
    "Frontend":   ["react","vue","angular","svelte","next.js","html","css","sass","tailwind","webpack","redux","graphql","jquery","bootstrap"],
    "Backend":    ["node.js","express","django","flask","fastapi","spring","rails","laravel","nestjs"],
    "Databases":  ["postgresql","mysql","mongodb","redis","elasticsearch","dynamodb","sqlite","firebase"],
    "DevOps":     ["aws","azure","gcp","docker","kubernetes","terraform","jenkins","github actions","linux","nginx","ci/cd"],
    "ML/AI":      ["tensorflow","pytorch","scikit-learn","keras","pandas","numpy","hugging face","openai","langchain","spark"],
    "Soft Skills":["leadership","agile","scrum","mentoring","communication","teamwork","project management"],
}
ALL_SKILLS = [s for v in SKILLS.values() for s in v]

# ── Auth helpers ──────────────────────────────────────────────────────────────
def hash_pw(pw, salt):
    return hashlib.pbkdf2_hmac("sha256", pw.encode(), salt.encode(), 260000).hex()

def make_token(username):
    return jwt.encode({
        "sub": username,
        "iat": datetime.datetime.now(datetime.timezone.utc),
        "exp": datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(hours=JWT_HOURS),
        "jti": str(uuid.uuid4()),
    }, JWT_SECRET, algorithm=JWT_ALG)

def verify_token(token):
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALG])
    except:
        return None

def require_auth(f):
    @wraps(f)
    def inner(*a, **kw):
        hdr = request.headers.get("Authorization", "")
        token = hdr[7:] if hdr.startswith("Bearer ") else request.cookies.get("auth_token")
        payload = verify_token(token) if token else None
        if not payload:
            return jsonify({"error": "Auth required"}), 401
        request.username = payload["sub"]
        return f(*a, **kw)
    return inner

# ── ML analysis ───────────────────────────────────────────────────────────────
def extract_skills(text):
    t = text.lower()
    found = {}
    for cat, skills in SKILLS.items():
        hits = [s for s in skills if re.search(r'\b' + re.escape(s) + r'\b', t)]
        if hits:
            found[cat] = hits
    return found

def tfidf_sim(a, b):
    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1,2), max_features=3000)
        m = vec.fit_transform([a, b])
        return round(float(cosine_similarity(m[0:1], m[1:2])[0][0]) * 100, 1)
    except:
        return 0.0

def top_keywords(text, n=15):
    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1,2), max_features=300)
        vec.fit_transform([text])
        scores = dict(zip(vec.get_feature_names_out(), vec.idf_))
        return [k for k, _ in sorted(scores.items(), key=lambda x: x[1])[:n] if len(k) > 3]
    except:
        return []

def ml_analyze(resume, job):
    rs = extract_skills(resume)
    js = extract_skills(job)
    rf = set(s for v in rs.values() for s in v)
    jf = set(s for v in js.values() for s in v)
    matched = sorted(rf & jf)
    missing = sorted(jf - rf)
    extra   = sorted(rf - jf)
    sim     = tfidf_sim(resume, job)
    skill_score = int(len(rf&jf)/len(jf)*100) if jf else 50
    rl = resume.lower()
    exp_score = min(100, sum(20 for w in ["experience","years","senior","led","manager"] if w in rl))
    fmt_score = 0
    if len(resume) > 300: fmt_score += 20
    if re.search(r'\d+%|\d+x|\$\d+', rl): fmt_score += 35
    if re.search(r'\b(led|built|designed|launched|reduced|increased)\b', rl): fmt_score += 30
    if re.search(r'(experience|education|skills)', rl): fmt_score += 15
    breakdown = {
        "skillsMatch": min(100, skill_score),
        "experienceMatch": min(100, exp_score),
        "keywordsMatch": min(100, int(sim)),
        "formatQuality": min(100, fmt_score),
    }
    overall = int(np.mean(list(breakdown.values())))
    return {"sim": sim, "matched": matched, "missing": missing, "extra": extra,
            "breakdown": breakdown, "overall": overall,
            "keywords": top_keywords(job), "resume_cats": rs}

# ── Gemini AI ─────────────────────────────────────────────────────────────────
def call_gemini(resume, job, ml):
    if not GROQ_OK or not GROQ_API_KEY or "your-groq-key" in GROQ_API_KEY:
        print("⚠️  Groq key not set — using ML only")
        return None

    prompt = f"""You are an expert resume analyst and career coach.

ML PRE-SCORES: {json.dumps(ml['breakdown'])} | TF-IDF sim: {ml['sim']}% | Matched skills: {ml['matched'][:12]}

RESUME:
{resume[:3000]}

JOB DESCRIPTION:
{job[:2000]}

Return ONLY raw JSON (no markdown, no backticks, no explanation):
{{
  "overallScore": <integer 0-100, close to {ml['overall']}>,
  "verdict": "<strong|good|weak>",
  "verdictText": "<one sharp sentence>",
  "partialSkills": ["skill1", "skill2"],
  "bulletRewrites": [
    {{"original": "<weak bullet from resume>", "improved": "<stronger rewrite with metrics>"}},
    {{"original": "<weak bullet>", "improved": "<improved>"}},
    {{"original": "<weak bullet>", "improved": "<improved>"}}
  ],
  "keywords": [
    {{"word": "<keyword from JD>", "found": true, "importance": "high"}},
    {{"word": "<keyword>", "found": false, "importance": "medium"}}
  ],
  "summary": {{
    "strengths": ["s1", "s2", "s3"],
    "gaps": ["g1", "g2", "g3"],
    "quickWins": ["w1", "w2", "w3"],
    "overallFeedback": "<2-3 sentences>"
  }},
  "suggestedRoles": [
    {{"title": "<role>", "company": "<company>", "matchPct": <75-95>, "emoji": "<emoji>", "tags": ["t1","t2","t3"], "level": "Senior", "type": "Remote"}},
    {{"title": "<role>", "company": "<company>", "matchPct": <75-95>, "emoji": "<emoji>", "tags": ["t1","t2"], "level": "Mid", "type": "Hybrid"}},
    {{"title": "<role>", "company": "<company>", "matchPct": <75-95>, "emoji": "<emoji>", "tags": ["t1","t2"], "level": "Lead", "type": "On-site"}},
    {{"title": "<role>", "company": "<company>", "matchPct": <75-95>, "emoji": "<emoji>", "tags": ["t1","t2"], "level": "Senior", "type": "Remote"}},
    {{"title": "<role>", "company": "<company>", "matchPct": <75-95>, "emoji": "<emoji>", "tags": ["t1","t2"], "level": "Senior", "type": "Hybrid"}}
  ]
}}"""

    response = GROQ_CLIENT.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=3000,
        temperature=0.3
    )
    raw = response.choices[0].message.content.strip()
    raw = re.sub(r'```json\s*', '', raw)
    raw = re.sub(r'```\s*', '', raw)
    return json.loads(raw.strip())

# ── Routes: Auth ──────────────────────────────────────────────────────────────
@app.route("/api/auth/register", methods=["POST"])
def register():
    d = request.get_json()
    u = (d.get("username") or "").strip().lower()
    p = d.get("password") or ""
    e = (d.get("email") or "").strip()
    if not u or len(u) < 3: return jsonify({"error":"Username must be 3+ chars"}), 400
    if not re.match(r'^[a-z0-9_]+$', u): return jsonify({"error":"Username: letters/numbers/underscore only"}), 400
    if len(p) < 8: return jsonify({"error":"Password must be 8+ chars"}), 400
    if not re.search(r'[A-Z]', p): return jsonify({"error":"Password needs an uppercase letter"}), 400
    if not re.search(r'[0-9]', p): return jsonify({"error":"Password needs a number"}), 400
    conn = get_db()
    existing = conn.execute("SELECT username FROM users WHERE username=?", (u,)).fetchone()
    if existing:
        conn.close()
        return jsonify({"error":"Username already taken"}), 409
    salt = secrets.token_hex(16)
    conn.execute(
        "INSERT INTO users (username, password_hash, salt, email, created_at) VALUES (?,?,?,?,?)",
        (u, hash_pw(p,salt), salt, e, datetime.datetime.now(datetime.timezone.utc).isoformat())
    )
    conn.commit()
    conn.close()
    token = make_token(u)
    resp = jsonify({"token":token,"username":u})
    resp.set_cookie("auth_token", token, httponly=True, samesite="Lax", max_age=JWT_HOURS*3600)
    return resp, 201

@app.route("/api/auth/login", methods=["POST"])
def login():
    d = request.get_json()
    u = (d.get("username") or "").strip().lower()
    p = d.get("password") or ""
    conn = get_db()
    user = conn.execute("SELECT * FROM users WHERE username=?", (u,)).fetchone()
    conn.close()
    if not user or not secrets.compare_digest(hash_pw(p, user["salt"]), user["password_hash"]):
        return jsonify({"error":"Invalid credentials"}), 401
    token = make_token(u)
    resp = jsonify({"token":token,"username":u})
    resp.set_cookie("auth_token", token, httponly=True, samesite="Lax", max_age=JWT_HOURS*3600)
    return resp

@app.route("/api/auth/logout", methods=["POST"])
def logout():
    resp = jsonify({"ok":True})
    resp.delete_cookie("auth_token")
    return resp

@app.route("/api/auth/me")
@require_auth
def me():
    conn = get_db()
    user = conn.execute("SELECT * FROM users WHERE username=?", (request.username,)).fetchone()
    total = conn.execute("SELECT COUNT(*) FROM analyses WHERE username=?", (request.username,)).fetchone()[0]
    conn.close()
    if not user:
        return jsonify({"error":"User not found"}), 404
    return jsonify({"username":request.username, "email":user["email"],
                    "created_at":user["created_at"], "total":total})

# ── Routes: PDF ───────────────────────────────────────────────────────────────
@app.route("/api/upload-pdf", methods=["POST"])
@require_auth
def upload_pdf():
    if not PDF_OK: return jsonify({"error":"pdfplumber not installed"}), 500
    if "file" not in request.files: return jsonify({"error":"No file"}), 400
    f = request.files["file"]
    if not f.filename.lower().endswith(".pdf"): return jsonify({"error":"PDF only"}), 400
    path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4().hex}.pdf")
    f.save(path)
    try:
        parts = []
        with pdfplumber.open(path) as pdf:
            for pg in pdf.pages:
                t = pg.extract_text()
                if t: parts.append(t)
        text = "\n".join(parts)
        if not text.strip(): return jsonify({"error":"No text found — PDF may be image-based"}), 422
        return jsonify({"text":text,"chars":len(text),"pages":len(parts)})
    except Exception as ex:
        return jsonify({"error":str(ex)}), 500
    finally:
        if os.path.exists(path): os.remove(path)

# ── Routes: Analyze ───────────────────────────────────────────────────────────
@app.route("/api/analyze", methods=["POST"])
@require_auth
def analyze():
    d = request.get_json()
    resume = (d.get("resume") or "").strip()
    job    = (d.get("job") or "").strip()
    if len(resume) < 50: return jsonify({"error":"Resume too short"}), 400
    if len(job)    < 30: return jsonify({"error":"Job description too short"}), 400

    ml = ml_analyze(resume, job)
    ai = None
    try:
        ai = call_gemini(resume, job, ml)
        if ai:
            print("✅ Gemini analysis successful")
    except Exception as ex:
        print(f"❌ Gemini error: {ex}")
        ai = None

    if ai:
        result = ai
        result["scoreBreakdown"] = ml["breakdown"]
        result["mlSim"] = ml["sim"]
        result["matchedSkills"] = ml["matched"]
        result["missingSkills"] = ml["missing"]
        result["resumeCategories"] = ml["resume_cats"]
    else:
        kws = [{"word":k,"found":k in resume.lower(),"importance":"high" if i<5 else "medium"}
               for i,k in enumerate(ml["keywords"][:12])]
        v = "strong" if ml["overall"]>=70 else "good" if ml["overall"]>=45 else "weak"
        result = {
            "overallScore": ml["overall"], "scoreBreakdown": ml["breakdown"],
            "mlSim": ml["sim"], "verdict": v,
            "verdictText": f"ML analysis: {ml['sim']}% TF-IDF cosine similarity. Set ANTHROPIC_API_KEY for AI coaching.",
            "matchedSkills": ml["matched"], "missingSkills": ml["missing"],
            "partialSkills": ml["extra"][:5], "bulletRewrites": [],
            "keywords": kws, "resumeCategories": ml["resume_cats"],
            "summary": {
                "strengths": [f"Matched skills: {', '.join(ml['matched'][:3])}" if ml['matched'] else "Good foundation"],
                "gaps": [f"Add: {s}" for s in ml["missing"][:3]],
                "quickWins": ["Quantify achievements with numbers","Mirror job keywords exactly","Strengthen your summary section"],
                "overallFeedback": f"ML cosine similarity: {ml['sim']}%. Add ANTHROPIC_API_KEY for full AI-powered analysis and bullet rewrites."
            },
            "suggestedRoles": []
        }

    conn = get_db()
    conn.execute(
        "INSERT INTO analyses (username, score, job, ts) VALUES (?,?,?,?)",
        (request.username, result.get("overallScore", 0), job[:60]+"...",
         datetime.datetime.now(datetime.timezone.utc).isoformat())
    )
    conn.commit()
    conn.close()
    return jsonify(result)

@app.route("/api/history")
@require_auth
def history():
    conn = get_db()
    rows = conn.execute(
        "SELECT score, job, ts FROM analyses WHERE username=? ORDER BY id DESC LIMIT 10",
        (request.username,)
    ).fetchall()
    conn.close()
    return jsonify({"analyses": [{"score":r["score"],"job":r["job"],"ts":r["ts"]} for r in rows]})

# ── Pages ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index(): return render_template("index.html")

@app.route("/app")
def app_page(): return render_template("app.html")

if __name__ == "__main__":
    print("\n  ResumeIQ v2 → http://localhost:5000")
    print(f"  Groq AI    : {'✅ Ready' if GROQ_OK and 'your-groq-key' not in GROQ_API_KEY else '❌ Add your Groq key'}")
    conn = get_db()
    user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    conn.close()
    print(f"  Database   : ✅ resumeiq.db — {user_count} user(s)\n")
    app.run(debug=True, host="0.0.0.0", port=5000)