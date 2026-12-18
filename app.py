import os
import json
import sqlite3
import threading
from datetime import datetime
from functools import wraps
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

app = Flask(__name__)
app.secret_key = (os.getenv("SECRET_KEY") or "verifact-dev-secret-key").strip()
DB_PATH = (
    os.getenv("DB_PATH")
    or ("/tmp/verifact.db" if os.getenv("VERCEL") else "verifact.db")
).strip()

# Initialize Gemini Client
GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or "").strip()
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

_db_init_lock = threading.Lock()
_db_initialized = False


# ---------------- DATABASE ----------------
def get_db():
    parent = os.path.dirname(DB_PATH)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS verifications (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                claim TEXT NOT NULL,
                verdict TEXT NOT NULL,
                confidence INTEGER NOT NULL,
                explanation TEXT NOT NULL,
                sources TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        """)
        conn.commit()


def ensure_db_initialized():
    global _db_initialized
    if _db_initialized:
        return
    with _db_init_lock:
        if not _db_initialized:
            init_db()
            _db_initialized = True


ensure_db_initialized()


@app.before_request
def _ensure_tables_before_request():
    ensure_db_initialized()


# ---------------- AUTH HELPER ----------------
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


# ---------------- AI FACT CHECKER ----------------
def fact_check_with_ai(claim: str) -> dict:
    if not client:
        return {
            "verdict": "Unverified",
            "confidence": 0,
            "explanation": "GEMINI_API_KEY is missing in your environment or .env file. Please add it and restart the server.",
            "sources": []
        }

    system_prompt = """
    You are VeriFact AI, an expert, objective fact-checker.
    Analyze the user's claim, headline, or statement carefully using both established knowledge and live Google Search results when needed.

    Rules:
1. Do NOT blindly flag basic facts as false (e.g., "The Sun rises in the East" is True; "Narendra Modi is the PM of India" is True if currently accurate per search).
2. Classify the claim into EXACTLY one of these four verdicts:
  - "True"
  - "False"
  - "Misleading"
  - "Unverified"
3. Give an honest confidence score between 0 and 100.
4. Write a clear, concise explanation (2-4 sentences).
5. Return ONLY valid JSON in this exact structure (no markdown fences, no extra text):
    {
      "verdict": "True",
      "confidence": 98,
      "explanation": "Your concise explanation here."
    }
    """

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=f"{system_prompt}\n\nClaim to verify:\n{claim}",
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
            ),
        )

        raw_text = (response.text or "").strip()
        # Clean markdown fences if the model includes them
        if raw_text.startswith("```"):
            parts = raw_text.split("```")
            if len(parts) >= 2:
                raw_text = parts[1]
                if raw_text.startswith("json"):
                    raw_text = raw_text[4:]
                raw_text = raw_text.strip()

        result = json.loads(raw_text)
        verdict = result.get("verdict", "Unverified")
        if verdict not in ["True", "False", "Misleading", "Unverified"]:
            verdict = "Unverified"

        confidence = int(result.get("confidence", 50))
        confidence = max(0, min(100, confidence))
        explanation = result.get("explanation", "No explanation provided.")

        # Extract real grounding sources returned by Google Search
        sources = []
        seen_urls = set()
        if response.candidates and response.candidates[0].grounding_metadata:
            gm = response.candidates[0].grounding_metadata
            if getattr(gm, "grounding_chunks", None):
                for chunk in gm.grounding_chunks:
                    web = getattr(chunk, "web", None)
                    if web and web.uri and web.uri not in seen_urls:
                        seen_urls.add(web.uri)
                        sources.append({
                            "title": web.title or web.uri,
                            "url": web.uri
                        })

        return {
            "verdict": verdict,
            "confidence": confidence,
            "explanation": explanation,
            "sources": sources[:5]
        }

    except Exception as e:
        return {
            "verdict": "Unverified",
            "confidence": 0,
            "explanation": f"Could not complete verification due to an error: {str(e)}",
            "sources": []
        }


# ---------------- ROUTES ----------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        with get_db() as conn:
            user = conn.execute(
                "SELECT * FROM users WHERE username = ?", (username,)
            ).fetchone()

        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            return redirect(url_for("dashboard"))
        flash("Invalid username or password.", "error")

    return render_template("auth.html", mode="login")


@app.route("/register", methods=["GET", "POST"])
def register():
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        if len(username) < 3:
            flash("Username must be at least 3 characters.", "error")
        elif len(password) < 6:
            flash("Password must be at least 6 characters.", "error")
        elif password != confirm:
            flash("Passwords do not match.", "error")
        else:
            try:
                with get_db() as conn:
                    conn.execute(
                        "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                        (username, generate_password_hash(password), datetime.now().strftime("%Y-%m-%d %H:%M"))
                    )
                    conn.commit()
                flash("Account created! Please log in.", "success")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("That username is already taken.", "error")

    return render_template("auth.html", mode="register")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/")
@login_required
def dashboard():
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM verifications WHERE user_id = ? ORDER BY id DESC",
            (session["user_id"],)
        ).fetchall()

    history = []
    for row in rows:
        history.append({
            "id": row["id"],
            "claim": row["claim"],
            "verdict": row["verdict"],
            "confidence": row["confidence"],
            "explanation": row["explanation"],
            "sources": json.loads(row["sources"]),
            "created_at": row["created_at"]
        })

    return render_template("index.html", username=session["username"], history=history)


@app.route("/api/verify", methods=["POST"])
@login_required
def api_verify():
    data = request.get_json() or {}
    claim = data.get("claim", "").strip()

    if len(claim) < 5:
        return jsonify({"error": "Please enter a valid claim or headline."}), 400

    result = fact_check_with_ai(claim)
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M")

    with get_db() as conn:
        cur = conn.execute(
            """INSERT INTO verifications
               (user_id, claim, verdict, confidence, explanation, sources, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                session["user_id"],
                claim,
                result["verdict"],
                result["confidence"],
                result["explanation"],
                json.dumps(result["sources"]),
                created_at
            )
        )
        conn.commit()
        record_id = cur.lastrowid

    return jsonify({
        "id": record_id,
        "claim": claim,
        "verdict": result["verdict"],
        "confidence": result["confidence"],
        "explanation": result["explanation"],
        "sources": result["sources"],
        "created_at": created_at
    })


@app.route("/api/history/<int:item_id>", methods=["DELETE"])
@login_required
def delete_history(item_id):
    with get_db() as conn:
        conn.execute(
            "DELETE FROM verifications WHERE id = ? AND user_id = ?",
            (item_id, session["user_id"])
        )
        conn.commit()
    return jsonify({"status": "deleted"})


if __name__ == "__main__":
    init_db()
    app.run(debug=True)
