import os
import sys
import io
import json
import base64
import sqlite3
from datetime import datetime
from functools import wraps

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

import cv2
import numpy as np
from PIL import Image, ImageOps
from flask import (
    Flask, render_template, request, redirect,
    url_for, session, flash, send_file, jsonify
)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

from skin_analyzer import analyze_skin
from face_engine import (
    save_user_face_sample, train_recognizer,
    recognize_face, extract_primary_face
)
from pdf_generator import generate_pdf_report

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(APP_DIR, "skin_analysis.db")
UPLOAD_DIR = os.path.join(APP_DIR, "static", "uploads")
FACES_DIR = os.path.join(APP_DIR, "static", "faces")
MODEL_PATH = os.path.join(APP_DIR, "face_model.yml")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
MAX_UPLOAD_BYTES = 16 * 1024 * 1024

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(FACES_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "skin-analysis-secret-key-2026")
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


# ---------------------------------------------------------------------------
# Database Utilities
# ---------------------------------------------------------------------------
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn

def init_db():
    with get_db() as db:
        # Users Table
        db.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                face_registered INTEGER NOT NULL DEFAULT 0,
                face_sample_path TEXT,
                created_at TEXT NOT NULL
            )
        """)
        # Analyses Table
        db.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                image_name TEXT NOT NULL,
                annotated_image_name TEXT NOT NULL,
                face_detected INTEGER NOT NULL,
                face_count INTEGER NOT NULL,
                overall_score INTEGER NOT NULL,
                primary_concern TEXT NOT NULL,
                acne_count INTEGER NOT NULL,
                acne_severity TEXT NOT NULL,
                dark_spot_count INTEGER NOT NULL,
                pigmentation_severity TEXT NOT NULL,
                wrinkle_count INTEGER NOT NULL,
                wrinkle_density REAL NOT NULL,
                wrinkle_severity TEXT NOT NULL,
                redness_percent REAL NOT NULL,
                redness_severity TEXT NOT NULL,
                texture_score REAL NOT NULL,
                texture_quality TEXT NOT NULL,
                recommendations_json TEXT NOT NULL,
                notes TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)

        # Seed default Admin and Demo user if none exist
        admin = db.execute("SELECT * FROM users WHERE username='admin'").fetchone()
        if not admin:
            db.execute("""
                INSERT INTO users (username, password_hash, role, face_registered, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, ("admin", generate_password_hash("admin1234"), "admin", 0, datetime.now().isoformat(timespec="seconds")))

        demo = db.execute("SELECT * FROM users WHERE username='demo'").fetchone()
        if not demo:
            db.execute("""
                INSERT INTO users (username, password_hash, role, face_registered, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, ("demo", generate_password_hash("demo1234"), "user", 0, datetime.now().isoformat(timespec="seconds")))


# ---------------------------------------------------------------------------
# Auth Decorators
# ---------------------------------------------------------------------------
def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Please sign in to access this page.", "warning")
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped

def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Please sign in to access the admin portal.", "warning")
            return redirect(url_for("login"))
        if session.get("role") != "admin":
            flash("Access denied: Administrator privileges required.", "error")
            return redirect(url_for("dashboard"))
        return view(*args, **kwargs)
    return wrapped


# ---------------------------------------------------------------------------
# Image Helpers
# ---------------------------------------------------------------------------
def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def decode_image_bytes(raw_bytes):
    """Converts raw image bytes to BGR numpy array with EXIF orientation correction."""
    pil_img = Image.open(io.BytesIO(raw_bytes))
    try:
        transposed = ImageOps.exif_transpose(pil_img)
        if transposed is not None:
            pil_img = transposed
    except Exception:
        pass
    pil_img = pil_img.convert("RGB")
    rgb = np.array(pil_img)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

def decode_base64_image(data_uri):
    """Decodes data:image/...;base64 string to BGR numpy array."""
    if not data_uri:
        raise ValueError("Empty image data received.")
    if "," in data_uri:
        header, encoded = data_uri.split(",", 1)
    else:
        encoded = data_uri
    raw = base64.b64decode(encoded.strip())
    return decode_image_bytes(raw)


# ---------------------------------------------------------------------------
# Public & Authentication Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return render_template("index.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        if len(username) < 3 or len(password) < 6:
            flash("Username must be at least 3 characters and password at least 6 characters.", "error")
            return render_template("register.html")
        try:
            with get_db() as db:
                db.execute(
                    "INSERT INTO users (username, password_hash, role, created_at) VALUES (?, ?, 'user', ?)",
                    (username, generate_password_hash(password), datetime.now().isoformat(timespec="seconds"))
                )
            flash("Account registered successfully! Please log in.", "success")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("That username is already taken. Please pick another.", "error")
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        with get_db() as db:
            user = db.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
        if user and check_password_hash(user["password_hash"], password):
            session.clear()
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["role"] = user["role"]
            session["face_registered"] = bool(user["face_registered"])
            flash(f"Welcome back, {user['username']}!", "success")
            if user["role"] == "admin":
                return redirect(url_for("admin_dashboard"))
            return redirect(url_for("dashboard"))
        flash("Invalid username or password.", "error")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("index"))


# ---------------------------------------------------------------------------
# Face Biometrics (Registration & Recognition)
# ---------------------------------------------------------------------------
@app.route("/register_face", methods=["POST"])
@login_required
def register_face():
    """Enrolls the logged-in user's face using webcam snapshot or uploaded file."""
    bgr_img = None
    data_uri = request.form.get("webcam_data")
    if data_uri:
        try:
            bgr_img = decode_base64_image(data_uri)
        except Exception as e:
            return jsonify({"success": False, "message": f"Could not decode camera image: {e}"}), 400
    elif "image" in request.files:
        upload = request.files["image"]
        if upload and upload.filename and allowed_file(upload.filename):
            try:
                bgr_img = decode_image_bytes(upload.read())
            except Exception as e:
                return jsonify({"success": False, "message": f"Could not read uploaded image: {e}"}), 400

    if bgr_img is None:
        return jsonify({"success": False, "message": "No valid face image provided. Please capture a frame or upload a portrait photo."}), 400

    user_id = session["user_id"]
    saved_path = save_user_face_sample(user_id, bgr_img, FACES_DIR, allow_fallback=False)
    if not saved_path:
        return jsonify({"success": False, "message": "No clear human face detected in the image. Please ensure your face is well-lit, looking at the camera, and try again."}), 400

    # Retrain recognizer
    sample_count = train_recognizer(FACES_DIR, MODEL_PATH)

    with get_db() as db:
        db.execute("UPDATE users SET face_registered=1, face_sample_path=? WHERE id=?",
                   (os.path.basename(saved_path), user_id))
    session["face_registered"] = True

    return jsonify({
        "success": True,
        "message": f"Biometric face profile registered successfully ({sample_count} training samples generated)!",
        "redirect": url_for("dashboard")
    })

@app.route("/face_login", methods=["POST"])
def face_login():
    """Identifies and logs in user using biometric face recognition from live camera or uploaded photo."""
    bgr_img = None

    # 1. Check for JSON / Form webcam_data
    data = request.get_json(silent=True) or request.form
    data_uri = data.get("webcam_data") if data else None

    if data_uri:
        try:
            bgr_img = decode_base64_image(data_uri)
        except Exception as e:
            return jsonify({"success": False, "message": f"Failed to decode camera frame: {e}"}), 400
    elif "image" in request.files:
        upload = request.files["image"]
        if upload and upload.filename and allowed_file(upload.filename):
            try:
                bgr_img = decode_image_bytes(upload.read())
            except Exception as e:
                return jsonify({"success": False, "message": f"Failed to parse uploaded image: {e}"}), 400

    if bgr_img is None:
        return jsonify({"success": False, "message": "No image data provided. Please use live webcam or upload a selfie."}), 400

    if not os.path.exists(MODEL_PATH):
        return jsonify({
            "success": False,
            "message": "No biometric face profiles enrolled in the system yet. Please sign in with password first and enroll your face in the dashboard."
        }), 400

    rec_res = recognize_face(bgr_img, MODEL_PATH, distance_threshold=82.0)
    if not rec_res["face_detected"]:
        return jsonify({
            "success": False,
            "message": "No face detected in camera viewfinder. Please face the camera directly in good lighting."
        }), 400

    if not rec_res["matched"] or rec_res["user_id"] is None:
        return jsonify({
            "success": False,
            "message": f"Face not recognized (match distance: {rec_res['raw_distance']}). Please register your face first or sign in with your password."
        }), 401

    with get_db() as db:
        user = db.execute("SELECT * FROM users WHERE id=?", (rec_res["user_id"],)).fetchone()

    if not user:
        return jsonify({"success": False, "message": "Associated user account not found in system."}), 404

    session.clear()
    session["user_id"] = user["id"]
    session["username"] = user["username"]
    session["role"] = user["role"]
    session["face_registered"] = bool(user["face_registered"])

    return jsonify({
        "success": True,
        "username": user["username"],
        "confidence": rec_res["confidence_pct"],
        "message": f"Identity verified: Welcome {user['username']}! ({rec_res['confidence_pct']}% confidence)",
        "redirect": url_for("dashboard") if user["role"] != "admin" else url_for("admin_dashboard")
    })


# ---------------------------------------------------------------------------
# User Workspace & Skin Analysis
# ---------------------------------------------------------------------------
@app.route("/dashboard")
@login_required
def dashboard():
    with get_db() as db:
        analyses = db.execute(
            "SELECT * FROM analyses WHERE user_id=? ORDER BY id DESC LIMIT 8",
            (session["user_id"],)
        ).fetchall()
        
        stats = db.execute("""
            SELECT 
                COUNT(*) as total_scans,
                AVG(overall_score) as avg_score,
                MIN(overall_score) as min_score,
                MAX(overall_score) as max_score
            FROM analyses WHERE user_id=?
        """, (session["user_id"],)).fetchone()

    return render_template("dashboard.html", analyses=analyses, stats=stats)

@app.route("/analyze", methods=["POST"])
@login_required
def analyze():
    """Handles image upload or live webcam snapshot for skin analysis."""
    bgr_img = None
    data_uri = request.form.get("webcam_data")

    if data_uri:
        try:
            bgr_img = decode_base64_image(data_uri)
        except Exception:
            flash("Error processing webcam frame.", "error")
            return redirect(url_for("dashboard"))
    elif "image" in request.files:
        upload = request.files["image"]
        if not upload or not upload.filename:
            flash("Please choose an image file or use the live camera.", "warning")
            return redirect(url_for("dashboard"))
        if not allowed_file(upload.filename):
            flash("Allowed formats: PNG, JPG, JPEG, WEBP.", "error")
            return redirect(url_for("dashboard"))
        raw = upload.read()
        if not raw:
            flash("The uploaded file is empty.", "error")
            return redirect(url_for("dashboard"))
        try:
            bgr_img = decode_image_bytes(raw)
        except Exception:
            flash("Could not parse image. Please upload a valid portrait photo.", "error")
            return redirect(url_for("dashboard"))

    if bgr_img is None:
        flash("No valid image data received.", "error")
        return redirect(url_for("dashboard"))

    # Execute comprehensive skin analysis
    metrics, annotated_bgr = analyze_skin(bgr_img)

    timestamp_str = datetime.now().strftime("%Y%m%d%H%M%S%f")
    orig_name = f"orig_{session['user_id']}_{timestamp_str}.jpg"
    annot_name = f"annot_{session['user_id']}_{timestamp_str}.jpg"

    cv2.imwrite(os.path.join(UPLOAD_DIR, orig_name), bgr_img)
    cv2.imwrite(os.path.join(UPLOAD_DIR, annot_name), annotated_bgr)

    # Insert into Database
    with get_db() as db:
        cur = db.execute("""
            INSERT INTO analyses (
                user_id, image_name, annotated_image_name, face_detected, face_count,
                overall_score, primary_concern, acne_count, acne_severity,
                dark_spot_count, pigmentation_severity, wrinkle_count, wrinkle_density,
                wrinkle_severity, redness_percent, redness_severity, texture_score,
                texture_quality, recommendations_json, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            session["user_id"], orig_name, annot_name,
            int(metrics["face_detected"]), metrics["face_count"],
            metrics["overall_score"], metrics["primary_concern"],
            metrics["acne_count"], metrics["acne_severity"],
            metrics["dark_spot_count"], metrics["pigmentation_severity"],
            metrics["wrinkle_count"], metrics["wrinkle_density"], metrics["wrinkle_severity"],
            metrics["redness_percent"], metrics["redness_severity"],
            metrics["texture_score"], metrics["texture_quality"],
            json.dumps(metrics["recommendations"]),
            "Visual CV assessment",
            datetime.now().isoformat(timespec="seconds")
        ))
        analysis_id = cur.lastrowid

    return redirect(url_for("result", analysis_id=analysis_id))

@app.route("/result/<int:analysis_id>")
@login_required
def result(analysis_id):
    with get_db() as db:
        row = db.execute("SELECT * FROM analyses WHERE id=?", (analysis_id,)).fetchone()
    if not row or (row["user_id"] != session["user_id"] and session.get("role") != "admin"):
        flash("Analysis record not found.", "error")
        return redirect(url_for("dashboard"))

    recs = json.loads(row["recommendations_json"]) if row["recommendations_json"] else {}
    return render_template("result.html", item=row, recs=recs)

@app.route("/analysis/delete/<int:analysis_id>", methods=["POST"])
@login_required
def delete_analysis(analysis_id):
    with get_db() as db:
        row = db.execute("SELECT * FROM analyses WHERE id=?", (analysis_id,)).fetchone()
        if not row:
            flash("Analysis record not found.", "error")
            return redirect(request.referrer or url_for("history"))

        if row["user_id"] != session["user_id"] and session.get("role") != "admin":
            flash("You do not have permission to delete this record.", "error")
            return redirect(url_for("dashboard"))

        for col in ["image_name", "annotated_image_name"]:
            if row[col]:
                p = os.path.join(UPLOAD_DIR, row[col])
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except Exception:
                        pass

        db.execute("DELETE FROM analyses WHERE id=?", (analysis_id,))

    flash(f"Analysis scan #{analysis_id} deleted successfully.", "success")
    return redirect(request.referrer or url_for("history"))


# ---------------------------------------------------------------------------
# Before & After Comparison Module
# ---------------------------------------------------------------------------
@app.route("/compare")
@login_required
def compare():
    user_id = session["user_id"]
    with get_db() as db:
        scans = db.execute(
            "SELECT id, overall_score, primary_concern, created_at FROM analyses WHERE user_id=? ORDER BY id ASC",
            (user_id,)
        ).fetchall()

    if len(scans) < 2:
        flash("You need at least 2 skin scans to perform a Before & After comparison.", "info")
        return redirect(url_for("dashboard"))

    scan1_id = request.args.get("scan1", type=int) or scans[0]["id"]
    scan2_id = request.args.get("scan2", type=int) or scans[-1]["id"]

    with get_db() as db:
        s1 = db.execute("SELECT * FROM analyses WHERE id=? AND user_id=?", (scan1_id, user_id)).fetchone()
        s2 = db.execute("SELECT * FROM analyses WHERE id=? AND user_id=?", (scan2_id, user_id)).fetchone()

    delta = None
    if s1 and s2:
        delta = {
            "score_diff": s2["overall_score"] - s1["overall_score"],
            "acne_diff": s2["acne_count"] - s1["acne_count"],
            "dark_spot_diff": s2["dark_spot_count"] - s1["dark_spot_count"],
            "wrinkle_diff": round(s2["wrinkle_density"] - s1["wrinkle_density"], 2),
            "redness_diff": round(s2["redness_percent"] - s1["redness_percent"], 1),
        }

    return render_template("compare.html", scans=scans, s1=s1, s2=s2, delta=delta)


# ---------------------------------------------------------------------------
# 8 Specialized Reports Suite
# ---------------------------------------------------------------------------
@app.route("/reports")
@login_required
def reports():
    user_id = session["user_id"]
    active_tab = request.args.get("tab", "skin_analysis")
    start_date = request.args.get("start_date", "")
    end_date = request.args.get("end_date", "")
    concern_filter = request.args.get("concern", "")

    with get_db() as db:
        all_scans = db.execute(
            "SELECT * FROM analyses WHERE user_id=? ORDER BY id DESC",
            (user_id,)
        ).fetchall()

        # Date-filtered
        query_date = "SELECT * FROM analyses WHERE user_id=?"
        params_date = [user_id]
        if start_date:
            query_date += " AND created_at >= ?"
            params_date.append(f"{start_date}T00:00:00")
        if end_date:
            query_date += " AND created_at <= ?"
            params_date.append(f"{end_date}T23:59:59")
        query_date += " ORDER BY id DESC"
        date_scans = db.execute(query_date, params_date).fetchall()

        # Concern-filtered
        if concern_filter:
            concern_scans = db.execute(
                "SELECT * FROM analyses WHERE user_id=? AND primary_concern LIKE ? ORDER BY id DESC",
                (user_id, f"%{concern_filter}%")
            ).fetchall()
        else:
            concern_scans = all_scans

        # Summary for User-Wise
        user_summary = db.execute("""
            SELECT 
                COUNT(*) as total_scans,
                AVG(overall_score) as avg_score,
                AVG(acne_count) as avg_acne,
                AVG(dark_spot_count) as avg_spots,
                AVG(wrinkle_density) as avg_wrinkles,
                AVG(redness_percent) as avg_redness
            FROM analyses WHERE user_id=?
        """, (user_id,)).fetchone()

    return render_template(
        "reports.html",
        active_tab=active_tab,
        all_scans=all_scans,
        date_scans=date_scans,
        concern_scans=concern_scans,
        user_summary=user_summary,
        start_date=start_date,
        end_date=end_date,
        concern_filter=concern_filter
    )

@app.route("/report/<int:analysis_id>/pdf")
@login_required
def report_pdf(analysis_id):
    with get_db() as db:
        row = db.execute("SELECT * FROM analyses WHERE id=?", (analysis_id,)).fetchone()
        if not row or (row["user_id"] != session["user_id"] and session.get("role") != "admin"):
            flash("Report not found.", "error")
            return redirect(url_for("reports"))
        user = db.execute("SELECT username FROM users WHERE id=?", (row["user_id"],)).fetchone()
        username = user["username"] if user else "User"

    pdf_buffer = generate_pdf_report(row, username)
    return send_file(
        pdf_buffer,
        as_attachment=True,
        download_name=f"SkinAnalysis_Report_{row['id']}.pdf",
        mimetype="application/pdf"
    )


# ---------------------------------------------------------------------------
# History
# ---------------------------------------------------------------------------
@app.route("/history")
@login_required
def history():
    with get_db() as db:
        analyses = db.execute(
            "SELECT * FROM analyses WHERE user_id=? ORDER BY id DESC",
            (session["user_id"],)
        ).fetchall()
    return render_template("history.html", analyses=analyses)


# ---------------------------------------------------------------------------
# Admin Portal & Monitoring
# ---------------------------------------------------------------------------
@app.route("/admin")
@admin_required
def admin_dashboard():
    with get_db() as db:
        users = db.execute("""
            SELECT u.*, COUNT(a.id) as scan_count, AVG(a.overall_score) as user_avg_score
            FROM users u
            LEFT JOIN analyses a ON u.id = a.user_id
            GROUP BY u.id
            ORDER BY u.id ASC
        """).fetchall()

        stats = db.execute("""
            SELECT 
                (SELECT COUNT(*) FROM users) as total_users,
                (SELECT COUNT(*) FROM analyses) as total_analyses,
                (SELECT AVG(overall_score) FROM analyses) as platform_avg_score,
                (SELECT COUNT(*) FROM users WHERE face_registered = 1) as biometric_users
        """).fetchone()

        recent_all = db.execute("""
            SELECT a.*, u.username 
            FROM analyses a
            JOIN users u ON a.user_id = u.id
            ORDER BY a.id DESC LIMIT 15
        """).fetchall()

    return render_template("admin.html", users=users, stats=stats, recent_all=recent_all)

@app.route("/admin/delete_user/<int:user_id>", methods=["POST"])
@admin_required
def admin_delete_user(user_id):
    if user_id == session["user_id"]:
        flash("You cannot delete your own admin account.", "error")
        return redirect(url_for("admin_dashboard"))

    # Remove face biometric sample files
    for filename in os.listdir(FACES_DIR):
        if filename.startswith(f"user_{user_id}_"):
            try:
                os.remove(os.path.join(FACES_DIR, filename))
            except Exception:
                pass

    # Retrain recognizer without this user
    train_recognizer(FACES_DIR, MODEL_PATH)

    with get_db() as db:
        db.execute("DELETE FROM users WHERE id=?", (user_id,))
    flash(f"User #{user_id} and associated biometric records deleted successfully.", "success")
    return redirect(url_for("admin_dashboard"))

@app.route("/admin/delete_face/<int:user_id>", methods=["POST"])
@admin_required
def admin_delete_face(user_id):
    with get_db() as db:
        user = db.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
        if not user:
            flash(f"User #{user_id} not found.", "error")
            return redirect(url_for("admin_dashboard"))

        for filename in os.listdir(FACES_DIR):
            if filename.startswith(f"user_{user_id}_"):
                try:
                    os.remove(os.path.join(FACES_DIR, filename))
                except Exception:
                    pass

        db.execute("UPDATE users SET face_registered=0, face_sample_path=NULL WHERE id=?", (user_id,))

        if session.get("user_id") == user_id:
            session["face_registered"] = False

    train_recognizer(FACES_DIR, MODEL_PATH)
    flash(f"Biometric face profile for user '{user['username']}' deleted successfully.", "success")
    return redirect(url_for("admin_dashboard"))

@app.route("/delete_my_face", methods=["POST"])
@login_required
def delete_my_face():
    user_id = session["user_id"]
    with get_db() as db:
        user = db.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
        if not user or not user["face_registered"]:
            flash("No enrolled face profile found to delete.", "info")
            return redirect(url_for("dashboard"))

        for filename in os.listdir(FACES_DIR):
            if filename.startswith(f"user_{user_id}_"):
                try:
                    os.remove(os.path.join(FACES_DIR, filename))
                except Exception:
                    pass

        db.execute("UPDATE users SET face_registered=0, face_sample_path=NULL WHERE id=?", (user_id,))
        session["face_registered"] = False

    train_recognizer(FACES_DIR, MODEL_PATH)
    flash("Your biometric face profile has been removed.", "success")
    return redirect(url_for("dashboard"))


# ---------------------------------------------------------------------------
# Error Handlers
# ---------------------------------------------------------------------------
@app.errorhandler(413)
def too_large(_error):
    flash("The selected image file is too large (maximum 16 MB).", "error")
    return redirect(url_for("dashboard"))

@app.errorhandler(404)
def not_found(_error):
    return render_template("index.html"), 404


if __name__ == "__main__":
    init_db()
    print("=" * 60)
    print("AI-Based Face Recognition and Skin Analysis System")
    print("Local URL:   http://127.0.0.1:5000")
    print("Network URL: http://0.0.0.0:5000")
    print("Default demo user: demo / demo1234")
    print("Default admin user: admin / admin1234")
    print("=" * 60)
    app.run(host="0.0.0.0", port=5000, debug=True)
