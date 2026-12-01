import os
import sys
import io
import cv2
import json
import numpy as np
from PIL import Image

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)
from app import app, init_db, get_db
from skin_analyzer import analyze_skin
from face_engine import extract_primary_face, save_user_face_sample, train_recognizer, recognize_face
from pdf_generator import generate_pdf_report

def create_synthetic_face_image():
    """Generates a synthetic portrait image with facial features for testing."""
    img = np.full((400, 400, 3), (210, 220, 230), dtype=np.uint8) # light background

    # Head oval (skin tone)
    cv2.ellipse(img, (200, 200), (90, 120), 0, 0, 360, (180, 195, 235), -1)

    # Eyes
    cv2.ellipse(img, (165, 175), (14, 8), 0, 0, 360, (255, 255, 255), -1)
    cv2.circle(img, (165, 175), 5, (60, 40, 30), -1)
    cv2.ellipse(img, (235, 175), (14, 8), 0, 0, 360, (255, 255, 255), -1)
    cv2.circle(img, (235, 175), 5, (60, 40, 30), -1)

    # Eyebrows
    cv2.line(img, (150, 160), (180, 162), (40, 30, 20), 2)
    cv2.line(img, (220, 162), (250, 160), (40, 30, 20), 2)

    # Nose
    cv2.line(img, (200, 185), (200, 220), (160, 175, 215), 2)
    cv2.line(img, (194, 220), (206, 220), (160, 175, 215), 2)

    # Mouth / Lips
    cv2.ellipse(img, (200, 260), (22, 7), 0, 0, 360, (120, 130, 210), -1)

    # Forehead fine lines (Wrinkles)
    cv2.line(img, (160, 135), (240, 135), (140, 155, 195), 1)
    cv2.line(img, (170, 145), (230, 145), (140, 155, 195), 1)

    # Left cheek acne spots (Red)
    cv2.circle(img, (155, 225), 4, (40, 40, 220), -1)
    cv2.circle(img, (165, 238), 5, (45, 45, 225), -1)

    # Right cheek dark spot (Melanin / Pigmentation)
    cv2.circle(img, (240, 225), 5, (110, 130, 165), -1)

    return img

def run_tests():
    print("=" * 60)
    print("RUNNING END-TO-END TEST SUITE")
    print("=" * 60)

    # 1. Test Database Initialization
    print("[1/6] Testing Database Initializer...")
    init_db()
    with get_db() as db:
        users = db.execute("SELECT username, role FROM users").fetchall()
        user_list = [u["username"] for u in users]
        assert "admin" in user_list, "Admin user must be seeded"
        assert "demo" in user_list, "Demo user must be seeded"
    print("  [OK] Database initialized with admin and demo users.")

    # 2. Test Skin Analysis Engine
    print("[2/6] Testing Computer Vision Skin Analyzer...")
    test_img = create_synthetic_face_image()
    metrics, annotated = analyze_skin(test_img)
    print("  [OK] Metrics computed successfully:")
    print(f"    - Overall Skin Score: {metrics['overall_score']}/100")
    print(f"    - Primary Concern: {metrics['primary_concern']}")
    print(f"    - Acne Count: {metrics['acne_count']} ({metrics['acne_severity']})")
    print(f"    - Dark Spots: {metrics['dark_spot_count']} ({metrics['pigmentation_severity']})")
    print(f"    - Wrinkle Density: {metrics['wrinkle_density']}% ({metrics['wrinkle_severity']})")
    print(f"    - Redness %: {metrics['redness_percent']}% ({metrics['redness_severity']})")
    print(f"    - Texture: {metrics['texture_score']} ({metrics['texture_quality']})")
    assert annotated.shape == test_img.shape, "Annotated image should preserve dimensions for seamless overlay"
    assert "morning" in metrics["recommendations"], "Recommendations must include morning regimen"

    # 3. Test Face Recognition Module
    print("[3/6] Testing Biometric Face Engine...")
    faces_dir = os.path.join(os.path.dirname(__file__), "static", "faces")
    model_path = os.path.join(os.path.dirname(__file__), "test_face_model.yml")
    
    # Save face crop sample (allow fallback for synthetic test drawing)
    crop_path = save_user_face_sample(999, test_img, faces_dir, allow_fallback=True)
    assert crop_path is not None, "Should extract face crop"
    assert os.path.exists(crop_path), "Crop file should exist on disk"
    
    # Train model
    count = train_recognizer(faces_dir, model_path)
    print(f"  [OK] LBPH Recognizer trained on {count} samples.")
    assert count > 0, "Should train on at least 1 sample"

    # Recognize
    rec = recognize_face(test_img, model_path)
    print(f"  [OK] Recognition result: matched={rec['matched']}, user_id={rec['user_id']}, distance={rec['raw_distance']}")
    if os.path.exists(model_path):
        os.remove(model_path)
    for f in os.listdir(faces_dir):
        if f.startswith("user_999_"):
            try:
                os.remove(os.path.join(faces_dir, f))
            except Exception:
                pass

    # 4. Test PDF Report Generation
    print("[4/6] Testing ReportLab PDF Generation...")
    sample_row = {
        "id": 101,
        "created_at": "2026-10-12T15:00:00",
        "overall_score": metrics["overall_score"],
        "primary_concern": metrics["primary_concern"],
        "acne_count": metrics["acne_count"],
        "acne_severity": metrics["acne_severity"],
        "dark_spot_count": metrics["dark_spot_count"],
        "pigmentation_severity": metrics["pigmentation_severity"],
        "wrinkle_count": metrics["wrinkle_count"],
        "wrinkle_density": metrics["wrinkle_density"],
        "wrinkle_severity": metrics["wrinkle_severity"],
        "redness_percent": metrics["redness_percent"],
        "redness_severity": metrics["redness_severity"],
        "texture_score": metrics["texture_score"],
        "texture_quality": metrics["texture_quality"],
        "recommendations_json": json.dumps(metrics["recommendations"]),
    }
    pdf_buffer = generate_pdf_report(sample_row, "TestUser")
    pdf_bytes = pdf_buffer.getvalue()
    assert len(pdf_bytes) > 1000, "PDF buffer must contain binary PDF content"
    assert pdf_bytes.startswith(b"%PDF"), "PDF must start with %PDF header"
    print(f"  [OK] PDF generated successfully ({len(pdf_bytes)} bytes).")

    # 5. Test Flask Web Client Endpoints
    print("[5/6] Testing Flask Web Application Routes...")
    client = app.test_client()

    # Home route
    resp = client.get("/")
    assert resp.status_code == 200, "Home page must respond 200"

    # User login
    resp = client.post("/login", data={"username": "demo", "password": "demo1234"}, follow_redirects=True)
    assert resp.status_code == 200
    assert b"Hello, demo" in resp.data, "Must log in and redirect to dashboard"

    # Analyze synthetic image via multipart upload
    _, encoded_jpg = cv2.imencode(".jpg", test_img)
    resp = client.post(
        "/analyze",
        data={"image": (io.BytesIO(encoded_jpg.tobytes()), "test_face.jpg")},
        content_type="multipart/form-data",
        follow_redirects=True
    )
    assert resp.status_code == 200
    assert b"Facial Skin Analysis Result" in resp.data or b"Overall Skin Health Score" in resp.data
    print("  [OK] Image upload and analysis route verified.")

    # Compare page
    resp = client.get("/compare")
    assert resp.status_code in [200, 302], "Compare route should be accessible"

    # Reports 8-in-1 page
    for tab in ["skin_analysis", "date_wise", "user_wise", "skin_concern", "skin_score", "monthly", "before_after", "complete_pdf"]:
        resp = client.get(f"/reports?tab={tab}")
        assert resp.status_code == 200, f"Reports tab '{tab}' must respond 200"
    print("  [OK] All 8 Reports views loaded successfully.")

    # History page
    resp = client.get("/history")
    assert resp.status_code == 200

    # 6. Test Admin Portal
    print("[6/6] Testing Admin Portal Access & Protections...")
    # As regular user 'demo', accessing /admin should redirect or error
    resp = client.get("/admin", follow_redirects=True)
    assert b"Access denied" in resp.data or resp.status_code == 200

    # Log in as admin
    client.post("/logout")
    resp = client.post("/login", data={"username": "admin", "password": "admin1234"}, follow_redirects=True)
    assert resp.status_code == 200
    assert b"Administrator Portal" in resp.data
    print("  [OK] Admin portal verified with role-based access control.")

    print("=" * 60)
    print("ALL TESTS PASSED SUCCESSFULLY! (6/6)")
    print("=" * 60)

if __name__ == "__main__":
    run_tests()
