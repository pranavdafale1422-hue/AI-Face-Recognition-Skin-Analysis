import os
import sys
import json

APP_DIR = r"E:\Pythone Project\face_skin_analysis_project"
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from skin_analyzer import generate_recommendations
from pdf_generator import generate_pdf_report
from app import app

# 1. Test VERY GOOD report (Score >= 82)
recs_good = generate_recommendations(
    concern="Balanced / Minimal Findings",
    score=92,
    acne_count=0,
    dark_spot_count=0,
    wrinkle_density=0.5,
    redness_percent=1.5
)
assert recs_good["tier"] == "optimal", f"Expected optimal, got {recs_good['tier']}"
assert "Preventative Longevity" in recs_good["strategy_title"]
print("=" * 60)
print("1. VERY GOOD REPORT AI SOLUTION (Score >= 82)")
print("=" * 60)
print("Tier:", recs_good["tier"])
print("Grade:", recs_good["grade"])
print("Strategy:", recs_good["strategy_title"])
print("Actives:", recs_good["key_ingredients"])
print("Avoid:", recs_good["ingredients_to_avoid"])
print("DOs:", recs_good["dos"][:2])
print("DON'Ts:", recs_good["donts"][:2])
print("Timeline:", len(recs_good["recovery_timeline"]), "phases")
print("Clinical Guidance:", recs_good["clinical_guidance"])

# 2. Test BAD / SEVERE report (Score < 55)
recs_bad = generate_recommendations(
    concern="Acne & Blemishes",
    score=42,
    acne_count=18,
    dark_spot_count=6,
    wrinkle_density=12.0,
    redness_percent=18.5
)
assert recs_bad["tier"] == "severe", f"Expected severe, got {recs_bad['tier']}"
assert "Emergency Barrier" in recs_bad["strategy_title"]
print("\n" + "=" * 60)
print("2. BAD / SEVERE REPORT AI SOLUTION (Score < 55)")
print("=" * 60)
print("Tier:", recs_bad["tier"])
print("Grade:", recs_bad["grade"])
print("Strategy:", recs_bad["strategy_title"])
print("Actives:", recs_bad["key_ingredients"])
print("Avoid:", recs_bad["ingredients_to_avoid"])
print("DOs:", recs_bad["dos"][:2])
print("DON'Ts:", recs_bad["donts"][:2])
print("Timeline:", len(recs_bad["recovery_timeline"]), "phases")
print("Clinical Guidance:", recs_bad["clinical_guidance"])

# 3. Test PDF generation for both
row_good = {
    "id": 701, "created_at": "2026-11-03T10:00:00", "overall_score": 92,
    "image_name": "orig_test.jpg", "annotated_image_name": "annot_test.jpg",
    "face_detected": 1, "face_count": 1,
    "primary_concern": "Balanced Skin", "acne_count": 0, "acne_severity": "None",
    "dark_spot_count": 0, "pigmentation_severity": "None", "wrinkle_count": 1,
    "wrinkle_density": 0.5, "wrinkle_severity": "Smooth", "redness_percent": 1.5,
    "redness_severity": "Normal", "texture_score": 25.0, "texture_quality": "Smooth",
    "recommendations_json": json.dumps(recs_good)
}
pdf_good = generate_pdf_report(row_good, "GoodSkinUser")
assert len(pdf_good.getvalue()) > 2000
print(f"\n[OK] PDF for Very Good Report generated: {len(pdf_good.getvalue())} bytes.")

row_bad = {
    "id": 702, "created_at": "2026-11-03T10:05:00", "overall_score": 42,
    "image_name": "orig_test.jpg", "annotated_image_name": "annot_test.jpg",
    "face_detected": 1, "face_count": 1,
    "primary_concern": "Acne & Blemishes", "acne_count": 18, "acne_severity": "Severe",
    "dark_spot_count": 6, "pigmentation_severity": "Moderate", "wrinkle_count": 8,
    "wrinkle_density": 12.0, "wrinkle_severity": "Moderate", "redness_percent": 18.5,
    "redness_severity": "High", "texture_score": 120.0, "texture_quality": "Rough",
    "recommendations_json": json.dumps(recs_bad)
}
pdf_bad = generate_pdf_report(row_bad, "DistressedSkinUser")
assert len(pdf_bad.getvalue()) > 2000
print(f"[OK] PDF for Bad Report generated: {len(pdf_bad.getvalue())} bytes.")

# 4. Test Template Rendering in Flask
client = app.test_client()
with client.session_transaction() as sess:
    sess["user_id"] = 1
    sess["username"] = "admin"
    sess["role"] = "admin"

with app.test_request_context("/"):
    from flask import render_template
    html_good = render_template("result.html", item=row_good, recs=recs_good)
    assert "Preventative Longevity" in html_good
    assert "TIER 1" in html_good
    assert "GRADE" in html_good

    html_bad = render_template("result.html", item=row_bad, recs=recs_bad)
    assert "Emergency Barrier Reconstruction" in html_bad
    assert "TIER 4" in html_bad
    assert "GRADE" in html_bad
    assert "Clinical Dermatologist Advisory" in html_bad

print("[OK] Flask result.html rendered successfully for both Optimal and Severe tiers!")
print("\nALL AI SOLUTION LOGIC VERIFIED WITH ZERO ERRORS!")
